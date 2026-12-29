import math
from contextlib import nullcontext
from functools import partial
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from infinity.models.basic import (
    AdaLNBeforeHead,
    CrossAttention,
    CrossAttnBlock,
    FastRMSNorm,
    SelfAttnBlock,
    flash_attn_func,
    precompute_rope2d_freqs_grid,
)
from infinity.models.flex_attn import FlexAttn
from infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates

try:
    from infinity.models.fused_op import fused_ada_layer_norm, fused_ada_rms_norm
except ImportError:
    fused_ada_layer_norm, fused_ada_rms_norm = None, None


class MultiInpIdentity(nn.Module):
    def forward(self, x, *args, **kwargs):
        return x


class TextAttentivePool(nn.Module):
    def __init__(self, Ct5: int, D: int):
        super().__init__()
        self.Ct5, self.D = Ct5, D
        if D > 4096:
            self.head_dim = 64
        else:
            self.head_dim = 128

        self.num_heads = Ct5 // self.head_dim
        self.ca = CrossAttention(
            for_attn_pool=True, embed_dim=self.D, kv_dim=Ct5, num_heads=self.num_heads
        )

    def forward(self, ca_kv):
        return self.ca(None, ca_kv).squeeze(1)


class SharedAdaLin(nn.Linear):
    def forward(self, cond_BD):
        C = self.weight.shape[0] // 6
        return super().forward(cond_BD).reshape(-1, 1, 6, C)


class MultipleLayers(nn.Module):
    def __init__(self, ls, num_blocks_in_a_chunk, index):
        super().__init__()
        self.module = nn.ModuleList()
        for i in range(index, index + num_blocks_in_a_chunk):
            self.module.append(ls[i])

    def forward(
        self,
        x,
        cond_BD,
        ca_kv,
        attn_bias_or_two_vector,
        attn_fn=None,
        scale_schedule=None,
        rope2d_freqs_grid=None,
        scale_ind=0,
    ):
        h = x
        for m in self.module:
            h = m(
                x=h,
                cond_BD=cond_BD,
                ca_kv=ca_kv,
                attn_bias_or_two_vector=attn_bias_or_two_vector,
                attn_fn=attn_fn,
                scale_schedule=scale_schedule,
                rope2d_freqs_grid=rope2d_freqs_grid,
                scale_ind=scale_ind,
            )
        return h


class Infinity(nn.Module):
    def __init__(
        self,
        vae_local,
        text_channels=0,
        text_maxlen=0,
        selecting_idx=None,
        embed_dim=1024,
        depth=16,
        num_heads=16,
        mlp_ratio=4.0,
        drop_rate=0.0,
        drop_path_rate=0.0,
        norm_eps=1e-6,
        rms_norm=False,
        shared_aln=False,
        head_aln=True,
        cond_drop_rate=0.1,
        rand_uncond=False,
        cross_attn_layer_scale=-1.0,
        nm0=False,
        tau=1,
        cos_attn=True,
        swiglu=False,
        raw_scale_schedule=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
        head_depth=1,
        top_p=0.0,
        top_k=0.0,
        customized_flash_attn=False,
        fused_mlp=False,
        fused_norm=False,
        block_chunks=1,
        pad_to_multiplier=0,
        use_flex_attn=False,
        batch_size=2,
        add_lvl_embeding_only_first_block=1,
        use_bit_label=1,
        rope2d_each_sa_layer=0,
        rope2d_normalized_by_hw=0,
        pn=None,
        aspect_ratios=None,
        video_frames=1,
        max_scales=20,
        apply_spatial_patchify=0,
        inference_mode=False,
    ):
        self.C = embed_dim
        self.inference_mode = inference_mode
        self.apply_spatial_patchify = apply_spatial_patchify

        if self.apply_spatial_patchify:
            self.d_vae = vae_local.embed_dim * 4
        else:
            self.d_vae = vae_local.embed_dim
        self.use_bit_label = use_bit_label

        self.codebook_dim = self.d_vae

        self.V = (self.codebook_dim * 2) if self.use_bit_label else vae_local.vocab_size
        self.bit_mask = vae_local.quantizer.lfq.mask if self.use_bit_label else None

        self.Ct5 = text_channels
        self.depth = depth
        self.num_heads = num_heads
        self.batch_size = batch_size
        self.mlp_ratio = mlp_ratio
        self.cond_drop_rate = cond_drop_rate

        self.norm_eps = norm_eps
        self.prog_si = -1
        self.pn = pn
        self.aspect_ratios = aspect_ratios if aspect_ratios else h_div_w_templates
        self.video_frames = video_frames
        self.max_scales = max_scales

        assert add_lvl_embeding_only_first_block in [0, 1]
        self.add_lvl_embeding_only_first_block = add_lvl_embeding_only_first_block
        assert rope2d_each_sa_layer in [0, 1]
        self.rope2d_each_sa_layer = rope2d_each_sa_layer
        self.rope2d_normalized_by_hw = rope2d_normalized_by_hw
        head_up_method = ""
        word_patch_size = 1 if head_up_method in {"", "no"} else 2
        if word_patch_size > 1:
            assert all(raw_pn % word_patch_size == 0 for raw_pn in raw_scale_schedule), (
                f"raw_scale_schedule={raw_scale_schedule}, not compatible with word_patch_size={word_patch_size}"
            )

        self.pad_to_multiplier = max(1, pad_to_multiplier)

        customized_kernel_installed = any(
            "Infinity" in arg_name for arg_name in flash_attn_func.__code__.co_varnames
        )
        self.customized_flash_attn = customized_flash_attn and customized_kernel_installed
        if customized_flash_attn and not customized_kernel_installed:
            import warnings

            warnings.warn("Custom FlashAttention is unavailable", ImportWarning)

        self.raw_scale_schedule = raw_scale_schedule
        self.first_l = 1
        self.top_p, self.top_k = (
            max(min(top_p, 1), 0),
            (round(top_k * self.V) if 0 < top_k < 1 else round(top_k)),
        )
        if self.top_p < 1e-5:
            self.top_p = 0
        if self.top_k >= self.V or self.top_k <= 0:
            self.top_k = 0

        super().__init__()
        self.maybe_record_function = nullcontext
        self.text_maxlen = text_maxlen

        self.t2i = text_channels != 0

        init_std = math.sqrt(1 / self.C / 3)
        self.norm0_cond = nn.Identity()

        if self.t2i:
            self.selecting_idx = None
            self.num_classes = 0
            self.D = self.C

            cfg_uncond = torch.empty(self.text_maxlen, self.Ct5)
            rng = torch.Generator(device="cpu")
            rng.manual_seed(0)
            torch.nn.init.trunc_normal_(cfg_uncond, std=1.2, generator=rng)
            cfg_uncond /= self.Ct5**0.5
            if rand_uncond:
                self.register_buffer("cfg_uncond", cfg_uncond)
            else:
                self.cfg_uncond = nn.Parameter(cfg_uncond)

            self.text_norm = FastRMSNorm(self.Ct5, elementwise_affine=True, eps=norm_eps)

            self.text_proj_for_sos = TextAttentivePool(self.Ct5, self.D)

            self.text_proj_for_ca = nn.Sequential(
                nn.Linear(self.Ct5, self.D),
                nn.GELU(approximate="tanh"),
                nn.Linear(self.D, self.D),
            )
        else:
            if selecting_idx is None:
                num_classes = 1000
                selecting_idx = torch.full(
                    (1, num_classes),
                    fill_value=1 / num_classes,
                    dtype=torch.float32,
                    device=torch.device("cpu"),
                )
            self.selecting_idx = selecting_idx
            self.num_classes = selecting_idx.shape[-1]
            self.D = self.C
            self.class_emb = nn.Embedding(self.num_classes + 1, self.C)
            nn.init.trunc_normal_(self.class_emb.weight.data, mean=0, std=init_std)

        self.pos_start = nn.Parameter(torch.empty(1, self.first_l, self.C))
        nn.init.trunc_normal_(self.pos_start.data, mean=0, std=init_std)
        if self.rope2d_each_sa_layer:
            rope2d_freqs_grid = precompute_rope2d_freqs_grid(
                dim=self.C // self.num_heads,
                dynamic_resolution_h_w=dynamic_resolution_h_w,
                pad_to_multiplier=self.pad_to_multiplier,
                rope2d_normalized_by_hw=self.rope2d_normalized_by_hw,
            )
            self.rope2d_freqs_grid = rope2d_freqs_grid
        else:
            raise ValueError(
                f"self.rope2d_each_sa_layer={self.rope2d_each_sa_layer} not implemented"
            )

        self.lvl_embed = nn.Embedding(15, self.C)
        nn.init.trunc_normal_(self.lvl_embed.weight.data, mean=0, std=init_std)

        norm_layer = partial(FastRMSNorm if rms_norm else nn.LayerNorm, eps=norm_eps)
        self.norm0_ve = norm_layer(self.d_vae) if nm0 else nn.Identity()

        self.word_embed = nn.Linear(self.d_vae, self.C)

        self.shared_ada_lin = (
            nn.Sequential(nn.SiLU(inplace=False), SharedAdaLin(self.D, 6 * self.C))
            if shared_aln
            else nn.Identity()
        )

        if fused_norm:
            fused_norm_func = fused_ada_rms_norm if rms_norm else fused_ada_layer_norm
        else:
            fused_norm_func = None

        self.use_flex_attn = use_flex_attn
        self.attn_fn_compile_dict = {}
        self.batch_size = batch_size
        if self.use_flex_attn:
            self.attn_fn_compile_dict = self.compile_flex_attn()

        self.drop_path_rate = drop_path_rate
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        self.unregistered_blocks = []
        for block_idx in range(depth):
            block = (CrossAttnBlock if self.t2i else SelfAttnBlock)(
                embed_dim=self.C,
                kv_dim=self.D,
                cross_attn_layer_scale=cross_attn_layer_scale,
                cond_dim=self.D,
                act=True,
                shared_aln=shared_aln,
                norm_layer=norm_layer,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                drop_path=dpr[block_idx],
                tau=tau,
                cos_attn=cos_attn,
                swiglu=swiglu,
                customized_flash_attn=self.customized_flash_attn,
                fused_mlp=fused_mlp,
                fused_norm_func=fused_norm_func,
                use_flex_attn=use_flex_attn,
                batch_size=batch_size,
                pad_to_multiplier=pad_to_multiplier,
                rope2d_normalized_by_hw=rope2d_normalized_by_hw,
            )
            self.unregistered_blocks.append(block)

        V = self.V
        if head_aln:
            self.head_nm = AdaLNBeforeHead(
                self.C, self.D, act=True, norm_layer=norm_layer, fused_norm_func=fused_norm_func
            )
            self.head = (
                nn.Linear(self.C, V)
                if head_depth == 1
                else nn.Sequential(
                    nn.Linear(self.C, self.C, bias=True),
                    nn.GELU(approximate="tanh"),
                    nn.Linear(self.C, V),
                )
            )
        else:
            self.head_nm = MultiInpIdentity()
            self.head = (
                nn.Sequential(norm_layer(self.C), nn.Linear(self.C, V))
                if head_depth == 1
                else nn.Sequential(
                    norm_layer(self.C),
                    nn.Linear(self.C, self.C, bias=True),
                    nn.GELU(approximate="tanh"),
                    nn.Linear(self.C, V),
                )
            )

        self.num_block_chunks = block_chunks or 1
        self.num_blocks_in_a_chunk = depth // block_chunks
        assert self.num_blocks_in_a_chunk * block_chunks == depth

        if self.num_block_chunks == 1:
            self.blocks = nn.ModuleList(self.unregistered_blocks)
        else:
            self.block_chunks = nn.ModuleList()
            for i in range(self.num_block_chunks):
                self.block_chunks.append(
                    MultipleLayers(
                        self.unregistered_blocks,
                        self.num_blocks_in_a_chunk,
                        i * self.num_blocks_in_a_chunk,
                    )
                )

    def compile_flex_attn(self):
        attn_fn_compile_dict = {}
        for h_div_w in self.aspect_ratios:
            h_div_w_template = h_div_w_templates[
                np.argmin(np.abs(float(h_div_w) - h_div_w_templates))
            ]
            full_scale_schedule = dynamic_resolution_h_w[h_div_w_template][self.pn]["scales"]

            if self.inference_mode:
                apply_flex_attn_scales = list(range(1, 1 + len(full_scale_schedule)))
                mask_type = "infinity_infer_mask_with_kv_cache"
                auto_padding = True
            else:
                mask_type = "var"
                auto_padding = False
                apply_flex_attn_scales = [min(self.max_scales, len(full_scale_schedule))]
            for scales_num in apply_flex_attn_scales:
                scale_schedule = full_scale_schedule[:scales_num]
                scale_schedule = [
                    (min(t, self.video_frames // 4 + 1), h, w) for (t, h, w) in scale_schedule
                ]
                patchs_nums_tuple = tuple(scale_schedule)
                SEQ_L = sum(pt * ph * pw for pt, ph, pw in patchs_nums_tuple)
                aligned_L = (
                    SEQ_L + (self.pad_to_multiplier - SEQ_L % self.pad_to_multiplier)
                    if SEQ_L % self.pad_to_multiplier != 0
                    else SEQ_L
                )
                attn_fn = FlexAttn(
                    block_scales=patchs_nums_tuple,
                    mask_type=mask_type,
                    B=self.batch_size,
                    H=self.num_heads,
                    L=aligned_L,
                    auto_padding=auto_padding,
                )
                attn_fn_compile_dict[patchs_nums_tuple] = attn_fn

            if self.video_frames > 1:
                scale_schedule = [(1, h, w) for (t, h, w) in scale_schedule]
                patchs_nums_tuple = tuple(scale_schedule)
                SEQ_L = sum(pt * ph * pw for pt, ph, pw in patchs_nums_tuple)
                aligned_L = (
                    SEQ_L + (self.pad_to_multiplier - SEQ_L % self.pad_to_multiplier)
                    if SEQ_L % self.pad_to_multiplier != 0
                    else SEQ_L
                )
                attn_fn = FlexAttn(
                    block_scales=patchs_nums_tuple,
                    mask_type=mask_type,
                    B=self.batch_size,
                    H=self.num_heads,
                    L=aligned_L,
                )
                attn_fn_compile_dict[patchs_nums_tuple] = attn_fn
        return attn_fn_compile_dict

    def get_logits(self, h: torch.Tensor, cond_BD: Optional[torch.Tensor]):
        with torch.amp.autocast("cuda", enabled=False):
            return self.head(self.head_nm(h.float(), cond_BD.float()))

    def add_lvl_embeding(self, feature, scale_ind, scale_schedule, need_to_pad=0):
        bs, seq_len, c = feature.shape
        patch_t, patch_h, patch_w = scale_schedule[scale_ind]
        t_mul_h_mul_w = patch_t * patch_h * patch_w
        assert t_mul_h_mul_w + need_to_pad == seq_len
        feature[:, :t_mul_h_mul_w] += self.lvl_embed(
            scale_ind * torch.ones((bs, t_mul_h_mul_w), dtype=torch.int).to(feature.device)
        )
        return feature

    def add_lvl_embeding_for_x_BLC(self, x_BLC, scale_schedule, need_to_pad=0):
        ptr = 0
        x_BLC_list = []
        for scale_ind, patch_t_h_w in enumerate(scale_schedule):
            scale_seq_len = np.array(patch_t_h_w[:3]).prod()
            x_BLC_this_scale = x_BLC[:, ptr : ptr + scale_seq_len]
            ptr += scale_seq_len
            x_BLC_this_scale = self.add_lvl_embeding(x_BLC_this_scale, scale_ind, scale_schedule)
            x_BLC_list.append(x_BLC_this_scale)
        assert x_BLC.shape[1] == (ptr + need_to_pad), f"{x_BLC.shape[1]} != {ptr} + {need_to_pad}"
        x_BLC_list.append(x_BLC[:, ptr:])
        x_BLC = torch.cat(x_BLC_list, dim=1)
        return x_BLC

    def forward(
        self,
        text_condition,
        vae,
        scale_schedule,
        labels,
        prefix_count: int,
        seed: int,
        amp_dtype: torch.dtype = torch.bfloat16,
    ):
        guidance, temperature = 3.0, 0.5
        K = len(scale_schedule)
        prefix_count = int(prefix_count)
        if not (0 <= prefix_count <= K):
            raise ValueError(f"prefix_count must be in [0,{K}], got {prefix_count}")

        device = self.pos_start.device
        kv_compact, lens, cu_seqlens_k, max_seqlen_k = text_condition
        kv_compact = kv_compact.to(device, non_blocking=True)
        cu_seqlens_k = cu_seqlens_k.to(device, non_blocking=True)
        B = len(lens)
        bs = 2 * B
        kv_compact_un = kv_compact.clone()
        total = 0
        for length in lens:
            length = int(length)
            kv_compact_un[total : total + length] = self.cfg_uncond[:length]
            total += length
        kv_compact = torch.cat((kv_compact, kv_compact_un), dim=0)
        cu_seqlens_k = torch.cat((cu_seqlens_k, cu_seqlens_k[1:] + cu_seqlens_k[-1]), dim=0)
        final_size = scale_schedule[-1]

        with torch.amp.autocast("cuda", enabled=False):
            kv_compact = self.text_norm(kv_compact).contiguous()
            sos = cond_BD = (
                self.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k))
                .float()
                .contiguous()
            )
            kv_compact = self.text_proj_for_ca(kv_compact).contiguous()
            ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k
            last_stage = sos.unsqueeze(1).expand(bs, 1, -1) + self.pos_start.expand(bs, 1, -1)
            cond_BD_or_gss = self.shared_ada_lin(cond_BD.float()).float().contiguous()

        summed_codes = 0
        final_hidden = None
        final_discrete_cond = None
        sampling_rng = torch.Generator(device=device).manual_seed(seed)
        scale_dim = int(vae.codebook_dim)
        for b in self.unregistered_blocks:
            (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(True)

        try:
            for si, pn in enumerate(scale_schedule):
                need_to_pad = 0
                attn_fn = None
                if getattr(self, "use_flex_attn", False):
                    attn_fn = self.attn_fn_compile_dict.get(tuple(scale_schedule[: si + 1]), None)

                for block_idx, chunk in enumerate(self.block_chunks):
                    if self.add_lvl_embeding_only_first_block and block_idx == 0:
                        last_stage = self.add_lvl_embeding(
                            last_stage, si, scale_schedule, need_to_pad=need_to_pad
                        )
                    if not self.add_lvl_embeding_only_first_block:
                        last_stage = self.add_lvl_embeding(
                            last_stage, si, scale_schedule, need_to_pad=need_to_pad
                        )

                    with torch.amp.autocast(
                        "cuda",
                        enabled=torch.cuda.is_available(),
                        dtype=amp_dtype,
                        cache_enabled=True,
                    ):
                        last_stage = chunk(
                            x=last_stage,
                            cond_BD=cond_BD_or_gss,
                            ca_kv=ca_kv,
                            attn_bias_or_two_vector=None,
                            attn_fn=attn_fn,
                            scale_schedule=scale_schedule,
                            rope2d_freqs_grid=self.rope2d_freqs_grid,
                            scale_ind=si,
                        )

                if si < prefix_count:
                    indices = labels[si].to(device=device, non_blocking=True)
                else:
                    with torch.amp.autocast(
                        "cuda",
                        enabled=torch.cuda.is_available(),
                        dtype=amp_dtype,
                        cache_enabled=True,
                    ):
                        logits = self.get_logits(last_stage, cond_BD)
                        logits = logits.mul(1.0 / temperature)
                        logits = guidance * logits[:B] + (1.0 - guidance) * logits[B:]
                    tmp_bs, tmp_seq_len, tmp_v = logits.shape
                    if tmp_v % 2 != 0:
                        raise RuntimeError(
                            f"Expected bit-label suffix logits V divisible by 2, got {tuple(logits.shape)}"
                        )
                    bit_logits = logits.reshape(tmp_bs, tmp_seq_len, -1, 2)
                    bit_logits = bit_logits[:, :, :scale_dim, :]
                    flat_logits = bit_logits.reshape(tmp_bs, -1, 2)
                    sampled = sample_tokens(flat_logits, top_k=2, top_p=0.97, rng=sampling_rng)
                    indices = sampled.reshape(tmp_bs, tmp_seq_len, scale_dim).to(torch.int32)

                if int(indices.shape[-1]) != scale_dim:
                    raise RuntimeError(
                        f"Scale {si} label width {indices.shape[-1]} != expected {scale_dim}"
                    )

                _, ph, pw = pn
                idx = indices.reshape(B, ph, pw, -1).unsqueeze(1)
                codes = vae.quantizer.lfq.indices_to_codes(idx, label_type="bit_label")

                if si == K - 1:
                    final_hidden = last_stage[:B]
                    final_tokens = (
                        codes.squeeze(-3)
                        .reshape(B, codes.shape[1], -1)
                        .permute(0, 2, 1)
                        .contiguous()
                    )
                    final_discrete_cond = self.word_embed(self.norm0_ve(final_tokens))
                    summed_codes = summed_codes + codes
                else:
                    summed_codes = summed_codes + F.interpolate(
                        codes, size=final_size, mode=vae.quantizer.z_interplote_up
                    )
                    next_codes = F.interpolate(
                        summed_codes,
                        size=scale_schedule[si + 1],
                        mode=vae.quantizer.z_interplote_up,
                    )
                    next_tokens = (
                        next_codes.squeeze(-3)
                        .reshape(B, next_codes.shape[1], -1)
                        .permute(0, 2, 1)
                        .contiguous()
                    )
                    last_stage = self.word_embed(self.norm0_ve(next_tokens))
                    last_stage = last_stage.repeat(2, 1, 1)

            condition = final_hidden + final_discrete_cond
            return summed_codes.squeeze(2).contiguous(), condition.contiguous()

        finally:
            for b in self.unregistered_blocks:
                (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(False)

    def load_state_dict(self, state_dict: Dict[str, Any], strict=False, assign=False):
        for k in state_dict:
            if "cfg_uncond" in k:
                old, new = state_dict[k], self.cfg_uncond.data
                min_tlen = min(old.shape[0], new.shape[0])
                if min_tlen == old.shape[0]:
                    state_dict[k] = torch.cat(
                        (old.to(device=new.device, dtype=new.dtype), new[min_tlen:])
                    )
                else:
                    state_dict[k] = old[:min_tlen]

        for buf_name in (
            "lvl_1L",
            "attn_bias_for_masking",
            "Infinity_visible_kvlen",
            "Infinity_invisible_qlen",
        ):
            state_dict.pop(buf_name, None)
            if hasattr(self, buf_name):
                state_dict[buf_name] = getattr(self, buf_name)

        return super().load_state_dict(state_dict=state_dict, strict=strict, assign=assign)


def sample_tokens(
    logits: torch.Tensor, top_k: int = 0, top_p: float = 0.0, rng=None
) -> torch.Tensor:
    batch, length, vocab = logits.shape
    if top_k > 0:
        top_k = min(top_k, vocab)
        idx_to_remove = logits < logits.topk(top_k, largest=True, sorted=False, dim=-1)[0].amin(
            dim=-1, keepdim=True
        )
        logits.masked_fill_(idx_to_remove, -torch.inf)
    if top_p > 0:
        sorted_logits, sorted_idx = logits.sort(dim=-1, descending=False)
        sorted_idx_to_remove = sorted_logits.softmax(dim=-1).cumsum_(dim=-1) <= (1 - top_p)
        sorted_idx_to_remove[..., -1:] = False
        logits.masked_fill_(
            sorted_idx_to_remove.scatter(sorted_idx.ndim - 1, sorted_idx, sorted_idx_to_remove),
            -torch.inf,
        )
    return torch.multinomial(
        logits.softmax(dim=-1).view(-1, vocab),
        num_samples=1,
        replacement=True,
        generator=rng,
    ).view(batch, length)
