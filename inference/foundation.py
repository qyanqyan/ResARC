import numpy as np
import torch
import torch.nn.functional as F

from infinity.models.basic import CrossAttnBlock


def set_all_seeds(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def encode_prompt(text_tokenizer, text_encoder, prompt: str):
    tokens = text_tokenizer(
        text=[prompt or ""],
        max_length=512,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    input_ids = tokens.input_ids.cuda(non_blocking=True)
    mask = tokens.attention_mask.cuda(non_blocking=True)
    text_features = text_encoder(input_ids=input_ids, attention_mask=mask)[
        "last_hidden_state"
    ].float()

    lens = mask.sum(dim=-1).tolist()
    cu_seqlens_k = F.pad(mask.sum(dim=-1).to(dtype=torch.int32).cumsum_(0), (1, 0))
    max_length = max(lens)

    kv_compact = []
    for len_i, feat_i in zip(lens, text_features.unbind(0)):
        kv_compact.append(feat_i[:len_i])
    kv_compact = torch.cat(kv_compact, dim=0)
    return (kv_compact, lens, cu_seqlens_k, max_length)


def infinity_autocast():
    return torch.amp.autocast(
        "cuda",
        enabled=torch.cuda.is_available(),
        dtype=torch.bfloat16,
        cache_enabled=True,
    )


def to_uint8_hwc(image):
    pixels = ((image.clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8)
    return pixels[0].permute(1, 2, 0).contiguous().cpu().numpy()


@torch.no_grad()
def quantize_scales(vae, scale_schedule, raw_features):
    with torch.amp.autocast("cuda", enabled=False):
        B = raw_features.shape[0]
        codes_out = raw_features.unsqueeze(2) if raw_features.dim() == 4 else raw_features
        accumulated = 0
        bit_labels = []

        for si, scale_item in enumerate(scale_schedule):
            pt, ph, pw = scale_item
            residual = codes_out - accumulated
            if si != len(scale_schedule) - 1:
                residual = F.interpolate(
                    residual,
                    size=(pt, ph, pw),
                    mode=vae.quantizer.z_interplote_down,
                ).contiguous()

            quantized, _, bit_indices = vae.quantizer.lfq(residual, pm=None)
            bit_labels.append(bit_indices)

            accumulated = (
                accumulated
                + F.interpolate(
                    quantized,
                    size=scale_schedule[-1][:3],
                    mode=vae.quantizer.z_interplote_up,
                ).contiguous()
            )

        labels = [item.reshape(B, -1, vae.codebook_dim) for item in bit_labels]
    return labels


@torch.no_grad()
def decode_tokens(vae, indices, pn):
    B = indices.shape[0]
    _, ph, pw = pn
    idx = indices.reshape(B, ph, pw, -1).unsqueeze(1)
    return vae.quantizer.lfq.indices_to_codes(idx, label_type="bit_label")


@torch.no_grad()
def decode_scales(vae, labels, scale_schedule):
    final_size = scale_schedule[-1]
    summed_codes = 0
    last_si = len(scale_schedule) - 1
    for si, pn in enumerate(scale_schedule):
        codes = decode_tokens(vae, labels[si], pn)
        if si != last_si:
            summed_codes = summed_codes + F.interpolate(
                codes, size=final_size, mode=vae.quantizer.z_interplote_up
            )
        else:
            summed_codes = summed_codes + codes
    return summed_codes.squeeze(2).contiguous()


@torch.no_grad()
def prefix_probabilities(infinity, vae, scale_schedule, text_condition, labels, prefix_count):
    kv_compact, lens, cu_seqlens_k, max_seqlen_k = text_condition

    bs = B = 1
    kv_compact = infinity.text_norm(kv_compact)
    sos = cond_BD = infinity.text_proj_for_sos((kv_compact, cu_seqlens_k, max_seqlen_k))
    kv_compact = infinity.text_proj_for_ca(kv_compact)
    ca_kv = kv_compact, cu_seqlens_k, max_seqlen_k

    last_stage = sos.unsqueeze(1).expand(bs, 1, -1) + infinity.pos_start.expand(bs, 1, -1)
    with torch.amp.autocast("cuda", enabled=False):
        cond_BD_or_gss = infinity.shared_ada_lin(cond_BD.float()).float().contiguous()

    for b in infinity.unregistered_blocks:
        (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(True)

    prob_list = []
    summed_codes = 0

    try:
        for si, pn in enumerate(scale_schedule[:prefix_count]):
            need_to_pad = 0
            attn_fn = None
            if infinity.use_flex_attn:
                attn_fn = infinity.attn_fn_compile_dict.get(tuple(scale_schedule[: (si + 1)]), None)

            for block_idx, b in enumerate(infinity.block_chunks):
                if block_idx == 0 or not infinity.add_lvl_embeding_only_first_block:
                    last_stage = infinity.add_lvl_embeding(
                        last_stage, si, scale_schedule, need_to_pad=need_to_pad
                    )

                for m in b.module:
                    with infinity_autocast():
                        last_stage = m(
                            x=last_stage,
                            cond_BD=cond_BD_or_gss,
                            ca_kv=ca_kv,
                            attn_bias_or_two_vector=None,
                            attn_fn=attn_fn,
                            scale_schedule=scale_schedule,
                            rope2d_freqs_grid=infinity.rope2d_freqs_grid,
                            scale_ind=si,
                        )

            with infinity_autocast():
                logits = infinity.get_logits(last_stage[:B], cond_BD[:B])
            prob_list.append(logits.reshape(-1, 2).softmax(dim=-1))

            if si + 1 == prefix_count:
                break
            codes = decode_tokens(vae, labels[si], pn)
            summed_codes = summed_codes + F.interpolate(
                codes, size=scale_schedule[-1], mode=vae.quantizer.z_interplote_up
            )
            next_codes = F.interpolate(
                summed_codes, size=scale_schedule[si + 1], mode=vae.quantizer.z_interplote_up
            )
            next_codes = next_codes.squeeze(-3).reshape(
                next_codes.shape[0], next_codes.shape[1], -1
            )
            next_codes = torch.permute(next_codes, [0, 2, 1])
            last_stage = infinity.word_embed(infinity.norm0_ve(next_codes))
    finally:
        for b in infinity.unregistered_blocks:
            (b.sa if isinstance(b, CrossAttnBlock) else b.attn).kv_caching(False)

    return prob_list
