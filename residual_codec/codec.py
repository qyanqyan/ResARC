from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from .entropy import LaplaceEntropyModel, bits_from_likelihood
from .layers import (
    DepthConvBlock,
    FeatureAffine,
    Fuse,
    ResidualBlockUpsample,
    ResidualBlockWithStride,
    conv3x3,
)


@dataclass(frozen=True)
class CodecConfig:
    latent_channels: int = 32
    condition_channels: int = 2048
    context_channels: int = 64
    enc_channels_1: int = 96
    enc_channels_2: int = 128
    y_channels: int = 192
    z_channels: int = 96
    embedding_dim: int = 128
    num_prefix_classes: int = 14
    rate_levels: int = 14
    rate_anchors: int = 14
    lambda_anchors: Tuple[float, ...] = (1.0,) * 14
    z_support: int = 63
    y_support: int = 127


class KIndexedChannelGain(nn.Module):
    def __init__(
        self,
        num_k: int,
        channels: int,
        initial_gain_by_k: Sequence[float],
    ) -> None:
        super().__init__()
        values = tuple(float(value) for value in initial_gain_by_k)
        if len(values) != int(num_k):
            raise ValueError(f"initial_gain_by_k must have {num_k} values, got {len(values)}")
        if any(not math.isfinite(value) or value <= 0.0 for value in values):
            raise ValueError("all initial k gains must be finite and positive")
        initial = torch.tensor(values, dtype=torch.float32).log()
        initial = initial[:, None, None, None].expand(-1, int(channels), 1, 1)
        self.log_gain_by_k = nn.Parameter(initial.clone())

    def forward(
        self,
        k: int | torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        if isinstance(k, int):
            indices = torch.full((int(batch_size),), int(k), device=device, dtype=torch.long)
        else:
            indices = k.to(device=device, dtype=torch.long).view(-1)
            if indices.numel() == 1 and int(batch_size) > 1:
                indices = indices.expand(int(batch_size))
        if indices.numel() != int(batch_size):
            raise ValueError(f"k batch mismatch: {indices.numel()} vs {batch_size}")
        if int(indices.min()) < 1 or int(indices.max()) > 12:
            raise ValueError("coded generation residual requires k in [1,12]")
        log_gain = self.log_gain_by_k[indices].clamp(-4.0, 4.0)
        return torch.exp(log_gain)


class GenerationResidualCodec(nn.Module):
    _COMPACT_MAGIC = bytes.fromhex("56 32 31 43")
    _COMPACT_VERSION = 12
    _COMPACT_HEADER = struct.Struct("<4sBB")
    _COMPACT_FIXED_BYTES = _COMPACT_HEADER.size + 8 + 4

    def __init__(
        self,
        *,
        latent_channels: int = 32,
        condition_channels: int = 2048,
        context_channels: int = 64,
        enc_channels_1: int = 96,
        enc_channels_2: int = 128,
        y_channels: int = 192,
        z_channels: int = 96,
        embedding_dim: int = 128,
        num_prefix_classes: int = 14,
        rate_levels: int = 14,
        rate_anchors: int = 14,
        lambda_anchors: Sequence[float] = (1.0,) * 14,
        z_support: int = 63,
        y_support: int = 127,
    ) -> None:
        super().__init__()
        if y_channels % 4 != 0:
            raise ValueError("y_channels must be divisible by four")
        if len(lambda_anchors) != int(rate_anchors):
            raise ValueError("lambda_anchors length must equal rate_anchors")
        if any(float(x) <= 0 or not math.isfinite(float(x)) for x in lambda_anchors):
            raise ValueError("all lambda anchors must be finite and positive")

        self.config = CodecConfig(
            latent_channels=int(latent_channels),
            condition_channels=int(condition_channels),
            context_channels=int(context_channels),
            enc_channels_1=int(enc_channels_1),
            enc_channels_2=int(enc_channels_2),
            y_channels=int(y_channels),
            z_channels=int(z_channels),
            embedding_dim=int(embedding_dim),
            num_prefix_classes=int(num_prefix_classes),
            rate_levels=int(rate_levels),
            rate_anchors=int(rate_anchors),
            lambda_anchors=tuple(float(x) for x in lambda_anchors),
            z_support=int(z_support),
            y_support=int(y_support),
        )
        c = self.config

        self.prefix_embedding = nn.Embedding(c.num_prefix_classes, c.embedding_dim)
        self.condition_mlp = nn.Sequential(
            nn.Linear(c.embedding_dim, c.embedding_dim),
            nn.SiLU(),
            nn.Linear(c.embedding_dim, c.embedding_dim),
        )

        self.infinity_condition_proj = nn.Linear(c.condition_channels, c.context_channels)
        self.context_in = nn.Sequential(
            conv3x3(c.context_channels + c.latent_channels, c.context_channels),
            DepthConvBlock(c.context_channels, c.context_channels),
        )
        self.context_down_1 = nn.Sequential(
            ResidualBlockWithStride(c.context_channels, c.enc_channels_1),
            DepthConvBlock(c.enc_channels_1, c.enc_channels_1),
        )
        self.context_down_2 = nn.Sequential(
            ResidualBlockWithStride(c.enc_channels_1, c.enc_channels_2),
            DepthConvBlock(c.enc_channels_2, c.enc_channels_2),
        )
        self.context_down_3 = nn.Sequential(
            ResidualBlockWithStride(c.enc_channels_2, c.y_channels),
            DepthConvBlock(c.y_channels, c.y_channels),
        )

        self.log_residual_scale = nn.Parameter(torch.zeros(c.num_prefix_classes, c.latent_channels))

        self.analysis_down_1 = ResidualBlockWithStride(
            c.latent_channels * 2 + c.context_channels, c.enc_channels_1
        )
        self.analysis_fuse_1 = Fuse(c.enc_channels_1, c.enc_channels_1, c.enc_channels_1)
        self.analysis_blocks_1 = nn.Sequential(
            DepthConvBlock(c.enc_channels_1, c.enc_channels_1),
            DepthConvBlock(c.enc_channels_1, c.enc_channels_1),
        )
        self.analysis_affine_1 = FeatureAffine(c.embedding_dim, c.enc_channels_1)

        self.analysis_down_2 = ResidualBlockWithStride(c.enc_channels_1, c.enc_channels_2)
        self.analysis_fuse_2 = Fuse(c.enc_channels_2, c.enc_channels_2, c.enc_channels_2)
        self.analysis_blocks_2 = nn.Sequential(
            DepthConvBlock(c.enc_channels_2, c.enc_channels_2),
            DepthConvBlock(c.enc_channels_2, c.enc_channels_2),
            DepthConvBlock(c.enc_channels_2, c.enc_channels_2),
        )
        self.analysis_affine_2 = FeatureAffine(c.embedding_dim, c.enc_channels_2)

        self.analysis_down_3 = ResidualBlockWithStride(c.enc_channels_2, c.y_channels)
        self.analysis_fuse_3 = Fuse(c.y_channels, c.y_channels, c.y_channels)
        self.analysis_blocks_3 = nn.Sequential(
            DepthConvBlock(c.y_channels, c.y_channels),
            DepthConvBlock(c.y_channels, c.y_channels),
            DepthConvBlock(c.y_channels, c.y_channels),
        )
        self.analysis_affine_3 = FeatureAffine(c.embedding_dim, c.y_channels)
        self.analysis_out = conv3x3(c.y_channels, c.y_channels)

        prior_in = c.y_channels + c.embedding_dim
        self.prior_fusion = nn.Sequential(
            nn.Conv2d(prior_in, c.y_channels * 2, kernel_size=1),
            DepthConvBlock(c.y_channels * 2, c.y_channels * 2),
            DepthConvBlock(c.y_channels * 2, c.y_channels * 3),
        )
        spatial_in = c.y_channels + c.y_channels * 3
        self.spatial_adaptors = nn.ModuleList(
            [nn.Conv2d(spatial_in, c.y_channels * 3, kernel_size=1) for _ in range(3)]
        )
        self.spatial_prior = nn.Sequential(
            DepthConvBlock(c.y_channels * 3, c.y_channels * 3),
            DepthConvBlock(c.y_channels * 3, c.y_channels * 2),
            DepthConvBlock(c.y_channels * 2, c.y_channels * 2),
        )

        self.synthesis_in = nn.Sequential(
            DepthConvBlock(c.y_channels, c.y_channels),
            DepthConvBlock(c.y_channels, c.y_channels),
            DepthConvBlock(c.y_channels, c.y_channels),
        )
        self.synthesis_affine_3 = FeatureAffine(c.embedding_dim, c.y_channels)
        self.synthesis_fuse_3 = Fuse(c.y_channels, c.y_channels, c.y_channels)
        self.synthesis_up_2 = ResidualBlockUpsample(c.y_channels, c.enc_channels_2)
        self.synthesis_fuse_2 = Fuse(c.enc_channels_2, c.enc_channels_2, c.enc_channels_2)
        self.synthesis_blocks_2 = nn.Sequential(
            DepthConvBlock(c.enc_channels_2, c.enc_channels_2),
            DepthConvBlock(c.enc_channels_2, c.enc_channels_2),
            DepthConvBlock(c.enc_channels_2, c.enc_channels_2),
        )
        self.synthesis_affine_2 = FeatureAffine(c.embedding_dim, c.enc_channels_2)
        self.synthesis_up_1 = ResidualBlockUpsample(c.enc_channels_2, c.enc_channels_1)
        self.synthesis_fuse_1 = Fuse(c.enc_channels_1, c.enc_channels_1, c.enc_channels_1)
        self.synthesis_blocks_1 = nn.Sequential(
            DepthConvBlock(c.enc_channels_1, c.enc_channels_1),
            DepthConvBlock(c.enc_channels_1, c.enc_channels_1),
        )
        self.synthesis_affine_1 = FeatureAffine(c.embedding_dim, c.enc_channels_1)
        self.synthesis_up_0 = ResidualBlockUpsample(c.enc_channels_1, c.context_channels)
        self.synthesis_fuse_0 = Fuse(c.context_channels, c.context_channels, c.context_channels)
        self.synthesis_blocks_0 = nn.Sequential(
            DepthConvBlock(c.context_channels, c.context_channels),
            DepthConvBlock(c.context_channels, c.context_channels),
        )
        self.synthesis_out = conv3x3(c.context_channels, c.latent_channels)

        self.laplace_model = LaplaceEntropyModel(support=c.y_support)
        self.register_buffer(
            "lambda_anchors_tensor",
            torch.tensor(c.lambda_anchors, dtype=torch.float32),
            persistent=True,
        )
        self._mask_cache: Dict[Tuple[int, int, str, torch.dtype], Tuple[torch.Tensor, ...]] = {}

        self.k_gain = KIndexedChannelGain(c.num_prefix_classes, c.y_channels, (1.0,) * 14)

    def _condition_indices(
        self,
        prefix_count: int | torch.Tensor,
        rate_index: int | torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        def _to_index(value: int | torch.Tensor, max_value: int, name: str) -> torch.Tensor:
            if isinstance(value, int):
                tensor = torch.full((batch_size,), int(value), device=device, dtype=torch.long)
            else:
                tensor = value.to(device=device, dtype=torch.long).view(-1)
                if tensor.numel() == 1 and batch_size > 1:
                    tensor = tensor.expand(batch_size)
            if tensor.numel() != batch_size:
                raise ValueError(f"{name} batch mismatch")
            if int(tensor.min()) < 0 or int(tensor.max()) >= max_value:
                raise ValueError(f"{name} outside [0,{max_value - 1}]")
            return tensor

        prefix = _to_index(prefix_count, self.config.num_prefix_classes, "prefix_count")
        rate = _to_index(rate_index, self.config.rate_levels, "rate_index")
        return prefix, rate

    def _residual_scale(self, prefix: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        log_scale = self.log_residual_scale[prefix].clamp(-4.0, 4.0)
        return torch.exp(log_scale).to(dtype=dtype)[:, :, None, None]

    def _context_pyramid(
        self,
        q_mix: torch.Tensor,
        condition_blc: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if q_mix.ndim != 4:
            raise ValueError(f"q_mix must be BCHW, got {tuple(q_mix.shape)}")
        if condition_blc.ndim != 3:
            raise ValueError(f"Infinity condition must be BLC, got {tuple(condition_blc.shape)}")
        b, _, h, w = q_mix.shape
        if condition_blc.shape[0] != b or condition_blc.shape[1] != h * w:
            raise ValueError(
                f"condition/q_mix mismatch: cond={tuple(condition_blc.shape)} q_mix={tuple(q_mix.shape)}"
            )
        condition_f = F.layer_norm(
            condition_blc.float(),
            (int(condition_blc.shape[-1]),),
            eps=1e-5,
        ).clamp(-8.0, 8.0)
        cond = (
            self.infinity_condition_proj(condition_f)
            .transpose(1, 2)
            .reshape(b, self.config.context_channels, h, w)
        )
        c0 = self.context_in(torch.cat((cond, q_mix), dim=1))
        c1 = self.context_down_1(c0)
        c2 = self.context_down_2(c1)
        c3 = self.context_down_3(c2)
        return c0, c1, c2, c3

    def _analysis(
        self,
        residual_norm: torch.Tensor,
        q_mix: torch.Tensor,
        contexts: Tuple[torch.Tensor, ...],
        embedding: torch.Tensor,
    ) -> torch.Tensor:
        c0, c1, c2, c3 = contexts
        x = self.analysis_down_1(torch.cat((residual_norm, q_mix, c0), dim=1))
        x = self.analysis_fuse_1(x, c1)
        x = self.analysis_affine_1(self.analysis_blocks_1(x), embedding)
        x = self.analysis_down_2(x)
        x = self.analysis_fuse_2(x, c2)
        x = self.analysis_affine_2(self.analysis_blocks_2(x), embedding)
        x = self.analysis_down_3(x)
        x = self.analysis_fuse_3(x, c3)
        x = self.analysis_affine_3(self.analysis_blocks_3(x), embedding)
        return self.analysis_out(x)

    @staticmethod
    def _split_common(common: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_raw, scale_raw, means = common.chunk(3, dim=1)
        quant_step = (F.softplus(q_raw.float().clamp(-20.0, 20.0)) + 0.5).clamp(0.5, 24.0)
        scales = (F.softplus(scale_raw.float().clamp(-20.0, 20.0)) + 0.01).clamp(0.01, 64.0)
        means = means.float().clamp(-64.0, 64.0)
        return quant_step.to(common.dtype), scales.to(common.dtype), means.to(common.dtype)

    @staticmethod
    def _spatial_parameters(raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        scale_raw, means = raw.chunk(2, dim=1)
        scales = (F.softplus(scale_raw.float().clamp(-20.0, 20.0)) + 0.01).clamp(0.01, 64.0)
        means = means.float().clamp(-64.0, 64.0)
        return scales.to(raw.dtype), means.to(raw.dtype)

    def _masks(
        self, h: int, w: int, dtype: torch.dtype, device: torch.device
    ) -> Tuple[torch.Tensor, ...]:
        key = (int(h), int(w), str(device), dtype)
        cached = self._mask_cache.get(key)
        if cached is not None:
            return cached
        patterns = (
            ((1, 0), (0, 0)),
            ((0, 1), (0, 0)),
            ((0, 0), (1, 0)),
            ((0, 0), (0, 1)),
        )
        masks = []
        for pattern in patterns:
            micro = torch.tensor(pattern, dtype=dtype, device=device)
            mask = micro.repeat((h + 1) // 2, (w + 1) // 2)[:h, :w]
            masks.append(mask[None, None])
        result = tuple(masks)
        self._mask_cache[key] = result
        return result

    @staticmethod
    def _quantize_masked(
        y_group: torch.Tensor,
        scales_group: torch.Tensor,
        means_group: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        means_masked = means_group * mask
        residual = (y_group - means_masked) * mask
        quantized = torch.round(residual)
        reconstructed = quantized + means_masked
        return residual, quantized, reconstructed, scales_group * mask

    def _four_part_forward(
        self,
        y_scaled: torch.Tensor,
        common: torch.Tensor,
        *,
        return_passes: bool,
    ) -> Dict[str, Any]:
        quant_step, common_scales, common_means = self._split_common(common)
        y_norm = y_scaled / quant_step
        y_groups = list(y_norm.chunk(4, dim=1))
        h, w = int(y_norm.shape[-2]), int(y_norm.shape[-1])
        masks = self._masks(h, w, y_norm.dtype, y_norm.device)
        schedule = (
            (0, 1, 2, 3),
            (3, 2, 1, 0),
            (2, 3, 0, 1),
            (1, 0, 3, 2),
        )
        group_reconstructed = [torch.zeros_like(group) for group in y_groups]
        group_residual = [torch.zeros_like(group) for group in y_groups]
        group_quantized = [torch.zeros_like(group) for group in y_groups]
        group_scales = [torch.zeros_like(group) for group in y_groups]
        pass_quantized: List[torch.Tensor] = []
        pass_scales: List[torch.Tensor] = []

        scales = common_scales
        means = common_means
        for pass_id, mask_ids in enumerate(schedule):
            scale_groups = list(scales.chunk(4, dim=1))
            mean_groups = list(means.chunk(4, dim=1))
            current_q = []
            current_s = []
            for group_id, mask_id in enumerate(mask_ids):
                residual, quantized, reconstructed, masked_scale = self._quantize_masked(
                    y_groups[group_id],
                    scale_groups[group_id],
                    mean_groups[group_id],
                    masks[mask_id],
                )
                group_residual[group_id] = group_residual[group_id] + residual
                group_quantized[group_id] = group_quantized[group_id] + quantized
                group_reconstructed[group_id] = group_reconstructed[group_id] + reconstructed
                group_scales[group_id] = group_scales[group_id] + masked_scale
                current_q.append(quantized)
                current_s.append(masked_scale)
            pass_quantized.append(sum(current_q[1:], current_q[0]))
            pass_scales.append(sum(current_s[1:], current_s[0]))

            if pass_id < 3:
                y_hat_so_far = torch.cat(group_reconstructed, dim=1)
                params = torch.cat((y_hat_so_far, common), dim=1)
                raw = self.spatial_prior(self.spatial_adaptors[pass_id](params))
                scales, means = self._spatial_parameters(raw)

        y_residual = torch.cat(group_residual, dim=1)
        y_quantized = torch.cat(group_quantized, dim=1)
        y_hat_norm = torch.cat(group_reconstructed, dim=1)
        scales_hat = torch.cat(group_scales, dim=1)
        result: Dict[str, Any] = {
            "y_residual": y_residual,
            "y_quantized": y_quantized,
            "y_hat_scaled": y_hat_norm * quant_step,
            "scales_hat": scales_hat,
            "quant_step": quant_step,
        }
        if return_passes:
            result["pass_quantized"] = pass_quantized
            result["pass_scales"] = pass_scales
        return result

    def _four_part_decode_incremental(
        self,
        stream_decoder,
        common: torch.Tensor,
    ) -> torch.Tensor:
        quant_step, common_scales, common_means = self._split_common(common)
        b, channels, h, w = common_means.shape
        if b != 1:
            raise ValueError("actual residual bitstream decoding currently requires batch size 1")
        group_channels = channels // 4
        masks = self._masks(h, w, common.dtype, common.device)
        schedule = (
            (0, 1, 2, 3),
            (3, 2, 1, 0),
            (2, 3, 0, 1),
            (1, 0, 3, 2),
        )
        group_reconstructed = [
            torch.zeros(
                (1, group_channels, h, w),
                device=common.device,
                dtype=common.dtype,
            )
            for _ in range(4)
        ]
        scales = common_scales
        means = common_means
        for pass_id, mask_ids in enumerate(schedule):
            scale_groups = list(scales.chunk(4, dim=1))
            mean_groups = list(means.chunk(4, dim=1))
            pass_scale = torch.zeros_like(scale_groups[0])
            for group_id, mask_id in enumerate(mask_ids):
                pass_scale = pass_scale + scale_groups[group_id] * masks[mask_id]
            indexes = self.laplace_model.build_indexes(pass_scale)
            q_pass = stream_decoder.decode(indexes, dtype=common.dtype)
            for group_id, mask_id in enumerate(mask_ids):
                mask = masks[mask_id]
                group_reconstructed[group_id] = (
                    group_reconstructed[group_id] + (q_pass + mean_groups[group_id]) * mask
                )
            if pass_id < 3:
                y_hat_so_far = torch.cat(group_reconstructed, dim=1)
                params = torch.cat((y_hat_so_far, common), dim=1)
                raw = self.spatial_prior(self.spatial_adaptors[pass_id](params))
                scales, means = self._spatial_parameters(raw)
        stream_decoder.finish()
        return torch.cat(group_reconstructed, dim=1) * quant_step

    def _synthesis_core(
        self,
        y_hat: torch.Tensor,
        contexts: Tuple[torch.Tensor, ...],
        embedding: torch.Tensor,
    ) -> torch.Tensor:
        c0, c1, c2, c3 = contexts
        x = self.synthesis_affine_3(self.synthesis_in(y_hat), embedding)
        x = self.synthesis_fuse_3(x, c3)
        x = self.synthesis_up_2(x)
        x = self.synthesis_fuse_2(x, c2)
        x = self.synthesis_affine_2(self.synthesis_blocks_2(x), embedding)
        x = self.synthesis_up_1(x)
        x = self.synthesis_fuse_1(x, c1)
        x = self.synthesis_affine_1(self.synthesis_blocks_1(x), embedding)
        x = self.synthesis_up_0(x)
        x = self.synthesis_fuse_0(x, c0)
        return self.synthesis_out(self.synthesis_blocks_0(x))

    def _common_prior_nohyper(self, c3: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        emb_map = embedding[:, :, None, None].expand(-1, -1, int(c3.shape[-2]), int(c3.shape[-1]))
        return self.prior_fusion(torch.cat((c3, emb_map), dim=1))

    @torch.no_grad()
    def update_entropy_coders(self) -> None:
        self.laplace_model.update()

    @staticmethod
    def _validate_k_value(k: int | torch.Tensor) -> None:
        if isinstance(k, int):
            minimum = maximum = int(k)
        else:
            value = k.detach().to(dtype=torch.long).view(-1)
            if value.numel() == 0:
                raise ValueError("k tensor must not be empty")
            minimum, maximum = int(value.min()), int(value.max())
        if minimum < 1 or maximum > 12:
            raise ValueError("coded generation residual requires k in [1,12]")

    def _embedding(self, prefix: torch.Tensor, internal_k_alias: torch.Tensor) -> torch.Tensor:
        if not torch.equal(prefix, internal_k_alias):
            raise RuntimeError("internal k alias diverged from prefix_count")
        return self.condition_mlp(self.prefix_embedding(prefix))

    def _stable_direct_synthesis(
        self,
        y_hat: torch.Tensor,
        contexts: Tuple[torch.Tensor, ...],
        embedding: torch.Tensor,
        *,
        common: torch.Tensor,
        gain: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        residual, reference = self._direct_synthesis_impl(
            y_hat,
            contexts,
            embedding,
            common=common,
            gain=gain,
        )
        fallback_used = not (
            bool(torch.isfinite(residual.detach()).all())
            and bool(torch.isfinite(reference.detach()).all())
        )
        if fallback_used:
            del residual, reference
            with torch.amp.autocast(
                device_type=y_hat.device.type,
                enabled=False,
            ):
                residual, reference = self._direct_synthesis_impl(
                    y_hat.float(),
                    tuple(context.float() for context in contexts),
                    embedding.float(),
                    common=common.float(),
                    gain=gain.float(),
                )
        residual = residual.float().clamp(-64.0, 64.0)
        reference = reference.float().clamp(-64.0, 64.0)
        fallback = torch.full(
            (int(y_hat.shape[0]),),
            1.0 if fallback_used else 0.0,
            device=y_hat.device,
            dtype=torch.float32,
        )
        return residual, reference, fallback

    def _direct_synthesis_impl(
        self,
        y_hat: torch.Tensor,
        contexts: Tuple[torch.Tensor, ...],
        embedding: torch.Tensor,
        *,
        common: torch.Tensor,
        gain: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        raw = self._synthesis_core(y_hat, contexts, embedding)
        return raw, torch.zeros_like(raw)

    @classmethod
    def _pack_compact(cls, *, prefix_count: int, stream: bytes) -> bytes:
        if not 1 <= int(prefix_count) <= 12:
            raise ValueError("compact residual requires k in [1,12]")
        if not stream:
            raise ValueError("compact residual requires a non-empty rANS stream")
        return (
            cls._COMPACT_HEADER.pack(
                cls._COMPACT_MAGIC,
                cls._COMPACT_VERSION,
                int(prefix_count),
            )
            + stream
        )

    @classmethod
    def _unpack_compact(cls, bitstream: bytes) -> Dict[str, Any]:
        if len(bitstream) <= cls._COMPACT_HEADER.size:
            raise ValueError("truncated compact stream")
        magic, version, prefix_count = cls._COMPACT_HEADER.unpack(
            bitstream[: cls._COMPACT_HEADER.size]
        )
        if magic != cls._COMPACT_MAGIC or int(version) != cls._COMPACT_VERSION:
            raise ValueError(f"unsupported compact stream: magic={magic!r} version={version}")
        if not 1 <= int(prefix_count) <= 12:
            raise ValueError(f"invalid compact k: {prefix_count}")
        return {
            "prefix_count": int(prefix_count),
            "header_bytes": cls._COMPACT_HEADER.size,
            "stream": bitstream[cls._COMPACT_HEADER.size :],
        }

    @torch.no_grad()
    def compress(
        self,
        *,
        residual: torch.Tensor,
        q_mix: torch.Tensor,
        condition_blc: torch.Tensor,
        prefix_count: int,
        num_pixels: int,
    ) -> Dict[str, Any]:
        self._validate_k_value(prefix_count)
        if self.training:
            raise RuntimeError("call model.eval() before compact compression")
        if residual.shape != q_mix.shape or int(residual.shape[0]) != 1:
            raise ValueError("compact compression requires matching batch-1 BCHW tensors")
        if int(num_pixels) <= 0:
            raise ValueError("num_pixels must be positive")
        prefix, internal_k = self._condition_indices(
            int(prefix_count), int(prefix_count), 1, residual.device
        )
        embedding = self._embedding(prefix, internal_k)
        contexts = self._context_pyramid(q_mix, condition_blc)
        residual_scale = self._residual_scale(prefix, residual.dtype)
        y = self._analysis(residual / residual_scale, q_mix, contexts, embedding)
        gain = self.k_gain(internal_k, 1, residual.device).to(dtype=y.dtype)
        common = self._common_prior_nohyper(contexts[3], embedding)
        prior = self._four_part_forward(
            y * gain,
            common,
            return_passes=True,
        )
        combined_stream = self.laplace_model.encode_many(
            prior["pass_quantized"],
            prior["pass_scales"],
        )
        bitstream = self._pack_compact(
            prefix_count=int(prefix_count),
            stream=combined_stream,
        )
        direct_norm_hat, synthesis_reference, _fallback = self._stable_direct_synthesis(
            prior["y_hat_scaled"] / gain,
            contexts,
            embedding,
            common=common,
            gain=gain,
        )
        residual_hat = direct_norm_hat * residual_scale.float()

        bits = bits_from_likelihood(
            self.laplace_model.likelihood(prior["y_quantized"].float(), prior["scales_hat"].float())
        ).sum()
        return {
            "bitstream": bitstream,
            "actual_bits": len(bitstream) * 8,
            "residual_hat": residual_hat,
            "estimated_bpp": (float(bits) + 8 * self._COMPACT_FIXED_BYTES) / num_pixels,
        }

    @torch.no_grad()
    def decompress(
        self,
        *,
        bitstream: bytes,
        q_mix: torch.Tensor,
        condition_blc: torch.Tensor,
    ) -> Dict[str, Any]:
        if self.training:
            raise RuntimeError("call model.eval() before compact decompression")
        if int(q_mix.shape[0]) != 1:
            raise ValueError("compact decompression requires batch size 1")
        parsed = self._unpack_compact(bitstream)
        prefix_count = int(parsed["prefix_count"])
        prefix, internal_k = self._condition_indices(prefix_count, prefix_count, 1, q_mix.device)
        embedding = self._embedding(prefix, internal_k)
        contexts = self._context_pyramid(q_mix, condition_blc)
        common = self._common_prior_nohyper(contexts[3], embedding)
        stream_decoder = self.laplace_model.begin_decode(parsed["stream"])
        y_hat_scaled = self._four_part_decode_incremental(
            stream_decoder,
            common,
        )
        gain = self.k_gain(internal_k, 1, q_mix.device).to(dtype=q_mix.dtype)
        direct_norm_hat, synthesis_reference, _fallback = self._stable_direct_synthesis(
            y_hat_scaled / gain,
            contexts,
            embedding,
            common=common,
            gain=gain,
        )
        residual_hat = direct_norm_hat * self._residual_scale(prefix, q_mix.dtype).float()
        return {"residual_hat": residual_hat}
