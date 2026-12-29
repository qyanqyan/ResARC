from contextlib import nullcontext
from functools import partial
from math import ceil, log2

import numpy as np
import torch
import torch.nn.functional as F
from einops import pack, rearrange, unpack
from torch import nn
from torch.amp import autocast
from torch.nn import Module


def exists(v):
    return v is not None


def identity(t):
    return t


def default(*args):
    for arg in args:
        if exists(arg):
            return arg() if callable(arg) else arg
    return None


def round_up_multiple(num, mult):
    return ceil(num / mult) * mult


def pack_one(t, pattern):
    return pack([t], pattern)


def unpack_one(t, ps, pattern):
    return unpack(t, ps, pattern)[0]


def l2norm(t):
    return F.normalize(t, dim=-1)


class CosineSimLinear(Module):
    def __init__(self, dim_in, dim_out, scale=1.0):
        super().__init__()
        self.scale = scale
        self.weight = nn.Parameter(torch.randn(dim_in, dim_out))

    def forward(self, x):
        x = F.normalize(x, dim=-1)
        w = F.normalize(self.weight, dim=0)
        return (x @ w) * self.scale


class LayerNorm(nn.Module):
    def __init__(self, normalized_shape, norm_weight=False, eps=1e-6, data_format="channels_first"):
        super().__init__()
        if norm_weight:
            self.weight = nn.Parameter(torch.ones(normalized_shape) / (normalized_shape**0.5))
        else:
            self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            if x.ndim == 4:
                x = self.weight[:, None, None] * x + self.bias[:, None, None]
            elif x.ndim == 5:
                x = self.weight[:, None, None, None] * x + self.bias[:, None, None, None]
            else:
                raise ValueError("the number of dimensions of the input should be 4 or 5")
            return x


class MultiScaleBSQ(Module):
    def __init__(
        self, *, dim, codebook_size, ln_before_quant=False, ln_init_by_sqrt=False, **kwargs
    ):
        super().__init__()
        codebook_dim = int(log2(codebook_size))

        requires_projection = codebook_dim != dim
        self.project_in = nn.Linear(dim, codebook_dim) if requires_projection else nn.Identity()
        self.project_out = nn.Linear(codebook_dim, dim) if requires_projection else nn.Identity()
        self.has_projections = requires_projection
        self.layernorm = (
            LayerNorm(codebook_dim, norm_weight=ln_init_by_sqrt)
            if ln_before_quant
            else nn.Identity()
        )

        self.lfq = BSQ(dim=codebook_dim, codebook_scale=1 / np.sqrt(codebook_dim), **kwargs)
        self.z_interplote_up = "trilinear"
        self.z_interplote_down = "area"


class BSQ(Module):
    def __init__(
        self,
        *,
        dim=None,
        codebook_size=None,
        diversity_gamma=1.0,
        straight_through_activation=nn.Identity(),
        num_codebooks=1,
        keep_num_codebooks_dim=None,
        codebook_scale=1.0,
        has_projections=None,
        projection_has_bias=True,
        soft_clamp_input_value=None,
        cosine_sim_project_in=False,
        cosine_sim_project_in_scale=None,
        channel_first=None,
        spherical=True,
        force_quantization_f32=True,
        preserve_norm=False,
        new_quant=False,
        mask_out=False,
        use_out_phi=False,
        use_out_phi_res=False,
    ):
        super().__init__()

        assert exists(dim) or exists(codebook_size), (
            "either dim or codebook_size must be specified for LFQ"
        )
        assert not exists(codebook_size) or log2(codebook_size).is_integer(), (
            f"your codebook size must be a power of 2 for lookup free quantization (suggested {2 ** ceil(log2(codebook_size))})"
        )

        codebook_size = default(codebook_size, lambda: 2**dim)
        self.codebook_size = codebook_size

        codebook_dim = int(log2(codebook_size))
        codebook_dims = codebook_dim * num_codebooks
        dim = default(dim, codebook_dims)
        self.codebook_dims = codebook_dims

        has_projections = default(has_projections, dim != codebook_dims)

        if cosine_sim_project_in:
            cosine_sim_project_in = default(cosine_sim_project_in_scale, codebook_scale)
            project_in_klass = partial(CosineSimLinear, scale=cosine_sim_project_in)
        else:
            project_in_klass = partial(nn.Linear, bias=projection_has_bias)

        self.project_in = project_in_klass(dim, codebook_dims) if has_projections else nn.Identity()
        self.project_out = (
            nn.Linear(codebook_dims, dim, bias=projection_has_bias)
            if has_projections
            else nn.Identity()
        )
        self.has_projections = has_projections

        self.out_phi = nn.Linear(codebook_dims, codebook_dims) if use_out_phi else nn.Identity()
        self.use_out_phi_res = use_out_phi_res
        if self.use_out_phi_res:
            self.out_phi_scale = nn.Parameter(torch.zeros(codebook_dims), requires_grad=True)

        self.dim = dim
        self.codebook_dim = codebook_dim
        self.num_codebooks = num_codebooks

        keep_num_codebooks_dim = default(keep_num_codebooks_dim, num_codebooks > 1)
        assert not (num_codebooks > 1 and not keep_num_codebooks_dim)
        self.keep_num_codebooks_dim = keep_num_codebooks_dim

        self.channel_first = channel_first

        self.activation = straight_through_activation

        if not spherical:
            raise ValueError("For BSQ, spherical must be True.")
        self.preserve_norm = preserve_norm
        self.new_quant = new_quant
        self.mask_out = mask_out

        self.diversity_gamma = diversity_gamma

        self.codebook_scale = codebook_scale

        self.soft_clamp_input_value = soft_clamp_input_value
        assert not exists(soft_clamp_input_value) or soft_clamp_input_value >= codebook_scale

        self.register_buffer("mask", 2 ** torch.arange(codebook_dim - 1, -1, -1))

        self.force_quantization_f32 = force_quantization_f32

    def bits_to_codes(self, bits):
        return bits * self.codebook_scale * 2 - self.codebook_scale

    def indices_to_codes(self, indices, label_type="int_label", project_out=True):
        assert label_type in ["int_label", "bit_label"]
        is_img_or_video = indices.ndim >= (3 + int(self.keep_num_codebooks_dim))
        should_transpose = default(self.channel_first, is_img_or_video)

        if not self.keep_num_codebooks_dim:
            if label_type == "int_label":
                indices = rearrange(indices, "... -> ... 1")
            else:
                indices = indices.unsqueeze(-2)

        if label_type == "int_label":
            assert indices[..., None].int().min() > 0
            bits = ((indices[..., None].int() & self.mask) != 0).float()
        else:
            bits = indices

        codes = self.bits_to_codes(bits)

        codes = l2norm(codes)

        codes = rearrange(codes, "... c d -> ... (c d)")

        if project_out:
            codes = self.project_out(codes)

        if should_transpose:
            codes = rearrange(codes, "b ... d -> b d ...")

        return codes

    def quantize(self, z):
        assert z.shape[-1] == self.codebook_dims, (
            f"Expected {self.codebook_dims} dimensions, got {z.shape[-1]}"
        )

        zhat = torch.where(
            z > 0,
            torch.tensor(1, dtype=z.dtype, device=z.device),
            torch.tensor(-1, dtype=z.dtype, device=z.device),
        )
        return z + (zhat - z).detach()

    def quantize_new(self, z, pm=None):
        assert z.shape[-1] == self.codebook_dims, (
            f"Expected {self.codebook_dims} dimensions, got {z.shape[-1]}"
        )

        zhat = torch.where(
            z > 0,
            torch.tensor(1, dtype=z.dtype, device=z.device),
            torch.tensor(-1, dtype=z.dtype, device=z.device),
        )
        if pm is not None:
            active_dim = int(pm) * 4
            if not (0 < active_dim <= self.codebook_dims):
                raise ValueError(
                    f"Invalid group mask pm={pm}: active_dim={active_dim}, "
                    f"codebook_dims={self.codebook_dims}"
                )
            zhat[..., active_dim:] = -1

        q_scale = 1.0 / (self.codebook_dims**0.5)
        zhat = q_scale * zhat

        return z + (zhat - z).detach()

    def forward(
        self,
        x,
        pm=None,
        mask=None,
    ):
        is_img_or_video = x.ndim >= 4
        should_transpose = default(self.channel_first, is_img_or_video)

        if should_transpose:
            x = rearrange(x, "b d ... -> b ... d")
            x, ps = pack_one(x, "b * d")

        assert x.shape[-1] == self.dim, (
            f"expected dimension of {self.dim} but received {x.shape[-1]}"
        )

        x = self.project_in(x)

        x = rearrange(x, "b n (c d) -> b n c d", c=self.num_codebooks)

        x = l2norm(x)

        force_f32 = self.force_quantization_f32

        quantization_context = (
            partial(autocast, "cuda", enabled=False) if force_f32 else nullcontext
        )

        indices = None
        with quantization_context():
            if force_f32:
                orig_dtype = x.dtype
                x = x.float()

            if self.new_quant:
                quantized = self.quantize_new(x, pm)

            bit_indices = (quantized > 0).int()

            if force_f32:
                x = x.type(orig_dtype)

        x = quantized
        x = rearrange(x, "b n c d -> b n (c d)")

        x = self.project_out(x)

        if should_transpose:
            x = unpack_one(x, ps, "b * d")
            x = rearrange(x, "b ... d -> b d ...")

            bit_indices = unpack_one(bit_indices, ps, "b * c d")

        if not self.keep_num_codebooks_dim:
            bit_indices = rearrange(bit_indices, "... 1 d -> ... d")
        return x, indices, bit_indices
