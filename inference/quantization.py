from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_DIT_PATCH_SIZE = 2
DEFAULT_DIT_WIDTH = 640
DEFAULT_DIT_DEPTH = 8
DEFAULT_DIT_HEADS = 8
DEFAULT_DIT_MLP_RATIO = 4.0


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def _timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10_000) -> torch.Tensor:
    if t.ndim != 1:
        t = t.reshape(-1)
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(0, half, dtype=torch.float32, device=t.device)
        / max(1, half)
    )
    args = t.float()[:, None] * freqs[None, :]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _sincos_2d_pos_embed(
    h: int,
    w: int,
    dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if dim % 4 != 0:
        raise ValueError(f"DiT hidden dim must be divisible by 4 for 2-D sin/cos, got {dim}")
    y = torch.arange(h, device=device, dtype=torch.float32)
    x = torch.arange(w, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    omega = torch.arange(dim // 4, device=device, dtype=torch.float32)
    omega = 1.0 / (10_000 ** (omega / max(1, dim // 4)))
    out_y = yy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = xx.reshape(-1, 1) * omega.reshape(1, -1)
    pos = torch.cat(
        [torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)],
        dim=-1,
    )
    return pos.unsqueeze(0).to(dtype=dtype)


def _scaled_dot_product_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    if hasattr(F, "scaled_dot_product_attention"):
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
    scale = 1.0 / math.sqrt(float(q.shape[-1]))
    attn = torch.matmul(q, k.transpose(-2, -1)).mul(scale).softmax(dim=-1)
    return torch.matmul(attn, v)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(self.dim, self.dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = _scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class CrossAttention(nn.Module):
    def __init__(self, dim: int, context_dim: int, num_heads: int, qkv_bias: bool = True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = int(dim)
        self.context_dim = int(context_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.q = nn.Linear(self.dim, self.dim, bias=qkv_bias)
        self.kv = nn.Linear(self.context_dim, self.dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(self.dim, self.dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        if context.ndim != 3 or context.shape[0] != B:
            raise ValueError(
                f"Bad cross-attn context shape: x={tuple(x.shape)}, context={tuple(context.shape)}"
            )
        M = int(context.shape[1])
        q = self.q(x).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv(context).reshape(B, M, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = _scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj(out)


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class ResidualDiTBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = SelfAttention(dim, num_heads)
        self.norm_cross = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attn = CrossAttention(dim, dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(dim, int(round(dim * float(mlp_ratio))))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 7 * dim))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, cond_vec: torch.Tensor
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, gate_cross, shift_mlp, scale_mlp, gate_mlp = self.ada(
            cond_vec
        ).chunk(7, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(_modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_cross.unsqueeze(1) * self.cross_attn(self.norm_cross(x), context)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class ResidualDiT(nn.Module):
    def __init__(
        self,
        in_channels: int,
        cond_channels: int,
        hidden_dim: int = DEFAULT_DIT_WIDTH,
        depth: int = DEFAULT_DIT_DEPTH,
        num_heads: int = DEFAULT_DIT_HEADS,
        patch_size: int = DEFAULT_DIT_PATCH_SIZE,
        mlp_ratio: float = DEFAULT_DIT_MLP_RATIO,
        num_prefix_classes: int = 0,
        cond_dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.cond_channels = int(cond_channels)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.num_heads = int(num_heads)
        self.patch_size = int(patch_size)
        self.mlp_ratio = float(mlp_ratio)
        self.num_prefix_classes = int(num_prefix_classes)
        self.cond_dropout = float(cond_dropout)
        if self.patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if self.hidden_dim % self.num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if self.hidden_dim % 4 != 0:
            raise ValueError("hidden_dim must be divisible by 4")
        if not (0.0 <= self.cond_dropout < 1.0):
            raise ValueError("cond_dropout must be in [0,1)")

        self.patch_embed = nn.Conv2d(
            self.in_channels,
            self.hidden_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=True,
        )
        self.cond_norm = nn.LayerNorm(self.cond_channels, eps=1e-6)
        self.cond_proj = nn.Linear(self.cond_channels, self.hidden_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 4),
            nn.SiLU(),
            nn.Linear(self.hidden_dim * 4, self.hidden_dim),
        )
        if self.num_prefix_classes > 0:
            self.cond_prefix_embed = nn.Embedding(self.num_prefix_classes, self.cond_channels)
            self.time_prefix_embed = nn.Embedding(self.num_prefix_classes, self.hidden_dim)
            nn.init.zeros_(self.cond_prefix_embed.weight)
            nn.init.zeros_(self.time_prefix_embed.weight)
        else:
            self.cond_prefix_embed = None
            self.time_prefix_embed = None

        self.blocks = nn.ModuleList(
            [
                ResidualDiTBlock(self.hidden_dim, self.num_heads, self.mlp_ratio)
                for _ in range(self.depth)
            ]
        )
        self.final_norm = nn.LayerNorm(self.hidden_dim, eps=1e-6)
        self.final_proj = nn.Linear(
            self.hidden_dim, self.in_channels * self.patch_size * self.patch_size
        )
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        def _init(module: nn.Module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.xavier_uniform_(module.weight.view(module.weight.shape[0], -1))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(_init)
        for block in self.blocks:
            nn.init.zeros_(block.ada[-1].weight)
            nn.init.zeros_(block.ada[-1].bias)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)
        if self.cond_prefix_embed is not None:
            nn.init.zeros_(self.cond_prefix_embed.weight)
            nn.init.zeros_(self.time_prefix_embed.weight)

    def _prefix_ids(
        self, prefix_count, batch_size: int, device: torch.device
    ) -> Optional[torch.Tensor]:
        if self.num_prefix_classes <= 0:
            return None
        if prefix_count is None:
            raise ValueError("prefix_count is required when prefix embeddings are enabled")
        if torch.is_tensor(prefix_count):
            ids = prefix_count.to(device=device, dtype=torch.long, non_blocking=True)
            if ids.ndim == 0:
                ids = ids.expand(batch_size)
            elif ids.ndim == 2 and ids.shape[1] == 1:
                ids = ids[:, 0]
            elif ids.ndim != 1:
                raise ValueError(f"Bad prefix_count tensor shape: {tuple(ids.shape)}")
            if ids.numel() == 1 and batch_size > 1:
                ids = ids.expand(batch_size)
            if ids.numel() != batch_size:
                raise ValueError(f"prefix_count has {ids.numel()} values but B={batch_size}")
        else:
            ids = torch.full((batch_size,), int(prefix_count), device=device, dtype=torch.long)
        if int(ids.min()) < 0 or int(ids.max()) >= self.num_prefix_classes:
            raise ValueError(
                f"prefix_count must be in [0,{self.num_prefix_classes - 1}], "
                f"got min={int(ids.min())}, max={int(ids.max())}"
            )
        return ids

    def _condition_tokens(
        self,
        cond_BLC: torch.Tensor,
        h: int,
        w: int,
        prefix_ids: Optional[torch.Tensor],
        target_dtype: torch.dtype,
    ) -> torch.Tensor:
        if cond_BLC.ndim != 3:
            raise ValueError(f"Expected condition [B,L,C], got {tuple(cond_BLC.shape)}")
        B, L, C = cond_BLC.shape
        if int(C) != self.cond_channels:
            raise ValueError(f"Expected condition channels={self.cond_channels}, got {C}")
        if int(L) != int(h) * int(w):
            raise ValueError(f"Condition token length {L} != h*w={int(h) * int(w)}")

        cond = cond_BLC.float()
        if prefix_ids is not None:
            cond = cond + self.cond_prefix_embed(prefix_ids).float()[:, None, :]
        cond = self.cond_norm(cond)
        cond = cond.transpose(1, 2).reshape(B, self.cond_channels, int(h), int(w)).contiguous()
        cond = F.avg_pool2d(cond, kernel_size=self.patch_size, stride=self.patch_size)
        cond = cond.flatten(2).transpose(1, 2).contiguous()
        cond = self.cond_proj(cond).to(dtype=target_dtype)
        return cond

    def _unpatchify(self, tokens: torch.Tensor, hp: int, wp: int) -> torch.Tensor:
        B, N, _ = tokens.shape
        p = self.patch_size
        if int(N) != int(hp) * int(wp):
            raise ValueError(f"Token length {N} != hp*wp={int(hp) * int(wp)}")
        x = self.final_proj(tokens)
        x = x.reshape(B, int(hp), int(wp), self.in_channels, p, p)
        x = x.permute(0, 3, 1, 4, 2, 5).reshape(B, self.in_channels, int(hp) * p, int(wp) * p)
        return x.contiguous()

    def forward(
        self,
        x_BCHW: torch.Tensor,
        t: torch.Tensor,
        cond_BLC: torch.Tensor,
        prefix_count=None,
    ) -> torch.Tensor:
        if x_BCHW.ndim != 4:
            raise ValueError(f"Expected noisy residual [B,C,H,W], got {tuple(x_BCHW.shape)}")
        B, C, H, W = x_BCHW.shape
        if int(C) != self.in_channels:
            raise ValueError(f"Expected residual channels={self.in_channels}, got {C}")
        if int(H) % self.patch_size != 0 or int(W) % self.patch_size != 0:
            raise ValueError(f"H,W must be divisible by patch_size={self.patch_size}, got {(H, W)}")
        if t.ndim != 1:
            t = t.reshape(-1)
        if t.numel() == 1 and B > 1:
            t = t.expand(B)
        if t.numel() != B:
            raise ValueError(f"t has {t.numel()} values but B={B}")

        prefix_ids = self._prefix_ids(prefix_count, B, x_BCHW.device)
        x = self.patch_embed(x_BCHW)
        Hp, Wp = int(x.shape[-2]), int(x.shape[-1])
        x = x.flatten(2).transpose(1, 2).contiguous()
        x = x + _sincos_2d_pos_embed(Hp, Wp, self.hidden_dim, x.device, x.dtype)

        context = self._condition_tokens(cond_BLC, int(H), int(W), prefix_ids, x.dtype)
        if context.shape[1] != x.shape[1]:
            raise RuntimeError(
                f"condition patch tokens {context.shape[1]} != residual patch tokens {x.shape[1]}"
            )

        cond_vec = self.time_mlp(
            _timestep_embedding(t.to(x.device), self.hidden_dim).to(dtype=x.dtype)
        )

        if prefix_ids is not None:
            cond_vec = cond_vec + self.time_prefix_embed(prefix_ids).to(dtype=x.dtype)
        for block in self.blocks:
            x = block(x, context, cond_vec)
        x = self.final_norm(x)
        return self._unpatchify(x, Hp, Wp)


class ResidualSampler(nn.Module):
    def __init__(
        self,
        target_channels: int,
        z_channels: int,
        dit_width: int = DEFAULT_DIT_WIDTH,
        dit_depth: int = DEFAULT_DIT_DEPTH,
        dit_heads: int = DEFAULT_DIT_HEADS,
        patch_size: int = DEFAULT_DIT_PATCH_SIZE,
        mlp_ratio: float = DEFAULT_DIT_MLP_RATIO,
        num_sampling_steps: int = 16,
        solver: str = "heun",
        vae_scale: float = 1.2,
        num_prefix_classes: int = 0,
        time_eps: float = 1e-5,
        cond_dropout: float = 0.0,
        network: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.in_channels = int(target_channels)
        self.z_channels = int(z_channels)
        self.num_sampling_steps = int(num_sampling_steps)
        self.solver = str(solver).lower()
        self.vae_scale = float(vae_scale)
        self.time_eps = float(time_eps)
        if self.in_channels <= 0 or self.z_channels <= 0:
            raise ValueError("target_channels/z_channels must be positive")
        if self.num_sampling_steps <= 0:
            raise ValueError("num_sampling_steps must be positive")
        if self.solver not in {"euler", "heun"}:
            raise ValueError(f"Unsupported flow solver: {self.solver}")
        if self.vae_scale <= 0:
            raise ValueError("vae_scale must be positive")
        if not (0.0 <= self.time_eps < 0.5):
            raise ValueError("time_eps must be in [0, 0.5)")
        self.net = (
            network
            if network is not None
            else ResidualDiT(
                in_channels=self.in_channels,
                cond_channels=self.z_channels,
                hidden_dim=int(dit_width),
                depth=int(dit_depth),
                num_heads=int(dit_heads),
                patch_size=int(patch_size),
                mlp_ratio=float(mlp_ratio),
                num_prefix_classes=int(num_prefix_classes),
                cond_dropout=float(cond_dropout),
            )
        )

    @torch.no_grad()
    def sample(
        self,
        cond_BLC: torch.Tensor,
        spatial_hw: Tuple[int, int],
        prefix_count=None,
        temperature: float = 1.0,
        cfg: float = 1.0,
        *,
        solver: Optional[str] = None,
        num_steps: Optional[int] = None,
        noise: Optional[torch.Tensor] = None,
        autocast_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        if float(cfg) != 1.0:
            raise ValueError("Expected CFG = 1")
        if cond_BLC.ndim != 3:
            raise ValueError(f"sample expects condition [B,L,C], got {tuple(cond_BLC.shape)}")
        B = int(cond_BLC.shape[0])
        H, W = int(spatial_hw[0]), int(spatial_hw[1])
        if int(cond_BLC.shape[1]) != H * W:
            raise ValueError(f"condition token length {cond_BLC.shape[1]} != H*W={H * W}")
        solver = str(solver or self.solver).lower()
        if solver not in {"euler", "heun"}:
            raise ValueError(f"Unsupported flow solver: {solver}")
        steps = int(num_steps or self.num_sampling_steps)
        if steps <= 0:
            raise ValueError("num_steps must be positive")
        if noise is None:
            x = torch.randn(B, self.in_channels, H, W, device=cond_BLC.device, dtype=torch.float32)
        else:
            expected = (B, self.in_channels, H, W)
            if tuple(noise.shape) != expected:
                raise ValueError(f"noise shape {tuple(noise.shape)} != expected {expected}")
            x = noise.to(device=cond_BLC.device, dtype=torch.float32).clone()
        x.mul_(float(temperature))
        use_autocast = cond_BLC.device.type == "cuda" and autocast_dtype in {
            torch.float16,
            torch.bfloat16,
        }

        def _autocast_context():
            return (
                torch.amp.autocast("cuda", dtype=autocast_dtype) if use_autocast else nullcontext()
            )

        def _predict(
            value: torch.Tensor,
            time: torch.Tensor,
        ) -> torch.Tensor:
            net_kwargs = {"prefix_count": prefix_count}
            return self.net(value, time, cond_BLC, **net_kwargs)

        dt = -1.0 / float(steps)
        for index in range(steps, 0, -1):
            t_value = float(index) / float(steps)
            t = torch.full((B,), t_value, device=x.device, dtype=torch.float32)
            with _autocast_context():
                v_now = _predict(x, t)
            v_now = v_now.float()
            if solver == "heun" and index > 1:
                x_euler = x + dt * v_now
                t_next = torch.full(
                    (B,), float(index - 1) / float(steps), device=x.device, dtype=torch.float32
                )
                with _autocast_context():
                    v_next = _predict(x_euler, t_next)
                v_next = v_next.float()
                x = x + 0.5 * dt * (v_now + v_next)
            else:
                x = x + dt * v_now
        return (x * self.vae_scale).float()


class ChannelAllocator(nn.Module):
    def __init__(self, channels: int, max_abs_log_scale: float = 0.7):
        super().__init__()
        if int(channels) <= 0 or float(max_abs_log_scale) <= 0:
            raise ValueError("allocator dimensions and bound must be positive")
        self.channels = int(channels)
        self.max_abs_log_scale = float(max_abs_log_scale)
        self.log_scale = nn.Parameter(torch.zeros(self.channels))

    def scales(self, strength: float = 1.0) -> torch.Tensor:
        strength_value = float(strength)
        if not 0.0 <= strength_value <= 1.0:
            raise ValueError("allocator strength must lie in [0,1]")
        bounded = self.max_abs_log_scale * torch.tanh(self.log_scale)
        return torch.exp(strength_value * bounded)

    def forward(self, residual: torch.Tensor, *, strength: float = 1.0):
        if residual.ndim != 4 or int(residual.shape[1]) != self.channels:
            raise ValueError(
                f"allocator expected BCHW with C={self.channels}, got {tuple(residual.shape)}"
            )
        return residual * self.scales(strength).to(residual.dtype)[None, :, None, None]


class QuantizationResidualPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.flow = ResidualSampler(
            target_channels=32,
            z_channels=2048,
            dit_width=640,
            dit_depth=8,
            dit_heads=8,
            patch_size=2,
            mlp_ratio=4.0,
            num_sampling_steps=4,
            solver="heun",
            vae_scale=1.2,
        )
        self.allocator = ChannelAllocator(32)

    @torch.no_grad()
    def forward(self, condition, spatial_hw, *, noise, amp_dtype=None):
        residual = self.flow.sample(condition, spatial_hw, noise=noise, autocast_dtype=amp_dtype)
        return self.allocator(residual.float()).float()
