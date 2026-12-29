from __future__ import annotations

import torch
from torch import nn


def finite_activation(x: torch.Tensor, limit: float = 256.0) -> torch.Tensor:
    bound = float(limit)
    return torch.nan_to_num(x, nan=0.0, posinf=bound, neginf=-bound).clamp(min=-bound, max=bound)


def conv1x1(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride)


def conv3x3(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)


def subpel_conv1x1(in_ch: int, out_ch: int, scale: int = 2) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch * scale * scale, kernel_size=1),
        nn.PixelShuffle(scale),
    )


class ResidualBlockWithStride(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2) -> None:
        super().__init__()
        self.conv1 = conv3x3(in_ch, out_ch, stride=stride)
        self.act1 = nn.LeakyReLU(negative_slope=0.1, inplace=False)
        self.conv2 = conv3x3(out_ch, out_ch)
        self.act2 = nn.LeakyReLU(negative_slope=0.1, inplace=False)
        self.skip = (
            conv1x1(in_ch, out_ch, stride=stride)
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.conv1(x))
        out = self.act2(self.conv2(out))
        return finite_activation(out + self.skip(x), 256.0)


class ResidualBlockUpsample(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, scale: int = 2) -> None:
        super().__init__()
        self.up1 = subpel_conv1x1(in_ch, out_ch, scale)
        self.act1 = nn.LeakyReLU(negative_slope=0.1, inplace=False)
        self.conv = conv3x3(out_ch, out_ch)
        self.act2 = nn.LeakyReLU(negative_slope=0.1, inplace=False)
        self.skip = subpel_conv1x1(in_ch, out_ch, scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act1(self.up1(x))
        out = self.act2(self.conv(out))
        return finite_activation(out + self.skip(x), 256.0)


class DepthConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.pre = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=1, stride=stride),
            nn.LeakyReLU(negative_slope=0.1, inplace=False),
        )
        self.depth = nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch)
        self.post = nn.Conv2d(in_ch, out_ch, kernel_size=1)
        if stride == 1 and in_ch == out_ch:
            self.skip = nn.Identity()
        elif stride == 2:
            self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2)
        else:
            self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return finite_activation(self.post(self.depth(self.pre(x))) + self.skip(x), 256.0)


class GatedConvFFN(nn.Module):
    def __init__(self, channels: int, expansion: int = 2) -> None:
        super().__init__()
        hidden = channels * expansion
        self.in_proj = nn.Conv2d(channels, hidden * 2, kernel_size=1)
        self.out_proj = nn.Conv2d(hidden, channels, kernel_size=1)
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.in_proj(finite_activation(x, 256.0)).chunk(2, dim=1)

        a = finite_activation(a.float(), 64.0)
        b = finite_activation(b.float(), 64.0)
        gated = finite_activation(a * self.act(b), 4096.0).to(dtype=x.dtype)
        update = finite_activation(self.out_proj(gated), 256.0)
        return finite_activation(x + update, 256.0)


class DepthConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.depth = DepthConv(in_ch, out_ch, stride=stride)
        self.ffn = GatedConvFFN(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.depth(x))


class FeatureAffine(nn.Module):
    def __init__(self, embedding_dim: int, channels: int) -> None:
        super().__init__()
        self.proj = nn.Linear(embedding_dim, channels * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, embedding: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(embedding).chunk(2, dim=-1)
        gamma = finite_activation(gamma.float(), 8.0)[:, :, None, None]
        beta = finite_activation(beta.float(), 64.0)[:, :, None, None]
        out = finite_activation(x.float(), 256.0) * (1.0 + gamma) + beta
        return finite_activation(out, 256.0).to(dtype=x.dtype)


class Fuse(nn.Module):
    def __init__(self, in_ch: int, cond_ch: int, out_ch: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_ch + cond_ch, out_ch, kernel_size=1)
        self.block = DepthConvBlock(out_ch, out_ch)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != condition.shape[-2:]:
            raise ValueError(
                f"Fuse spatial mismatch: x={tuple(x.shape)} cond={tuple(condition.shape)}"
            )
        return self.block(self.proj(torch.cat((x, condition), dim=1)))
