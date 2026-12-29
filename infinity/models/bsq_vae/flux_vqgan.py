import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

from .conv import Conv
from .multiscale_bsq import MultiScaleBSQ

ptdtype = {
    None: torch.float32,
    "fp32": torch.float32,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


class Normalize(nn.Module):
    def __init__(self, in_channels, norm_type, norm_axis="spatial"):
        super().__init__()
        self.norm_axis = norm_axis
        assert norm_type in ["group", "batch", "no"]
        if norm_type == "group":
            if in_channels % 32 == 0:
                self.norm = nn.GroupNorm(
                    num_groups=32, num_channels=in_channels, eps=1e-6, affine=True
                )
            elif in_channels % 24 == 0:
                self.norm = nn.GroupNorm(
                    num_groups=24, num_channels=in_channels, eps=1e-6, affine=True
                )
            else:
                raise NotImplementedError
        elif norm_type == "batch":
            self.norm = nn.SyncBatchNorm(in_channels, track_running_stats=False)
        elif norm_type == "no":
            self.norm = nn.Identity()

    def forward(self, x):
        if self.norm_axis == "spatial":
            if x.ndim == 4:
                x = self.norm(x)
            else:
                B, C, T, H, W = x.shape
                x = rearrange(x, "B C T H W -> (B T) C H W")
                x = self.norm(x)
                x = rearrange(x, "(B T) C H W -> B C T H W", T=T)
        elif self.norm_axis == "spatial-temporal":
            x = self.norm(x)
        else:
            raise NotImplementedError
        return x


def swish(x: Tensor) -> Tensor:
    try:
        return x * torch.sigmoid(x)
    except RuntimeError:
        device = x.device
        x = x.cpu().pin_memory()
        return (x * torch.sigmoid(x)).to(device=device)


class AttnBlock(nn.Module):
    def __init__(self, in_channels, norm_type="group", cnn_param=None):
        super().__init__()
        self.in_channels = in_channels

        self.norm = Normalize(in_channels, norm_type, norm_axis=cnn_param["cnn_norm_axis"])

        self.q = Conv(in_channels, in_channels, kernel_size=1)
        self.k = Conv(in_channels, in_channels, kernel_size=1)
        self.v = Conv(in_channels, in_channels, kernel_size=1)
        self.proj_out = Conv(in_channels, in_channels, kernel_size=1)

    def attention(self, h_: Tensor) -> Tensor:
        B, _, T, _, _ = h_.shape
        h_ = self.norm(h_)
        h_ = rearrange(h_, "B C T H W -> (B T) C H W")
        q = self.q(h_)
        k = self.k(h_)
        v = self.v(h_)

        b, c, h, w = q.shape
        q = rearrange(q, "b c h w -> b 1 (h w) c").contiguous()
        k = rearrange(k, "b c h w -> b 1 (h w) c").contiguous()
        v = rearrange(v, "b c h w -> b 1 (h w) c").contiguous()

        h_ = nn.functional.scaled_dot_product_attention(q, k, v)

        return rearrange(h_, "(b t) 1 (h w) c -> b c t h w", h=h, w=w, c=c, b=B, t=T)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.proj_out(self.attention(x))


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, norm_type="group", cnn_param=None):
        super().__init__()
        self.in_channels = in_channels
        out_channels = in_channels if out_channels is None else out_channels
        self.out_channels = out_channels

        self.norm1 = Normalize(in_channels, norm_type, norm_axis=cnn_param["cnn_norm_axis"])
        if cnn_param["res_conv_2d"] in ["half", "full"]:
            self.conv1 = Conv(
                in_channels, out_channels, kernel_size=3, stride=1, padding=1, cnn_type="2d"
            )
        else:
            self.conv1 = Conv(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                cnn_type=cnn_param["cnn_type"],
            )
        self.norm2 = Normalize(out_channels, norm_type, norm_axis=cnn_param["cnn_norm_axis"])
        if cnn_param["res_conv_2d"] in ["full"]:
            self.conv2 = Conv(
                out_channels, out_channels, kernel_size=3, stride=1, padding=1, cnn_type="2d"
            )
        else:
            self.conv2 = Conv(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                cnn_type=cnn_param["cnn_type"],
            )
        if self.in_channels != self.out_channels:
            self.nin_shortcut = Conv(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        h = x
        h = self.norm1(h)
        h = swish(h)
        h = self.conv1(h)

        h = self.norm2(h)
        h = swish(h)
        h = self.conv2(h)

        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)

        return x + h


class Downsample(nn.Module):
    def __init__(self, in_channels, cnn_type="2d", spatial_down=False, temporal_down=False):
        super().__init__()
        assert spatial_down
        if cnn_type == "2d":
            self.pad = (0, 1, 0, 1)
        if cnn_type == "3d":
            self.pad = (
                0,
                1,
                0,
                1,
                0,
                0,
            )
        self.conv = Conv(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=2,
            padding=0,
            cnn_type=cnn_type,
            temporal_down=temporal_down,
        )

    def forward(self, x: Tensor):
        x = nn.functional.pad(x, self.pad, mode="constant", value=0)
        x = self.conv(x)
        return x


class Upsample(nn.Module):
    def __init__(
        self, in_channels, cnn_type="2d", spatial_up=False, temporal_up=False, use_pxsl=False
    ):
        super().__init__()
        if cnn_type == "2d":
            self.scale_factor = 2
            self.causal_offset = 0
        else:
            assert spatial_up
            if temporal_up:
                self.scale_factor = (2, 2, 2)
                self.causal_offset = -1
            else:
                self.scale_factor = (1, 2, 2)
                self.causal_offset = 0
        self.use_pxsl = use_pxsl
        if self.use_pxsl:
            self.conv = Conv(
                in_channels,
                in_channels * 4,
                kernel_size=3,
                stride=1,
                padding=1,
                cnn_type=cnn_type,
                causal_offset=self.causal_offset,
            )
            self.pxsl = nn.PixelShuffle(2)
        else:
            self.conv = Conv(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                cnn_type=cnn_type,
                causal_offset=self.causal_offset,
            )

    def forward(self, x: Tensor):
        if self.use_pxsl:
            x = self.conv(x)
            x = self.pxsl(x)
        else:
            try:
                x = F.interpolate(x, scale_factor=self.scale_factor, mode="nearest")
            except RuntimeError:
                _xs = []
                for i in range(x.shape[1]):
                    _x = F.interpolate(
                        x[:, i : i + 1, ...], scale_factor=self.scale_factor, mode="nearest"
                    )
                    _xs.append(_x)
                x = torch.cat(_xs, dim=1)
            x = self.conv(x)
        return x


class Encoder(nn.Module):
    def __init__(
        self,
        ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        z_channels: int,
        in_channels=3,
        patch_size=8,
        temporal_patch_size=4,
        norm_type="group",
        cnn_param=None,
        use_vae=True,
    ):
        super().__init__()
        self.max_down = np.log2(patch_size)
        self.temporal_max_down = np.log2(temporal_patch_size)
        self.temporal_down_offset = self.max_down - self.temporal_max_down
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.in_channels = in_channels
        self.cnn_param = cnn_param
        if cnn_param["conv_in_out_2d"] == "yes":
            self.conv_in = Conv(in_channels, ch, kernel_size=3, stride=1, padding=1, cnn_type="2d")
        else:
            self.conv_in = Conv(
                in_channels, ch, kernel_size=3, stride=1, padding=1, cnn_type=cnn_param["cnn_type"]
            )

        in_ch_mult = (1,) + tuple(ch_mult)
        self.in_ch_mult = in_ch_mult
        self.down = nn.ModuleList()
        block_in = self.ch
        for i_level in range(self.num_resolutions):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = ch * in_ch_mult[i_level]
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks):
                block.append(
                    ResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        norm_type=norm_type,
                        cnn_param=cnn_param,
                    )
                )
                block_in = block_out
            down = nn.Module()
            down.block = block
            down.attn = attn
            spatial_down = True if i_level < self.max_down else False
            temporal_down = (
                True if i_level < self.max_down and i_level >= self.temporal_down_offset else False
            )
            if spatial_down or temporal_down:
                down.downsample = Downsample(
                    block_in,
                    cnn_type=cnn_param["cnn_type"],
                    spatial_down=spatial_down,
                    temporal_down=temporal_down,
                )
            self.down.append(down)

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(
            in_channels=block_in, out_channels=block_in, norm_type=norm_type, cnn_param=cnn_param
        )
        if cnn_param["cnn_attention"] == "yes":
            self.mid.attn_1 = AttnBlock(block_in, norm_type, cnn_param=cnn_param)
        self.mid.block_2 = ResnetBlock(
            in_channels=block_in, out_channels=block_in, norm_type=norm_type, cnn_param=cnn_param
        )

        self.norm_out = Normalize(block_in, norm_type, norm_axis=cnn_param["cnn_norm_axis"])

        if cnn_param["conv_inner_2d"] == "yes":
            self.conv_out = Conv(
                block_in,
                (int(use_vae) + 1) * z_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                cnn_type="2d",
            )
        else:
            self.conv_out = Conv(
                block_in,
                (int(use_vae) + 1) * z_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                cnn_type=cnn_param["cnn_type"],
            )

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv_in(x)
        for i_level in range(self.num_resolutions):
            for i_block in range(self.num_res_blocks):
                h = self.down[i_level].block[i_block](h)
                if len(self.down[i_level].attn) > 0:
                    h = self.down[i_level].attn[i_block](h)
            if hasattr(self.down[i_level], "downsample"):
                h = self.down[i_level].downsample(h)

        h = self.mid.block_1(h)
        if self.cnn_param["cnn_attention"] == "yes":
            h = self.mid.attn_1(h)
        h = self.mid.block_2(h)
        h = self.norm_out(h)
        h = swish(h)
        h = self.conv_out(h)
        return h


class Decoder(nn.Module):
    def __init__(
        self,
        ch: int,
        ch_mult: list[int],
        num_res_blocks: int,
        z_channels: int,
        out_ch=3,
        patch_size=8,
        temporal_patch_size=4,
        norm_type="group",
        cnn_param=None,
        use_freq_dec=False,
        use_pxsf=False,
    ):
        super().__init__()
        self.max_up = np.log2(patch_size)
        self.temporal_max_up = np.log2(temporal_patch_size)
        self.temporal_up_offset = self.max_up - self.temporal_max_up
        self.ch = ch
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = num_res_blocks
        self.ffactor = 2 ** (self.num_resolutions - 1)
        self.cnn_param = cnn_param
        self.use_freq_dec = use_freq_dec
        self.use_pxsf = use_pxsf

        block_in = ch * ch_mult[self.num_resolutions - 1]

        if cnn_param["conv_inner_2d"] == "yes":
            self.conv_in = Conv(
                z_channels, block_in, kernel_size=3, stride=1, padding=1, cnn_type="2d"
            )
        else:
            self.conv_in = Conv(
                z_channels,
                block_in,
                kernel_size=3,
                stride=1,
                padding=1,
                cnn_type=cnn_param["cnn_type"],
            )

        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(
            in_channels=block_in, out_channels=block_in, norm_type=norm_type, cnn_param=cnn_param
        )
        if cnn_param["cnn_attention"] == "yes":
            self.mid.attn_1 = AttnBlock(block_in, norm_type=norm_type, cnn_param=cnn_param)
        self.mid.block_2 = ResnetBlock(
            in_channels=block_in, out_channels=block_in, norm_type=norm_type, cnn_param=cnn_param
        )

        self.up = nn.ModuleList()
        for i_level in reversed(range(self.num_resolutions)):
            block = nn.ModuleList()
            attn = nn.ModuleList()
            block_out = ch * ch_mult[i_level]
            for _ in range(self.num_res_blocks + 1):
                block.append(
                    ResnetBlock(
                        in_channels=block_in,
                        out_channels=block_out,
                        norm_type=norm_type,
                        cnn_param=cnn_param,
                    )
                )
                block_in = block_out
            up = nn.Module()
            up.block = block
            up.attn = attn
            spatial_up = True if 1 <= i_level <= self.max_up else False
            temporal_up = (
                True
                if 1 <= i_level <= self.max_up and i_level >= self.temporal_up_offset + 1
                else False
            )
            if spatial_up or temporal_up:
                up.upsample = Upsample(
                    block_in,
                    cnn_type=cnn_param["cnn_type"],
                    spatial_up=spatial_up,
                    temporal_up=temporal_up,
                    use_pxsl=self.use_pxsf,
                )
            self.up.insert(0, up)

        self.norm_out = Normalize(block_in, norm_type, norm_axis=cnn_param["cnn_norm_axis"])
        if cnn_param["conv_in_out_2d"] == "yes":
            self.conv_out = Conv(
                block_in, out_ch, kernel_size=3, stride=1, padding=1, cnn_type="2d"
            )
        else:
            self.conv_out = Conv(
                block_in, out_ch, kernel_size=3, stride=1, padding=1, cnn_type=cnn_param["cnn_type"]
            )

    def forward(self, z: Tensor) -> Tensor:
        h = self.conv_in(z)

        h = self.mid.block_1(h)
        if self.cnn_param["cnn_attention"] == "yes":
            h = self.mid.attn_1(h)
        h = self.mid.block_2(h)

        for i_level in reversed(range(self.num_resolutions)):
            for i_block in range(self.num_res_blocks + 1):
                h = self.up[i_level].block[i_block](h)
                if len(self.up[i_level].attn) > 0:
                    h = self.up[i_level].attn[i_block](h)
            if hasattr(self.up[i_level], "upsample"):
                h = self.up[i_level].upsample(h)

        h = self.norm_out(h)
        h = swish(h)
        h = self.conv_out(h)
        return h


class AutoEncoder(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        cnn_param = dict(
            cnn_type=args.cnn_type,
            conv_in_out_2d=args.conv_in_out_2d,
            res_conv_2d=args.res_conv_2d,
            cnn_attention=args.cnn_attention,
            cnn_norm_axis=args.cnn_norm_axis,
            conv_inner_2d=args.conv_inner_2d,
        )
        self.encoder = Encoder(
            ch=args.base_ch,
            ch_mult=args.encoder_ch_mult,
            num_res_blocks=args.num_res_blocks,
            z_channels=args.codebook_dim,
            patch_size=args.patch_size,
            temporal_patch_size=args.temporal_patch_size,
            cnn_param=cnn_param,
            use_vae=args.use_vae,
        )
        self.decoder = Decoder(
            ch=args.base_ch,
            ch_mult=args.decoder_ch_mult,
            num_res_blocks=args.num_res_blocks,
            z_channels=args.codebook_dim,
            patch_size=args.patch_size,
            temporal_patch_size=args.temporal_patch_size,
            cnn_param=cnn_param,
            use_freq_dec=args.use_freq_dec,
            use_pxsf=args.use_pxsf,
        )
        self.z_drop = nn.Dropout(args.z_drop)
        self.scale_factor = 0.3611
        self.shift_factor = 0.1159
        self.codebook_dim = self.embed_dim = args.codebook_dim

        self.use_vae = args.use_vae
        self.quantizer = MultiScaleBSQ(
            dim=args.codebook_dim,
            codebook_size=args.codebook_size,
            preserve_norm=args.preserve_norm,
            ln_before_quant=args.ln_before_quant,
            ln_init_by_sqrt=args.ln_init_by_sqrt,
            new_quant=args.new_quant,
            mask_out=args.mask_out,
            use_out_phi=args.use_out_phi,
            use_out_phi_res=args.use_out_phi_res,
        )
        self.quantize = self.quantizer
        self.vocab_size = args.codebook_size

    def encode(self, image):
        with torch.amp.autocast("cuda", dtype=ptdtype[self.args.encoder_dtype]):
            return self.encoder(image).float()
