from pathlib import Path

import torch
from torch import nn

from residual_codec import GenerationResidualCodec

from .quantization import QuantizationResidualPredictor


def read_checkpoint(path):
    package = torch.load(Path(path), map_location="cpu", weights_only=True, mmap=True)
    return package["components"]


def load_state(module, state, prefix=""):
    tensors = {}
    for name, value in state.items():
        name = name.removeprefix("module.").removeprefix("_orig_mod.")
        if not name.startswith(prefix) or name[len(prefix) :] in tensors:
            raise ValueError(f"Unexpected checkpoint key {name}")
        tensors[name[len(prefix) :]] = value
    module.load_state_dict(tensors, strict=True)


class ResARC(nn.Module):
    def __init__(self, checkpoint, decoder):
        super().__init__()

        self.quantization = QuantizationResidualPredictor()
        self.codec = GenerationResidualCodec()
        self.decoder = decoder
        load_state(self.quantization.flow, checkpoint["dit"], "flowloss.")
        load_state(self.quantization.allocator, checkpoint["allocator"])
        load_state(self.codec, checkpoint["codec"])
        load_state(self.decoder, checkpoint["decoder"])
        self.eval().requires_grad_(False)

    def restore_latent(self, q_mix, condition, bitstream, noise, amp_dtype=None):
        decoded = self.codec.decompress(bitstream=bitstream, q_mix=q_mix, condition_blc=condition)
        r_g = decoded["residual_hat"].float()
        r_q = self.quantization(condition, noise.shape[-2:], noise=noise, amp_dtype=amp_dtype)
        return q_mix.float() + r_g + r_q.float()
