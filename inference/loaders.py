import torch

from infinity.models.infinity import Infinity

from .model import load_state


def load_visual_tokenizer(weights):
    from infinity.models.bsq_vae.vae import vae_model

    return vae_model(
        str(weights / "infinity_vae_d32reg.pth"),
        "dynamic",
        32,
        2**32,
        patch_size=16,
        encoder_ch_mult=[1, 2, 4, 4, 4],
        decoder_ch_mult=[1, 2, 4, 4, 4],
        test_mode=True,
    )


@torch.no_grad()
def load_transformer(vae, state, device):
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        model = Infinity(
            vae_local=vae,
            depth=32,
            embed_dim=2048,
            num_heads=16,
            drop_path_rate=0.1,
            mlp_ratio=4,
            block_chunks=8,
            text_channels=2048,
            text_maxlen=512,
            shared_aln=True,
            raw_scale_schedule=None,
            customized_flash_attn=False,
            fused_mlp=False,
            fused_norm=True,
            pad_to_multiplier=128,
            use_flex_attn=False,
            batch_size=1,
            add_lvl_embeding_only_first_block=1,
            use_bit_label=1,
            rope2d_each_sa_layer=1,
            rope2d_normalized_by_hw=2,
            pn="1M",
            apply_spatial_patchify=0,
            inference_mode=False,
            aspect_ratios=[1.0],
        ).to(device)
        for block in model.unregistered_blocks:
            block.bfloat16()

    load_state(model, state)
    return model.eval().requires_grad_(False)
