import argparse

import torch

from infinity.models.bsq_vae.flux_vqgan import AutoEncoder


def load_cnn(model, state_dict, prefix, expand=False, use_linear=False):
    delete_keys = []
    loaded_keys = []
    for key in state_dict:
        if key.startswith(prefix):
            _key = key[len(prefix) :]
            if _key in model.state_dict():
                if use_linear and (
                    ".q.weight" in key
                    or ".k.weight" in key
                    or ".v.weight" in key
                    or ".proj_out.weight" in key
                ):
                    load_weights = state_dict[key].squeeze()
                elif _key.endswith(".conv.weight") and expand:
                    if model.state_dict()[_key].shape == state_dict[key].shape:
                        load_weights = state_dict[key]
                    else:
                        _expand_dim = model.state_dict()[_key].shape[2]
                        load_weights = state_dict[key].unsqueeze(2).repeat(1, 1, _expand_dim, 1, 1)
                else:
                    load_weights = state_dict[key]
                model.state_dict()[_key].copy_(load_weights)
                delete_keys.append(key)
                loaded_keys.append(prefix + _key)
            conv_list = (
                ["conv"]
                if use_linear
                else ["conv", ".q.", ".k.", ".v.", ".proj_out.", ".nin_shortcut."]
            )
            if any(k in _key for k in conv_list):
                if _key.endswith(".weight"):
                    conv_key = _key.replace(".weight", ".conv.weight")
                    if conv_key and conv_key in model.state_dict():
                        if model.state_dict()[conv_key].shape == state_dict[key].shape:
                            load_weights = state_dict[key]
                        else:
                            _expand_dim = model.state_dict()[conv_key].shape[2]
                            load_weights = (
                                state_dict[key].unsqueeze(2).repeat(1, 1, _expand_dim, 1, 1)
                            )
                        model.state_dict()[conv_key].copy_(load_weights)
                        delete_keys.append(key)
                        loaded_keys.append(prefix + conv_key)
                if _key.endswith(".bias"):
                    conv_key = _key.replace(".bias", ".conv.bias")
                    if conv_key and conv_key in model.state_dict():
                        model.state_dict()[conv_key].copy_(state_dict[key])
                        delete_keys.append(key)
                        loaded_keys.append(prefix + conv_key)
            if "norm" in _key:
                if _key.endswith(".weight"):
                    norm_key = _key.replace(".weight", ".norm.weight")
                    if norm_key and norm_key in model.state_dict():
                        model.state_dict()[norm_key].copy_(state_dict[key])
                        delete_keys.append(key)
                        loaded_keys.append(prefix + norm_key)
                if _key.endswith(".bias"):
                    norm_key = _key.replace(".bias", ".norm.bias")
                    if norm_key and norm_key in model.state_dict():
                        model.state_dict()[norm_key].copy_(state_dict[key])
                        delete_keys.append(key)
                        loaded_keys.append(prefix + norm_key)

    for key in delete_keys:
        del state_dict[key]

    return model, state_dict, loaded_keys


def vae_model(
    vqgan_ckpt,
    schedule_mode,
    codebook_dim,
    codebook_size,
    test_mode=True,
    patch_size=16,
    encoder_ch_mult=[1, 2, 4, 4, 4],
    decoder_ch_mult=[1, 2, 4, 4, 4],
    strict_model_load=False,
):
    args = argparse.Namespace(
        vqgan_ckpt=vqgan_ckpt,
        ema="no",
        patch_size=patch_size,
        temporal_patch_size=4,
        codebook_dim=codebook_dim,
        use_vae=False,
        use_freq_dec=False,
        preserve_norm=False,
        ln_before_quant=False,
        ln_init_by_sqrt=False,
        use_pxsf=False,
        new_quant=True,
        mask_out=False,
        use_out_phi=False,
        use_out_phi_res=False,
        encoder_dtype="fp16",
        codebook_size=codebook_size,
        base_ch=128,
        num_res_blocks=2,
        encoder_ch_mult=encoder_ch_mult,
        decoder_ch_mult=decoder_ch_mult,
        cnn_type="2d",
        conv_in_out_2d="no",
        conv_inner_2d="no",
        res_conv_2d="no",
        cnn_attention="no",
        cnn_norm_axis="spatial",
        z_drop=0.0,
    )
    vae = AutoEncoder(args)
    if isinstance(vqgan_ckpt, str):
        state_dict = torch.load(
            args.vqgan_ckpt, map_location=torch.device("cpu"), weights_only=True
        )
    else:
        state_dict = args.vqgan_ckpt
    if state_dict:
        if args.ema == "yes":
            vae, new_state_dict, loaded_keys = load_cnn(
                vae, state_dict["ema"], prefix="", expand=False
            )
        else:
            vae, new_state_dict, loaded_keys = load_cnn(
                vae, state_dict["vae"], prefix="", expand=False
            )
        if strict_model_load:
            loaded = set(loaded_keys)
            missing_parameters = sorted(
                name for name, _ in vae.named_parameters() if name not in loaded
            )
            if missing_parameters:
                raise RuntimeError(
                    "Official VAE checkpoint did not initialize every model parameter: "
                    f"missing={missing_parameters}"
                )
    if test_mode:
        vae.eval()
        [p.requires_grad_(False) for p in vae.parameters()]
    return vae
