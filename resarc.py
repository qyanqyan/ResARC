from pathlib import Path

import torch
from PIL import Image

from inference.arithmetic import prefix_bits
from inference.model import ResARC, read_checkpoint


def _decode(decoder, latent):
    dtype = next(decoder.parameters()).dtype
    image = decoder(latent.to(dtype=dtype))
    if image.ndim == 5:
        image = image.squeeze(2)
    return image.float().clamp(-1, 1)


@torch.no_grad()
def reconstruct(image: Image.Image, prompt: str, weights: Path, prefix_count: int = 8):
    from torchvision.transforms.functional import to_tensor
    from transformers import AutoTokenizer, T5EncoderModel

    from inference import foundation
    from inference.loaders import load_transformer, load_visual_tokenizer
    from infinity.utils.dynamic_resolution import dynamic_resolution_h_w

    foundation.set_all_seeds(0)
    device = torch.device("cuda")
    resolution = dynamic_resolution_h_w[1.0]["1M"]
    if image.size != resolution["pixel"]:
        raise ValueError("Expected a 1024 x 1024 RGB image.")
    scales = [(1, height, width) for _, height, width in resolution["scales"]]
    pixels = image.width * image.height
    source = to_tensor(image).unsqueeze(0).to(device) * 2 - 1

    text_path = weights / "flan-t5-xl"
    tokenizer = AutoTokenizer.from_pretrained(text_path, legacy=True, local_files_only=True)
    text_encoder = (
        T5EncoderModel.from_pretrained(text_path, torch_dtype=torch.float16, local_files_only=True)
        .to(device)
        .eval()
    )
    text = foundation.encode_prompt(tokenizer, text_encoder, prompt)
    del text_encoder

    components = read_checkpoint(weights / "ResARC.pth")
    vae = load_visual_tokenizer(weights).to(device).eval()
    transformer = load_transformer(vae, components["frozen_transformer"]["infinity"], device)
    model = ResARC(components["adapted_decoder"], vae.decoder).to(device)
    model.codec.update_entropy_coders()
    del components

    with torch.inference_mode():
        features = vae.encode(source).squeeze(2).contiguous()
        labels = foundation.quantize_scales(vae, scales, features)
        quantized = foundation.decode_scales(vae, labels, scales).float()
        probabilities = foundation.prefix_probabilities(
            transformer, vae, scales, text, labels, prefix_count
        )
        image_bits = prefix_bits(probabilities, labels, vae.codebook_dim, prefix_count)

        prediction, condition = transformer(
            text, vae, scales, labels, prefix_count, seed=prefix_count
        )
        encoded = model.codec.compress(
            residual=quantized - prediction,
            q_mix=prediction,
            condition_blc=condition,
            prefix_count=prefix_count,
            num_pixels=pixels,
        )
        stream = encoded["bitstream"]
        generator = torch.Generator(device=device).manual_seed(97 * prefix_count)
        noise = torch.randn(
            features.shape, device=device, generator=generator, dtype=features.dtype
        )
        latent = model.restore_latent(prediction, condition, stream, noise, torch.bfloat16)
        reconstruction = _decode(model.decoder, latent)

    bits = image_bits + 8 * len(stream) + 8 * len(prompt.encode("utf-8"))
    return Image.fromarray(foundation.to_uint8_hwc(reconstruction)), bits / pixels
