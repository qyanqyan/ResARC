from pathlib import Path

import lpips
import torch
from DISTS_pytorch import DISTS
from PIL import Image
from torchvision.transforms.functional import to_tensor

from resarc import reconstruct

ROOT = Path(__file__).resolve().parent
IMAGE = ROOT / "examples" / "penguin.png"
PROMPT = "A penguin with a yellow crown standing on a rock."


@torch.no_grad()
def measure(original, reconstruction):
    reference = to_tensor(original).unsqueeze(0).cuda()
    decoded = to_tensor(reconstruction).unsqueeze(0).cuda()
    psnr = -10 * torch.log10((decoded - reference).square().mean())

    x, y = decoded * 2 - 1, reference * 2 - 1
    alex = lpips.LPIPS(net="alex", version="0.1", verbose=False).cuda().eval()
    dists = DISTS().cuda().eval()
    perceptual = alex(x, y)
    distance = dists((x + 1) / 2, (y + 1) / 2, require_grad=False, batch_average=False)
    return psnr.item(), perceptual.item(), distance.item()


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("ResARC requires a CUDA GPU with BF16 support.")

    with Image.open(IMAGE) as image:
        original = image.convert("RGB")
    reconstruction, bpp = reconstruct(original, PROMPT, ROOT / "assets", prefix_count=8)
    output = ROOT / "outputs" / "reconstruction.png"
    output.parent.mkdir(exist_ok=True)
    reconstruction.save(output)

    psnr, perceptual, distance = measure(original, reconstruction)
    print(f"bpp {bpp:.6f}  PSNR {psnr:.4f} dB  LPIPS {perceptual:.6f}  DISTS {distance:.6f}")
    print(output)


if __name__ == "__main__":
    main()
