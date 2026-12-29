# ResARC: Residual-Aware AutoRegressive Coding for <br>Ultra-Low Bitrate Image Compression

[![arXiv 2609.39451](figures/badges/paper.svg)](https://arxiv.org/abs/2609.39451) &nbsp; [![ResARC code](figures/badges/code.svg)](https://github.com/qyanqyan/ResARC) &nbsp; [![ResARC weights on Hugging Face](figures/badges/weights.svg)](https://huggingface.co/yanyanq/ResARC-ICLR2027)

[![At 0.022 bpp, ResARC reconstructs details around the eyes of a pufferfish and a diver. The side panels compare crops from several codecs.](figures/visual.png)](figures/visual.png)

This repository contains the official PyTorch inference code for [ResARC](https://arxiv.org/abs/2609.39451) (**ICLR 2027**). The [comparison above](figures/visual.png) shows ResARC reconstructions at **0.022 bpp**.

## 📣 Updates

- [x] **Dec 2026** · Added the [single-image demo](#demo) and [pretrained weights](https://huggingface.co/yanyanq/ResARC-ICLR2027).
- [x] **Dec 2026** · ResARC was accepted at **ICLR&nbsp;2027**.

## 💡 Introduction

At ultra-low bitrates, an autoregressive codec transmits coarse image tokens and generates the finer scales at the decoder. **ResARC** separates the resulting reconstruction error in latent space into two residuals.

- **Quantization residual.** Converting the continuous image latent into discrete tokens loses information. A diffusion transformer predicts the missing detail from the autoregressive decoding condition without transmitting extra bits.
- **Generation residual.** The generated tokens can differ from those of the input image. The encoder computes this difference in latent space and sends a compressed correction to the decoder.

ResARC adds both residuals to the reconstructed latent. An adapted VAE decoder maps the corrected latent back to pixels.

<a name="architecture"></a>

[![ResARC architecture showing the quantization residual generator and generation residual codec](figures/architecture.png)](figures/architecture.png)

<a name="installation"></a>

## 🛠️ Installation

Linux, Python 3.10 and CUDA 12.1.

```bash
git clone https://github.com/qyanqyan/ResARC.git
cd ResARC
bash install.sh
```

### 📦 Model weights

Place [ResARC.pth](https://huggingface.co/yanyanq/ResARC-ICLR2027/resolve/main/ResARC.pth), the [Infinity VAE](https://huggingface.co/FoundationVision/Infinity/resolve/e7108923249fb3c836ebfbc3f4b4d318d6131293/infinity_vae_d32reg.pth) and [FLAN-T5 XL](https://huggingface.co/google/flan-t5-xl/tree/7d6315df2c2fb742f0f5b556879d730926ca9001) in `assets/`.

```text
assets/
├── ResARC.pth
├── infinity_vae_d32reg.pth
└── flan-t5-xl/
    ├── config.json
    ├── model-00001-of-00002.safetensors
    ├── model-00002-of-00002.safetensors
    ├── model.safetensors.index.json
    ├── special_tokens_map.json
    ├── spiece.model
    ├── tokenizer.json
    └── tokenizer_config.json
```

<a name="demo"></a>

## 🐧 Single-image demo

Run [demo.py](demo.py) on the included [penguin image](examples/penguin.png) from DIV2K at `k=8`.

```bash
.venv/bin/python demo.py
```

The demo saves the reconstruction to `outputs/reconstruction.png` and reports bpp, PSNR, LPIPS and DISTS. LPIPS and DISTS download their pretrained backbones on first use.

The bitrate includes the token prefix, the generation residual bitstream and the text prompt.

<a name="results"></a>

## 📈 Results

[Rate–perception curves](figures/results.png) on the DIV2K validation set (left) and the CLIC2020 test set (right). Lower values are better for all six metrics.

[![Rate–perception curves for DIV2K and CLIC2020](figures/results.png)](figures/results.png)

## Acknowledgements

We thank the authors of [Infinity](https://github.com/FoundationVision/Infinity), [ARPC](https://github.com/Joanna-0421/ARPC), [HART](https://github.com/mit-han-lab/hart), [DCVC](https://github.com/microsoft/DCVC), [FLUX](https://github.com/black-forest-labs/flux) and [Project Nayuki’s arithmetic coder](https://github.com/nayuki/Reference-arithmetic-coding) for sharing their code.

## License

The source code is available under the [MIT License](LICENSE).

## Citation

```bibtex
@inproceedings{yan2027resarc,
  title = {{ResARC}: Residual-Aware AutoRegressive Coding for Ultra-Low Bitrate Image Compression},
  author = {Yan, Qin and Dong, Ruixiao and Xie, Yutao and Li, Li and Chen, Ying and Li, Kai and Li, Daowen and Li, Houqiang},
  booktitle = {International Conference on Learning Representations},
  year = {2027}
}
```
