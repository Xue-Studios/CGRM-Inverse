# CGRM-Inverse

> **Deterministic `float64` inverse-graphics engine: 2D Radix-2 FFT spectral decomposition, parametric SDF equation fitting (`Image -> CGRM-Canvas Equations`), pixel residual error heatmaps, and compact mathematical vision JSON for LLMs.**

`CGRM-Inverse` is a standalone, zero-eval, pure-Rust inverse-graphics coprocessor (`~631 KB` release binary, zero OpenCV/Python/GPU/font dependencies) built by **Xue Studios LLC**. Given **any real `.PNG` image**, it decomposes the raster pixels deterministically in `~105–135 ms` on CPU into:

1. **Exact 2D Fourier Wave Decomposition (`src/fft2d.rs`):** Centered log-magnitude 2D frequency spectrum + top-$K$ trigonometric wave reconstruction ($45\times\text{–}51\times$ spectral compression retaining `94–97%` of image energy).
2. **Parametric SDF Equation Fitting (`src/sdf_fit.rs`):** Greedily optimizes analytical 2D ellipses and rectangles via deterministic candidate search + coordinate descent + closed-form optimal RGB solving, outputting exact `PSNR (dB)`, `SSIM`, `RMSE`, and a runnable **`CGRM-Canvas` shader snippet**.
3. **5-Panel `1600×900` Analysis Sheet (`.PNG`) + Mathematical Signature JSON:** Original target, 2D FFT spectrum, Fourier wave reconstruction, SDF equation reconstruction, amplified `2.8×` pixel residual heatmap, K-means dominant hex palette, and horizontal/vertical reflection symmetry.

---

## Visual Showcase (100% Pure-Rust Output)

### Real Brand Logo Decomposition (`500×500` PNG → 2D FFT Cross + 60 SDF Primitives in `130 ms`)
Notice the exact 45°/135° glowing cross in the 2D FFT frequency spectrum, `95.2%` energy retained in `360/16,384` Fourier waves (`24.15 dB`), `SSIM = 0.842` from 60 analytical primitives, and exact `H/V = 0.95` symmetry:

![Real Logo Inverse Mathematical Decomposition](docs/assets/xue_logo_inverse.png)

### Saturnian Planet & Tilted Rings (`SSIM = 0.9012`, `23.24 dB` in `108 ms`)
![Planetary Rings Inverse Mathematical Decomposition](docs/assets/planetary_rings.png)

### Bauhaus Geometric Emblem (`SSIM = 0.8852`, `96.7%` FFT Energy in `107 ms`)
![Bauhaus Emblem Inverse Mathematical Decomposition](docs/assets/bauhaus_emblem.png)

---

## Quick Start

```bash
cargo test
cargo build --release

# Decompose any real PNG image into Fourier waves + SDF equations + 5-panel sheet
./target/release/cgrm-inverse analyze --in path/to/image.png --fft-k 360 --prims 60 --png out_sheet.png --json-out report.json

# Run built-in geometric targets
./target/release/cgrm-inverse demo bauhaus_emblem --png renders/bauhaus.png
./target/release/cgrm-inverse demo planetary_rings --png renders/planetary.png
```

## Governance, Security & License

- **License:** [Apache License, Version 2.0](LICENSE) — see [NOTICE](NOTICE).
- **Security:** See [SECURITY.md](SECURITY.md) (`security@xuestudios.com`).
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Copyright 2026 **Xue Studios LLC** ([xuestudios.com](https://xuestudios.com)).
