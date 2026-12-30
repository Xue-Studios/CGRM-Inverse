# CGRM-Inverse

> **Deterministic `float64` inverse-graphics engine: 2D Radix-2 FFT spectral decomposition, semantic PCA region/stroke extraction, differentiable Adam SDF equation fitting (`Image -> CGRM-Canvas Equations`), and mathematical vision JSON for text-only & multimodal LLMs.**

`CGRM-Inverse` is a standalone, zero-eval, pure-Rust inverse-graphics coprocessor (`~640 KB` release binary, zero OpenCV/Python/GPU/font dependencies) built by **Xue Studios LLC**. Given **any real `.PNG` image**, it decomposes the raster pixels deterministically in **`20–95 ms`** on CPU into:

1. **Semantic PCA Region & Stroke Topology Extractor (`src/regions.rs`):** Segments foreground objects via connected-region BFS, solves exact 2×2 PCA covariance eigenvalues/eigenvectors to classify `stroke_bar`, `ring`, `circle_disc`, `ellipse`, and `rectangle`, recovers exact stroke angles in degrees, and detects geometric relations (`PERPENDICULAR ~90°`, `COLLINEAR`, `CONCENTRIC`).
2. **Joint Differentiable Adam SDF Equation Fitter (`src/sdf_fit.rs`):** Warm-starts directly from PCA semantic regions using `capsule`, `ring`, `ellipse`, and `rect` analytical SDFs, then jointly optimizes all primitives' `(cx, cy, rx, ry, angle, alpha, r, g, b)` via reverse-mode compositing gradients and Adam — outputting crisp equations + runnable **`CGRM-Canvas`** shader code.
3. **Exact 2D Fourier Wave Decomposition (`src/fft2d.rs`):** Centered log-magnitude 2D frequency spectrum + top-$K$ trigonometric wave reconstruction (`45×–51×` compression retaining `94–97%` energy).
4. **5-Panel `1600×900` Analysis Sheet (`.PNG`) + Mathematical Vision JSON:** Acts as **mathematical eyes** for text-only LLMs and **optical calipers** (`PSNR`, `SSIM`, exact `#HEX`, exact angles) for vision models (VLMs).

---

## Visual Showcase — v0.2 (100% Pure-Rust Output)

### Real Brand Logo (`500×500` PNG → Only `5` Analytical Equations in `19.7 ms`, `SSIM = 0.909`)
Notice the razor-sharp Panel 4 replica from just 5 primitives (vs 60 noisy ellipses in v0.1), the glowing `45°/135°` 2D FFT cross, and the exact PCA semantic relations (`R1 #FEFEFD at 135° ⊥ R2/R3 #F39D0B at 45°`):

![Real Logo Inverse Mathematical Decomposition v0.2](docs/assets/xue_logo_inverse.png)

### Bauhaus Geometric Emblem (`RING` + `STROKE_BAR` + `CIRCLE_DISC` Detected by PCA)
![Bauhaus Emblem Inverse Mathematical Decomposition v0.2](docs/assets/bauhaus_emblem.png)

### Saturnian Planet & Tilted Rings (`94.1 ms`, `94.3%` FFT Energy)
![Planetary Rings Inverse Mathematical Decomposition v0.2](docs/assets/planetary_rings.png)

---

## Verified v0.1 → v0.2 Breakthrough (Local Text-Only 7B Blind-Vision Test)

Tested on the exact same real `500×500` logo PNG fed to a **text-only local 7B model (`cgrm-unified-7b-v2:latest`, ZERO vision encoder)** with filename & title stripped:

| Metric | `CGRM-Inverse v0.1` (Greedy Ellipses) | **`CGRM-Inverse v0.2`** (PCA Regions + Joint Adam SDF) | Gain |
| :--- | :---: | :---: | :---: |
| **Total CPU runtime** | `130.0 ms` | **`19.7 ms`** | **6.6× faster** |
| **Fitted SDF equations** | `60` overlapping ellipses | **`5` razor-sharp capsules/primitives** | **12× cleaner equations** |
| **Reconstruction fidelity** | `22.18 dB` / `SSIM 0.842` | **`23.13 dB` / `SSIM 0.909`** | **+0.95 dB / +0.067 SSIM** |
| **Text-only 7B interpretation** | *"central sunburst with 8 rays"* (wrong) | ***"X / cross symbol formed by intersecting gold (`#F39D0B`) and silver (`#FEFEFD`) bars perpendicular at `45°` & `135°` meeting at `(0,0)`"*** | **Exact structural sight!** |

## Quick Start

```bash
cargo test
cargo build --release

# Decompose any real PNG image into semantic PCA regions + Fourier waves + Adam SDF equations
./target/release/cgrm-inverse analyze --in path/to/image.png --fft-k 360 --prims 40 --png out_sheet.png --json-out report.json

# Run built-in geometric targets
./target/release/cgrm-inverse demo bauhaus_emblem --png renders/bauhaus.png
./target/release/cgrm-inverse demo planetary_rings --png renders/planetary.png
```

## Governance, Security & License

- **License:** [Apache License, Version 2.0](LICENSE) — see [NOTICE](NOTICE).
- **Security:** See [SECURITY.md](SECURITY.md) (`security@xuestudios.com`).
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

Copyright 2026 **Xue Studios LLC** ([xuestudios.com](https://xuestudios.com)).
