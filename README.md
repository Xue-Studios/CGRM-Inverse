# CGRM-Inverse

> **Deterministic `float64` inverse-graphics engine: 2D Radix-2 FFT spectral decomposition, semantic PCA region/stroke extraction, differentiable Adam SDF equation fitting (`Image -> CGRM-Canvas Equations`), and mathematical vision JSON for text-only & multimodal LLMs.**

`CGRM-Inverse` is a standalone, zero-eval, pure-Rust inverse-graphics coprocessor (`~719 KB` release binary, zero OpenCV/Python/GPU/font dependencies) built by **Xue Studios LLC**. Given **any real `.PNG` image**, it decomposes the raster pixels deterministically in **`20–115 ms`** on CPU into:

1. **Perceptual CIELAB Region, Occlusion & 3D Lighting Extractor (`src/regions.rs`):** Segments foreground objects in CIELAB (`ΔE`), measures each outline to name it `circle_disc`, `ellipse`, `rectangle`, `triangle`, `stroke_bar`, `ring`, `frame`, `convex_polygon` (with its corners), `convex_shape` or `concave`, fits per-region 3D directional lighting gradients (`light_dir_deg`, `shading_gradient_strength`), and reports **likely `PASSES IN FRONT OF` occlusions**: two pieces of one color with a region that hides the gap between them and sticks out on both sides.
2. **Exact 1D Complex Fourier Contour Epicycles (`src/contour.rs`):** Runs Moore-Neighbor 8-connected boundary tracing + 64-point complex DFT ($z(t) = \sum c_k e^{i 2\pi k t}$), reconstructing crisp concave silhouettes (`contour_rmse ~ 0.002–0.009`) and overlaying them on the analysis sheet.
3. **Gradient-Capable Joint Differentiable Adam SDF Fitter (`src/sdf_fit.rs`):** Warm-starts directly from PCA semantic regions (including 3D shading gradients) and optimizes all primitives jointly via reverse-mode compositing gradients.
4. **Exact 2D Fourier Wave Decomposition (`src/fft2d.rs`)** + **5-Panel `1600×900` Analysis Sheet (`.PNG`)**.

---

## Held-Out Unseen Evaluation (v0.3 — Never Seen During Tuning)

### Unseen Occluded Beams + 3D Directionally Lit Sphere (`25.9 ms` · `8` Primitives · `SSIM 0.934`)
- **Occlusion:** Found that `R1 (#EB3857 vertical bar)` **PASSES IN FRONT OF** split `R2+R5 (#24C2F0 horizontal bar)`.
- **3D Lighting Direction:** Ground truth light vector `(-0.65, -0.65)` = **`225.0°`** → measured **`224.9°`** (`0.1°` error!), while flat bars measured exact `grad_strength = 0.0`.
- **Fourier Contours:** `contour_rmse = 0.0023–0.0052` (cyan overlay in Panel 5).
- **Text-Only Local 7B Blind Vision (`cgrm-unified-7b-v2`, zero vision encoder):** Correctly deduced the red bar passing in front of the split blue bar AND the golden 3D-lit sphere illuminated from `224.9°` (upper-left)!

![Unseen Held-Out Occluded Beams and 3D Lit Sphere v0.3](docs/assets/unseen_occluded_optics.png)

### Held-Out Benchmark Summary Across 3 Unseen Real & Synthetic Targets

| Unseen Target Image | CPU Time | 2D FFT PSNR | SDF Recon (`Prims / SSIM`) | Fourier Contour RMSE | Verified Mathematical Discoveries |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Occluded Beams + 3D Sphere** | **`25.9 ms`** | `25.72 dB` | `8` prims · **`0.934`** | `0.0023–0.0052` | Exact `in_front_of` occlusion + `224.9°` light (`0.1°` err) |
| **Physics Pendulum FBD (`1080p`)** | **`107.5 ms`** | `22.80 dB` | `44` prims · `0.623` | `0.0007–0.0033` | Recovered ceiling (`0°`), gravity arrow (`90°`), tilted FFT ray |
| **3D Gyroscopic Cage Sheet** | **`115.4 ms`** | `26.20 dB` | `44` prims · `0.605` | `0.0028–0.0094` | Detected 4 nested viewport rings & inner bore contours |

---

## What to know before using the numbers

- **Units:** the center is `(0,0)` and `1` is half the height; `x` grows to the right and `y` down, as in `CGRM-Canvas`. Angles go clockwise from the right. The picture keeps its proportions, so a circle in a wide picture is a circle.
- **Detail:** regions are found on a 128 x 128 grid. What is thinner than about 1% of the picture is not seen, and `warnings` says so when nothing was found in a picture that is not plain.
- **Margin:** each region has a `margin`, about one cell of that grid or less. Sizes and positions of flat shapes are inside it.
- **What is left out is said:** `region_count` counts every shape found, `regions` describes the 10 largest, and `warnings` names small details that were not measured and shapes that reach the edge.
- **Transparent pictures** are read over dark or white, whichever shows them best. `warnings` says which.
- **Occlusions** are a guess from the shapes, never a proof. Shapes that only touch are not reported.
- **Photos and screenshots:** the equations are a rough copy. `warnings` says it when SSIM is under 0.8.
- **`cgrm_canvas_snippet`** draws the first 7 shapes with functions that both `CGRM-Canvas` and `CGRM-Lab` have.

The sheets and figures above this section, and the logo below, were made with the first v0.3.0, before these rules.

---

## Built-In & Logo Showcase (100% Pure-Rust Output)

### Real Brand Logo (`500×500` PNG → Only `5` Analytical Equations in `19.7 ms`, `SSIM = 0.909`)
Notice the razor-sharp Panel 4 replica from just 5 primitives (vs 60 noisy ellipses in v0.1), the glowing `45°/135°` 2D FFT cross, and the exact PCA semantic relations (`R1 #FEFEFD at 135° ⊥ R2/R3 #F39D0B at 45°`):

![Real Logo Inverse Mathematical Decomposition v0.2](docs/assets/xue_logo_inverse.png)

### Bauhaus Geometric Emblem (`RING` + `STROKE_BAR` + `CIRCLE_DISC` → `3` equations, `SSIM = 0.977`)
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
