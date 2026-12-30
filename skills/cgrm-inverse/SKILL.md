---
name: cgrm-inverse
description: Decompose any raster PNG image mathematically into 2D Fourier wave harmonics, parametric SDF equations (compatible with CGRM-Canvas), K-means color palette, H/V symmetry scores, and SSIM/PSNR error heatmaps.
---

# CGRM-Inverse Image-to-Equations Skill

Use `cgrm-inverse` to convert any raster `.png` image into exact mathematical representations:

```bash
cgrm-inverse analyze --in target.png --fft-k 320 --prims 48 --png sheet.png --json-out report.json
```

Outputs exact `PSNR (dB)`, `SSIM`, `RMSE`, K-means hex palette, horizontal/vertical symmetry, top 2D FFT spatial harmonics, fitted SDF ellipses/rectangles, and a runnable `CGRM-Canvas` shader snippet.
