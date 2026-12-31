---
name: cgrm-inverse
description: Decompose any raster PNG image mathematically into 2D Fourier wave harmonics, parametric SDF equations (compatible with CGRM-Canvas), K-means color palette, H/V symmetry scores, and SSIM/PSNR error heatmaps.
---

# CGRM-Inverse Image-to-Equations Skill

Use `cgrm-inverse` to convert any raster `.png` image into exact mathematical representations:

```bash
cgrm-inverse analyze --in target.png --fft-k 320 --prims 48 --png sheet.png --json-out report.json
```

The report is one JSON object. Read it in this order:

1. `warnings`: what could not be seen or trusted. Say it to the user when it matters.
2. `units`: the center is `(0,0)`, `1` is half the height, `x` to the right and `y` down, angles clockwise from the right.
3. `semantic.region_count` is how many shapes were found. `semantic.regions` describes the 10 largest: `shape_class`, `color`, position, `major_radius`, `minor_radius` (half the length and half the width), `margin` (how far those numbers can be off), `angle_deg`, `area_pct`.
   - `convex_polygon` gives its number of `corners`. `convex_shape` is a rounded outline that is neither an ellipse nor a polygon of 8 sides or fewer, such as half a disc: do not call it an ellipse.
   - `hole_shape` says what the hole looks like. `ring` is only a round hole in a round shape, and has `inner_radius`.
   - `touches_edge` means that the shape may go on outside the picture.
   - `light_dir_deg` is `null` when the color is flat.
   - `semantic.small_details` counts what was seen but is too small to measure.
4. `semantic.relations` and `semantic.occlusions`: how they stand to each other. An occlusion starts with `LIKELY` because it is a guess.
5. `palette`, `symmetry_h`, `symmetry_v` (1 is a perfect match), `fft2d.top_harmonics`.
6. `sdf_fit`: the shapes as equations, how close the copy is (`ssim`, 1 is identical), and `cgrm_canvas_snippet`, a program for `CGRM-Canvas`.

- `--prims` takes 1 to 72 and `--fft-k` 16 to 16384. The picture can have up to 40 million pixels.
- With SSIM under 0.8, describe the picture from the regions and not from the equations.
- It works best with logos, diagrams and flat drawings. It does not read text or recognize objects.
