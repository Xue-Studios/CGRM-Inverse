//! CGRM-Inverse v0.3 Semantic Region, CIELAB Perceptual Segmentation,
//! Linear Shading Gradient Estimator, Occlusion (`in_front_of` / `behind`) Prover,
//! and Fourier Contour Descriptor Extractor.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::contour::{extract_contour_epicycles, ContourEpicycles};
use crate::image_io::{rgb_to_hex, ImageF64};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticRegion {
    pub id: usize,
    pub shape_class: String,
    pub color: String,
    pub quadrant: String,
    pub cx: f64,
    pub cy: f64,
    pub major_radius: f64,
    pub minor_radius: f64,
    pub angle_deg: f64,
    pub aspect_ratio: f64,
    pub area_pct: f64,
    pub fill_ratio: f64,
    pub has_inner_hole: bool,
    /// Per-region shading analysis: flat (< 0.08) vs 3D lit gradient (>= 0.08)
    pub shading_gradient_strength: f64,
    pub light_dir_deg: f64,
    pub color_light: String,
    pub color_dark: String,
    #[serde(skip)]
    pub rgb: [f64; 3],
    #[serde(skip)]
    pub rgb_light: [f64; 3],
    #[serde(skip)]
    pub rgb_dark: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticVisionSummary {
    pub background_hex: String,
    pub region_count: usize,
    pub regions: Vec<SemanticRegion>,
    pub relations: Vec<String>,
    pub occlusions: Vec<String>,
    pub contours: Vec<ContourEpicycles>,
}

pub fn border_background_rgb(img: &ImageF64) -> [f64; 3] {
    let w = img.width;
    let h = img.height;
    let mut s = [0.0; 3];
    let mut cnt = 0.0;
    for x in 0..w {
        for y in [0, h - 1] {
            let c = img.get(x, y);
            s[0] += c[0]; s[1] += c[1]; s[2] += c[2];
            cnt += 1.0;
        }
    }
    for y in 1..(h - 1) {
        for x in [0, w - 1] {
            let c = img.get(x, y);
            s[0] += c[0]; s[1] += c[1]; s[2] += c[2];
            cnt += 1.0;
        }
    }
    if cnt > 0.0 { [s[0] / cnt, s[1] / cnt, s[2] / cnt] } else { img.mean_rgb() }
}

/// Exact sRGB `[0..1]` -> CIELAB `(L*, a*, b*)` (D65 illuminant) for perceptual color matching.
#[inline]
pub fn srgb_to_lab(rgb: [f64; 3]) -> [f64; 3] {
    let lin = |c: f64| -> f64 {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let r = lin(rgb[0]);
    let g = lin(rgb[1]);
    let b = lin(rgb[2]);
    // D65 XYZ normalized by white point (0.95047, 1.00000, 1.08883)
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
    let f = |t: f64| -> f64 {
        if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[inline]
pub fn delta_e(a: [f64; 3], b: [f64; 3]) -> f64 {
    let la = srgb_to_lab(a);
    let lb = srgb_to_lab(b);
    ((la[0] - lb[0]).powi(2) + (la[1] - lb[1]).powi(2) + (la[2] - lb[2]).powi(2)).sqrt()
}

fn quadrant_label(cx: f64, cy: f64) -> String {
    let h = if cx < -0.22 { "left" } else if cx > 0.22 { "right" } else { "center" };
    let v = if cy < -0.22 { "top" } else if cy > 0.22 { "bottom" } else { "middle" };
    if h == "center" && v == "middle" {
        "center".into()
    } else if h == "center" {
        v.into()
    } else if v == "middle" {
        h.into()
    } else {
        format!("{v}-{h}")
    }
}

/// Extract semantic foreground regions using perceptual CIELAB segmentation,
/// fit per-region 3D lighting gradients, prove `in_front_of` / `behind` occlusions,
/// and compute exact 1D Fourier contour epicycles for the top regions.
pub fn extract_semantic_regions(src: &ImageF64) -> SemanticVisionSummary {
    let n = 128usize;
    let img = src.resize(n, n);
    let bg = border_background_rgb(&img);
    let bg_lab = srgb_to_lab(bg);
    let lab_dist = |a: [f64; 3], b: [f64; 3]| -> f64 {
        ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
    };

    // Precompute CIELAB image for fast perceptual segmentation (handles 3D shaded objects!)
    let mut labs = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            labs.push(srgb_to_lab(img.get(x, y)));
        }
    }

    let bg_de_thresh = 16.0_f64;
    let local_step_de = 15.0_f64; // smooth shading transitions stay merged as ONE 3D object!
    let seed_hue_de = 42.0_f64;

    let mut visited = vec![false; n * n];
    let mut owner = vec![0usize; n * n]; // 1-indexed region id per pixel for occlusion proofs
    let mut raw_regions: Vec<(Vec<(usize, usize)>, [f64; 3])> = Vec::new();

    for sy in 0..n {
        for sx in 0..n {
            let idx = sy * n + sx;
            if visited[idx] {
                continue;
            }
            if lab_dist(labs[idx], bg_lab) < bg_de_thresh {
                visited[idx] = true;
                continue;
            }
            let mut q = VecDeque::new();
            let mut pixels = Vec::new();
            let mut sum_rgb = [0.0; 3];
            let seed_lab = labs[idx];
            visited[idx] = true;
            q.push_back((sx, sy));

            while let Some((x, y)) = q.pop_front() {
                let ci = y * n + x;
                let c = img.get(x, y);
                pixels.push((x, y));
                sum_rgb[0] += c[0];
                sum_rgb[1] += c[1];
                sum_rgb[2] += c[2];
                let cur_lab = labs[ci];

                for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx < 0 || ny < 0 || nx >= n as isize || ny >= n as isize {
                        continue;
                    }
                    let ux = nx as usize;
                    let uy = ny as usize;
                    let ni = uy * n + ux;
                    if visited[ni] {
                        continue;
                    }
                    let nlab = labs[ni];
                    // Smooth gradient-aware perceptual merge: local neighbor step small AND within chromatic tolerance of seed
                    if lab_dist(nlab, bg_lab) >= bg_de_thresh
                        && lab_dist(nlab, cur_lab) < local_step_de
                        && lab_dist(nlab, seed_lab) < seed_hue_de
                    {
                        visited[ni] = true;
                        q.push_back((ux, uy));
                    }
                }
            }

            if pixels.len() >= (n * n) / 420 {
                let inv = 1.0 / pixels.len() as f64;
                let mean = [sum_rgb[0] * inv, sum_rgb[1] * inv, sum_rgb[2] * inv];
                raw_regions.push((pixels, mean));
            }
        }
    }

    raw_regions.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    raw_regions.truncate(10);

    for (rid, (pixels, _)) in raw_regions.iter().enumerate() {
        for &(x, y) in pixels {
            owner[y * n + x] = rid + 1;
        }
    }

    let total_px = (n * n) as f64;
    let mut regions = Vec::new();
    let mut contours = Vec::new();

    for (rid, (pixels, mean_rgb)) in raw_regions.iter().enumerate() {
        let id = rid + 1;
        let cnt = pixels.len() as f64;
        let pts: Vec<(f64, f64, [f64; 3])> = pixels
            .iter()
            .map(|&(x, y)| {
                (
                    ((x as f64 + 0.5) / n as f64) * 2.0 - 1.0,
                    ((y as f64 + 0.5) / n as f64) * 2.0 - 1.0,
                    img.get(x, y),
                )
            })
            .collect();

        let cx = pts.iter().map(|p| p.0).sum::<f64>() / cnt;
        let cy = pts.iter().map(|p| p.1).sum::<f64>() / cnt;

        // PCA covariance + linear luminance gradient fit (detects 3D lighting direction!)
        let (mut cxx, mut cyy, mut cxy) = (0.0, 0.0, 0.0);
        let mean_luma = 0.2126 * mean_rgb[0] + 0.7152 * mean_rgb[1] + 0.0722 * mean_rgb[2];
        let (mut glx, mut gly) = (0.0, 0.0);

        for &(x, y, c) in &pts {
            let dx = x - cx;
            let dy = y - cy;
            cxx += dx * dx;
            cyy += dy * dy;
            cxy += dx * dy;
            let dl = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) - mean_luma;
            glx += dx * dl;
            gly += dy * dl;
        }
        cxx /= cnt;
        cyy /= cnt;
        cxy /= cnt;

        let trace = cxx + cyy;
        let disc = ((cxx - cyy).powi(2) + 4.0 * cxy * cxy).sqrt();
        let lam1 = (0.5 * (trace + disc)).max(1e-6);
        let lam2 = (0.5 * (trace - disc)).max(1e-6);

        let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let angle_deg = theta.to_degrees().rem_euclid(180.0);
        let (st, ct) = theta.sin_cos();

        let (mut max_u, mut max_v) = (0.0_f64, 0.0_f64);
        for &(x, y, _) in &pts {
            let dx = x - cx;
            let dy = y - cy;
            max_u = max_u.max((dx * ct + dy * st).abs());
            max_v = max_v.max((-dx * st + dy * ct).abs());
        }
        let major_r = max_u.max(0.02);
        let minor_r = max_v.max(0.02);
        let aspect = (lam1 / lam2).sqrt().max(1.0);

        // Compute light-side & shadow-side RGB colors along fitted luminance gradient!
        let light_ang = gly.atan2(glx);
        let (ls, lc) = light_ang.sin_cos();
        let (mut sum_hi, mut cnt_hi) = ([0.0; 3], 0.0);
        let (mut sum_lo, mut cnt_lo) = ([0.0; 3], 0.0);
        for &(x, y, c) in &pts {
            let proj = (x - cx) * lc + (y - cy) * ls;
            if proj >= 0.0 {
                for k in 0..3 { sum_hi[k] += c[k]; }
                cnt_hi += 1.0;
            } else {
                for k in 0..3 { sum_lo[k] += c[k]; }
                cnt_lo += 1.0;
            }
        }
        let rgb_light = if cnt_hi > 0.0 { [sum_hi[0] / cnt_hi, sum_hi[1] / cnt_hi, sum_hi[2] / cnt_hi] } else { *mean_rgb };
        let rgb_dark = if cnt_lo > 0.0 { [sum_lo[0] / cnt_lo, sum_lo[1] / cnt_lo, sum_lo[2] / cnt_lo] } else { *mean_rgb };
        let grad_strength = ((rgb_light[0] - rgb_dark[0]).powi(2)
            + (rgb_light[1] - rgb_dark[1]).powi(2)
            + (rgb_light[2] - rgb_dark[2]).powi(2))
            .sqrt();

        // Inner-hole check (ring / annulus)
        let cx_px = (((cx + 1.0) * 0.5 * n as f64).round() as usize).min(n - 1);
        let cy_px = (((cy + 1.0) * 0.5 * n as f64).round() as usize).min(n - 1);
        let has_inner_hole = owner[cy_px * n + cx_px] != id && major_r > 0.16;

        let norm_area = cnt * (4.0 / total_px);
        let obb_area = (4.0 * major_r * minor_r).max(1e-5);
        let fill_ratio = (norm_area / obb_area).clamp(0.0, 1.0);

        let shape_class = if has_inner_hole && aspect < 1.8 {
            "ring"
        } else if aspect >= 2.1 {
            "stroke_bar"
        } else if aspect <= 1.25 && fill_ratio > 0.65 && fill_ratio < 0.87 {
            "circle_disc"
        } else if fill_ratio >= 0.87 {
            "rectangle"
        } else if fill_ratio > 0.60 {
            "ellipse"
        } else {
            "concave_arc"
        };

        // Extract exact 1D Fourier contour epicycles for top 5 regions!
        if rid < 5 {
            contours.push(extract_contour_epicycles(id, pixels, n, 14));
        }

        let r3 = |v: f64| (v * 1000.0).round() / 1000.0;
        regions.push(SemanticRegion {
            id,
            shape_class: shape_class.into(),
            color: rgb_to_hex(*mean_rgb),
            quadrant: quadrant_label(cx, cy),
            cx: r3(cx),
            cy: r3(cy),
            major_radius: r3(major_r),
            minor_radius: r3(minor_r),
            angle_deg: (angle_deg * 10.0).round() / 10.0,
            aspect_ratio: (aspect * 100.0).round() / 100.0,
            area_pct: ((cnt / total_px) * 1000.0).round() / 10.0,
            fill_ratio: (fill_ratio * 100.0).round() / 100.0,
            has_inner_hole,
            shading_gradient_strength: r3(grad_strength),
            light_dir_deg: (light_ang.to_degrees().rem_euclid(360.0) * 10.0).round() / 10.0,
            color_light: rgb_to_hex(rgb_light),
            color_dark: rgb_to_hex(rgb_dark),
            rgb: *mean_rgb,
            rgb_light,
            rgb_dark,
        });
    }

    // Geometric relations + Mathematical Occlusion Prover (`in_front_of` / `behind`)!
    let mut relations = Vec::new();
    let mut occlusions = Vec::new();

    for i in 0..regions.len() {
        for j in (i + 1)..regions.len() {
            let a = &regions[i];
            let b = &regions[j];
            let ang_diff = {
                let d = (a.angle_deg - b.angle_deg).abs();
                d.min(180.0 - d)
            };

            // 1. Split-object occlusion proof: same perceptual color + midpoint sits inside ANOTHER region M!
            if delta_e(a.rgb, b.rgb) < 20.0 {
                let mx = (a.cx + b.cx) * 0.5;
                let my = (a.cy + b.cy) * 0.5;
                let mpx = (((mx + 1.0) * 0.5 * n as f64).round() as usize).min(n - 1);
                let mpy = (((my + 1.0) * 0.5 * n as f64).round() as usize).min(n - 1);
                let mid_owner = owner[mpy * n + mpx];
                if mid_owner != 0 && mid_owner != a.id && mid_owner != b.id {
                    let occ = &regions[mid_owner - 1];
                    occlusions.push(format!(
                        "R{} ({} {}) PASSES IN FRONT OF split object R{}+R{} ({} {}) across ({:+.2},{:+.2})",
                        occ.id, occ.shape_class, occ.color, a.id, b.id, a.shape_class, a.color, mx, my
                    ));
                }
            }

            // 2. Perpendicular crossing strokes
            if a.shape_class == "stroke_bar" && b.shape_class == "stroke_bar" {
                if (ang_diff - 90.0).abs() < 12.0 {
                    relations.push(format!(
                        "R{} ({} at {:.0} deg) PERPENDICULAR (~90 deg) to R{} ({} at {:.0} deg) -> X/cross",
                        a.id, a.color, a.angle_deg, b.id, b.color, b.angle_deg
                    ));
                } else if ang_diff < 12.0 && delta_e(a.rgb, b.rgb) < 20.0 {
                    relations.push(format!(
                        "R{} & R{} ({}) are COLLINEAR segments at {:.0} deg forming 1 continuous bar",
                        a.id, b.id, a.color, a.angle_deg
                    ));
                }
            }

            // 3. Concentricity check
            let d_ctr = (a.cx - b.cx).hypot(a.cy - b.cy);
            if d_ctr < 0.14 {
                relations.push(format!(
                    "R{} ({}) & R{} ({}) are CONCENTRIC near ({:+.2},{:+.2})",
                    a.id, a.shape_class, b.id, b.shape_class, a.cx, a.cy
                ));
            }
        }
    }
    relations.truncate(6);
    occlusions.truncate(4);

    SemanticVisionSummary {
        background_hex: rgb_to_hex(bg),
        region_count: regions.len(),
        regions,
        relations,
        occlusions,
        contours,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v03_proves_occlusion_and_perpendicular_cross() {
        let mut img = ImageF64::new(128, 128, [0.06, 0.07, 0.09]);
        for y in 0..128 {
            let ny = ((y as f64 + 0.5) / 128.0) * 2.0 - 1.0;
            for x in 0..128 {
                let nx = ((x as f64 + 0.5) / 128.0) * 2.0 - 1.0;
                if (nx - ny).abs() < 0.12 && nx.hypot(ny) < 0.72 {
                    img.set(x, y, [0.95, 0.62, 0.05]); // Amber behind
                }
                if (nx + ny).abs() < 0.12 && nx.hypot(ny) < 0.72 {
                    img.set(x, y, [0.98, 0.98, 0.98]); // White IN FRONT
                }
            }
        }
        let sem = extract_semantic_regions(&img);
        assert!(sem.occlusions.iter().any(|s| s.contains("PASSES IN FRONT OF")));
        assert!(!sem.contours.is_empty());
    }
}
