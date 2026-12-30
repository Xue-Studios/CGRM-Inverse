//! Deterministic Parametric SDF Equation Fitter ("Image -> Mathematical Equations").
//!
//! Fits a compact sequence of analytical 2D primitives (rotated ellipses, circles, rounded boxes)
//! by minimizing exact float64 RGB L2 error via deterministic XorShift64 candidate search
//! + coordinate-descent local refinement + exact optimal closed-form color solving.

use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::image_io::{compute_metrics, rgb_to_hex, FidelityMetrics, ImageF64};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrimKind {
    Ellipse,
    Rect,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedPrimitive {
    pub kind: PrimKind,
    /// Center in normalized `[-1, +1]` coordinates
    pub cx: f64,
    pub cy: f64,
    /// Semi-axes in normalized `[0, 2]` coordinates
    pub rx: f64,
    pub ry: f64,
    pub angle_deg: f64,
    pub alpha: f64,
    pub color: String,
    #[serde(skip)]
    pub rgb: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SdfFitResult {
    pub background_hex: String,
    pub num_primitives: usize,
    pub metrics: FidelityMetrics,
    pub primitives: Vec<FittedPrimitive>,
    pub cgrm_canvas_snippet: String,
}

pub struct SdfFitOutput {
    pub recon_image: ImageF64,
    pub error_heatmap: ImageF64,
    pub result: SdfFitResult,
}

#[derive(Clone)]
struct DetRng(u64);
impl DetRng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    #[inline]
    fn next_01(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    #[inline]
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_01()
    }
}

#[derive(Clone, Copy)]
struct Cand {
    kind: PrimKind,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    angle: f64,
    alpha: f64,
}

/// Evaluate exact analytical coverage `[0..1]` and compute closed-form optimal RGB + L2 improvement!
fn eval_candidate(
    c: &Cand,
    target: &ImageF64,
    cur: &ImageF64,
) -> (f64, [f64; 3]) {
    let w = target.width;
    let h = target.height;
    let (sa, ca) = c.angle.sin_cos();

    // Tight pixel bounding box of primitive
    let bound = c.rx.max(c.ry) * 1.45;
    let x0 = (((c.cx - bound + 1.0) * 0.5 * w as f64).floor() as isize).clamp(0, w as isize - 1) as usize;
    let x1 = (((c.cx + bound + 1.0) * 0.5 * w as f64).ceil() as isize).clamp(0, w as isize - 1) as usize;
    let y0 = (((c.cy - bound + 1.0) * 0.5 * h as f64).floor() as isize).clamp(0, h as isize - 1) as usize;
    let y1 = (((c.cy + bound + 1.0) * 0.5 * h as f64).ceil() as isize).clamp(0, h as isize - 1) as usize;

    let inv_rx = 1.0 / c.rx.max(0.015);
    let inv_ry = 1.0 / c.ry.max(0.015);

    // Pass 1: Closed-form optimal RGB minimizing sum((target - ((1-a)*cur + a*rgb))^2)
    // Optimal rgb_k = sum(a * (target_k - (1-a)*cur_k)) / sum(a^2)
    let mut num = [0.0; 3];
    let mut den = 0.0;
    for y in y0..=y1 {
        let ny = ((y as f64 + 0.5) / h as f64) * 2.0 - 1.0 - c.cy;
        for x in x0..=x1 {
            let nx = ((x as f64 + 0.5) / w as f64) * 2.0 - 1.0 - c.cx;
            let lx = (nx * ca + ny * sa) * inv_rx;
            let ly = (-nx * sa + ny * ca) * inv_ry;
            let inside = match c.kind {
                PrimKind::Ellipse => lx * lx + ly * ly <= 1.0,
                PrimKind::Rect => lx.abs() <= 1.0 && ly.abs() <= 1.0,
            };
            if inside {
                let a = c.alpha;
                let idx = (y * w + x) * 3;
                for k in 0..3 {
                    num[k] += a * (target.data[idx + k] - (1.0 - a) * cur.data[idx + k]);
                }
                den += a * a;
            }
        }
    }
    if den < 1e-6 {
        return (0.0, [0.0; 3]);
    }
    let rgb = [
        (num[0] / den).clamp(0.0, 1.0),
        (num[1] / den).clamp(0.0, 1.0),
        (num[2] / den).clamp(0.0, 1.0),
    ];

    // Pass 2: Exact L2 squared-error reduction delta (>0 means improvement)
    let mut delta = 0.0;
    for y in y0..=y1 {
        let ny = ((y as f64 + 0.5) / h as f64) * 2.0 - 1.0 - c.cy;
        for x in x0..=x1 {
            let nx = ((x as f64 + 0.5) / w as f64) * 2.0 - 1.0 - c.cx;
            let lx = (nx * ca + ny * sa) * inv_rx;
            let ly = (-nx * sa + ny * ca) * inv_ry;
            let inside = match c.kind {
                PrimKind::Ellipse => lx * lx + ly * ly <= 1.0,
                PrimKind::Rect => lx.abs() <= 1.0 && ly.abs() <= 1.0,
            };
            if inside {
                let a = c.alpha;
                let idx = (y * w + x) * 3;
                for k in 0..3 {
                    let t = target.data[idx + k];
                    let old = cur.data[idx + k];
                    let new_v = old * (1.0 - a) + rgb[k] * a;
                    let e_old = t - old;
                    let e_new = t - new_v;
                    delta += e_old * e_old - e_new * e_new;
                }
            }
        }
    }
    (delta, rgb)
}

fn stamp_primitive(img: &mut ImageF64, c: &Cand, rgb: [f64; 3]) {
    let w = img.width;
    let h = img.height;
    let (sa, ca) = c.angle.sin_cos();
    let inv_rx = 1.0 / c.rx.max(0.015);
    let inv_ry = 1.0 / c.ry.max(0.015);
    let aa = 2.2 / w.min(h) as f64;

    for y in 0..h {
        let ny = ((y as f64 + 0.5) / h as f64) * 2.0 - 1.0 - c.cy;
        for x in 0..w {
            let nx = ((x as f64 + 0.5) / w as f64) * 2.0 - 1.0 - c.cx;
            let lx = (nx * ca + ny * sa) * inv_rx;
            let ly = (-nx * sa + ny * ca) * inv_ry;
            let d = match c.kind {
                PrimKind::Ellipse => lx.hypot(ly) - 1.0,
                PrimKind::Rect => lx.abs().max(ly.abs()) - 1.0,
            };
            let cov = if d < -aa {
                1.0
            } else if d > aa {
                0.0
            } else {
                0.5 - d / (2.0 * aa)
            };
            if cov > 1e-4 {
                let a = c.alpha * cov;
                let idx = (y * w + x) * 3;
                for k in 0..3 {
                    img.data[idx + k] = img.data[idx + k] * (1.0 - a) + rgb[k] * a;
                }
            }
        }
    }
}

fn border_mean_rgb(img: &ImageF64) -> [f64; 3] {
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

/// Fit `num_primitives` exact analytical 2D primitives onto `target`, returning
/// a crisp reconstruction, pixel error heatmap, and runnable `CGRM-Canvas` shader equations!
pub fn fit_sdf_equations(target_hi: &ImageF64, num_primitives: usize, render_res: usize) -> SdfFitOutput {
    let n_prims = num_primitives.clamp(4, 96);
    let work_res = 96usize;
    let target = target_hi.resize(work_res, work_res);
    let bg = border_mean_rgb(&target);
    let mut cur = ImageF64::new(work_res, work_res, bg);
    let mut hi_recon = ImageF64::new(render_res, render_res, bg);

    let mut fitted = Vec::with_capacity(n_prims);

    for step in 0..n_prims {
        // Find top residual-error pixels to guide candidate centers deterministically
        let mut hotspot_pts: Vec<(usize, usize, f64)> = Vec::new();
        for y in 0..work_res {
            for x in 0..work_res {
                let idx = (y * work_res + x) * 3;
                let e = (target.data[idx] - cur.data[idx]).powi(2)
                    + (target.data[idx + 1] - cur.data[idx + 1]).powi(2)
                    + (target.data[idx + 2] - cur.data[idx + 2]).powi(2);
                if e > 0.015 {
                    hotspot_pts.push((x, y, e));
                }
            }
        }
        hotspot_pts.sort_by(|a, b| b.2.total_cmp(&a.2));
        let hot_cap = hotspot_pts.len().min(96);

        // Evaluate 96 deterministic candidates in parallel (seeded by step index -> bit-exact!)
        let scale_decay = 0.75_f64.powf(step as f64 / 14.0).clamp(0.14, 1.0);
        let cands: Vec<Cand> = (0..96usize)
            .map(|ci| {
                let mut rng = DetRng::new(0xD1B5_4A32_D192_ED03_u64 ^ ((step as u64) << 16) ^ (ci as u64));
                let (cx, cy) = if hot_cap > 0 && ci < 64 {
                    let (hx, hy, _) = hotspot_pts[ci % hot_cap];
                    (
                        ((hx as f64 + 0.5) / work_res as f64) * 2.0 - 1.0 + rng.range(-0.08, 0.08),
                        ((hy as f64 + 0.5) / work_res as f64) * 2.0 - 1.0 + rng.range(-0.08, 0.08),
                    )
                } else {
                    (rng.range(-0.92, 0.92), rng.range(-0.92, 0.92))
                };
                let kind = if ci % 4 == 0 { PrimKind::Rect } else { PrimKind::Ellipse };
                let r1 = rng.range(0.05, 0.78 * scale_decay);
                let r2 = if ci % 3 == 1 { r1 } else { rng.range(0.05, 0.78 * scale_decay) };
                let alpha = match ci % 3 {
                    0 => 1.0,
                    1 => 0.85,
                    _ => 0.60,
                };
                Cand {
                    kind,
                    cx: cx.clamp(-1.0, 1.0),
                    cy: cy.clamp(-1.0, 1.0),
                    rx: r1,
                    ry: r2,
                    angle: if ci % 3 == 1 { 0.0 } else { rng.range(0.0, PI) },
                    alpha,
                }
            })
            .collect();

        let scored: Vec<(f64, Cand, [f64; 3])> = cands
            .par_iter()
            .map(|&c| {
                let (d, rgb) = eval_candidate(&c, &target, &cur);
                (d, c, rgb)
            })
            .collect();

        let mut best = scored
            .into_iter()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();

        // Deterministic coordinate-descent local refinement (10 rounds, halving step size)
        let mut rad = 0.14_f64;
        for _ in 0..10 {
            let mut improved = false;
            let mut neighbors = Vec::with_capacity(14);
            let c0 = best.1;
            for delta in [-rad, rad] {
                neighbors.push(Cand { cx: (c0.cx + delta).clamp(-1.0, 1.0), ..c0 });
                neighbors.push(Cand { cy: (c0.cy + delta).clamp(-1.0, 1.0), ..c0 });
                neighbors.push(Cand { rx: (c0.rx + delta * 0.8).clamp(0.02, 1.35), ..c0 });
                neighbors.push(Cand { ry: (c0.ry + delta * 0.8).clamp(0.02, 1.35), ..c0 });
                neighbors.push(Cand {
                    rx: (c0.rx + delta * 0.8).clamp(0.02, 1.35),
                    ry: (c0.ry + delta * 0.8).clamp(0.02, 1.35),
                    ..c0
                });
                neighbors.push(Cand { angle: c0.angle + delta * 2.2, ..c0 });
                neighbors.push(Cand { alpha: (c0.alpha + delta * 1.5).clamp(0.25, 1.0), ..c0 });
            }
            for nb in neighbors {
                let (d, rgb) = eval_candidate(&nb, &target, &cur);
                if d > best.0 + 1e-6 {
                    best = (d, nb, rgb);
                    improved = true;
                }
            }
            if !improved {
                rad *= 0.5;
            }
        }

        if best.0 <= 1e-5 {
            break;
        }
        stamp_primitive(&mut cur, &best.1, best.2);
        stamp_primitive(&mut hi_recon, &best.1, best.2);

        let r3 = |v: f64| (v * 1000.0).round() / 1000.0;
        fitted.push(FittedPrimitive {
            kind: best.1.kind,
            cx: r3(best.1.cx),
            cy: r3(best.1.cy),
            rx: r3(best.1.rx),
            ry: r3(best.1.ry),
            angle_deg: ((best.1.angle.to_degrees().rem_euclid(180.0)) * 10.0).round() / 10.0,
            alpha: (best.1.alpha * 100.0).round() / 100.0,
            color: rgb_to_hex(best.2),
            rgb: best.2,
        });
    }

    let target_eval = target_hi.resize(render_res, render_res);
    let metrics = compute_metrics(&target_eval, &hi_recon);

    // Build pixel-by-pixel residual error heatmap (amplified 2.8x for crisp inspection)
    let mut error_heatmap = ImageF64::new(render_res, render_res, [0.0; 3]);
    for y in 0..render_res {
        for x in 0..render_res {
            let a = target_eval.get(x, y);
            let b = hi_recon.get(x, y);
            let err = (((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)) / 3.0).sqrt();
            let e = (err * 2.8).clamp(0.0, 1.0);
            // Obsidian -> crimson -> amber -> white
            let rgb = [
                (0.05 + 0.95 * e.powf(0.65)).clamp(0.0, 1.0),
                (0.07 + 0.85 * (e - 0.35).max(0.0) * 1.5).clamp(0.0, 1.0),
                (0.11 + 0.70 * (e - 0.72).max(0.0) * 3.0).clamp(0.0, 1.0),
            ];
            error_heatmap.set(x, y, rgb);
        }
    }

    // Emit clean CGRM-Canvas SDF equation snippet for the top 8 primitives
    let mut snippet = format!(
        "r={:.3};g={:.3};b={:.3};",
        bg[0], bg[1], bg[2]
    );
    for (i, p) in fitted.iter().take(8).enumerate() {
        let m = match p.kind {
            PrimKind::Ellipse => format!("m{i}=ellipse(x,y,{:.3},{:.3},{:.3},{:.3})*{:.2};", p.cx, p.cy, p.rx, p.ry, p.alpha),
            PrimKind::Rect => format!("m{i}=rect(x,y,{:.3},{:.3},{:.3},{:.3})*{:.2};", p.cx, p.cy, p.rx, p.ry, p.alpha),
        };
        snippet.push_str(&m);
        snippet.push_str(&format!(
            "r=mix(r,{:.3},m{i});g=mix(g,{:.3},m{i});b=mix(b,{:.3},m{i});",
            p.rgb[0], p.rgb[1], p.rgb[2]
        ));
    }

    SdfFitOutput {
        recon_image: hi_recon,
        error_heatmap,
        result: SdfFitResult {
            background_hex: rgb_to_hex(bg),
            num_primitives: fitted.len(),
            metrics,
            primitives: fitted,
            cgrm_canvas_snippet: snippet,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sdf_fitter_reconstructs_geometric_circle_accurately() {
        let mut img = ImageF64::new(64, 64, [0.08, 0.11, 0.16]);
        for y in 0..64 {
            for x in 0..64 {
                let nx = ((x as f64 + 0.5) / 64.0) * 2.0 - 1.0;
                let ny = ((y as f64 + 0.5) / 64.0) * 2.0 - 1.0;
                if nx.hypot(ny) < 0.55 {
                    img.set(x, y, [0.95, 0.65, 0.12]);
                }
            }
        }
        let out = fit_sdf_equations(&img, 10, 64);
        assert!(out.result.metrics.psnr_db > 22.0, "Got PSNR {}", out.result.metrics.psnr_db);
        assert!(out.result.metrics.ssim > 0.88, "Got SSIM {}", out.result.metrics.ssim);
    }
}
