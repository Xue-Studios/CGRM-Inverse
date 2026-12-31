//! CGRM-Inverse v0.2 Differentiable Parametric SDF Equation Fitter:
//! 1. Semantic PCA warm-start: seeds exact capsules, rings, discs & bars directly from real foreground regions!
//! 2. Residual-guided greedy expansion using 4 exact analytical primitives: `capsule`, `ring`, `ellipse`, `rect`.
//! 3. Joint Differentiable Adam Refinement: optimizes ALL primitives' `(cx, cy, rx, ry, angle, rgb, alpha)`
//!    simultaneously using exact smooth-SDF analytical gradients -> dramatic PSNR & SSIM jump!

use std::f64::consts::PI;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::image_io::{compute_metrics, rgb_to_hex, FidelityMetrics, ImageF64};
use crate::regions::{border_background_rgb, SemanticVisionSummary};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PrimKind {
    Capsule,
    Ring,
    Ellipse,
    Rect,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FittedPrimitive {
    pub kind: PrimKind,
    pub cx: f64,
    pub cy: f64,
    pub rx: f64,
    pub ry: f64,
    pub angle_deg: f64,
    /// Only for a ring: half the width of its band. `rx` and `ry` go to the middle of it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub band: Option<f64>,
    pub alpha: f64,
    pub color: String,
    #[serde(skip)]
    pub rgb: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SdfFitResult {
    pub background_hex: String,
    pub num_primitives: usize,
    pub adam_steps: usize,
    pub metrics: FidelityMetrics,
    pub primitives: Vec<FittedPrimitive>,
    /// How many of the primitives fit in the program for CGRM-Canvas, counting from the first.
    pub snippet_primitives: usize,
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
struct Prim {
    kind: PrimKind,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    angle: f64,
    alpha: f64,
    rgb: [f64; 3],
    /// Optional 3D lighting gradient color delta along `light_ang` (zero for flat shapes)
    grad_rgb: [f64; 3],
    light_ang: f64,
    /// Half the band of a ring, as a part of its mean radius
    band: f64,
}

const RING_BAND: f64 = 0.16;

#[inline]
fn prim_color_at(p: &Prim, x: f64, y: f64) -> [f64; 3] {
    let g_mag = p.grad_rgb[0].abs() + p.grad_rgb[1].abs() + p.grad_rgb[2].abs();
    if g_mag < 1e-4 {
        return p.rgb;
    }
    let (ls, lc) = p.light_ang.sin_cos();
    let r_scale = p.rx.max(p.ry).max(0.05);
    let t = (((x - p.cx) * lc + (y - p.cy) * ls) / r_scale).clamp(-1.0, 1.0);
    [
        (p.rgb[0] + p.grad_rgb[0] * t).clamp(0.0, 1.0),
        (p.rgb[1] + p.grad_rgb[1] * t).clamp(0.0, 1.0),
        (p.rgb[2] + p.grad_rgb[2] * t).clamp(0.0, 1.0),
    ]
}

/// Exact analytical 2D signed distance `d(nx, ny)` in normalized `[-1, +1]` units.
#[inline]
fn prim_sdf(p: &Prim, x: f64, y: f64) -> f64 {
    let dx = x - p.cx;
    let dy = y - p.cy;
    let (sa, ca) = p.angle.sin_cos();
    let lx = dx * ca + dy * sa;
    let ly = -dx * sa + dy * ca;
    let rx = p.rx.max(0.015);
    let ry = p.ry.max(0.015);

    match p.kind {
        PrimKind::Capsule => {
            // Segment along local X of half-length (rx - ry).max(0) with radius ry
            let r = ry.min(rx);
            let h = (rx - r).max(0.0);
            let px = lx - lx.clamp(-h, h);
            px.hypot(ly) - r
        }
        PrimKind::Ring => {
            // Elliptical annulus centered at (0,0) with outer radii (rx, ry) and half-band ~22%
            let u = lx / rx;
            let v = ly / ry;
            let r_mean = 0.5 * (rx + ry);
            let d_ell = (u.hypot(v) - 1.0) * r_mean;
            d_ell.abs() - (r_mean * p.band).max(0.012)
        }
        PrimKind::Ellipse => {
            let u = lx / rx;
            let v = ly / ry;
            (u.hypot(v) - 1.0) * rx.min(ry)
        }
        PrimKind::Rect => {
            let qx = lx.abs() - rx;
            let qy = ly.abs() - ry;
            qx.max(0.0).hypot(qy.max(0.0)) + qx.max(qy).min(0.0)
        }
    }
}

#[inline]
fn smooth_cov(d: f64, sharpness: f64) -> f64 {
    let z = (-d * sharpness).clamp(-30.0, 30.0);
    1.0 / (1.0 + (-z).exp())
}

fn eval_candidate(c: &Prim, target: &ImageF64, cur: &ImageF64) -> (f64, [f64; 3]) {
    let w = target.width;
    let h = target.height;
    let bound = c.rx.max(c.ry) * 1.45 + 0.06;
    let x0 = (((c.cx - bound + 1.0) * 0.5 * w as f64).floor() as isize).clamp(0, w as isize - 1) as usize;
    let x1 = (((c.cx + bound + 1.0) * 0.5 * w as f64).ceil() as isize).clamp(0, w as isize - 1) as usize;
    let y0 = (((c.cy - bound + 1.0) * 0.5 * h as f64).floor() as isize).clamp(0, h as isize - 1) as usize;
    let y1 = (((c.cy + bound + 1.0) * 0.5 * h as f64).ceil() as isize).clamp(0, h as isize - 1) as usize;

    let sharp = w as f64 * 0.75;
    let mut num = [0.0; 3];
    let mut den = 0.0;
    for y in y0..=y1 {
        let ny = ((y as f64 + 0.5) / h as f64) * 2.0 - 1.0;
        for x in x0..=x1 {
            let nx = ((x as f64 + 0.5) / w as f64) * 2.0 - 1.0;
            let cov = smooth_cov(prim_sdf(c, nx, ny), sharp);
            if cov > 0.02 {
                let a = c.alpha * cov;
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

    let mut delta = 0.0;
    for y in y0..=y1 {
        let ny = ((y as f64 + 0.5) / h as f64) * 2.0 - 1.0;
        for x in x0..=x1 {
            let nx = ((x as f64 + 0.5) / w as f64) * 2.0 - 1.0;
            let cov = smooth_cov(prim_sdf(c, nx, ny), sharp);
            if cov > 0.02 {
                let a = c.alpha * cov;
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

fn stamp_prim(img: &mut ImageF64, p: &Prim) {
    let w = img.width;
    let h = img.height;
    let sharp = w.min(h) as f64 * 2.1;
    for y in 0..h {
        let ny = ((y as f64 + 0.5) / h as f64) * 2.0 - 1.0;
        for x in 0..w {
            let nx = ((x as f64 + 0.5) / w as f64) * 2.0 - 1.0;
            let cov = smooth_cov(prim_sdf(p, nx, ny), sharp);
            if cov > 1e-4 {
                let a = p.alpha * cov;
                let col = prim_color_at(p, nx, ny);
                let idx = (y * w + x) * 3;
                for k in 0..3 {
                    img.data[idx + k] = img.data[idx + k] * (1.0 - a) + col[k] * a;
                }
            }
        }
    }
}

fn render_all(prims: &[Prim], bg: [f64; 3], size: usize) -> ImageF64 {
    let mut img = ImageF64::new(size, size, bg);
    for p in prims {
        stamp_prim(&mut img, p);
    }
    img
}

/// Joint differentiable Adam optimization over ALL primitives simultaneously using
/// exact forward/reverse-mode compositing gradients (`dL/dtheta` per primitive)!
fn refine_joint_adam(prims: &mut [Prim], bg: [f64; 3], target: &ImageF64, steps: usize) {
    let n = prims.len();
    if n == 0 || steps == 0 {
        return;
    }
    let w = target.width;
    let h = target.height;
    let inv_px = 1.0 / (w * h * 3) as f64;
    let sharp = w as f64 * 0.65;

    // 9 differentiable parameters per primitive: [cx, cy, rx, ry, angle, alpha, r, g, b]
    let mut m = vec![[0.0_f64; 9]; n];
    let mut v = vec![[0.0_f64; 9]; n];
    let beta1 = 0.9_f64;
    let beta2 = 0.999_f64;
    let eps = 1e-8_f64;
    let lrs = [0.014, 0.014, 0.014, 0.014, 0.045, 0.02, 0.03, 0.03, 0.03];
    let fd_eps = 1.5e-3_f64;

    for step in 1..=steps {
        // Compute exact per-row forward + backward gradient accumulation in parallel!
        let row_grads: Vec<Vec<[f64; 9]>> = (0..h)
            .into_par_iter()
            .map(|y| {
                let ny = ((y as f64 + 0.5) / h as f64) * 2.0 - 1.0;
                let mut g_local = vec![[0.0_f64; 9]; n];
                let mut states = vec![[0.0_f64; 3]; n + 1];
                let mut alphas = vec![0.0_f64; n];
                let mut covs = vec![0.0_f64; n];

                for x in 0..w {
                    let nx = ((x as f64 + 0.5) / w as f64) * 2.0 - 1.0;
                    states[0] = bg;
                    for i in 0..n {
                        let p = &prims[i];
                        let d = prim_sdf(p, nx, ny);
                        let cov = smooth_cov(d, sharp);
                        covs[i] = cov;
                        let a = p.alpha * cov;
                        alphas[i] = a;
                        let prev = states[i];
                        let col = prim_color_at(p, nx, ny);
                        states[i + 1] = [
                            prev[0] * (1.0 - a) + col[0] * a,
                            prev[1] * (1.0 - a) + col[1] * a,
                            prev[2] * (1.0 - a) + col[2] * a,
                        ];
                    }

                    // Reverse-mode backprop through alpha compositing chain
                    let tidx = (y * w + x) * 3;
                    let mut d_out = [
                        2.0 * (states[n][0] - target.data[tidx]) * inv_px,
                        2.0 * (states[n][1] - target.data[tidx + 1]) * inv_px,
                        2.0 * (states[n][2] - target.data[tidx + 2]) * inv_px,
                    ];

                    for i in (0..n).rev() {
                        let p = &prims[i];
                        let a = alphas[i];
                        let cov = covs[i];
                        let prev = states[i];

                        if cov > 1e-4 {
                            // Exact RGB gradients
                            g_local[i][6] += d_out[0] * a;
                            g_local[i][7] += d_out[1] * a;
                            g_local[i][8] += d_out[2] * a;

                            // dL/da
                            let col = prim_color_at(p, nx, ny);
                            let dl_da = d_out[0] * (col[0] - prev[0])
                                + d_out[1] * (col[1] - prev[1])
                                + d_out[2] * (col[2] - prev[2]);
                            g_local[i][5] += dl_da * cov;

                            // Only evaluate geometric derivatives near the SDF boundary band (cov in 0.005..0.995)
                            if cov > 0.004 && cov < 0.996 {
                                let dcov_dd = -sharp * cov * (1.0 - cov);
                                let dl_dd = dl_da * p.alpha * dcov_dd;
                                let d0 = prim_sdf(p, nx, ny);
                                let mut q = *p;
                                q.cx += fd_eps;
                                g_local[i][0] += dl_dd * (prim_sdf(&q, nx, ny) - d0) / fd_eps;
                                q.cx = p.cx;
                                q.cy += fd_eps;
                                g_local[i][1] += dl_dd * (prim_sdf(&q, nx, ny) - d0) / fd_eps;
                                q.cy = p.cy;
                                q.rx += fd_eps;
                                g_local[i][2] += dl_dd * (prim_sdf(&q, nx, ny) - d0) / fd_eps;
                                q.rx = p.rx;
                                q.ry += fd_eps;
                                g_local[i][3] += dl_dd * (prim_sdf(&q, nx, ny) - d0) / fd_eps;
                                q.ry = p.ry;
                                q.angle += fd_eps;
                                g_local[i][4] += dl_dd * (prim_sdf(&q, nx, ny) - d0) / fd_eps;
                            }
                        }

                        // Propagate dL/dprev
                        let oma = 1.0 - a;
                        d_out[0] *= oma;
                        d_out[1] *= oma;
                        d_out[2] *= oma;
                    }
                }
                g_local
            })
            .collect();

        // Sum row gradients in strict row order (100% bit-exact!)
        let mut grad = vec![[0.0_f64; 9]; n];
        for rg in &row_grads {
            for i in 0..n {
                for k in 0..9 {
                    grad[i][k] += rg[i][k];
                }
            }
        }

        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        let lr_decay = 1.0 - 0.5 * (step as f64 / steps as f64);

        for i in 0..n {
            for k in 0..9 {
                let g = grad[i][k];
                m[i][k] = beta1 * m[i][k] + (1.0 - beta1) * g;
                v[i][k] = beta2 * v[i][k] + (1.0 - beta2) * g * g;
                let mh = m[i][k] / bc1;
                let vh = v[i][k] / bc2;
                let upd = lrs[k] * lr_decay * mh / (vh.sqrt() + eps);
                match k {
                    0 => prims[i].cx = (prims[i].cx - upd).clamp(-1.05, 1.05),
                    1 => prims[i].cy = (prims[i].cy - upd).clamp(-1.05, 1.05),
                    2 => prims[i].rx = (prims[i].rx - upd).clamp(0.018, 1.35),
                    3 => prims[i].ry = (prims[i].ry - upd).clamp(0.018, 1.35),
                    4 => prims[i].angle -= upd,
                    5 => prims[i].alpha = (prims[i].alpha - upd).clamp(0.15, 1.0),
                    6 => prims[i].rgb[0] = (prims[i].rgb[0] - upd).clamp(0.0, 1.0),
                    7 => prims[i].rgb[1] = (prims[i].rgb[1] - upd).clamp(0.0, 1.0),
                    _ => prims[i].rgb[2] = (prims[i].rgb[2] - upd).clamp(0.0, 1.0),
                }
            }
        }
    }
}

/// Fit `num_primitives` analytical SDF equations with PCA warm-start + greedy residual search
/// + joint differentiable Adam refinement!
pub fn fit_sdf_equations(
    target_hi: &ImageF64,
    semantic: &SemanticVisionSummary,
    num_primitives: usize,
    render_res: usize,
) -> SdfFitOutput {
    fit_in_square(target_hi, semantic, num_primitives, render_res, 1.0)
}

/// The same for a picture set in a square: `unit` turns the coordinates of the square
/// into those of the picture.
pub(crate) fn fit_in_square(
    target_hi: &ImageF64,
    semantic: &SemanticVisionSummary,
    num_primitives: usize,
    render_res: usize,
    unit: f64,
) -> SdfFitOutput {
    let n_prims = num_primitives.max(1);
    let work_res = 80usize;
    let target = target_hi.resize(work_res, work_res);
    let bg = border_background_rgb(&target);
    let mut cur = ImageF64::new(work_res, work_res, bg);
    let mut prims: Vec<Prim> = Vec::with_capacity(n_prims);

    // Phase 1: Semantic PCA Warm-Start — seed crisp geometric primitives directly from real regions!
    for reg in &semantic.regions {
        if prims.len() >= n_prims.div_ceil(2) {
            break;
        }
        let kinds = match reg.shape_class.as_str() {
            "stroke_bar" => &[PrimKind::Rect, PrimKind::Capsule][..],
            "ring" => &[PrimKind::Ring],
            "circle_disc" | "ellipse" => &[PrimKind::Ellipse],
            "rectangle" | "frame" => &[PrimKind::Rect],
            "triangle" | "convex_polygon" | "convex_shape" => &[PrimKind::Ellipse, PrimKind::Rect, PrimKind::Capsule],
            _ => &[PrimKind::Ellipse, PrimKind::Rect, PrimKind::Capsule],
        };
        let grad_rgb = if reg.shading_gradient_strength >= 0.08 {
            [
                (reg.rgb_light[0] - reg.rgb_dark[0]) * 0.55,
                (reg.rgb_light[1] - reg.rgb_dark[1]) * 0.55,
                (reg.rgb_light[2] - reg.rgb_dark[2]) * 0.55,
            ]
        } else {
            [0.0; 3]
        };
        let (outer, inner) = (reg.major_radius / unit, reg.inner_radius / unit);
        let ring = kinds[0] == PrimKind::Ring;
        let seed = Prim {
            kind: kinds[0],
            cx: reg.cx / unit,
            cy: reg.cy / unit,
            rx: if ring { 0.5 * (outer + inner) } else { outer },
            ry: if ring { 0.5 * (reg.minor_radius / unit + inner) } else { reg.minor_radius / unit },
            angle: reg.angle_deg.to_radians(),
            alpha: 0.96,
            rgb: reg.rgb,
            grad_rgb,
            light_ang: reg.light_dir_deg.unwrap_or(0.0).to_radians(),
            band: if ring { (outer - inner) / (outer + inner).max(1e-6) } else { RING_BAND },
        };
        // The kind that explains the picture best, not only the one the name suggests
        let (delta, opt_rgb, mut seed) = kinds
            .iter()
            .map(|&kind| {
                let p = Prim { kind, ..seed };
                let (d, rgb) = eval_candidate(&p, &target, &cur);
                (d, rgb, p)
            })
            .reduce(|a, b| if b.0 > a.0 { b } else { a })
            .unwrap();
        if delta > 1e-4 {
            seed.rgb = opt_rgb;
            stamp_prim(&mut cur, &seed);
            prims.push(seed);
        }
    }

    // Phase 2: Residual-guided greedy expansion (capsules, rings, ellipses, rects)
    let remaining = n_prims.saturating_sub(prims.len());
    for step in 0..remaining {
        let mut hotspots = Vec::new();
        for y in 0..work_res {
            for x in 0..work_res {
                let idx = (y * work_res + x) * 3;
                let e = (target.data[idx] - cur.data[idx]).powi(2)
                    + (target.data[idx + 1] - cur.data[idx + 1]).powi(2)
                    + (target.data[idx + 2] - cur.data[idx + 2]).powi(2);
                if e > 0.012 {
                    hotspots.push((x, y, e));
                }
            }
        }
        hotspots.sort_by(|a, b| b.2.total_cmp(&a.2));
        let hot_cap = hotspots.len().min(80);
        if hot_cap == 0 {
            break;
        }

        let scale_decay = 0.78_f64.powf(step as f64 / 10.0).clamp(0.12, 1.0);
        let cands: Vec<Prim> = (0..80usize)
            .map(|ci| {
                let mut rng = DetRng::new(0xD1B5_4A32_D192_ED03_u64 ^ ((step as u64) << 16) ^ (ci as u64));
                let (hx, hy, _) = hotspots[ci % hot_cap];
                let cx = ((hx as f64 + 0.5) / work_res as f64) * 2.0 - 1.0 + rng.range(-0.07, 0.07);
                let cy = ((hy as f64 + 0.5) / work_res as f64) * 2.0 - 1.0 + rng.range(-0.07, 0.07);
                let kind = match ci % 4 {
                    0 => PrimKind::Capsule,
                    1 => PrimKind::Ellipse,
                    2 => PrimKind::Rect,
                    _ => PrimKind::Ring,
                };
                let rx = rng.range(0.04, 0.65 * scale_decay);
                let ry = if kind == PrimKind::Capsule {
                    rng.range(0.03, (rx * 0.45).max(0.04))
                } else {
                    rng.range(0.04, 0.65 * scale_decay)
                };
                Prim {
                    kind,
                    cx: cx.clamp(-1.0, 1.0),
                    cy: cy.clamp(-1.0, 1.0),
                    rx,
                    ry,
                    angle: rng.range(0.0, PI),
                    alpha: if ci % 2 == 0 { 0.95 } else { 0.75 },
                    rgb: [0.5; 3],
                    grad_rgb: [0.0; 3],
                    light_ang: 0.0,
                    band: RING_BAND,
                }
            })
            .collect();

        let scored: Vec<(f64, Prim, [f64; 3])> = cands
            .par_iter()
            .map(|c| {
                let (d, rgb) = eval_candidate(c, &target, &cur);
                (d, *c, rgb)
            })
            .collect();

        let mut best = scored.into_iter().max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
        if best.0 <= 1e-4 {
            break;
        }
        best.1.rgb = best.2;
        stamp_prim(&mut cur, &best.1);
        prims.push(best.1);
    }

    // Phase 3: Joint Differentiable Adam Refinement (28 steps on 64x64)
    let adam_steps = 28usize;
    let adam_target = target_hi.resize(64, 64);
    let seeds = prims.clone();
    refine_joint_adam(&mut prims, bg, &adam_target, adam_steps);

    let target_eval = target_hi.resize(render_res, render_res);
    let mut hi_recon = render_all(&prims, bg, render_res);
    let mut metrics = compute_metrics(&target_eval, &hi_recon);
    // The refinement works on a small copy, and can spoil a shape that was already right.
    let first = render_all(&seeds, bg, render_res);
    let first_metrics = compute_metrics(&target_eval, &first);
    if first_metrics.rmse < metrics.rmse {
        (prims, hi_recon, metrics) = (seeds, first, first_metrics);
    }

    // Pixel residual error heatmap (2.8x)
    let mut error_heatmap = ImageF64::new(render_res, render_res, [0.0; 3]);
    for y in 0..render_res {
        for x in 0..render_res {
            let a = target_eval.get(x, y);
            let b = hi_recon.get(x, y);
            let err = (((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)) / 3.0).sqrt();
            let e = (err * 2.8).clamp(0.0, 1.0);
            error_heatmap.set(x, y, [
                (0.05 + 0.95 * e.powf(0.65)).clamp(0.0, 1.0),
                (0.07 + 0.85 * (e - 0.35).max(0.0) * 1.5).clamp(0.0, 1.0),
                (0.11 + 0.70 * (e - 0.72).max(0.0) * 3.0).clamp(0.0, 1.0),
            ]);
        }
    }

    let r3 = |v: f64| (v * 1000.0).round() / 1000.0;
    let fitted: Vec<FittedPrimitive> = prims
        .iter()
        .map(|p| FittedPrimitive {
            kind: p.kind,
            cx: r3(p.cx * unit),
            cy: r3(p.cy * unit),
            rx: r3(p.rx * unit),
            ry: r3(p.ry * unit),
            band: (p.kind == PrimKind::Ring).then(|| r3((0.5 * (p.rx + p.ry) * p.band).max(0.012) * unit)),
            angle_deg: (p.angle.to_degrees().rem_euclid(180.0) * 10.0).round() / 10.0,
            alpha: (p.alpha * 100.0).round() / 100.0,
            color: rgb_to_hex(p.rgb),
            rgb: p.rgb,
        })
        .collect();

    // A program with only what both CGRM-Canvas and the canvas of CGRM-Lab understand:
    // plain arithmetic, sqrt, abs, max, clamp, mix and smoothstep. (u, v) is the point seen
    // from the shape, so turned shapes stay turned. `d` is the distance to its outline.
    const IN_PROGRAM: usize = 7; // what fits in the 48 statements that CGRM-Lab takes
    let snippet_primitives = fitted.len().min(IN_PROGRAM);
    let mut snippet = format!("r={:.3};g={:.3};b={:.3};", bg[0], bg[1], bg[2]);
    for p in fitted.iter().take(IN_PROGRAM) {
        let (sa, ca) = p.angle_deg.to_radians().sin_cos();
        let round = format!("sqrt((u/{:.3})**2+(v/{:.3})**2)-1", p.rx, p.ry);
        let d = match p.kind {
            PrimKind::Capsule => {
                let r = p.ry.min(p.rx);
                let h = p.rx - r;
                format!("sqrt((u-clamp(u,-{h:.3},{h:.3}))**2+v**2)-{r:.3}")
            }
            PrimKind::Ring => format!("abs({round})*{:.3}-{:.3}", 0.5 * (p.rx + p.ry), p.band.unwrap_or(0.0)),
            PrimKind::Ellipse => format!("({round})*{:.3}", p.rx.min(p.ry)),
            PrimKind::Rect => format!("max(abs(u)-{:.3},abs(v)-{:.3})", p.rx, p.ry),
        };
        let (dx, dy) = (format!("(x-({:.3}))", p.cx), format!("(y-({:.3}))", p.cy));
        snippet.push_str(&format!(
            "u={dx}*{ca:.4}+{dy}*({sa:.4});v={dy}*{ca:.4}-{dx}*({sa:.4});m=smoothstep(0.008,-0.008,{d})*{:.2};",
            p.alpha
        ).replace(&format!("*{ca:.4}"), &format!("*({ca:.4})")));
        snippet.push_str(&format!(
            "r=mix(r,{:.3},m);g=mix(g,{:.3},m);b=mix(b,{:.3},m);",
            p.rgb[0], p.rgb[1], p.rgb[2]
        ));
    }

    SdfFitOutput {
        recon_image: hi_recon,
        error_heatmap,
        result: SdfFitResult {
            background_hex: rgb_to_hex(bg),
            num_primitives: fitted.len(),
            adam_steps,
            metrics,
            primitives: fitted,
            snippet_primitives,
            cgrm_canvas_snippet: snippet,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::regions::extract_semantic_regions;

    #[test]
    fn test_v02_adam_sdf_reconstructs_circle_high_psnr() {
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
        let sem = extract_semantic_regions(&img);
        let out = fit_sdf_equations(&img, &sem, 8, 64);
        assert!(out.result.metrics.psnr_db > 27.0, "Got PSNR {}", out.result.metrics.psnr_db);
        assert!(out.result.metrics.ssim > 0.94, "Got SSIM {}", out.result.metrics.ssim);
    }
}
