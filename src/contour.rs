//! Exact Moore-Neighbor 8-connected Boundary Contour Tracer + 1D Complex Fourier Epicycles
//! (`z(t) = sum_k c_k * exp(i * 2*pi * k * t)`).
//!
//! Represents arbitrary concave shapes, rings, letters, and occluded silhouettes with
//! ~12 exact complex harmonic descriptors and computes exact boundary reconstruction RMSE.

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpicycleTerm {
    pub freq: i32,
    pub amp: f64,
    pub phase_deg: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContourEpicycles {
    pub region_id: usize,
    pub boundary_pixels: usize,
    pub kept_terms: usize,
    pub contour_rmse: f64,
    pub top_epicycles: Vec<EpicycleTerm>,
    /// Closed reconstructed contour polyline in normalized `[-1, +1]` coordinates (64 pts)
    #[serde(skip)]
    pub reconstructed_pts: Vec<(f64, f64)>,
}

/// Trace ordered outer boundary of a binary mask (`w * h`) using Moore-Neighbor tracing.
fn trace_moore_boundary(mask: &[bool], w: usize, h: usize) -> Vec<(f64, f64)> {
    // Find topmost-leftmost foreground pixel
    let mut start = None;
    'find: for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                start = Some((x as isize, y as isize));
                break 'find;
            }
        }
    }
    let Some((sx, sy)) = start else {
        return Vec::new();
    };

    // 8 clockwise Moore neighbors starting from West (-1, 0)
    let dirs: [(isize, isize); 8] = [
        (-1, 0), (-1, -1), (0, -1), (1, -1),
        (1, 0), (1, 1), (0, 1), (-1, 1),
    ];

    let is_fg = |x: isize, y: isize| -> bool {
        x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h && mask[(y as usize) * w + (x as usize)]
    };

    let mut boundary = Vec::new();
    let mut cur = (sx, sy);
    let mut enter_dir = 0usize; // entered from West (which is guaranteed background)
    let max_steps = (w + h) * 8;

    for _ in 0..max_steps {
        boundary.push((
            ((cur.0 as f64 + 0.5) / w as f64) * 2.0 - 1.0,
            ((cur.1 as f64 + 0.5) / h as f64) * 2.0 - 1.0,
        ));
        let mut found = None;
        for step in 1..=8 {
            let d = (enter_dir + step) % 8;
            let nx = cur.0 + dirs[d].0;
            let ny = cur.1 + dirs[d].1;
            if is_fg(nx, ny) {
                found = Some(((nx, ny), (d + 4) % 8));
                break;
            }
        }
        match found {
            Some((next_p, next_enter)) => {
                cur = next_p;
                enter_dir = next_enter;
                if cur == (sx, sy) && boundary.len() > 2 {
                    break;
                }
            }
            None => break,
        }
    }
    boundary
}

/// Resample a closed contour uniformly by arc length to `m` complex samples.
fn resample_closed(pts: &[(f64, f64)], m: usize) -> Vec<(f64, f64)> {
    if pts.len() < 2 {
        return vec![(0.0, 0.0); m];
    }
    let mut cum = Vec::with_capacity(pts.len() + 1);
    cum.push(0.0_f64);
    let mut total = 0.0;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        total += (b.0 - a.0).hypot(b.1 - a.1);
        cum.push(total);
    }
    if total < 1e-9 {
        return vec![pts[0]; m];
    }

    let mut out = Vec::with_capacity(m);
    let mut seg = 0usize;
    for k in 0..m {
        let target_s = (k as f64 / m as f64) * total;
        while seg + 1 < pts.len() && cum[seg + 1] < target_s {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if s1 > s0 + 1e-12 { ((target_s - s0) / (s1 - s0)).clamp(0.0, 1.0) } else { 0.0 };
        let a = pts[seg];
        let b = pts[(seg + 1) % pts.len()];
        out.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t));
    }
    out
}

/// Compute 1D Complex Fourier Epicycles for a region pixel set (`n x n` grid).
pub fn extract_contour_epicycles(
    region_id: usize,
    pixels: &[(usize, usize)],
    n: usize,
    keep_k: usize,
) -> ContourEpicycles {
    let mut mask = vec![false; n * n];
    for &(x, y) in pixels {
        mask[y * n + x] = true;
    }
    let raw = trace_moore_boundary(&mask, n, n);
    let m = 64usize;
    let samples = resample_closed(&raw, m);

    // Exact 64-point complex DFT: C_k = (1/M) * sum_{j=0}^{M-1} z_j * exp(-i * 2*pi * k * j / M)
    let mut coeffs: Vec<(i32, f64, f64, f64)> = Vec::with_capacity(m); // (freq, re, im, amp)
    let inv_m = 1.0 / m as f64;
    let half = (m / 2) as i32;
    for ki in 0..m {
        let freq = if (ki as i32) <= half { ki as i32 } else { ki as i32 - m as i32 };
        let (mut re, mut im) = (0.0, 0.0);
        for (j, &(zx, zy)) in samples.iter().enumerate() {
            let ang = -TAU * (freq as f64) * (j as f64) * inv_m;
            let (s, c) = ang.sin_cos();
            re += zx * c - zy * s;
            im += zx * s + zy * c;
        }
        re *= inv_m;
        im *= inv_m;
        coeffs.push((freq, re, im, re.hypot(im)));
    }

    // Always keep DC (freq == 0) + top-(keep_k - 1) largest amplitude harmonics
    coeffs.sort_by(|a, b| {
        if a.0 == 0 {
            std::cmp::Ordering::Less
        } else if b.0 == 0 {
            std::cmp::Ordering::Greater
        } else {
            b.3.total_cmp(&a.3)
        }
    });
    let kept = keep_k.clamp(4, 24).min(coeffs.len());
    let active = &coeffs[..kept];

    // Reconstruct closed curve from kept epicycles & measure exact boundary RMSE
    let mut recon = Vec::with_capacity(m);
    let mut sq_err = 0.0;
    for (j, &(tx, ty)) in samples.iter().enumerate() {
        let (mut rx, mut ry) = (0.0, 0.0);
        for &(freq, cre, cim, _) in active {
            let ang = TAU * (freq as f64) * (j as f64) * inv_m;
            let (s, c) = ang.sin_cos();
            rx += cre * c - cim * s;
            ry += cre * s + cim * c;
        }
        sq_err += (rx - tx).powi(2) + (ry - ty).powi(2);
        recon.push((rx, ry));
    }
    let rmse = (sq_err / m as f64).sqrt();

    let top_epicycles = active
        .iter()
        .take(8)
        .map(|&(freq, cre, cim, amp)| EpicycleTerm {
            freq,
            amp: (amp * 10000.0).round() / 10000.0,
            phase_deg: (cim.atan2(cre).to_degrees() * 10.0).round() / 10.0,
        })
        .collect();

    ContourEpicycles {
        region_id,
        boundary_pixels: raw.len(),
        kept_terms: kept,
        contour_rmse: (rmse * 10000.0).round() / 10000.0,
        top_epicycles,
        reconstructed_pts: recon,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fourier_epicycles_reconstruct_square_accurately() {
        let n = 64usize;
        let mut pts = Vec::new();
        for y in 16..48 {
            for x in 16..48 {
                pts.push((x, y));
            }
        }
        let ep = extract_contour_epicycles(1, &pts, n, 12);
        assert!(ep.boundary_pixels >= 100);
        assert!(ep.contour_rmse < 0.025, "Expected contour RMSE < 0.025, got {}", ep.contour_rmse);
    }
}
