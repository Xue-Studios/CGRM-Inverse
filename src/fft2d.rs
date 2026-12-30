//! Exact Pure-Rust 2D Radix-2 FFT Spectral Decomposition & Top-K Wave Reconstruction.
//!
//! Proves mathematically how any image decomposes into 2D trigonometric waves:
//! `I(x, y) = sum_k A_k cos(2*pi*(u_k x + v_k y) + phi_k)`

use std::f64::consts::TAU;

use serde::{Deserialize, Serialize};

use crate::image_io::{compute_metrics, FidelityMetrics, ImageF64};

fn fft_1d(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two());
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * TAU / len as f64;
        let w_re = ang.cos();
        let w_im = ang.sin();
        let mut i = 0;
        while i < n {
            let (mut cur_re, mut cur_im) = (1.0, 0.0);
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * cur_re - im[i + k + half] * cur_im;
                let v_im = re[i + k + half] * cur_im + im[i + k + half] * cur_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let nr = cur_re * w_re - cur_im * w_im;
                let ni = cur_re * w_im + cur_im * w_re;
                cur_re = nr;
                cur_im = ni;
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

fn fft_2d(re: &mut [f64], im: &mut [f64], n: usize, inverse: bool) {
    // Rows
    for y in 0..n {
        let off = y * n;
        fft_1d(&mut re[off..off + n], &mut im[off..off + n], inverse);
    }
    // Columns
    let mut col_re = vec![0.0; n];
    let mut col_im = vec![0.0; n];
    for x in 0..n {
        for y in 0..n {
            col_re[y] = re[y * n + x];
            col_im[y] = im[y * n + x];
        }
        fft_1d(&mut col_re, &mut col_im, inverse);
        for y in 0..n {
            re[y * n + x] = col_re[y];
            im[y * n + x] = col_im[y];
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FourierHarmonic {
    pub u: i32,
    pub v: i32,
    pub amp: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Fft2DSummary {
    pub grid_size: usize,
    pub total_coefficients: usize,
    pub kept_harmonics: usize,
    pub compression_ratio: f64,
    pub energy_retained_pct: f64,
    pub metrics: FidelityMetrics,
    pub top_harmonics: Vec<FourierHarmonic>,
}

pub struct Fft2DOutput {
    pub spectrum_vis: ImageF64,
    pub recon_image: ImageF64,
    pub summary: Fft2DSummary,
}

fn inferno_f64(t: f64) -> [f64; 3] {
    let t = t.clamp(0.0, 1.0);
    let stops: [(f64, [f64; 3]); 6] = [
        (0.00, [0.043, 0.059, 0.086]),
        (0.20, [0.180, 0.082, 0.345]),
        (0.45, [0.545, 0.133, 0.420]),
        (0.68, [0.855, 0.310, 0.220]),
        (0.88, [0.980, 0.660, 0.145]),
        (1.00, [0.992, 0.975, 0.720]),
    ];
    for w in stops.windows(2) {
        if t <= w[1].0 {
            let u = ((t - w[0].0) / (w[1].0 - w[0].0)).clamp(0.0, 1.0);
            return [
                w[0].1[0] + (w[1].1[0] - w[0].1[0]) * u,
                w[0].1[1] + (w[1].1[1] - w[0].1[1]) * u,
                w[0].1[2] + (w[1].1[2] - w[0].1[2]) * u,
            ];
        }
    }
    [0.992, 0.975, 0.720]
}

/// Decompose image via 2D FFT on a `grid`×`grid` (power of 2, e.g. 128) grid,
/// keep only the top-`keep_k` spatial wave harmonics, and reconstruct!
pub fn analyze_fft2d(src: &ImageF64, grid: usize, keep_k: usize) -> Fft2DOutput {
    let n = if grid.is_power_of_two() { grid } else { 128 };
    let sq = src.resize(n, n);
    let total = n * n;
    let k = keep_k.clamp(16, total);

    let mut ch_re = [vec![0.0; total], vec![0.0; total], vec![0.0; total]];
    let mut ch_im = [vec![0.0; total], vec![0.0; total], vec![0.0; total]];
    for i in 0..total {
        ch_re[0][i] = sq.data[i * 3];
        ch_re[1][i] = sq.data[i * 3 + 1];
        ch_re[2][i] = sq.data[i * 3 + 2];
    }
    for c in 0..3 {
        fft_2d(&mut ch_re[c], &mut ch_im[c], n, false);
    }

    // Combined RGB spectral power per (u, v) frequency bin
    let mut power: Vec<(usize, f64)> = Vec::with_capacity(total);
    let mut total_energy = 0.0;
    for i in 0..total {
        let e = (ch_re[0][i].powi(2) + ch_im[0][i].powi(2))
            + (ch_re[1][i].powi(2) + ch_im[1][i].powi(2))
            + (ch_re[2][i].powi(2) + ch_im[2][i].powi(2));
        total_energy += e;
        power.push((i, e));
    }

    // Centered log-magnitude spectrum visualization
    let max_mag = power.iter().map(|&(_, e)| e.sqrt()).fold(1e-9, f64::max);
    let log_denom = (1.0 + max_mag).ln();
    let mut spectrum_vis = ImageF64::new(n, n, [0.0; 3]);
    let half = n / 2;
    for y in 0..n {
        let sy = (y + half) % n;
        for x in 0..n {
            let sx = (x + half) % n;
            let mag = power[y * n + x].1.sqrt();
            let norm = ((1.0 + mag).ln() / log_denom).powf(0.75);
            spectrum_vis.set(sx, sy, inferno_f64(norm));
        }
    }

    // Sort frequency bins by energy descending and keep only top-K harmonics
    power.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut mask = vec![false; total];
    let mut kept_energy = 0.0;
    for &(idx, e) in power.iter().take(k) {
        mask[idx] = true;
        kept_energy += e;
    }

    // Extract top 8 non-DC harmonics for LLM inspection
    let mut top_harmonics = Vec::new();
    for &(idx, e) in power.iter() {
        if idx == 0 {
            continue;
        }
        let ux = (idx % n) as i32;
        let vy = (idx / n) as i32;
        let u = if ux <= half as i32 { ux } else { ux - n as i32 };
        let v = if vy <= half as i32 { vy } else { vy - n as i32 };
        top_harmonics.push(FourierHarmonic {
            u,
            v,
            amp: ((e.sqrt() / total as f64) * 10000.0).round() / 10000.0,
        });
        if top_harmonics.len() >= 8 {
            break;
        }
    }

    // Zero out pruned coefficients and run exact 2D inverse FFT
    for c in 0..3 {
        for i in 0..total {
            if !mask[i] {
                ch_re[c][i] = 0.0;
                ch_im[c][i] = 0.0;
            }
        }
        fft_2d(&mut ch_re[c], &mut ch_im[c], n, true);
    }

    let mut recon_image = ImageF64::new(n, n, [0.0; 3]);
    for i in 0..total {
        recon_image.data[i * 3] = ch_re[0][i].clamp(0.0, 1.0);
        recon_image.data[i * 3 + 1] = ch_re[1][i].clamp(0.0, 1.0);
        recon_image.data[i * 3 + 2] = ch_re[2][i].clamp(0.0, 1.0);
    }

    let metrics = compute_metrics(&sq, &recon_image);
    let energy_retained_pct = if total_energy > 1e-12 {
        ((kept_energy / total_energy) * 10000.0).round() / 100.0
    } else {
        100.0
    };

    Fft2DOutput {
        spectrum_vis,
        recon_image,
        summary: Fft2DSummary {
            grid_size: n,
            total_coefficients: total,
            kept_harmonics: k,
            compression_ratio: ((total as f64 / k as f64) * 10.0).round() / 10.0,
            energy_retained_pct,
            metrics,
            top_harmonics,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fft2d_exact_parseval_reconstruction() {
        let mut img = ImageF64::new(32, 32, [0.0; 3]);
        for y in 0..32 {
            for x in 0..32 {
                let v = 0.5 + 0.4 * (TAU * 3.0 * x as f64 / 32.0).cos() * (TAU * 2.0 * y as f64 / 32.0).cos();
                img.set(x, y, [v, v * 0.6, 1.0 - v * 0.5]);
            }
        }
        // Pure cosine wave image needs only ~16 harmonics for >60 dB exact reconstruction!
        let out = analyze_fft2d(&img, 32, 16);
        assert!(out.summary.energy_retained_pct > 99.9);
        assert!(out.summary.metrics.psnr_db > 60.0);
    }
}
