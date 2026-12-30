//! Deterministic float64 RGB image container, PNG decoder, bilinear resampler,
//! exact PSNR / SSIM / RMSE fidelity metrics, symmetry & palette extraction.

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct ImageF64 {
    pub width: usize,
    pub height: usize,
    /// Interleaved RGB in `[0.0, 1.0]` (`width * height * 3`)
    pub data: Vec<f64>,
}

impl ImageF64 {
    pub fn new(width: usize, height: usize, fill: [f64; 3]) -> Self {
        let mut data = vec![0.0; width * height * 3];
        for i in 0..(width * height) {
            data[i * 3] = fill[0];
            data[i * 3 + 1] = fill[1];
            data[i * 3 + 2] = fill[2];
        }
        Self { width, height, data }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize) -> [f64; 3] {
        let i = (y * self.width + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    #[inline]
    pub fn set(&mut self, x: usize, y: usize, rgb: [f64; 3]) {
        let i = (y * self.width + x) * 3;
        self.data[i] = rgb[0];
        self.data[i + 1] = rgb[1];
        self.data[i + 2] = rgb[2];
    }

    pub fn luma_at(&self, x: usize, y: usize) -> f64 {
        let c = self.get(x, y);
        0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    }

    /// Deterministic bilinear resample to `(dst_w, dst_h)`.
    pub fn resize(&self, dst_w: usize, dst_h: usize) -> Self {
        let mut out = Self::new(dst_w, dst_h, [0.0; 3]);
        for dy in 0..dst_h {
            let fy = ((dy as f64 + 0.5) * self.height as f64 / dst_h as f64 - 0.5)
                .clamp(0.0, (self.height - 1) as f64);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(self.height - 1);
            let ty = fy - y0 as f64;
            for dx in 0..dst_w {
                let fx = ((dx as f64 + 0.5) * self.width as f64 / dst_w as f64 - 0.5)
                    .clamp(0.0, (self.width - 1) as f64);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(self.width - 1);
                let tx = fx - x0 as f64;

                let c00 = self.get(x0, y0);
                let c10 = self.get(x1, y0);
                let c01 = self.get(x0, y1);
                let c11 = self.get(x1, y1);
                let mut rgb = [0.0; 3];
                for k in 0..3 {
                    let top = c00[k] * (1.0 - tx) + c10[k] * tx;
                    let bot = c01[k] * (1.0 - tx) + c11[k] * tx;
                    rgb[k] = top * (1.0 - ty) + bot * ty;
                }
                out.set(dx, dy, rgb);
            }
        }
        out
    }

    pub fn mean_rgb(&self) -> [f64; 3] {
        let n = (self.width * self.height).max(1) as f64;
        let mut s = [0.0; 3];
        for i in 0..(self.width * self.height) {
            s[0] += self.data[i * 3];
            s[1] += self.data[i * 3 + 1];
            s[2] += self.data[i * 3 + 2];
        }
        [s[0] / n, s[1] / n, s[2] / n]
    }
}

pub fn load_png_f64(path: &Path) -> Result<ImageF64, String> {
    let file = File::open(path).map_err(|e| format!("Failed opening '{}': {e}", path.display()))?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| format!("PNG decode info error: {e}"))?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).map_err(|e| format!("PNG frame error: {e}"))?;
    let w = info.width as usize;
    let h = info.height as usize;
    let raw = &buf[..info.buffer_size()];
    let mut img = ImageF64::new(w, h, [0.0; 3]);

    match info.color_type {
        png::ColorType::Rgb => {
            for i in 0..(w * h) {
                img.data[i * 3] = raw[i * 3] as f64 / 255.0;
                img.data[i * 3 + 1] = raw[i * 3 + 1] as f64 / 255.0;
                img.data[i * 3 + 2] = raw[i * 3 + 2] as f64 / 255.0;
            }
        }
        png::ColorType::Rgba => {
            // Composite over dark obsidian studio background (#0B0F14)
            let bg = [11.0 / 255.0, 15.0 / 255.0, 20.0 / 255.0];
            for i in 0..(w * h) {
                let a = raw[i * 4 + 3] as f64 / 255.0;
                for k in 0..3 {
                    let fg = raw[i * 4 + k] as f64 / 255.0;
                    img.data[i * 3 + k] = fg * a + bg[k] * (1.0 - a);
                }
            }
        }
        png::ColorType::Grayscale => {
            for i in 0..(w * h) {
                let v = raw[i] as f64 / 255.0;
                img.data[i * 3] = v;
                img.data[i * 3 + 1] = v;
                img.data[i * 3 + 2] = v;
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for i in 0..(w * h) {
                let v = raw[i * 2] as f64 / 255.0;
                let a = raw[i * 2 + 1] as f64 / 255.0;
                let c = v * a;
                img.data[i * 3] = c;
                img.data[i * 3 + 1] = c;
                img.data[i * 3 + 2] = c;
            }
        }
        other => return Err(format!("Unsupported PNG color type: {other:?}")),
    }
    Ok(img)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FidelityMetrics {
    pub rmse: f64,
    pub psnr_db: f64,
    pub ssim: f64,
}

/// Exact RMSE, PSNR (dB), and global+windowed structural similarity (SSIM) between two equal-sized images.
pub fn compute_metrics(target: &ImageF64, recon: &ImageF64) -> FidelityMetrics {
    assert_eq!(target.width, recon.width);
    assert_eq!(target.height, recon.height);
    let n_comp = target.data.len().max(1) as f64;
    let mut mse = 0.0;
    for (a, b) in target.data.iter().zip(recon.data.iter()) {
        let d = a - b;
        mse += d * d;
    }
    mse /= n_comp;
    let rmse = mse.sqrt();
    let psnr_db = if mse > 1e-12 { -10.0 * mse.log10() } else { 99.99 };

    // 8×8 block SSIM on luminance (Wang et al. 2004 constants C1=0.01^2, C2=0.03^2)
    let c1 = 0.0001_f64;
    let c2 = 0.0009_f64;
    let blk = 8usize;
    let mut ssim_sum = 0.0;
    let mut blocks = 0usize;
    let mut y = 0;
    while y + blk <= target.height {
        let mut x = 0;
        while x + blk <= target.width {
            let mut mx = 0.0;
            let mut my = 0.0;
            let cnt = (blk * blk) as f64;
            for dy in 0..blk {
                for dx in 0..blk {
                    mx += target.luma_at(x + dx, y + dy);
                    my += recon.luma_at(x + dx, y + dy);
                }
            }
            mx /= cnt;
            my /= cnt;
            let (mut vx, mut vy, mut cov) = (0.0, 0.0, 0.0);
            for dy in 0..blk {
                for dx in 0..blk {
                    let ax = target.luma_at(x + dx, y + dy) - mx;
                    let ay = recon.luma_at(x + dx, y + dy) - my;
                    vx += ax * ax;
                    vy += ay * ay;
                    cov += ax * ay;
                }
            }
            vx /= cnt;
            vy /= cnt;
            cov /= cnt;
            let s = ((2.0 * mx * my + c1) * (2.0 * cov + c2))
                / ((mx * mx + my * my + c1) * (vx + vy + c2));
            ssim_sum += s;
            blocks += 1;
            x += blk;
        }
        y += blk;
    }
    let ssim = if blocks > 0 { (ssim_sum / blocks as f64).clamp(-1.0, 1.0) } else { 1.0 };
    FidelityMetrics {
        rmse: (rmse * 10000.0).round() / 10000.0,
        psnr_db: (psnr_db * 100.0).round() / 100.0,
        ssim: (ssim * 10000.0).round() / 10000.0,
    }
}

pub fn rgb_to_hex(rgb: [f64; 3]) -> String {
    let r = (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8;
    let g = (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8;
    let b = (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{r:02X}{g:02X}{b:02X}")
}

/// Deterministic K-means palette extraction (5 dominant hex colors + coverage %).
pub fn extract_palette(img: &ImageF64, k: usize) -> Vec<(String, f64)> {
    let k = k.clamp(2, 8);
    let n = img.width * img.height;
    let step = (n / 1024).max(1);
    let mut samples: Vec<[f64; 3]> = Vec::new();
    let mut idx = 0;
    while idx < n {
        samples.push([img.data[idx * 3], img.data[idx * 3 + 1], img.data[idx * 3 + 2]]);
        idx += step;
    }
    if samples.is_empty() {
        return Vec::new();
    }

    // Deterministic farthest-point seeding
    let mut centers = vec![samples[0]];
    while centers.len() < k {
        let mut best_i = 0;
        let mut best_d = -1.0;
        for (i, s) in samples.iter().enumerate() {
            let d = centers
                .iter()
                .map(|c| (s[0] - c[0]).powi(2) + (s[1] - c[1]).powi(2) + (s[2] - c[2]).powi(2))
                .fold(f64::INFINITY, f64::min);
            if d > best_d {
                best_d = d;
                best_i = i;
            }
        }
        centers.push(samples[best_i]);
    }

    let mut counts = vec![0usize; k];
    for _ in 0..12 {
        let mut sums = vec![[0.0; 3]; k];
        counts.fill(0);
        for s in &samples {
            let mut best = 0;
            let mut bd = f64::INFINITY;
            for (ci, c) in centers.iter().enumerate() {
                let d = (s[0] - c[0]).powi(2) + (s[1] - c[1]).powi(2) + (s[2] - c[2]).powi(2);
                if d < bd {
                    bd = d;
                    best = ci;
                }
            }
            counts[best] += 1;
            sums[best][0] += s[0];
            sums[best][1] += s[1];
            sums[best][2] += s[2];
        }
        for ci in 0..k {
            if counts[ci] > 0 {
                let inv = 1.0 / counts[ci] as f64;
                centers[ci] = [sums[ci][0] * inv, sums[ci][1] * inv, sums[ci][2] * inv];
            }
        }
    }

    let tot = samples.len() as f64;
    let mut out: Vec<(String, f64)> = centers
        .iter()
        .zip(counts.iter())
        .filter(|(_, &cnt)| cnt > 0)
        .map(|(c, &cnt)| (rgb_to_hex(*c), ((cnt as f64 / tot) * 1000.0).round() / 10.0))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// Measure horizontal & vertical reflection symmetry (`0.0 .. 1.0`).
pub fn measure_symmetry(img: &ImageF64) -> (f64, f64) {
    let w = img.width;
    let h = img.height;
    let (mut err_h, mut err_v) = (0.0, 0.0);
    let n = (w * h * 3) as f64;
    for y in 0..h {
        for x in 0..w {
            let a = img.get(x, y);
            let bh = img.get(w - 1 - x, y);
            let bv = img.get(x, h - 1 - y);
            for k in 0..3 {
                err_h += (a[k] - bh[k]).abs();
                err_v += (a[k] - bv[k]).abs();
            }
        }
    }
    let sh = ((1.0 - err_h / n).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
    let sv = ((1.0 - err_v / n).clamp(0.0, 1.0) * 1000.0).round() / 1000.0;
    (sh, sv)
}
