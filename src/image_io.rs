//! Deterministic float64 RGB image container, PNG decoder, bilinear resampler,
//! exact PSNR / SSIM / RMSE fidelity metrics, symmetry & palette extraction.

use std::io::Cursor;
use std::path::Path;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone)]
pub struct ImageF64 {
    pub width: usize,
    pub height: usize,
    /// Interleaved RGB in `[0.0, 1.0]` (`width * height * 3`)
    pub data: Vec<f64>,
    /// What was put behind a transparent picture. `None` when it was opaque.
    pub backdrop: Option<[f64; 3]>,
}

impl ImageF64 {
    pub fn new(width: usize, height: usize, fill: [f64; 3]) -> Self {
        let mut data = vec![0.0; width * height * 3];
        for i in 0..(width * height) {
            data[i * 3] = fill[0];
            data[i * 3 + 1] = fill[1];
            data[i * 3 + 2] = fill[2];
        }
        Self { width, height, data, backdrop: None }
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

    /// Resample to `(dst_w, dst_h)`. When it shrinks, each pixel is the average of all it
    /// covers, so a thin line fades instead of falling between two samples.
    pub fn resize(&self, dst_w: usize, dst_h: usize) -> Self {
        let cols = spans(self.width, dst_w);
        let rows = spans(self.height, dst_h);
        let mut mid = Self::new(dst_w, self.height, [0.0; 3]);
        for y in 0..self.height {
            for (dx, span) in cols.iter().enumerate() {
                mid.set(dx, y, weighted(span, |x| self.get(x, y)));
            }
        }
        let mut out = Self::new(dst_w, dst_h, [0.0; 3]);
        for (dy, span) in rows.iter().enumerate() {
            for dx in 0..dst_w {
                out.set(dx, dy, weighted(span, |y| mid.get(dx, y)));
            }
        }
        out
    }

    /// The picture inside a square of side `size`, with its proportions kept and `fill`
    /// around it, and the place it takes: `[x, y, width, height]`.
    pub fn in_square(&self, size: usize, fill: [f64; 3]) -> (Self, [usize; 4]) {
        let longest = self.width.max(self.height) as f64;
        let side = |n: usize| ((n as f64 / longest * size as f64).round() as usize).clamp(1, size);
        let (w, h) = (side(self.width), side(self.height));
        let (x0, y0) = ((size - w) / 2, (size - h) / 2);
        let small = self.resize(w, h);
        let mut out = Self::new(size, size, fill);
        for y in 0..h {
            for x in 0..w {
                out.set(x0 + x, y0 + y, small.get(x, y));
            }
        }
        (out, [x0, y0, w, h])
    }

    pub fn crop(&self, [x0, y0, w, h]: [usize; 4]) -> Self {
        let mut out = Self::new(w, h, [0.0; 3]);
        for y in 0..h {
            for x in 0..w {
                out.set(x, y, self.get(x0 + x, y0 + y));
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

/// For each new pixel, the old ones it takes and how much of each (they add up to 1).
fn spans(src: usize, dst: usize) -> Vec<Vec<(usize, f64)>> {
    let ratio = src as f64 / dst as f64;
    (0..dst)
        .map(|i| {
            if ratio <= 1.0 {
                let f = ((i as f64 + 0.5) * ratio - 0.5).clamp(0.0, (src - 1) as f64);
                let a = f.floor() as usize;
                let t = f - a as f64;
                return vec![(a, 1.0 - t), ((a + 1).min(src - 1), t)];
            }
            let (from, to) = (i as f64 * ratio, (i + 1) as f64 * ratio);
            (from.floor() as usize..(to.ceil() as usize).min(src))
                .map(|k| (k, (to.min(k as f64 + 1.0) - from.max(k as f64)).max(0.0) / ratio))
                .collect()
        })
        .collect()
}

fn weighted(span: &[(usize, f64)], px: impl Fn(usize) -> [f64; 3]) -> [f64; 3] {
    let mut s = [0.0; 3];
    for &(k, w) in span {
        let c = px(k);
        for i in 0..3 {
            s[i] += c[i] * w;
        }
    }
    s
}

/// Largest picture accepted, in pixels. A small file can unpack into many gigabytes.
pub const MAX_PIXELS: usize = 40_000_000;

pub fn load_png_f64(path: &Path) -> Result<ImageF64, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("Failed opening '{}': {e}", path.display()))?;
    load_png_bytes(&bytes)
}

/// Decode a PNG that is already in memory.
pub fn load_png_bytes(bytes: &[u8]) -> Result<ImageF64, String> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| format!("PNG decode info error: {e}"))?;
    let (w, h) = (reader.info().width as usize, reader.info().height as usize);
    if w.saturating_mul(h) > MAX_PIXELS {
        return Err(format!("The picture has {w}x{h} pixels and the limit is {} million. Make it smaller first.", MAX_PIXELS / 1_000_000));
    }
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf).map_err(|e| format!("PNG frame error: {e}"))?;
    let raw = &buf[..info.buffer_size()];
    let (channels, gray) = match info.color_type {
        png::ColorType::Rgb => (3, false),
        png::ColorType::Rgba => (4, false),
        png::ColorType::Grayscale => (1, true),
        png::ColorType::GrayscaleAlpha => (2, true),
        other => return Err(format!("Unsupported PNG color type: {other:?}")),
    };
    // The frame of an animated PNG can be smaller than the picture.
    if raw.len() < w * h * channels {
        return Err(format!("The PNG holds fewer pixels than the {w}x{h} it announces. Save it again as a plain PNG."));
    }
    let color = |i: usize| -> [f64; 3] {
        let px = &raw[i * channels..];
        let at = |k: usize| px[if gray { 0 } else { k }] as f64 / 255.0;
        [at(0), at(1), at(2)]
    };
    let has_alpha = channels == 2 || channels == 4;
    let alpha = |i: usize| if has_alpha { raw[i * channels + channels - 1] as f64 / 255.0 } else { 1.0 };

    let mut img = ImageF64::new(w, h, [0.0; 3]);
    // Behind a transparent picture goes the ground, dark or white, that shows it best: a
    // black drawing on a dark ground cannot be seen.
    let (mut seen, mut on_dark, mut on_white) = (0.0, 0.0, 0.0);
    let dark = [11.0 / 255.0, 15.0 / 255.0, 20.0 / 255.0];
    for i in 0..w * h {
        let a = alpha(i);
        if a < 1.0 {
            img.backdrop = Some(dark);
        }
        let c = color(i);
        let light = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        seen += a;
        on_dark += a * (light - 0.057).abs();
        on_white += a * (1.0 - light);
    }
    if img.backdrop.is_some() && seen > 0.0 && on_white > on_dark {
        img.backdrop = Some([1.0; 3]);
    }
    let bg = img.backdrop.unwrap_or([0.0; 3]);
    for i in 0..w * h {
        let (a, c) = (alpha(i), color(i));
        for k in 0..3 {
            img.data[i * 3 + k] = c[k] * a + bg[k] * (1.0 - a);
        }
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
    let blk = 8usize.min(target.width).min(target.height).max(1);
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
    // An even grid of samples: one step along the whole picture fell on a few columns.
    let step = ((n as f64 / 4096.0).sqrt().ceil() as usize).max(1);
    // The mixed colors of a soft edge are not colors of the picture: they are counted with
    // the one they resemble, but none of them can be in the list.
    let flat = |x: usize, y: usize| {
        let c = img.get(x, y);
        [(1, 0), (0, 1)].iter().all(|&(dx, dy)| {
            [(x + dx, y + dy), (x.wrapping_sub(dx), y.wrapping_sub(dy))]
                .iter()
                .filter(|p| p.0 < img.width && p.1 < img.height)
                .all(|&(a, b)| (0..3).map(|k| (img.get(a, b)[k] - c[k]).abs()).sum::<f64>() < 0.06)
        })
    };
    let (mut samples, mut mixed): (Vec<[f64; 3]>, Vec<[f64; 3]>) = Default::default();
    for y in (step / 2..img.height).step_by(step) {
        for x in (step / 2..img.width).step_by(step) {
            if flat(x, y) { samples.push(img.get(x, y)) } else { mixed.push(img.get(x, y)) }
        }
    }
    if samples.len() < 2 * mixed.len() {
        samples.append(&mut mixed);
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

    // A color of a thin line is never flat. It is told from a mix because it is not
    // between two colors of the list.
    let mix_gap = |m: &[f64; 3], list: &[[f64; 3]]| -> f64 {
        let mut gap = f64::INFINITY;
        for a in list {
            for b in list {
                let d: Vec<f64> = (0..3).map(|k| b[k] - a[k]).collect();
                let len2 = d.iter().map(|v| v * v).sum::<f64>();
                let t = if len2 > 1e-9 { ((0..3).map(|k| (m[k] - a[k]) * d[k]).sum::<f64>() / len2).clamp(0.0, 1.0) } else { 0.0 };
                gap = gap.min((0..3).map(|k| (m[k] - a[k] - t * d[k]).powi(2)).sum::<f64>().sqrt());
            }
        }
        gap
    };
    while let Some(slot) = (0..k).find(|&i| counts[i] == 0) {
        let list: Vec<[f64; 3]> = (0..k).filter(|&i| counts[i] > 0).map(|i| centers[i]).collect();
        let Some((gap, i)) = mixed.iter().enumerate().map(|(i, m)| (mix_gap(m, &list), i)).max_by(|a, b| a.0.total_cmp(&b.0)) else { break };
        if gap < 0.2 {
            break;
        }
        centers[slot] = mixed.swap_remove(i);
        counts[slot] = 1;
        samples.push(centers[slot]);
    }
    for m in &mixed {
        let far = |c: &[f64; 3]| (0..3).map(|k| (m[k] - c[k]).powi(2)).sum::<f64>();
        let best = (0..k).filter(|&i| counts[i] > 0).min_by(|a, b| far(&centers[*a]).total_cmp(&far(&centers[*b])));
        if let Some(i) = best {
            counts[i] += 1;
        }
    }
    let tot = (samples.len() + mixed.len()) as f64;
    let mut out: Vec<(String, f64)> = centers
        .iter()
        .zip(counts.iter())
        .filter(|(_, &cnt)| cnt > 0)
        .map(|(c, &cnt)| (rgb_to_hex(*c), ((cnt as f64 / tot) * 1000.0).round() / 10.0))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

/// How much of the drawing falls on itself when the picture is flipped left to right and
/// top to bottom: 1 is a perfect match, 0 none. What equals the background does not count,
/// or any small drawing on a plain ground would look almost symmetric.
pub fn measure_symmetry(img: &ImageF64, bg: [f64; 3]) -> (f64, f64) {
    let (w, h) = (img.width, img.height);
    let apart = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| (a[k] - b[k]).abs()).sum::<f64>();
    let (mut miss_h, mut miss_v, mut ink) = (0.0, 0.0, 0.0);
    for y in 0..h {
        for x in 0..w {
            let a = img.get(x, y);
            miss_h += apart(a, img.get(w - 1 - x, y));
            miss_v += apart(a, img.get(x, h - 1 - y));
            ink += apart(a, bg);
        }
    }
    let score = |miss: f64| if ink > 1e-9 { ((1.0 - miss / (2.0 * ink)).clamp(0.0, 1.0) * 1000.0).round() / 1000.0 } else { 1.0 };
    (score(miss_h), score(miss_v))
}
