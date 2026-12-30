//! Pure-Rust deterministic `1600×900` Inverse-Graphics Analysis Sheet PNG renderer.
//!
//! 4-Panel Layout:
//! - Top-Left: Original Target Image
//! - Top-Right: 2D FFT Spatial Frequency Spectrum (left half) + Top-K Fourier Wave Reconstruction (right half)
//! - Bottom-Left: Parametric SDF Equation Reconstruction (`N` analytical ellipses & rects)
//! - Bottom-Right: Pixel-by-Pixel Residual Error Heatmap + Dominant K-Means Palette Swatches

use std::io::BufWriter;

use crate::image_io::ImageF64;
use crate::InverseReport;

const W: usize = 1600;
const H: usize = 900;

fn set_px(buf: &mut [u8], x: i32, y: i32, rgb: [u8; 3]) {
    if x < 0 || y < 0 || x >= W as i32 || y >= H as i32 {
        return;
    }
    let idx = (y as usize * W + x as usize) * 3;
    buf[idx] = rgb[0];
    buf[idx + 1] = rgb[1];
    buf[idx + 2] = rgb[2];
}

fn fill_rect(buf: &mut [u8], x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) {
    for y in y0.max(0)..y1.min(H as i32) {
        for x in x0.max(0)..x1.min(W as i32) {
            set_px(buf, x, y, rgb);
        }
    }
}

fn stroke_rect(buf: &mut [u8], x0: i32, y0: i32, x1: i32, y1: i32, rgb: [u8; 3]) {
    for x in x0..=x1 {
        set_px(buf, x, y0, rgb);
        set_px(buf, x, y1, rgb);
    }
    for y in y0..=y1 {
        set_px(buf, x0, y, rgb);
        set_px(buf, x1, y, rgb);
    }
}

fn glyph_5x7(c: char) -> [u8; 7] {
    match c.to_ascii_uppercase() {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01111, 0b10000, 0b10000, 0b10011, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10011, 0b10101, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        '.' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b01100, 0b01100],
        ':' => [0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '/' => [0b00001, 0b00010, 0b00100, 0b00100, 0b01000, 0b10000, 0b00000],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        '|' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '=' => [0b00000, 0b00000, 0b11111, 0b00000, 0b11111, 0b00000, 0b00000],
        '%' => [0b11001, 0b11010, 0b00100, 0b00100, 0b01011, 0b10011, 0b00000],
        '#' => [0b01010, 0b11111, 0b01010, 0b01010, 0b11111, 0b01010, 0b00000],
        '&' => [0b01100, 0b10010, 0b10100, 0b01000, 0b10101, 0b10010, 0b01101],
        '>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        ',' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00100, 0b00100, 0b01000],
        _ => [0; 7],
    }
}

fn draw_text(buf: &mut [u8], x: i32, y: i32, text: &str, scale: i32, rgb: [u8; 3]) {
    let mut cx = x;
    for ch in text.chars() {
        let g = glyph_5x7(ch);
        for (row, &bits) in g.iter().enumerate() {
            for col in 0..5 {
                if (bits & (1 << (4 - col))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            set_px(buf, cx + col * scale + sx, y + row as i32 * scale + sy, rgb);
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

fn blit_fit(canvas: &mut [u8], src: &ImageF64, x0: usize, y0: usize, w: usize, h: usize) {
    let rs = src.resize(w, h);
    for y in 0..h {
        for x in 0..w {
            let c = rs.get(x, y);
            let idx = ((y0 + y) * W + (x0 + x)) * 3;
            canvas[idx] = (c[0].clamp(0.0, 1.0) * 255.0).round() as u8;
            canvas[idx + 1] = (c[1].clamp(0.0, 1.0) * 255.0).round() as u8;
            canvas[idx + 2] = (c[2].clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
}

fn parse_hex_u8(hex: &str) -> [u8; 3] {
    let s = hex.trim_start_matches('#');
    if s.len() != 6 {
        return [128, 128, 128];
    }
    [
        u8::from_str_radix(&s[0..2], 16).unwrap_or(128),
        u8::from_str_radix(&s[2..4], 16).unwrap_or(128),
        u8::from_str_radix(&s[4..6], 16).unwrap_or(128),
    ]
}

pub fn render_inverse_sheet_png(
    target: &ImageF64,
    fft_spec: &ImageF64,
    fft_recon: &ImageF64,
    sdf_recon: &ImageF64,
    err_map: &ImageF64,
    report: &InverseReport,
) -> Result<Vec<u8>, String> {
    let mut img = vec![0u8; W * H * 3];
    fill_rect(&mut img, 0, 0, W as i32, H as i32, [11, 15, 20]);

    // Header
    fill_rect(&mut img, 0, 0, W as i32, 76, [16, 22, 31]);
    fill_rect(&mut img, 0, 75, W as i32, 77, [30, 41, 59]);
    draw_text(&mut img, 24, 14, &report.title, 3, [226, 232, 240]);
    let hdr = format!(
        "CGRM-INVERSE F64 | FFT PSNR {:.1}DB (SSIM {:.3}) | SDF {} PRIMS PSNR {:.1}DB (SSIM {:.3}) | SYM H{:.2}/V{:.2} | {:.0}MS",
        report.fft2d.metrics.psnr_db,
        report.fft2d.metrics.ssim,
        report.sdf_fit.num_primitives,
        report.sdf_fit.metrics.psnr_db,
        report.sdf_fit.metrics.ssim,
        report.symmetry_h,
        report.symmetry_v,
        report.total_ms
    );
    draw_text(&mut img, 24, 48, &hdr, 2, [148, 163, 184]);

    // 4 Cards + Bottom Palette Bar
    let cards: [(usize, usize, usize, usize, &str); 4] = [
        (24, 96, 360, 360, "1. ORIGINAL TARGET"),
        (414, 96, 360, 360, "2. 2D FFT SPECTRUM (LOG)"),
        (804, 96, 360, 360, "3. FOURIER WAVE RECON"),
        (1194, 96, 360, 360, "4. SDF EQUATION RECON"),
    ];

    // Top row: 4 square 360x360 panels side-by-side!
    for (idx, &(x, y, cw, ch, title)) in cards.iter().enumerate() {
        draw_text(&mut img, x as i32, y as i32 - 18, title, 2, [203, 213, 225]);
        let src = match idx {
            0 => target,
            1 => fft_spec,
            2 => fft_recon,
            _ => sdf_recon,
        };
        blit_fit(&mut img, src, x, y + 6, cw, ch);
        stroke_rect(&mut img, x as i32 - 1, y as i32 + 5, (x + cw) as i32, (y + 6 + ch) as i32, [45, 62, 86]);
    }

    // Bottom row: Left = Residual Error Heatmap + Exact Fourier Epicycle Contours Overlay (cyan!)
    let by = 496usize;
    draw_text(&mut img, 24, by as i32 - 18, "5. ERROR HEATMAP + FOURIER CONTOURS", 2, [253, 164, 175]);
    blit_fit(&mut img, err_map, 24, by + 6, 360, 360);
    // Overlay reconstructed 1D Fourier epicycle contours in crisp cyan-emerald!
    for cont in &report.semantic.contours {
        let pts = &cont.reconstructed_pts;
        if pts.len() < 3 {
            continue;
        }
        for i in 0..pts.len() {
            let a = pts[i];
            let b = pts[(i + 1) % pts.len()];
            let x0 = 24.0 + (a.0 + 1.0) * 0.5 * 360.0;
            let y0 = (by + 6) as f64 + (a.1 + 1.0) * 0.5 * 360.0;
            let x1 = 24.0 + (b.0 + 1.0) * 0.5 * 360.0;
            let y1 = (by + 6) as f64 + (b.1 + 1.0) * 0.5 * 360.0;
            let steps = ((x1 - x0).hypot(y1 - y0).ceil() as i32).max(1);
            for s in 0..=steps {
                let t = s as f64 / steps as f64;
                let px = (x0 + (x1 - x0) * t).round() as i32;
                let py = (y0 + (y1 - y0) * t).round() as i32;
                set_px(&mut img, px, py, [56, 224, 248]);
                set_px(&mut img, px + 1, py, [56, 224, 248]);
            }
        }
    }
    stroke_rect(&mut img, 23, by as i32 + 5, 384, (by + 366) as i32, [120, 42, 60]);

    // Right Telemetry & Mathematical Vision Card
    let rx0 = 414i32;
    let ry0 = (by + 6) as i32;
    let rx1 = 1554i32;
    let ry1 = (by + 366) as i32;
    fill_rect(&mut img, rx0, ry0, rx1, ry1, [15, 21, 30]);
    stroke_rect(&mut img, rx0, ry0, rx1, ry1, [38, 52, 72]);

    draw_text(&mut img, rx0 + 22, ry0 + 18, "MATHEMATICAL IMAGE SIGNATURE (VISION-FREE LLM IR)", 2, [56, 189, 248]);
    draw_text(
        &mut img,
        rx0 + 22,
        ry0 + 50,
        &format!(
            "2D FFT: KEPT {}/{} HARMONICS ({:.1}X COMP, {:.1}% ENERGY) | PSNR {:.2}DB | SSIM {:.4}",
            report.fft2d.kept_harmonics,
            report.fft2d.total_coefficients,
            report.fft2d.compression_ratio,
            report.fft2d.energy_retained_pct,
            report.fft2d.metrics.psnr_db,
            report.fft2d.metrics.ssim
        ),
        2,
        [226, 232, 240],
    );
    draw_text(
        &mut img,
        rx0 + 22,
        ry0 + 78,
        &format!(
            "SDF FIT: {} ANALYTICAL PRIMITIVES | BG {} | PSNR {:.2}DB | SSIM {:.4} | RMSE {:.4}",
            report.sdf_fit.num_primitives,
            report.sdf_fit.background_hex,
            report.sdf_fit.metrics.psnr_db,
            report.sdf_fit.metrics.ssim,
            report.sdf_fit.metrics.rmse
        ),
        2,
        [167, 243, 208],
    );

    // Dominant K-Means Palette Swatches
    draw_text(&mut img, rx0 + 22, ry0 + 116, "DOMINANT K-MEANS PALETTE:", 2, [148, 163, 184]);
    let mut sx = rx0 + 22;
    for (hex, pct) in report.palette.iter().take(5) {
        let sw = 210;
        let rgb = parse_hex_u8(hex);
        fill_rect(&mut img, sx, ry0 + 142, sx + 32, ry0 + 174, rgb);
        stroke_rect(&mut img, sx, ry0 + 142, sx + 32, ry0 + 174, [71, 85, 105]);
        draw_text(&mut img, sx + 42, ry0 + 150, &format!("{hex} {pct:.0}%"), 2, [226, 232, 240]);
        sx += sw + 10;
    }

    // Top Extracted Semantic PCA Regions & Relations Preview
    draw_text(&mut img, rx0 + 22, ry0 + 194, "SEMANTIC PCA REGIONS & GEOMETRY (CAPSULE/RING/STROKE):", 2, [251, 191, 36]);
    for (i, r) in report.semantic.regions.iter().take(4).enumerate() {
        let line = format!(
            "R{}: {:11} CTR ({:+.2},{:+.2}) R({:.2},{:.2}) ANG {:5.1} AR {:.1} {}",
            r.id,
            r.shape_class.to_ascii_uppercase(),
            r.cx,
            r.cy,
            r.major_radius,
            r.minor_radius,
            r.angle_deg,
            r.aspect_ratio,
            r.color
        );
        draw_text(&mut img, rx0 + 22, ry0 + 222 + i as i32 * 24, &line, 2, [203, 213, 225]);
    }
    if let Some(occ) = report.semantic.occlusions.first() {
        let cut = if occ.len() > 88 { &occ[..88] } else { occ.as_str() };
        draw_text(&mut img, rx0 + 22, ry0 + 324, &format!("OCC: {cut}"), 2, [110, 231, 183]);
    } else if let Some(rel) = report.semantic.relations.first() {
        let cut = if rel.len() > 88 { &rel[..88] } else { rel.as_str() };
        draw_text(&mut img, rx0 + 22, ry0 + 324, &format!("REL: {cut}"), 2, [110, 231, 183]);
    }

    let mut out = Vec::new();
    {
        let mut encoder = png::Encoder::new(BufWriter::new(&mut out), W as u32, H as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().map_err(|e| format!("PNG header error: {e}"))?;
        writer.write_image_data(&img).map_err(|e| format!("PNG write error: {e}"))?;
    }
    Ok(out)
}
