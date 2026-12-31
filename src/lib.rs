//! CGRM-Inverse: Deterministic pure-Rust float64 inverse-graphics engine
//! (2D FFT spectral decomposition, parametric SDF equation fitting, residual error heatmaps,
//! and compact mathematical vision JSON for text-only LLMs).

pub mod contour;
pub mod fft2d;
pub mod image_io;
pub mod regions;
pub mod sdf_fit;
pub mod viz;

use std::time::Instant;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::fft2d::{analyze_fft2d, Fft2DSummary};
use crate::image_io::{compute_metrics, extract_palette, measure_symmetry, rgb_to_hex, ImageF64};
use crate::regions::{border_background_rgb, extract_regions, SemanticVisionSummary};
use crate::sdf_fit::{fit_in_square, SdfFitResult};
pub use crate::viz::render_inverse_sheet_png;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InverseReport {
    pub title: String,
    pub source_dims: [usize; 2],
    /// How to read every position, radius and angle of the report.
    pub units: String,
    /// What the reader must know before using the numbers. Empty when nothing is wrong.
    pub warnings: Vec<String>,
    pub symmetry_h: f64,
    pub symmetry_v: f64,
    pub palette: Vec<(String, f64)>,
    pub semantic: SemanticVisionSummary,
    pub fft2d: Fft2DSummary,
    pub sdf_fit: SdfFitResult,
    pub total_ms: f64,
    pub report_sha256: String,
}

pub struct InverseAnalysis {
    pub report: InverseReport,
    pub sheet_png: Option<Vec<u8>>,
}

/// Decompose any `ImageF64` into exact 2D Fourier harmonics, parametric SDF equations,
/// K-means palette, symmetry scores, and an optional 5-panel `1600×900` visual sheet.
pub fn analyze_image(
    target: &ImageF64,
    title: &str,
    fft_keep_k: usize,
    sdf_primitives: usize,
    render_sheet: bool,
) -> Result<InverseAnalysis, String> {
    let t0 = Instant::now();
    if target.width == 0 || target.height == 0 {
        return Err("The picture has no pixels.".into());
    }
    if !(16..=16_384).contains(&fft_keep_k) {
        return Err(format!("fft-k is {fft_keep_k}. It must be between 16 and 16384."));
    }
    if !(1..=72).contains(&sdf_primitives) {
        return Err(format!("prims is {sdf_primitives}. It must be between 1 and 72."));
    }
    // The picture keeps its proportions inside a square of its background color.
    // Stretching it to fill the square turned circles into ellipses and moved every angle.
    const SIDE: usize = 256;
    let (first, place) = target.in_square(SIDE, [0.0; 3]);
    let ground = border_background_rgb(&first.crop(place));
    let (sq_ref, place) = target.in_square(SIDE, ground);
    let content = sq_ref.crop(place);
    let share = (place[2] * place[3]) as f64 / (SIDE * SIDE) as f64;
    let unit = SIDE as f64 / place[3] as f64;
    let palette = extract_palette(&content, 5);
    let (symmetry_h, symmetry_v) = measure_symmetry(&content, ground);
    let semantic = extract_regions(&sq_ref, unit, share);

    let mut fft_out = analyze_fft2d(&sq_ref, SIDE / 2, fft_keep_k);
    let mut sdf_out = fit_in_square(&sq_ref, &semantic, sdf_primitives, SIDE, unit);
    // The fidelity counts the picture alone, without the ground around it.
    let half = [place[0] / 2, place[1] / 2, (place[2] / 2).max(1), (place[3] / 2).max(1)];
    fft_out.summary.metrics = compute_metrics(&sq_ref.resize(SIDE / 2, SIDE / 2).crop(half), &fft_out.recon_image.crop(half));
    sdf_out.result.metrics = compute_metrics(&content, &sdf_out.recon_image.crop(place));

    let mut warnings = Vec::new();
    if let Some(b) = target.backdrop {
        warnings.push(format!("The picture is transparent. It was read over {}, the ground that shows it best.", rgb_to_hex(b)));
    }
    if semantic.background_share < 0.6 {
        warnings.push(format!("There is no clear background: its color covers {:.0}% of the border. The regions are less reliable.", semantic.background_share * 100.0));
    }
    if semantic.regions.is_empty() && sdf_out.result.metrics.rmse.max(palette.iter().skip(1).map(|p| p.1).sum::<f64>() / 100.0) > 0.002 {
        warnings.push("No region was found, but the picture is not plain: its details are too thin or too faint for the 128 x 128 grid.".into());
    }
    if semantic.regions_left_out > 0 {
        warnings.push(format!("{} smaller regions are not in the list.", semantic.regions_left_out));
    }
    if let Some([x, y]) = semantic.small_detail_at.filter(|_| !semantic.regions.is_empty()) {
        warnings.push(format!("{} small details were seen but not measured, the largest near ({x:+.2},{y:+.2}).", semantic.small_details));
    }
    let cut: Vec<String> = semantic.regions.iter().filter(|r| r.touches_edge).map(|r| format!("R{}", r.id)).collect();
    if !cut.is_empty() {
        warnings.push(format!("At the edge of the picture, and perhaps going on outside: {}. What is measured is the part in sight.", cut.join(", ")));
    }
    if sdf_out.result.metrics.ssim < 0.8 {
        warnings.push(format!("The equations are a rough copy (SSIM {:.2}): do not describe the picture from them alone.", sdf_out.result.metrics.ssim));
    }
    if sdf_out.result.snippet_primitives < sdf_out.result.primitives.len() {
        warnings.push(format!("The program for CGRM-Canvas draws only the first {} of {} shapes.", sdf_out.result.snippet_primitives, sdf_out.result.primitives.len()));
    }
    let total_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    let mut report = InverseReport {
        title: title.into(),
        source_dims: [target.width, target.height],
        units: "Positions and radii: the center is (0,0) and 1 is half the height; x grows to the right and y down, as in CGRM-Canvas. Angles in degrees, clockwise from the right.".into(),
        warnings,
        symmetry_h,
        symmetry_v,
        palette,
        semantic,
        fft2d: fft_out.summary,
        sdf_fit: sdf_out.result,
        total_ms,
        report_sha256: String::new(),
    };

    let canonical = serde_json::to_string(&report.sdf_fit).unwrap();
    let mut hasher = Sha256::new();
    hasher.update(canonical.as_bytes());
    report.report_sha256 = format!("{:x}", hasher.finalize());

    let sheet_png = if render_sheet {
        Some(render_inverse_sheet_png(
            &sq_ref,
            &fft_out.spectrum_vis,
            &fft_out.recon_image,
            &sdf_out.recon_image,
            &sdf_out.error_heatmap,
            &report,
        )?)
    } else {
        None
    };

    Ok(InverseAnalysis { report, sheet_png })
}

pub fn list_demos() -> &'static [&'static str] {
    &["bauhaus_emblem", "planetary_rings"]
}

/// Built-in crisp synthetic targets so anyone can run `cgrm-inverse demo <name>` with zero external files.
pub fn demo_image(name: &str) -> Result<(String, ImageF64), String> {
    let n = 256usize;
    match name.to_ascii_lowercase().as_str() {
        "bauhaus_emblem" => {
            let mut img = ImageF64::new(n, n, [0.06, 0.09, 0.14]);
            for y in 0..n {
                let ny = ((y as f64 + 0.5) / n as f64) * 2.0 - 1.0;
                for x in 0..n {
                    let nx = ((x as f64 + 0.5) / n as f64) * 2.0 - 1.0;
                    let mut col = [0.06, 0.09, 0.14];
                    // Large cyan circle
                    if (nx + 0.12).hypot(ny + 0.08) < 0.62 {
                        col = [0.14, 0.68, 0.88];
                    }
                    // Warm amber sun orb top-right
                    if (nx - 0.36).hypot(ny + 0.32) < 0.28 {
                        col = [0.96, 0.64, 0.12];
                    }
                    // Crisp dark cutout core
                    if (nx + 0.12).hypot(ny + 0.08) < 0.24 {
                        col = [0.07, 0.10, 0.15];
                    }
                    // Bottom architectural bar
                    if nx.abs() < 0.72 && (ny - 0.56).abs() < 0.11 {
                        col = [0.92, 0.95, 0.98];
                    }
                    img.set(x, y, col);
                }
            }
            Ok(("BAUHAUS GEOMETRIC EMBLEM (INVERSE DECOMPOSITION)".into(), img))
        }
        "planetary_rings" => {
            let mut img = ImageF64::new(n, n, [0.04, 0.05, 0.09]);
            for y in 0..n {
                let ny = ((y as f64 + 0.5) / n as f64) * 2.0 - 1.0;
                for x in 0..n {
                    let nx = ((x as f64 + 0.5) / n as f64) * 2.0 - 1.0;
                    let mut col = [0.04, 0.05, 0.09];
                    // Tilted orbital ring
                    let ang = -0.35_f64;
                    let rx = nx * ang.cos() - ny * ang.sin();
                    let ry = nx * ang.sin() + ny * ang.cos();
                    let ring_d = ((rx / 0.82).hypot(ry / 0.24) - 1.0).abs();
                    if ring_d < 0.16 {
                        col = [0.35, 0.78, 0.95];
                    }
                    // Central planet sphere with radial shading
                    let r = nx.hypot(ny);
                    if r < 0.42 {
                        let shade = (1.0 - (nx + 0.18).hypot(ny + 0.18) * 0.95).clamp(0.25, 1.0);
                        col = [0.95 * shade, 0.56 * shade, 0.18 * shade];
                    }
                    // Small moon top-left
                    if (nx + 0.62).hypot(ny + 0.52) < 0.11 {
                        col = [0.88, 0.92, 0.96];
                    }
                    img.set(x, y, col);
                }
            }
            Ok(("SATURNIAN PLANET & RINGS (INVERSE DECOMPOSITION)".into(), img))
        }
        other => Err(format!("Unknown demo '{other}'. Available: {}", list_demos().join(", "))),
    }
}
