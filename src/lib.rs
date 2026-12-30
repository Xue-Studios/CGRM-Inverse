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
use crate::image_io::{extract_palette, measure_symmetry, ImageF64};
use crate::regions::{extract_semantic_regions, SemanticVisionSummary};
use crate::sdf_fit::{fit_sdf_equations, SdfFitResult};
pub use crate::viz::render_inverse_sheet_png;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InverseReport {
    pub title: String,
    pub source_dims: [usize; 2],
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
    let sq_ref = target.resize(256, 256);
    let palette = extract_palette(&sq_ref, 5);
    let (symmetry_h, symmetry_v) = measure_symmetry(&sq_ref);
    let semantic = extract_semantic_regions(&sq_ref);

    let fft_out = analyze_fft2d(&sq_ref, 128, fft_keep_k);
    let sdf_out = fit_sdf_equations(&sq_ref, &semantic, sdf_primitives, 256);
    let total_ms = (t0.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;

    let mut report = InverseReport {
        title: title.into(),
        source_dims: [target.width, target.height],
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
