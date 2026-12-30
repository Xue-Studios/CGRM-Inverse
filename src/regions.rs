//! Deterministic Connected-Region & PCA Geometric Topology Extractor
//! ("Semantic Mathematical Eyes" for text-only LLMs and optical calipers for VLMs).
//!
//! Segments foreground objects distinct from the border background, computes exact
//! 2D Principal Component Analysis (PCA) eigenvalues/eigenvectors to recover exact
//! stroke angles (`deg`), elongation (`aspect_ratio`), circularity, ring holes,
//! and pairwise intersections (e.g. two perpendicular bars crossing at `(0, 0)`).

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::image_io::{rgb_to_hex, ImageF64};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticRegion {
    pub id: usize,
    /// Classified shape: "stroke_bar" | "circle_disc" | "ring" | "ellipse" | "rectangle" | "polygon"
    pub shape_class: String,
    pub color: String,
    /// Center in normalized `[-1, +1]` coordinates
    pub cx: f64,
    pub cy: f64,
    /// Semi-length along major & minor PCA axes (normalized `[-1, +1]`)
    pub major_radius: f64,
    pub minor_radius: f64,
    /// Major-axis orientation in degrees `[0, 180)` (0 = horizontal, 45 = diagonal `\`, 90 = vertical, 135 = diagonal `/`)
    pub angle_deg: f64,
    pub aspect_ratio: f64,
    pub area_pct: f64,
    pub fill_ratio: f64,
    pub has_inner_hole: bool,
    #[serde(skip)]
    pub rgb: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialRelation {
    pub relation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticVisionSummary {
    pub background_hex: String,
    pub region_count: usize,
    pub regions: Vec<SemanticRegion>,
    pub relations: Vec<String>,
    pub contour_fourier_terms: usize,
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

#[inline]
fn rgb_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Extract clean semantic foreground regions, exact PCA stroke angles, ring-hole checks,
/// and human/LLM-readable spatial relations (e.g. perpendicular crossing bars).
pub fn extract_semantic_regions(src: &ImageF64) -> SemanticVisionSummary {
    let n = 128usize;
    let img = src.resize(n, n);
    let bg = border_background_rgb(&img);
    let bg_thresh = 0.16_f64;
    let merge_thresh = 0.22_f64;

    let mut visited = vec![false; n * n];
    let mut raw_regions: Vec<(Vec<(usize, usize)>, [f64; 3])> = Vec::new();

    for sy in 0..n {
        for sx in 0..n {
            let idx = sy * n + sx;
            if visited[idx] {
                continue;
            }
            let c0 = img.get(sx, sy);
            if rgb_dist(c0, bg) < bg_thresh {
                visited[idx] = true;
                continue;
            }
            // Region-growing BFS matching similar foreground color
            let mut q = VecDeque::new();
            let mut pixels = Vec::new();
            let mut sum_rgb = [0.0; 3];
            visited[idx] = true;
            q.push_back((sx, sy));

            while let Some((x, y)) = q.pop_front() {
                let c = img.get(x, y);
                pixels.push((x, y));
                sum_rgb[0] += c[0];
                sum_rgb[1] += c[1];
                sum_rgb[2] += c[2];
                let mean = [
                    sum_rgb[0] / pixels.len() as f64,
                    sum_rgb[1] / pixels.len() as f64,
                    sum_rgb[2] / pixels.len() as f64,
                ];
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
                    let nc = img.get(ux, uy);
                    if rgb_dist(nc, bg) >= bg_thresh && rgb_dist(nc, mean) < merge_thresh {
                        visited[ni] = true;
                        q.push_back((ux, uy));
                    }
                }
            }

            // Keep meaningful regions (>= 0.25% of image area)
            if pixels.len() >= (n * n) / 400 {
                let inv = 1.0 / pixels.len() as f64;
                let mean = [sum_rgb[0] * inv, sum_rgb[1] * inv, sum_rgb[2] * inv];
                raw_regions.push((pixels, mean));
            }
        }
    }

    // Sort largest to smallest
    raw_regions.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    raw_regions.truncate(10);

    let total_px = (n * n) as f64;
    let mut regions = Vec::new();
    let mut contour_terms = 0usize;

    for (rid, (pixels, mean_rgb)) in raw_regions.into_iter().enumerate() {
        let cnt = pixels.len() as f64;
        // Convert to normalized [-1, +1] coordinates
        let pts: Vec<(f64, f64)> = pixels
            .iter()
            .map(|&(x, y)| {
                (
                    ((x as f64 + 0.5) / n as f64) * 2.0 - 1.0,
                    ((y as f64 + 0.5) / n as f64) * 2.0 - 1.0,
                )
            })
            .collect();

        let cx = pts.iter().map(|p| p.0).sum::<f64>() / cnt;
        let cy = pts.iter().map(|p| p.1).sum::<f64>() / cnt;

        // Exact 2x2 Covariance Matrix -> PCA eigenvalues & orientation angle
        let (mut cxx, mut cyy, mut cxy) = (0.0, 0.0, 0.0);
        for &(x, y) in &pts {
            let dx = x - cx;
            let dy = y - cy;
            cxx += dx * dx;
            cyy += dy * dy;
            cxy += dx * dy;
        }
        cxx /= cnt;
        cyy /= cnt;
        cxy /= cnt;

        let trace = cxx + cyy;
        let disc = ((cxx - cyy).powi(2) + 4.0 * cxy * cxy).sqrt();
        let lam1 = (0.5 * (trace + disc)).max(1e-6);
        let lam2 = (0.5 * (trace - disc)).max(1e-6);

        // Principal eigenvector angle in [0, 180) degrees (image coords: +x right, +y down)
        let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
        let angle_deg = theta.to_degrees().rem_euclid(180.0);
        let (st, ct) = theta.sin_cos();

        // Project points onto PCA major/minor axes to get exact tight semi-extents!
        let (mut max_u, mut max_v) = (0.0_f64, 0.0_f64);
        for &(x, y) in &pts {
            let dx = x - cx;
            let dy = y - cy;
            let u = (dx * ct + dy * st).abs();
            let v = (-dx * st + dy * ct).abs();
            max_u = max_u.max(u);
            max_v = max_v.max(v);
        }
        let major_r = max_u.max(0.02);
        let minor_r = max_v.max(0.02);
        let aspect = (lam1 / lam2).sqrt().max(1.0);

        // Check whether centroid itself is hollow (ring / annulus detector)
        let cx_px = (((cx + 1.0) * 0.5 * n as f64).round() as usize).min(n - 1);
        let cy_px = (((cy + 1.0) * 0.5 * n as f64).round() as usize).min(n - 1);
        let center_c = img.get(cx_px, cy_px);
        let has_inner_hole = rgb_dist(center_c, mean_rgb) > 0.25 && major_r > 0.16;

        // Area fill ratio inside oriented bounding box (4 * major_r * minor_r)
        let norm_area = cnt * (4.0 / total_px);
        let obb_area = (4.0 * major_r * minor_r).max(1e-5);
        let fill_ratio = (norm_area / obb_area).clamp(0.0, 1.0);

        let shape_class = if has_inner_hole && aspect < 1.55 {
            "ring"
        } else if aspect >= 2.2 {
            "stroke_bar"
        } else if aspect <= 1.25 && fill_ratio > 0.65 && fill_ratio < 0.87 {
            "circle_disc"
        } else if fill_ratio >= 0.87 {
            "rectangle"
        } else if fill_ratio > 0.62 {
            "ellipse"
        } else {
            "ring"
        };

        // Count boundary pixels for contour Fourier descriptor budget
        contour_terms += ((cnt.sqrt() * 0.6).round() as usize).clamp(4, 24);

        let r3 = |v: f64| (v * 1000.0).round() / 1000.0;
        regions.push(SemanticRegion {
            id: rid + 1,
            shape_class: shape_class.into(),
            color: rgb_to_hex(mean_rgb),
            cx: r3(cx),
            cy: r3(cy),
            major_radius: r3(major_r),
            minor_radius: r3(minor_r),
            angle_deg: (angle_deg * 10.0).round() / 10.0,
            aspect_ratio: (aspect * 100.0).round() / 100.0,
            area_pct: ((cnt / total_px) * 1000.0).round() / 10.0,
            fill_ratio: (fill_ratio * 100.0).round() / 100.0,
            has_inner_hole,
            rgb: mean_rgb,
        });
    }

    // Infer exact geometric relationships between top regions!
    let mut relations = Vec::new();
    for i in 0..regions.len() {
        for j in (i + 1)..regions.len() {
            let a = &regions[i];
            let b = &regions[j];
            let d_center = (a.cx - b.cx).hypot(a.cy - b.cy);
            // Collinear segments forming one split stroke (e.g. a bar split by a center gap!)
            let ang_diff = {
                let d = (a.angle_deg - b.angle_deg).abs();
                d.min(180.0 - d)
            };
            if a.shape_class == "stroke_bar" && b.shape_class == "stroke_bar" {
                if ang_diff < 12.0 && a.color == b.color {
                    let mid_x = (a.cx + b.cx) * 0.5;
                    let mid_y = (a.cy + b.cy) * 0.5;
                    relations.push(format!(
                        "Regions R{} & R{} ({}) are collinear diagonal/linear segments at ~{:.0} deg aligned across ({:+.2},{:+.2})",
                        a.id, b.id, a.color, a.angle_deg, mid_x, mid_y
                    ));
                } else if (ang_diff - 90.0).abs() < 12.0 {
                    relations.push(format!(
                        "Regions R{} ({} at {:.0} deg) & R{} ({} at {:.0} deg) are PERPENDICULAR (~90 deg), forming an X / cross structure",
                        a.id, a.color, a.angle_deg, b.id, b.color, b.angle_deg
                    ));
                }
            }
            if d_center < 0.12 && (a.shape_class == "ring" || b.shape_class == "ring" || a.shape_class == "circle_disc") {
                relations.push(format!(
                    "Regions R{} ({}) & R{} ({}) are CONCENTRIC near ({:+.2},{:+.2})",
                    a.id, a.shape_class, b.id, b.shape_class, a.cx, a.cy
                ));
            }
        }
    }
    relations.truncate(6);

    SemanticVisionSummary {
        background_hex: rgb_to_hex(bg),
        region_count: regions.len(),
        regions,
        relations,
        contour_fourier_terms: contour_terms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pca_detects_perpendicular_diagonal_x_bars() {
        let mut img = ImageF64::new(128, 128, [0.06, 0.07, 0.09]);
        for y in 0..128 {
            let ny = ((y as f64 + 0.5) / 128.0) * 2.0 - 1.0;
            for x in 0..128 {
                let nx = ((x as f64 + 0.5) / 128.0) * 2.0 - 1.0;
                // White bar along y = -x (135 deg)
                if (nx + ny).abs() < 0.12 && nx.hypot(ny) < 0.72 {
                    img.set(x, y, [0.98, 0.98, 0.98]);
                }
                // Amber bar along y = +x (45 deg), split by white bar in center
                if (nx - ny).abs() < 0.12 && nx.hypot(ny) < 0.72 && (nx + ny).abs() >= 0.14 {
                    img.set(x, y, [0.95, 0.62, 0.05]);
                }
            }
        }
        let sem = extract_semantic_regions(&img);
        assert!(sem.region_count >= 3);
        assert!(sem.regions.iter().any(|r| r.shape_class == "stroke_bar" && (r.angle_deg - 135.0).abs() < 8.0));
        assert!(sem.regions.iter().any(|r| r.shape_class == "stroke_bar" && (r.angle_deg - 45.0).abs() < 8.0));
        assert!(sem.relations.iter().any(|s| s.contains("PERPENDICULAR")));
    }
}
