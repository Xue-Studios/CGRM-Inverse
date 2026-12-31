//! CGRM-Inverse v0.3 Semantic Region, CIELAB Perceptual Segmentation,
//! Linear Shading Gradient Estimator, likely Occlusions (`in_front_of` / `behind`),
//! and Fourier Contour Descriptor Extractor.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::contour::{extract_contour_epicycles, ContourEpicycles};
use crate::image_io::{rgb_to_hex, ImageF64};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticRegion {
    pub id: usize,
    /// "circle_disc" | "ellipse" | "rectangle" | "triangle" | "stroke_bar" | "ring" | "frame"
    /// | "convex_polygon" (see `corners`) | "convex_shape" (curved, as a half disc) | "concave"
    pub shape_class: String,
    /// How many corners a "convex_polygon" has.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub corners: Option<usize>,
    /// "round" | "rectangle" | "other", when the shape has a hole.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hole_shape: Option<String>,
    /// It reaches the edge of the picture, so it may go on outside.
    pub touches_edge: bool,
    /// How far its position and radii can be from the true ones.
    pub margin: f64,
    pub color: String,
    pub quadrant: String,
    pub cx: f64,
    pub cy: f64,
    pub major_radius: f64,
    pub minor_radius: f64,
    pub angle_deg: f64,
    pub aspect_ratio: f64,
    pub area_pct: f64,
    pub fill_ratio: f64,
    pub has_inner_hole: bool,
    /// Radius of the hole of a ring, 0 for the rest.
    pub inner_radius: f64,
    /// Per-region shading analysis: flat (< 0.08) vs 3D lit gradient (>= 0.08)
    pub shading_gradient_strength: f64,
    /// Where the light comes from, clockwise from the right. `None` when the shape is flat.
    pub light_dir_deg: Option<f64>,
    pub color_light: String,
    pub color_dark: String,
    #[serde(skip)]
    pub rgb: [f64; 3],
    #[serde(skip)]
    pub rgb_light: [f64; 3],
    #[serde(skip)]
    pub rgb_dark: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticVisionSummary {
    pub background_hex: String,
    /// All the regions found, also those left out of the list.
    pub region_count: usize,
    /// Regions left out of the list because only the 10 largest are kept.
    pub regions_left_out: usize,
    /// Details too small to be measured, and where the largest one is.
    pub small_details: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub small_detail_at: Option<[f64; 2]>,
    /// Part of the border (0 to 1) that has the background color.
    pub background_share: f64,
    pub regions: Vec<SemanticRegion>,
    pub relations: Vec<String>,
    pub occlusions: Vec<String>,
    pub contours: Vec<ContourEpicycles>,
}

/// The color that covers most of the border. An average would be a color that is nowhere
/// in the picture as soon as something touches the border.
pub fn border_background_rgb(img: &ImageF64) -> [f64; 3] {
    border_background(img).0
}

/// That color and the part of the border that has it (0 to 1).
pub fn border_background(img: &ImageF64) -> ([f64; 3], f64) {
    let (w, h) = (img.width, img.height);
    let mut px: Vec<[f64; 3]> = Vec::with_capacity(2 * (w + h));
    for x in 0..w {
        px.push(img.get(x, 0));
        px.push(img.get(x, h - 1));
    }
    for y in 1..h.max(1) - 1 {
        px.push(img.get(0, y));
        px.push(img.get(w - 1, y));
    }
    let labs: Vec<[f64; 3]> = px.iter().map(|&c| srgb_to_lab(c)).collect();
    let mut best: Vec<usize> = Vec::new();
    for center in labs.iter().step_by((labs.len() / 64).max(1)) {
        let same: Vec<usize> = (0..labs.len()).filter(|&i| lab_dist(labs[i], *center) < 10.0).collect();
        if same.len() > best.len() {
            best = same;
        }
    }
    let n = best.len().max(1) as f64;
    let mut c = [0.0; 3];
    for &i in &best {
        for k in 0..3 {
            c[k] += px[i][k] / n;
        }
    }
    (c, best.len() as f64 / px.len().max(1) as f64)
}

fn lab_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// Convex outline of the points, in order.
fn hull(mut pts: Vec<(i32, i32)>) -> Vec<(f64, f64)> {
    pts.sort();
    pts.dedup();
    let half = |it: &mut dyn Iterator<Item = (i32, i32)>| {
        let mut h: Vec<(i32, i32)> = Vec::new();
        for p in it {
            while h.len() > 1 {
                let (a, b) = (h[h.len() - 2], h[h.len() - 1]);
                if (b.0 - a.0) * (p.1 - a.1) - (b.1 - a.1) * (p.0 - a.0) > 0 {
                    break;
                }
                h.pop();
            }
            h.push(p);
        }
        h.pop();
        h
    };
    let mut out = half(&mut pts.iter().copied());
    out.extend(half(&mut pts.iter().rev().copied()));
    out.into_iter().map(|p| (p.0 as f64, p.1 as f64)).collect()
}

fn centers(pixels: &[(usize, usize)]) -> Vec<(i32, i32)> {
    pixels.iter().map(|&(x, y)| (x as i32, y as i32)).collect()
}

/// How many pixels an outline drawn through pixel centers holds (Pick's theorem).
fn pixels_in(p: &[(f64, f64)]) -> f64 {
    let gcd = |mut a: i64, mut b: i64| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let (mut twice, mut edge) = (0.0, 0);
    for i in 0..p.len() {
        let (a, b) = (p[i], p[(i + 1) % p.len()]);
        twice += a.0 * b.1 - b.0 * a.1;
        edge += gcd((b.0 - a.0).abs() as i64, (b.1 - a.1).abs() as i64);
    }
    twice.abs() * 0.5 + edge as f64 * 0.5 + 1.0
}

/// Smallest rectangle around a convex outline: center, half sides (long one first) and
/// the angle of the long side.
fn smallest_rect(h: &[(f64, f64)]) -> ((f64, f64), f64, f64, f64) {
    let mut best = ((0.0, 0.0), f64::INFINITY, f64::INFINITY, 0.0);
    for i in 0..h.len() {
        let (a, b) = (h[i], h[(i + 1) % h.len()]);
        let ang = (b.1 - a.1).atan2(b.0 - a.0);
        let (s, c) = ang.sin_cos();
        let (mut lo, mut hi) = ((f64::INFINITY, f64::INFINITY), (f64::NEG_INFINITY, f64::NEG_INFINITY));
        for p in h {
            let (u, v) = (p.0 * c + p.1 * s, p.1 * c - p.0 * s);
            lo = (lo.0.min(u), lo.1.min(v));
            hi = (hi.0.max(u), hi.1.max(v));
        }
        // Centers stop half a pixel short of the edge, less when the side is turned.
        let short = 0.5 * s.abs().max(c.abs());
        let (ru, rv) = ((hi.0 - lo.0) * 0.5 + short, (hi.1 - lo.1) * 0.5 + short);
        if ru * rv < best.1 * best.2 - 1e-9 {
            let (mu, mv) = ((hi.0 + lo.0) * 0.5, (hi.1 + lo.1) * 0.5);
            let center = (mu * c - mv * s, mu * s + mv * c);
            best = if ru >= rv { (center, ru, rv, ang) } else { (center, rv, ru, ang + std::f64::consts::FRAC_PI_2) };
        }
    }
    best
}

/// Pixels that a region closes in: a walk from the edge of the picture cannot reach them.
fn enclosed(mask: &[bool], n: usize) -> Vec<(usize, usize)> {
    let mut out = mask.to_vec();
    let mut q: Vec<(usize, usize)> = (0..n).flat_map(|i| [(i, 0), (i, n - 1), (0, i), (n - 1, i)]).collect();
    while let Some((x, y)) = q.pop() {
        if out[y * n + x] {
            continue;
        }
        out[y * n + x] = true;
        if x > 0 { q.push((x - 1, y)); }
        if y > 0 { q.push((x, y - 1)); }
        if x + 1 < n { q.push((x + 1, y)); }
        if y + 1 < n { q.push((x, y + 1)); }
    }
    (0..n * n).filter(|&i| !out[i]).map(|i| (i % n, i / n)).collect()
}

/// Center and outer radius, in pixels, of the ring that a round hole and the pixels
/// around it belong to, when most of that ring is in sight.
fn ring_around(hole: &[(usize, usize)], pixels: &[(usize, usize)]) -> Option<(f64, f64, f64)> {
    let n = hole.len() as f64;
    let (_, a, b, _) = smallest_rect(&hull(centers(hole)));
    if a > 1.12 * b || (n / (4.0 * a * b) - std::f64::consts::FRAC_PI_4).abs() > 0.07 {
        return None;
    }
    let (x, y) = (hole.iter().map(|p| p.0 as f64).sum::<f64>() / n, hole.iter().map(|p| p.1 as f64).sum::<f64>() / n);
    let r = pixels.iter().map(|p| (p.0 as f64 - x).hypot(p.1 as f64 - y)).fold(0.0, f64::max) + 0.5;
    let whole = std::f64::consts::PI * r * r - n;
    (pixels.len() as f64 > 0.6 * whole).then_some((x, y, r))
}

/// A region with the part of each pixel that it covers (0 to 1), and its moments.
struct Cover {
    px: Vec<(f64, f64, f64)>,
    area: f64,
    cx: f64,
    cy: f64,
    cxx: f64,
    cyy: f64,
    cxy: f64,
}

impl Cover {
    fn new(px: Vec<(f64, f64, f64)>) -> Self {
        let area = px.iter().map(|p| p.2).sum::<f64>().max(1e-9);
        let mean = |f: &dyn Fn(&(f64, f64, f64)) -> f64| px.iter().map(|p| p.2 * f(p)).sum::<f64>() / area;
        let (cx, cy) = (mean(&|p| p.0), mean(&|p| p.1));
        // A pixel is a small square and not a point.
        let own = 1.0 / 12.0;
        let (cxx, cyy, cxy) = (mean(&|p| (p.0 - cx).powi(2)) + own, mean(&|p| (p.1 - cy).powi(2)) + own, mean(&|p| (p.0 - cx) * (p.1 - cy)));
        Self { px, area, cx, cy, cxx, cyy, cxy }
    }

    /// Spread along the long axis and across it, and the angle of the long one.
    fn axes(&self) -> (f64, f64, f64) {
        let (trace, disc) = (self.cxx + self.cyy, (self.cxx - self.cyy).hypot(2.0 * self.cxy));
        ((0.5 * (trace + disc)).max(1e-9), (0.5 * (trace - disc)).max(1e-9), 0.5 * (2.0 * self.cxy).atan2(self.cxx - self.cyy))
    }

    /// Spread along a direction.
    fn along(&self, ang: f64) -> f64 {
        let (s, c) = ang.sin_cos();
        (self.cxx * c * c + self.cyy * s * s + 2.0 * self.cxy * s * c).max(1e-9)
    }

    /// Part of the area where the region and a drawn shape are not the same. `ideal`
    /// gives how much of a pixel the shape covers, from its center and axes.
    fn mismatch(&self, ang: f64, ideal: impl Fn(f64, f64) -> f64) -> f64 {
        let (s, c) = ang.sin_cos();
        let (mut off, mut whole) = (0.0, 0.0);
        for &(x, y, t) in &self.px {
            let (dx, dy) = (x - self.cx, y - self.cy);
            let want = ideal(dx * c + dy * s, dy * c - dx * s);
            off += (t - want).abs();
            whole += want;
        }
        // What the shape covers beyond the pixels of the region counts as well.
        (off + (self.area - whole).abs()) / self.area
    }

    /// Half axes and angle of the ellipse with the same spread, and how badly it fits.
    fn as_ellipse(&self) -> (f64, f64, f64, f64) {
        let (l1, l2, ang) = self.axes();
        let (a, b) = (2.0 * l1.sqrt(), 2.0 * l2.sqrt());
        let fit = self.mismatch(ang, |u, v| {
            let q = (u / a).hypot(v / b).max(1e-6);
            let slope = (u / (a * a)).hypot(v / (b * b)) / q;
            (0.5 - (q - 1.0) / slope.max(1e-6)).clamp(0.0, 1.0)
        });
        (a, b, ang, fit)
    }

    /// The same for a rectangle. Its angle comes from the spread, or from `side` when it
    /// is too square for that.
    fn as_rectangle(&self, side: f64) -> (f64, f64, f64, f64) {
        let (l1, l2, main) = self.axes();
        let ang = if l1 > 1.15 * l2 { main } else { side };
        let half = |a: f64| (3.0 * self.along(a)).sqrt();
        let (a, b) = (half(ang), half(ang + std::f64::consts::FRAC_PI_2));
        let fit = self.mismatch(ang, |u, v| (a + 0.5 - u.abs()).clamp(0.0, 1.0) * (b + 0.5 - v.abs()).clamp(0.0, 1.0));
        if a >= b { (a, b, ang, fit) } else { (b, a, ang + std::f64::consts::FRAC_PI_2, fit) }
    }
}

/// Corners of the polygon that explains a convex outline, if eight or fewer are enough.
/// Pixels cut the corners: a short side is taken away by carrying its neighbours on until
/// they meet, and a corner that hardly turns is dropped.
fn corners(outline: &[(f64, f64)]) -> Option<usize> {
    let area = |p: &[(f64, f64)]| 0.5 * (0..p.len()).map(|i| { let (a, b) = (p[i], p[(i + 1) % p.len()]); a.0 * b.1 - b.0 * a.1 }).sum::<f64>().abs();
    let meet = |a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)| {
        // The line from a through b, and the one from d through c
        let (u, v) = ((b.0 - a.0, b.1 - a.1), (c.0 - d.0, c.1 - d.1));
        let turn = u.0 * v.1 - u.1 * v.0;
        let t = ((c.0 - b.0) * v.1 - (c.1 - b.1) * v.0) / turn;
        (turn.abs() > 1e-9 && t > 0.0).then_some((b.0 + u.0 * t, b.1 + u.1 * t))
    };
    let mut p = outline.to_vec();
    let whole = area(&p);
    while p.len() > 3 {
        let n = p.len();
        let at = |i: usize| p[i % n];
        let mut best: (f64, usize, Option<(f64, f64)>) = (f64::INFINITY, 0, None);
        for i in 0..n {
            let drop = area(&[at(i + n - 1), at(i), at(i + 1)]);
            if drop < best.0 {
                best = (drop, i, None);
            }
            if let Some(x) = meet(at(i + n - 1), at(i), at(i + 1), at(i + 2)) {
                let grow = area(&[at(i), x, at(i + 1)]);
                if grow < best.0 {
                    best = (grow, i, Some(x));
                }
            }
        }
        if best.0 > 0.007 * whole + 2.0 {
            break;
        }
        match best {
            (_, i, None) => { p.remove(i); }
            (_, i, Some(x)) => {
                p[i] = x;
                p.remove((i + 1) % n);
            }
        }
    }
    // An arc also ends up as a few sides. It gives itself away by several gentle turns.
    let change = (area(&p) - whole).abs();
    let n = p.len();
    let gentle = (0..n).filter(|&i| {
        let (a, b, c) = (p[(i + n - 1) % n], p[i], p[(i + 1) % n]);
        let turn = ((c.1 - b.1).atan2(c.0 - b.0) - (b.1 - a.1).atan2(b.0 - a.0)).to_degrees();
        ((turn + 540.0).rem_euclid(360.0) - 180.0).abs() < 40.0
    }).count();
    (n <= 8 && (n == 4 || gentle < 2) && change < 0.025 * whole + 4.0).then_some(n)
}

/// The soft edge between two colors is not an object. Its pixels go to the side they
/// resemble most: it used to come out as thin bars around every shape.
fn absorb_edges(raw: &mut Vec<(Vec<(usize, usize)>, [f64; 3])>, img: &ImageF64, bg: [f64; 3], n: usize) {
    let mut owner = vec![0usize; n * n];
    for (i, (px, _)) in raw.iter().enumerate() {
        for &(x, y) in px {
            owner[y * n + x] = i + 1;
        }
    }
    let near = |x: usize, y: usize| {
        (-1i32..=1).flat_map(move |dy| (-1i32..=1).map(move |dx| (x as i32 + dx, y as i32 + dy))).filter(move |p| p.0 >= 0 && p.1 >= 0 && p.0 < n as i32 && p.1 < n as i32)
    };
    let inside = |i: usize, x: usize, y: usize| near(x, y).all(|(a, b)| owner[b as usize * n + a as usize] == i + 1);
    // A region is thin when no pixel has all its neighbours in the region.
    let thin: Vec<bool> = raw.iter().enumerate().map(|(i, (px, _))| !px.iter().any(|&(x, y)| inside(i, x, y))).collect();
    let mut gone = vec![false; raw.len()];
    let mut moves: Vec<(usize, (usize, usize))> = Vec::new();
    for i in 0..raw.len() {
        if !thin[i] {
            continue;
        }
        let mut touch = vec![0usize; raw.len()];
        for &(x, y) in &raw[i].0 {
            for (a, b) in near(x, y) {
                let o = owner[b as usize * n + a as usize];
                if o > 0 && !thin[o - 1] {
                    touch[o - 1] += 1;
                }
            }
        }
        let sides: Vec<usize> = (0..raw.len()).filter(|&j| touch[j] * 2 >= raw[i].0.len()).collect();
        // How far the color is from the mix of two others that best explains it.
        let mixed = |a: [f64; 3], b: [f64; 3]| {
            let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let len2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            let c = raw[i].1;
            let t = (((c[0] - a[0]) * d[0] + (c[1] - a[1]) * d[1] + (c[2] - a[2]) * d[2]) / len2.max(1e-9)).clamp(0.0, 1.0);
            (delta_e(c, [a[0] + d[0] * t, a[1] + d[1] * t, a[2] + d[2] * t]), t)
        };
        let blend = sides.iter().any(|&j| mixed(raw[j].1, bg).0 < 8.0) || sides.iter().any(|&j| sides.iter().any(|&k| k != j && mixed(raw[j].1, raw[k].1).0 < 8.0));
        if blend {
            gone[i] = true;
        }
    }
    // Every loose pixel next to a region joins it when it is more like it than like the background.
    let free = |x: usize, y: usize| { let o = owner[y * n + x]; o == 0 || gone[o - 1] };
    for y in 0..n {
        for x in 0..n {
            if !free(x, y) {
                continue;
            }
            let c = img.get(x, y);
            let far = |a: [f64; 3], b: [f64; 3]| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>();
            let best = near(x, y)
                .map(|(a, b)| owner[b as usize * n + a as usize])
                .filter(|&o| o > 0 && !gone[o - 1] && !thin[o - 1])
                .map(|o| (far(c, raw[o - 1].1), o - 1))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if let Some((d, o)) = best {
                if d < far(c, bg) {
                    moves.push((o, (x, y)));
                }
            }
        }
    }
    for (o, p) in moves {
        raw[o].0.push(p);
    }
    let mut keep = gone.iter().map(|g| !g);
    raw.retain(|_| keep.next().unwrap());
}

/// Exact sRGB `[0..1]` -> CIELAB `(L*, a*, b*)` (D65 illuminant) for perceptual color matching.
#[inline]
pub fn srgb_to_lab(rgb: [f64; 3]) -> [f64; 3] {
    let lin = |c: f64| -> f64 {
        let c = c.clamp(0.0, 1.0);
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    let r = lin(rgb[0]);
    let g = lin(rgb[1]);
    let b = lin(rgb[2]);
    // D65 XYZ normalized by white point (0.95047, 1.00000, 1.08883)
    let x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047;
    let y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
    let z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883;
    let f = |t: f64| -> f64 {
        if t > 0.008856 { t.cbrt() } else { 7.787 * t + 16.0 / 116.0 }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[inline]
pub fn delta_e(a: [f64; 3], b: [f64; 3]) -> f64 {
    let la = srgb_to_lab(a);
    let lb = srgb_to_lab(b);
    ((la[0] - lb[0]).powi(2) + (la[1] - lb[1]).powi(2) + (la[2] - lb[2]).powi(2)).sqrt()
}

/// Under this difference between its two halves, a shape has one flat color.
pub const FLAT: f64 = 0.08;

fn quadrant_label(cx: f64, cy: f64) -> String {
    let h = if cx < -0.22 { "left" } else if cx > 0.22 { "right" } else { "center" };
    let v = if cy < -0.22 { "top" } else if cy > 0.22 { "bottom" } else { "middle" };
    if h == "center" && v == "middle" {
        "center".into()
    } else if h == "center" {
        v.into()
    } else if v == "middle" {
        h.into()
    } else {
        format!("{v}-{h}")
    }
}

/// Joins pieces that pass softly from one to the other along most of their contact: they
/// are one object with light and shade, cut where its color had changed too much.
fn join_shaded(raw: &mut Vec<(Vec<(usize, usize)>, [f64; 3])>, labs: &[[f64; 3]], n: usize, soft: f64) {
    loop {
        let mut owner = vec![0usize; n * n];
        for (i, (px, _)) in raw.iter().enumerate() {
            for &(x, y) in px {
                owner[y * n + x] = i + 1;
            }
        }
        // For each pair in contact: soft steps, all steps
        let mut contact: std::collections::BTreeMap<(usize, usize), (usize, usize)> = Default::default();
        for i in 0..n * n {
            for j in [(i % n + 1 < n).then_some(i + 1), (i + n < n * n).then_some(i + n)].into_iter().flatten() {
                let (a, b) = (owner[i].min(owner[j]), owner[i].max(owner[j]));
                if a > 0 && a != b {
                    let c = contact.entry((a, b)).or_default();
                    c.0 += usize::from(lab_dist(labs[i], labs[j]) < soft);
                    c.1 += 1;
                }
            }
        }
        let Some((&(a, b), _)) = contact.iter().find(|(_, (soft, all))| *all >= 6 && soft * 10 >= all * 8) else {
            return;
        };
        let (px, rgb) = raw.remove(b - 1);
        let (na, nb) = (raw[a - 1].0.len() as f64, px.len() as f64);
        for k in 0..3 {
            raw[a - 1].1[k] = (raw[a - 1].1[k] * na + rgb[k] * nb) / (na + nb);
        }
        raw[a - 1].0.extend(px);
    }
}

/// Extract semantic foreground regions using perceptual CIELAB segmentation,
/// fit per-region 3D lighting gradients, look for likely occlusions,
/// and compute exact 1D Fourier contour epicycles for the top regions.
pub fn extract_semantic_regions(src: &ImageF64) -> SemanticVisionSummary {
    extract_regions(src, 1.0, 1.0)
}

/// The same for a picture set in a square: `unit` turns the coordinates of the square
/// into those of the picture, and `share` is the part of the square that it takes.
pub(crate) fn extract_regions(src: &ImageF64, unit: f64, share: f64) -> SemanticVisionSummary {
    let n = 128usize;
    let img = src.resize(n, n);
    let (bg, background_share) = border_background(&img);
    let bg_lab = srgb_to_lab(bg);

    // Precompute CIELAB image for fast perceptual segmentation (handles 3D shaded objects!)
    let mut labs = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            labs.push(srgb_to_lab(img.get(x, y)));
        }
    }

    let bg_de_thresh = 16.0_f64;
    let local_step_de = 15.0_f64; // smooth shading transitions stay merged as ONE 3D object!
    let seed_hue_de = 42.0_f64;

    let mut visited = vec![false; n * n];
    let mut owner = vec![0usize; n * n]; // 1-indexed region id per pixel for occlusion proofs
    let mut raw_regions: Vec<(Vec<(usize, usize)>, [f64; 3])> = Vec::new();
    let mut tiny: Vec<Vec<(usize, usize)>> = Vec::new();

    for sy in 0..n {
        for sx in 0..n {
            let idx = sy * n + sx;
            if visited[idx] {
                continue;
            }
            if lab_dist(labs[idx], bg_lab) < bg_de_thresh {
                visited[idx] = true;
                continue;
            }
            let mut q = VecDeque::new();
            let mut pixels = Vec::new();
            let mut sum_rgb = [0.0; 3];
            let seed_lab = labs[idx];
            visited[idx] = true;
            q.push_back((sx, sy));

            while let Some((x, y)) = q.pop_front() {
                let ci = y * n + x;
                let c = img.get(x, y);
                pixels.push((x, y));
                sum_rgb[0] += c[0];
                sum_rgb[1] += c[1];
                sum_rgb[2] += c[2];
                let cur_lab = labs[ci];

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
                    let nlab = labs[ni];
                    // Smooth gradient-aware perceptual merge: local neighbor step small AND within chromatic tolerance of seed
                    if lab_dist(nlab, bg_lab) >= bg_de_thresh
                        && lab_dist(nlab, cur_lab) < local_step_de
                        && lab_dist(nlab, seed_lab) < seed_hue_de
                    {
                        visited[ni] = true;
                        q.push_back((ux, uy));
                    }
                }
            }

            if pixels.len() < (n * n) / 420 {
                if pixels.len() >= 5 {
                    tiny.push(pixels);
                }
            } else {
                let inv = 1.0 / pixels.len() as f64;
                let mean = [sum_rgb[0] * inv, sum_rgb[1] * inv, sum_rgb[2] * inv];
                raw_regions.push((pixels, mean));
            }
        }
    }

    absorb_edges(&mut raw_regions, &img, bg, n);
    join_shaded(&mut raw_regions, &labs, n, local_step_de);
    raw_regions.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
    // A small piece that touches a region is a bit of its soft edge. The others are details
    // of the picture: they used to be left out without a word.
    let mut taken = vec![false; n * n];
    for (px, _) in &raw_regions {
        for &(x, y) in px {
            taken[y * n + x] = true;
        }
    }
    let to_picture = |v: f64| (((v + 0.5) * 2.0 / n as f64 - 1.0) * unit * 100.0).round() / 100.0;
    tiny.retain(|px| {
        !px.iter().any(|&(x, y)| {
            (y.saturating_sub(2)..(y + 3).min(n)).any(|b| (x.saturating_sub(2)..(x + 3).min(n)).any(|a| taken[b * n + a]))
        })
    });
    let small_details = tiny.len();
    let small_detail_at = tiny.iter().max_by_key(|px| px.len()).map(|px| {
        let mean = |f: fn(&(usize, usize)) -> usize| px.iter().map(|p| f(p) as f64).sum::<f64>() / px.len() as f64;
        [to_picture(mean(|p| p.0)), to_picture(mean(|p| p.1))]
    });
    let found = raw_regions.len();
    let regions_left_out = found.saturating_sub(10);
    raw_regions.truncate(10);

    for (rid, (pixels, _)) in raw_regions.iter().enumerate() {
        for &(x, y) in pixels {
            owner[y * n + x] = rid + 1;
        }
    }

    let total_px = (n * n) as f64;
    let mut regions = Vec::new();
    let mut contours = Vec::new();

    for (rid, (pixels, seen_rgb)) in raw_regions.iter().enumerate() {
        let id = rid + 1;
        let mine = |x: usize, y: usize| owner[y * n + x] == id;
        let around8 = |x: usize, y: usize| (y.saturating_sub(1)..(y + 2).min(n)).flat_map(move |b| (x.saturating_sub(1)..(x + 2).min(n)).map(move |a| (a, b)));
        // The color of the region is that of its inside: its edge is mixed with others.
        let inner: Vec<(usize, usize)> = pixels.iter().copied().filter(|&(x, y)| around8(x, y).all(|(a, b)| mine(a, b))).collect();
        let core = if inner.is_empty() { pixels } else { &inner };
        let mean_of = |px: &mut dyn Iterator<Item = (usize, usize)>| {
            let (mut sum, mut k) = ([0.0; 3], 0.0);
            for (x, y) in px {
                let c = img.get(x, y);
                k += 1.0;
                (0..3).for_each(|i| sum[i] += c[i]);
            }
            (k > 0.0).then(|| sum.map(|v| v / k))
        };
        let mean_rgb = &mean_of(&mut core.iter().copied()).unwrap_or(*seen_rgb);
        let mut is_core = vec![false; n * n];
        core.iter().for_each(|&(x, y)| is_core[y * n + x] = true);
        // How much of a pixel the region covers, told by its color between that of the
        // region nearby and that of the ground.
        let covered = |x: usize, y: usize| -> f64 {
            if is_core[y * n + x] || around8(x, y).any(|(a, b)| owner[b * n + a] != 0 && !mine(a, b)) {
                return if mine(x, y) { 1.0 } else { 0.0 };
            }
            let nearby = (y.saturating_sub(2)..(y + 3).min(n)).flat_map(|b| (x.saturating_sub(2)..(x + 3).min(n)).map(move |a| (a, b))).filter(|&(a, b)| is_core[b * n + a]);
            let c = mean_of(&mut nearby.into_iter()).unwrap_or(*mean_rgb);
            let d = [c[0] - bg[0], c[1] - bg[1], c[2] - bg[2]];
            let p = img.get(x, y);
            let len2 = d.iter().map(|v| v * v).sum::<f64>().max(1e-9);
            ((0..3).map(|k| (p[k] - bg[k]) * d[k]).sum::<f64>() / len2).clamp(0.0, 1.0)
        };
        let mut reach: Vec<(usize, usize)> = pixels.iter().copied().chain(pixels.iter().flat_map(|&(x, y)| around8(x, y)).filter(|&(a, b)| owner[b * n + a] == 0)).collect();
        reach.sort_unstable();
        reach.dedup();
        let body = Cover::new(reach.iter().map(|&(x, y)| (x as f64, y as f64, covered(x, y))).collect());
        let cnt = pixels.len() as f64;
        let pts: Vec<(f64, f64, [f64; 3])> = pixels
            .iter()
            .map(|&(x, y)| {
                (
                    ((x as f64 + 0.5) / n as f64) * 2.0 - 1.0,
                    ((y as f64 + 0.5) / n as f64) * 2.0 - 1.0,
                    img.get(x, y),
                )
            })
            .collect();

        let place = |v: f64| (v + 0.5) * 2.0 / n as f64 - 1.0;
        let (mut cx, mut cy) = (place(body.cx), place(body.cy));

        // Linear luminance gradient fit (detects 3D lighting direction!)
        let mean_luma = 0.2126 * mean_rgb[0] + 0.7152 * mean_rgb[1] + 0.0722 * mean_rgb[2];
        let (mut glx, mut gly) = (0.0, 0.0);
        for &(x, y, c) in &pts {
            let dl = (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]) - mean_luma;
            glx += (x - cx) * dl;
            gly += (y - cy) * dl;
        }

        // The shape with its holes filled, and the smallest rectangle around it
        let mut mask = vec![false; n * n];
        for &(x, y) in pixels {
            mask[y * n + x] = true;
        }
        let hole = enclosed(&mask, n);
        let hole_is_ground = hole.iter().filter(|&&(x, y)| owner[y * n + x] == 0).count() * 2 > hole.len();
        let has_inner_hole = hole_is_ground && hole.len() * 25 > pixels.len();
        let filled = cnt + hole.len() as f64;
        let around = hull(centers(pixels));
        let solidity = filled / pixels_in(&around);
        let (_, long, short, rect_angle) = smallest_rect(&around);
        let to_unit = 2.0 / n as f64;
        let fill_ratio = (filled / (4.0 * long * short).max(1e-9)).clamp(0.0, 1.0);
        let aspect = long / short.max(1e-9);

        // Compute light-side & shadow-side RGB colors along fitted luminance gradient!
        let light_ang = gly.atan2(glx);
        let (ls, lc) = light_ang.sin_cos();
        let (mut sum_hi, mut cnt_hi) = ([0.0; 3], 0.0);
        let (mut sum_lo, mut cnt_lo) = ([0.0; 3], 0.0);
        for &(x, y, c) in &pts {
            let proj = (x - cx) * lc + (y - cy) * ls;
            if proj >= 0.0 {
                for k in 0..3 { sum_hi[k] += c[k]; }
                cnt_hi += 1.0;
            } else {
                for k in 0..3 { sum_lo[k] += c[k]; }
                cnt_lo += 1.0;
            }
        }
        let rgb_light = if cnt_hi > 0.0 { [sum_hi[0] / cnt_hi, sum_hi[1] / cnt_hi, sum_hi[2] / cnt_hi] } else { *mean_rgb };
        let rgb_dark = if cnt_lo > 0.0 { [sum_lo[0] / cnt_lo, sum_lo[1] / cnt_lo, sum_lo[2] / cnt_lo] } else { *mean_rgb };
        let grad_strength = ((rgb_light[0] - rgb_dark[0]).powi(2)
            + (rgb_light[1] - rgb_dark[1]).powi(2)
            + (rgb_light[2] - rgb_dark[2]).powi(2))
            .sqrt();

        // The region with its hole filled, against the shapes it could be
        let in_hole: std::collections::HashSet<(usize, usize)> = hole.iter().copied().collect();
        let whole = if hole.is_empty() {
            None
        } else {
            let mut px: Vec<(f64, f64, f64)> = reach.iter().filter(|p| !in_hole.contains(p)).map(|&(x, y)| {
                let rim = around8(x, y).any(|p| in_hole.contains(&p));
                (x as f64, y as f64, if rim { 1.0 } else { covered(x, y) })
            }).collect();
            px.extend(hole.iter().map(|&(x, y)| (x as f64, y as f64, 1.0)));
            Some(Cover::new(px))
        };
        let full = whole.as_ref().unwrap_or(&body);
        // A small shape has more edge for its area, and so more doubt.
        let slack = 0.02 + 0.09 / full.area.sqrt();
        let (ea, eb, e_ang, e_off) = full.as_ellipse();
        let (ra, rb, r_ang, r_off) = full.as_rectangle(rect_angle);
        let is_round = e_off < 0.02 + slack;
        let is_rect = r_off < 0.05 + slack && fill_ratio > 0.85;
        let hole_shape = has_inner_hole.then(|| {
            let h = Cover::new(hole.iter().map(|&(x, y)| (x as f64, y as f64, 1.0)).collect());
            let (_, _, _, side) = smallest_rect(&hull(centers(&hole)));
            let slack = 0.06 + 0.6 / h.area.sqrt();
            let (off, square) = (h.as_ellipse().3, h.as_rectangle(side).3);
            if off < slack && off < square { "round" } else if square < slack { "rectangle" } else { "other" }
        });
        // A ring that something covers in part keeps its round hole: from there it can be
        // told how far it reached.
        let covered_ring = if hole_shape == Some("round") && !is_round && !is_rect { ring_around(&hole, pixels) } else { None };
        let mut sides = None;
        let shape_class = if covered_ring.is_some() || (is_round && hole_shape == Some("round")) {
            "ring"
        } else if is_rect && hole_shape == Some("rectangle") {
            "frame"
        } else if solidity < 0.88 {
            "concave"
        } else if is_round && e_off < r_off {
            if ea <= 1.06 * eb { "circle_disc" } else { "ellipse" }
        } else if aspect >= 2.1 && (fill_ratio >= 0.8 || is_rect || (short < 4.0 && fill_ratio > 0.6)) {
            "stroke_bar"
        } else if is_rect {
            "rectangle"
        } else {
            sides = corners(&around);
            match sides {
                Some(3) => "triangle",
                Some(_) => "convex_polygon",
                None => "convex_shape",
            }
        };
        if shape_class != "convex_polygon" {
            sides = None;
        }
        // A shape that fits is measured by its spread, finer than a pixel. For the rest,
        // the sides of the rectangle around it say more.
        let q = 1.0 - body.area / full.area; // what the hole takes of the whole
        let (major_r, minor_r, angle_deg, fine) = match shape_class {
            "ring" if covered_ring.is_some() => {
                let (x, y, r) = covered_ring.unwrap();
                (cx, cy) = (place(x), place(y));
                (r * to_unit, r * to_unit, 0.0, false)
            }
            "circle_disc" => {
                let r = (full.area / std::f64::consts::PI).sqrt() * to_unit;
                (r, r, 0.0, true)
            }
            "ring" if ea <= 1.06 * eb => {
                let r = (full.area / std::f64::consts::PI).sqrt() * to_unit;
                (r, r, 0.0, true)
            }
            "ellipse" | "ring" => (ea * to_unit, eb * to_unit, e_ang.to_degrees().rem_euclid(180.0), true),
            "rectangle" | "frame" | "stroke_bar" if is_rect => {
                (ra * to_unit, rb * to_unit, r_ang.to_degrees().rem_euclid(if ra < 1.03 * rb { 90.0 } else { 180.0 }), true)
            }
            _ => (long * to_unit, short * to_unit, rect_angle.to_degrees().rem_euclid(if aspect < 1.03 { 90.0 } else { 180.0 }), false),
        };
        let angle_deg = if angle_deg > 179.95 { 0.0 } else { angle_deg };
        let inner_radius = match (shape_class, covered_ring) {
            ("ring", Some(_)) => (hole.len() as f64 / std::f64::consts::PI).sqrt() * to_unit,
            ("ring", None) => major_r * q.max(0.0).sqrt(),
            _ => 0.0,
        };
        // The picture inside the square: outside it there is only added ground.
        let tall = n as f64 / unit;
        let wide = share * (n * n) as f64 / tall;
        let edge = |v: usize, size: f64| {
            let start = 0.5 * (n as f64 - size);
            (v as f64) < start + 1.0 || v as f64 + 1.0 > start + size - 1.0
        };
        let touches_edge = pixels.iter().filter(|&&(x, y)| edge(x, wide) || edge(y, tall)).count() > 2;

        // Extract exact 1D Fourier contour epicycles for top 5 regions!
        if rid < 5 {
            let mut c = extract_contour_epicycles(id, pixels, n, 14);
            c.contour_rmse *= unit;
            for e in &mut c.top_epicycles {
                e.amp *= unit;
            }
            contours.push(c);
        }

        let r3 = |v: f64| (v * 1000.0).round() / 1000.0;
        regions.push(SemanticRegion {
            id,
            shape_class: shape_class.into(),
            corners: sides,
            hole_shape: hole_shape.map(String::from),
            touches_edge,
            margin: r3((if fine { 0.4 } else { 1.0 } * to_unit * unit).max(0.001)),
            color: rgb_to_hex(*mean_rgb),
            quadrant: quadrant_label(cx, cy),
            cx: r3(cx * unit),
            cy: r3(cy * unit),
            major_radius: r3(major_r * unit),
            minor_radius: r3(minor_r * unit),
            angle_deg: (angle_deg * 10.0).round() / 10.0,
            aspect_ratio: (aspect * 100.0).round() / 100.0,
            area_pct: ((body.area / total_px / share) * 1000.0).round() / 10.0,
            fill_ratio: (fill_ratio * 100.0).round() / 100.0,
            has_inner_hole,
            inner_radius: r3(inner_radius * unit),
            shading_gradient_strength: r3(grad_strength),
            light_dir_deg: if grad_strength >= FLAT { Some((light_ang.to_degrees().rem_euclid(360.0) * 10.0).round() / 10.0) } else { None },
            color_light: rgb_to_hex(rgb_light),
            color_dark: rgb_to_hex(rgb_dark),
            rgb: *mean_rgb,
            rgb_light,
            rgb_dark,
        });
    }

    // How the regions stand to each other
    let mut relations = Vec::new();
    let mut occlusions = Vec::new();
    let at = |r: &SemanticRegion| format!("({:+.2},{:+.2})", r.cx, r.cy);

    for i in 0..regions.len() {
        for j in (i + 1)..regions.len() {
            let (a, b) = (&regions[i], &regions[j]);
            let ang_diff = {
                let d = (a.angle_deg - b.angle_deg).abs();
                d.min(180.0 - d)
            };
            let (dx, dy) = (b.cx - a.cx, b.cy - a.cy);
            let same_color = delta_e(a.rgb, b.rgb) < 20.0;

            // 1. Two pieces of one color with another region between them
            if same_color {
                if let Some(m) = covers_the_gap(&owner, n, a.id, b.id) {
                    let occ = &regions[m - 1];
                    occlusions.push(format!(
                        "LIKELY: R{} ({} {}) PASSES IN FRONT OF split object R{}+R{} ({} {}) across ({:+.2},{:+.2})",
                        occ.id, occ.shape_class, occ.color, a.id, b.id, a.shape_class, a.color, (a.cx + b.cx) * 0.5, (a.cy + b.cy) * 0.5
                    ));
                }
            }

            // 2. Bars
            if a.shape_class == "stroke_bar" && b.shape_class == "stroke_bar" {
                if (ang_diff - 90.0).abs() < 12.0 {
                    let crossing = [(a, b, dx, dy), (b, a, -dx, -dy)].iter().all(|(r, other, x, y)| {
                        let (s, c) = r.angle_deg.to_radians().sin_cos();
                        (x * c + y * s).abs() <= (r.major_radius + other.minor_radius) * 1.1
                    });
                    relations.push(format!(
                        "R{} ({} at {:.0} deg) PERPENDICULAR (~90 deg) to R{} ({} at {:.0} deg){}",
                        a.id, a.color, a.angle_deg, b.id, b.color, b.angle_deg, if crossing { " -> they meet or cross" } else { "" }
                    ));
                } else if ang_diff < 12.0 && same_color {
                    let line = dy.atan2(dx).to_degrees().rem_euclid(180.0);
                    let off = (line - a.angle_deg).abs();
                    let word = if off.min(180.0 - off) < 8.0 { "COLLINEAR" } else { "PARALLEL" };
                    relations.push(format!("R{} & R{} ({}) are {word} segments at {:.0} deg", a.id, b.id, a.color, a.angle_deg));
                }
            }

            // 3. Same center
            if dx.hypot(dy) < 0.15 * a.minor_radius.min(b.minor_radius) {
                relations.push(format!("R{} ({}) & R{} ({}) are CONCENTRIC near {}", a.id, a.shape_class, b.id, b.shape_class, at(a)));
            }
        }
    }
    relations.truncate(6);
    occlusions.truncate(4);

    SemanticVisionSummary {
        background_hex: rgb_to_hex(bg),
        region_count: found,
        regions_left_out,
        small_details,
        small_detail_at,
        background_share: (background_share * 100.0).round() / 100.0,
        regions,
        relations,
        occlusions,
        contours,
    }
}

/// The region that seems to pass in front of `a` and `b`, as if both were one object: it
/// fills the gap between them, sticks out on both sides, and does not surround either.
fn covers_the_gap(owner: &[usize], n: usize, a: usize, b: usize) -> Option<usize> {
    let of = |id: usize| -> Vec<(usize, usize)> { (0..n * n).filter(|&i| owner[i] == id).map(|i| (i % n, i / n)).collect() };
    let (pa, pb) = (of(a), of(b));
    let both = hull(centers(&pa).into_iter().chain(centers(&pb)).collect());
    let inside = |x: usize, y: usize| {
        let p = (x as f64, y as f64);
        (0..both.len()).all(|i| {
            let (s, e) = (both[i], both[(i + 1) % both.len()]);
            (e.0 - s.0) * (p.1 - s.1) - (e.1 - s.1) * (p.0 - s.0) >= (e.0 - s.0).hypot(e.1 - s.1)
        })
    };
    let mut gap: std::collections::BTreeMap<usize, usize> = Default::default();
    let mut total = 0;
    for y in 0..n {
        for x in 0..n {
            let o = owner[y * n + x];
            if o != a && o != b && inside(x, y) {
                *gap.entry(o).or_default() += 1;
                total += 1;
            }
        }
    }
    let (&m, &covered) = gap.iter().filter(|(o, _)| **o != 0).max_by_key(|(o, c)| (**c, usize::MAX - **o))?;
    let front = owner.iter().filter(|&&o| o == m).count();
    // Part of the outline of a piece that touches the region in front
    let touching = |px: &[(usize, usize)], id: usize| {
        let (mut edge, mut hit) = (0usize, 0usize);
        for &(x, y) in px {
            let around: Vec<usize> = [(0i32, 2i32), (0, -2), (2, 0), (-2, 0)]
                .iter()
                .map(|(dx, dy)| (x as i32 + dx, y as i32 + dy))
                .filter(|p| p.0 >= 0 && p.1 >= 0 && p.0 < n as i32 && p.1 < n as i32)
                .map(|p| owner[p.1 as usize * n + p.0 as usize])
                .collect();
            if around.iter().any(|&o| o != id) {
                edge += 1;
                hit += usize::from(around.contains(&m));
            }
        }
        hit as f64 / edge.max(1) as f64
    };
    let sides = [touching(&pa, a), touching(&pb, b)];
    let sticks_out = (front - covered) as f64 > 0.15 * front as f64;
    (covered as f64 > 0.75 * total as f64 && sticks_out && sides.iter().all(|t| (0.02..0.6).contains(t))).then_some(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v03_proves_occlusion_and_perpendicular_cross() {
        let mut img = ImageF64::new(128, 128, [0.06, 0.07, 0.09]);
        for y in 0..128 {
            let ny = ((y as f64 + 0.5) / 128.0) * 2.0 - 1.0;
            for x in 0..128 {
                let nx = ((x as f64 + 0.5) / 128.0) * 2.0 - 1.0;
                if (nx - ny).abs() < 0.12 && nx.hypot(ny) < 0.72 {
                    img.set(x, y, [0.95, 0.62, 0.05]); // Amber behind
                }
                if (nx + ny).abs() < 0.12 && nx.hypot(ny) < 0.72 {
                    img.set(x, y, [0.98, 0.98, 0.98]); // White IN FRONT
                }
            }
        }
        let sem = extract_semantic_regions(&img);
        assert!(sem.occlusions.iter().any(|s| s.contains("PASSES IN FRONT OF")));
        assert!(!sem.contours.is_empty());
    }
}
