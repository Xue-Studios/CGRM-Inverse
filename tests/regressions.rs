//! Pictures with one known drawing, where the report used to say something else.

use cgrm_inverse::image_io::{load_png_bytes, ImageF64};
use cgrm_inverse::{analyze_image, InverseReport};
use std::f64::consts::PI;

const DARK: [f64; 3] = [0.05, 0.06, 0.08];
const RED: [f64; 3] = [0.9, 0.2, 0.2];
const GOLD: [f64; 3] = [0.95, 0.62, 0.05];
const BLUE: [f64; 3] = [0.1, 0.4, 0.9];

/// A drawing with soft edges: each pixel is the average of 4 x 4 points. `f` gets the
/// position from the center, in pixels.
fn draw(w: usize, h: usize, f: impl Fn(f64, f64) -> [f64; 3]) -> ImageF64 {
    let mut img = ImageF64::new(w, h, [0.0; 3]);
    for y in 0..h {
        for x in 0..w {
            let mut c = [0.0; 3];
            for k in 0..16 {
                let (sx, sy) = ((k % 4) as f64 / 4.0 + 0.125, (k / 4) as f64 / 4.0 + 0.125);
                let v = f(x as f64 + sx - w as f64 / 2.0, y as f64 + sy - h as f64 / 2.0);
                for i in 0..3 {
                    c[i] += v[i] / 16.0;
                }
            }
            img.set(x, y, c);
        }
    }
    img
}

fn on(ground: [f64; 3], color: [f64; 3], inside: bool) -> [f64; 3] {
    if inside { color } else { ground }
}

fn read(img: &ImageF64) -> InverseReport {
    analyze_image(img, "test", 320, 48, false).unwrap().report
}

fn close(got: f64, want: f64, by: f64) {
    assert!((got - want).abs() < by, "got {got}, expected {want}");
}

#[test]
fn a_plain_square_is_one_region_with_nothing_in_front() {
    for half in [80.0, 77.3, 91.7] {
        let r = read(&draw(400, 400, |x, y| on(DARK, RED, x.abs() < half && y.abs() < half)));
        assert_eq!(r.semantic.regions.len(), 1, "{:?}", r.semantic.regions);
        assert!(r.semantic.occlusions.is_empty() && r.semantic.relations.is_empty());
        let s = &r.semantic.regions[0];
        assert_eq!(s.shape_class, "rectangle");
        close(s.major_radius, half / 200.0, 0.02);
        close(s.area_pct, 100.0 * (half / 200.0).powi(2), 1.0);
    }
}

#[test]
fn a_wide_picture_keeps_circles_round_and_angles_true() {
    for (w, h) in [(400, 400), (640, 360), (360, 640), (900, 300)] {
        let (r, half) = (100.0, h as f64 / 2.0);
        let c = read(&draw(w, h, |x, y| on(DARK, RED, x.hypot(y) < r)));
        let s = &c.semantic.regions[0];
        assert_eq!(s.shape_class, "circle_disc", "{w}x{h}");
        close(s.major_radius, r / half, 0.03);
        close(s.area_pct, 100.0 * PI * r * r / (w * h) as f64, 1.0);

        let bar = read(&draw(w, h, |x, y| on(DARK, RED, (x + y).abs() < 180.0 && (x - y).abs() < 30.0)));
        let s = &bar.semantic.regions[0];
        assert_eq!(s.shape_class, "stroke_bar", "{w}x{h}");
        close(s.angle_deg, 45.0, 2.0);
    }
}

#[test]
fn each_shape_gets_its_name() {
    let shape = |f: &dyn Fn(f64, f64) -> bool| {
        let r = read(&draw(400, 400, |x, y| on(DARK, RED, f(x, y))));
        assert_eq!(r.semantic.regions.len(), 1);
        r.semantic.regions[0].clone()
    };
    let turned = |x: f64, y: f64| (x * 0.866 + y * 0.5, y * 0.866 - x * 0.5); // 30 degrees
    let s = shape(&|x, y| { let (u, v) = turned(x, y); (u / 140.0).hypot(v / 70.0) < 1.0 });
    assert_eq!(s.shape_class, "ellipse");
    close(s.angle_deg, 30.0, 2.0);
    close(s.major_radius, 0.7, 0.02);
    let s = shape(&|x, y| { let (u, v) = turned(x, y); u.abs() < 90.0 && v.abs() < 90.0 });
    assert_eq!(s.shape_class, "rectangle");
    close(s.angle_deg, 30.0, 2.0);
    assert_eq!(shape(&|x, y| y > -100.0 && y < 100.0 && x.abs() < (y + 100.0) * 0.6).shape_class, "triangle");
    let s = shape(&|x, y| (x.hypot(y) - 100.0).abs() < 18.0);
    assert_eq!(s.shape_class, "ring");
    close(s.inner_radius, 0.41, 0.02);
    // A moon goes around its own center without being a ring.
    assert_eq!(shape(&|x, y| x.hypot(y) < 110.0 && (x - 50.0).hypot(y) > 95.0).shape_class, "concave");
}

#[test]
fn in_front_needs_a_bar_that_hides_the_gap() {
    let cross = draw(400, 400, |x, y| {
        if x.abs() < 25.0 && y.abs() < 160.0 { BLUE } else { on(DARK, GOLD, y.abs() < 25.0 && x.abs() < 160.0) }
    });
    let r = read(&cross);
    assert_eq!(r.semantic.occlusions.len(), 1);
    assert!(r.semantic.occlusions[0].starts_with("LIKELY: R1 (stroke_bar #1") && r.semantic.occlusions[0].contains("PASSES IN FRONT OF split object R2+R3"), "{}", r.semantic.occlusions[0]);
    // Three bands of a flag, and a face over its eyes
    let flag = draw(600, 400, |x, _| if x.abs() < 100.0 { GOLD } else { on([1.0; 3], RED, x.abs() < 280.0) });
    let face = draw(400, 400, |x, y| {
        if (x.abs() - 60.0).hypot(y + 40.0) < 25.0 { [1.0; 3] } else { on(DARK, GOLD, x.hypot(y) < 150.0) }
    });
    for img in [flag, face] {
        let r = read(&img);
        assert_eq!(r.semantic.regions.len(), 3);
        assert!(r.semantic.occlusions.is_empty(), "{:?}", r.semantic.occlusions);
    }
}

#[test]
fn a_lit_ball_is_one_object() {
    let img = draw(400, 400, |x, y| {
        let light = (0.6 - 0.4 * 0.7 * (x + y) / 100.0).clamp(0.0, 1.0);
        on(DARK, [0.95 * light, 0.6 * light, 0.2 * light], x.hypot(y) < 100.0)
    });
    let r = read(&img);
    assert_eq!(r.semantic.regions.len(), 1);
    close(r.semantic.regions[0].light_dir_deg.unwrap(), 225.0, 3.0);
    let flat = read(&draw(400, 400, |x, y| on(DARK, RED, x.hypot(y) < 100.0)));
    assert_eq!(flat.semantic.regions[0].light_dir_deg, None);
}

fn png_rgba(n: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let data: Vec<u8> = (0..n * n).flat_map(|i| f(i % n, i / n)).collect();
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, n, n);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    enc.write_header().unwrap().write_image_data(&data).unwrap();
    out
}

#[test]
fn a_black_drawing_on_a_transparent_ground_is_seen() {
    let ball = |c: u8| png_rgba(200, move |x, y| {
        let r = (x as f64 - 99.5).hypot(y as f64 - 99.5);
        [c, c, c, if r < 60.0 { 255 } else { 0 }]
    });
    for (c, ground) in [(0, "#FFFFFF"), (255, "#0B0F14")] {
        let r = read(&load_png_bytes(&ball(c)).unwrap());
        assert_eq!(r.semantic.regions.len(), 1);
        assert_eq!(r.semantic.background_hex, ground);
        assert!(r.warnings[0].contains("transparent"));
    }
}

#[test]
fn colors_and_symmetry_count_the_whole_picture() {
    // One quarter of the picture: a sample every 64 pixels only saw four columns.
    let r = read(&draw(400, 400, |x, _| on(DARK, RED, x < -100.0)));
    close(r.palette[0].1, 75.0, 1.5);
    close(r.palette[1].1, 25.0, 1.5);
    assert!(r.symmetry_h < 0.1 && r.symmetry_v > 0.99, "{} {}", r.symmetry_h, r.symmetry_v);
    // The background is a color of the picture, not an average of its border.
    assert_eq!(r.semantic.background_hex, "#0D0F14");
}

#[test]
fn what_it_cannot_see_is_said() {
    let r = read(&draw(1500, 1500, |x, y| on([1.0; 3], [0.0; 3], (x - 300.0).abs() < 0.7 || (y - 100.0).abs() < 0.7)));
    assert!(r.semantic.regions.is_empty());
    assert!(r.warnings.iter().any(|w| w.contains("not plain")), "{:?}", r.warnings);
    assert!(read(&ImageF64::new(300, 300, DARK)).warnings.is_empty());
}

#[test]
fn the_program_for_canvas_uses_only_what_it_knows() {
    let known = ["r", "g", "b", "u", "v", "m", "x", "y", "sqrt", "abs", "max", "clamp", "mix", "smoothstep"];
    let img = draw(640, 360, |x, y| {
        let ring = ((x + 150.0).hypot(y) - 80.0).abs() < 15.0;
        if ring { RED } else if (x - 100.0).abs() < 60.0 && y.abs() < 40.0 { GOLD } else { on(DARK, BLUE, (x - 100.0).hypot(y - 100.0) < 30.0) }
    });
    let fit = read(&img).sdf_fit;
    assert!(fit.metrics.ssim > 0.9, "{}", fit.metrics.ssim);
    for word in fit.cgrm_canvas_snippet.split(|c: char| !c.is_alphabetic()).filter(|w| !w.is_empty()) {
        assert!(known.contains(&word), "'{word}' in {}", fit.cgrm_canvas_snippet);
    }
    assert!(fit.cgrm_canvas_snippet.matches(';').count() <= 48);
}

#[test]
fn a_ring_takes_one_equation() {
    let fit = read(&draw(400, 400, |x, y| on(DARK, RED, (x.hypot(y) - 100.0).abs() < 18.0))).sdf_fit;
    assert_eq!(fit.num_primitives, 1);
    close(fit.primitives[0].band.unwrap(), 0.09, 0.01);
    assert!(fit.metrics.ssim > 0.98, "{}", fit.metrics.ssim);
}

#[test]
fn numbers_out_of_range_are_an_error() {
    let img = ImageF64::new(64, 64, DARK);
    for (k, prims, word) in [(1, 48, "fft-k"), (320, 0, "prims"), (320, 1000, "prims")] {
        let e = analyze_image(&img, "t", k, prims, false).err().unwrap();
        assert!(e.contains(word), "{e}");
    }
    assert!(load_png_bytes(b"not a picture").is_err());
}

#[test]
fn a_ring_covered_in_part_is_still_a_ring() {
    let (title, img) = cgrm_inverse::demo_image("bauhaus_emblem").unwrap();
    let r = analyze_image(&img, &title, 320, 48, false).unwrap().report;
    let ring = &r.semantic.regions[0];
    assert_eq!(ring.shape_class, "ring");
    close(ring.cx, -0.12, 0.02);
    close(ring.cy, -0.08, 0.02);
    close(ring.major_radius, 0.62, 0.02);
    close(ring.inner_radius, 0.24, 0.02);
    assert_eq!(r.sdf_fit.num_primitives, 3);
    assert!(r.sdf_fit.metrics.ssim > 0.95, "{}", r.sdf_fit.metrics.ssim);
}

/// Distance to a regular polygon of `n` sides (negative inside).
fn polygon(x: f64, y: f64, n: usize, r: f64, turn: f64) -> f64 {
    let step = std::f64::consts::TAU / n as f64;
    let apothem = r * (step / 2.0).cos();
    (0..n).map(|k| { let a = turn + step * (k as f64 + 0.5); x * a.cos() + y * a.sin() - apothem }).fold(f64::MIN, f64::max)
}

#[test]
fn a_shape_is_not_called_what_it_only_resembles() {
    let one = |f: &dyn Fn(f64, f64) -> bool| {
        let r = read(&draw(512, 512, |x, y| on(DARK, GOLD, f(x, y))));
        assert_eq!(r.semantic.regions.len(), 1);
        r.semantic.regions[0].clone()
    };
    for turn in [0.2, 1.1, 2.9] {
        let (s, c) = f64::sin_cos(turn);
        assert_eq!(one(&|x, y| x.hypot(y) < 130.0 && x * c + y * s < 0.0).shape_class, "convex_shape", "half a disc");
        assert_eq!(one(&|x, y| x.hypot(y) < 150.0 && x * c + y * s < 0.0 && y * c - x * s < 0.0).shape_class, "convex_shape", "a quarter of a disc");
        for n in [5, 6] {
            let o = one(&|x, y| polygon(x, y, n, 140.0, turn) < 0.0);
            assert_eq!((o.shape_class.as_str(), o.corners), ("convex_polygon", Some(n)));
        }
    }
    let o = one(&|x, y| x.abs() / 210.0 + y.abs() / 70.0 < 1.0);
    assert_eq!((o.shape_class.as_str(), o.corners), ("convex_polygon", Some(4)));
}

#[test]
fn a_ring_needs_a_round_hole_in_a_round_shape() {
    let square = |x: f64, y: f64, a: f64| x.abs().max(y.abs()) < a;
    let r = read(&draw(512, 512, |x, y| on(DARK, GOLD, square(x, y, 150.0) && x.hypot(y) > 70.0)));
    let o = &r.semantic.regions[0];
    assert_eq!((o.shape_class.as_str(), o.hole_shape.as_deref()), ("rectangle", Some("round")));
    close(o.major_radius, 150.0 / 256.0, o.margin);
    let r = read(&draw(512, 512, |x, y| on(DARK, GOLD, x.hypot(y) < 150.0 && !square(x, y, 70.0))));
    let o = &r.semantic.regions[0];
    assert_eq!(o.shape_class, "circle_disc");
    assert!(o.hole_shape.is_some() && o.hole_shape.as_deref() != Some("round"));
}

#[test]
fn sizes_stay_inside_their_margin() {
    for a in [40.0, 63.0, 77.0, 90.0, 102.0, 131.0, 150.0] {
        for round in [false, true] {
            let r = read(&draw(512, 512, |x, y| on(DARK, GOLD, if round { x.hypot(y) < a } else { x.abs().max(y.abs()) < a })));
            let o = &r.semantic.regions[0];
            assert!(o.margin < 0.02);
            close(o.major_radius, a / 256.0, o.margin / 2.0);
            close(o.minor_radius, a / 256.0, o.margin / 2.0);
        }
    }
}

#[test]
fn what_is_left_out_is_said() {
    let r = read(&draw(512, 512, |x, y| {
        let dots = y.abs() < 12.0 && (0..4).any(|k| (x - 60.0 - 45.0 * k as f64).hypot(y) < 9.0);
        if dots { BLUE } else { on(DARK, GOLD, (x + 110.0).hypot(y) < 90.0) }
    }));
    assert_eq!((r.semantic.region_count, r.semantic.small_details), (1, 4));
    assert!(r.warnings.iter().any(|w| w.contains("4 small details")), "{:?}", r.warnings);
    // Twenty-five dots are twenty-five, though ten are described
    let near = |v: f64| (v / 90.0).round().clamp(-2.0, 2.0) * 90.0;
    let r = read(&draw(512, 512, |x, y| on(DARK, GOLD, (x - near(x)).hypot(y - near(y)) < 28.0)));
    assert_eq!((r.semantic.region_count, r.semantic.regions.len()), (25, 10));
    // A disc cut by the edge of the picture is not a whole shape
    let r = read(&draw(512, 512, |x, y| on(DARK, GOLD, (x - 244.0).hypot(y) < 120.0)));
    assert!(r.semantic.regions[0].touches_edge);
    assert!(r.warnings.iter().any(|w| w.contains("edge of the picture")), "{:?}", r.warnings);
}

#[test]
fn a_long_note_with_accents_does_not_stop_the_sheet() {
    let img = draw(300, 300, |x, y| on(DARK, GOLD, x.hypot(y) < 80.0));
    assert!(analyze_image(&img, &"Año ñandú ".repeat(40), 320, 12, true).unwrap().sheet_png.is_some());
}
