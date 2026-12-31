//! CGRM-Inverse CLI — Deterministic 2D FFT & Parametric SDF Image-to-Equations Engine.

use std::fs;
use std::path::PathBuf;

use cgrm_inverse::image_io::load_png_f64;
use cgrm_inverse::{analyze_image, demo_image, list_demos};

fn usage() {
    eprintln!(
        "cgrm-inverse v{} — Deterministic Image -> Fourier Waves & SDF Equations Engine\n\
         \n\
         USAGE:\n\
           cgrm-inverse analyze --in image.png [--title \"Name\"] [--fft-k 320] [--prims 48] [--png sheet.png] [--json-out report.json]\n\
           cgrm-inverse demo <name> [--fft-k 320] [--prims 48] [--png sheet.png] [--json-out report.json]\n\
           cgrm-inverse list-demos\n",
        env!("CARGO_PKG_VERSION")
    );
}

fn number(flag: &str, text: &str) -> usize {
    text.parse().unwrap_or_else(|_| {
        eprintln!("Error: {flag} takes a whole number, not '{text}'.");
        std::process::exit(1)
    })
}

fn write_with_dirs(path: &PathBuf, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    fs::write(path, bytes).map_err(|e| e.to_string())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        usage();
        return;
    }

    match args[0].as_str() {
        "list-demos" => {
            for d in list_demos() {
                println!("{d}");
            }
        }
        "demo" | "analyze" => {
            let is_demo = args[0] == "demo";
            let mut demo_name = String::new();
            let mut in_path: Option<PathBuf> = None;
            let mut title_override: Option<String> = None;
            let mut fft_k = 320usize;
            let mut prims = 48usize;
            let mut png_out: Option<PathBuf> = None;
            let mut json_out: Option<PathBuf> = None;

            let mut i = 1usize;
            if is_demo {
                if args.len() < 2 {
                    eprintln!("Missing demo name.");
                    std::process::exit(1);
                }
                demo_name = args[1].clone();
                i = 2;
            }
            while i < args.len() {
                match args[i].as_str() {
                    "--in" if i + 1 < args.len() => { in_path = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--title" if i + 1 < args.len() => { title_override = Some(args[i + 1].clone()); i += 2; }
                    "--fft-k" if i + 1 < args.len() => { fft_k = number(&args[i], &args[i + 1]); i += 2; }
                    "--prims" if i + 1 < args.len() => { prims = number(&args[i], &args[i + 1]); i += 2; }
                    "--png" if i + 1 < args.len() => { png_out = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    "--json-out" if i + 1 < args.len() => { json_out = Some(PathBuf::from(&args[i + 1])); i += 2; }
                    other => { eprintln!("Unknown flag: {other}"); std::process::exit(1); }
                }
            }

            let (default_title, img) = if is_demo {
                match demo_image(&demo_name) {
                    Ok(v) => v,
                    Err(e) => { eprintln!("Error: {e}"); std::process::exit(1); }
                }
            } else if let Some(ref p) = in_path {
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("IMAGE").to_ascii_uppercase();
                match load_png_f64(p) {
                    Ok(im) => (format!("INVERSE ANALYSIS: {stem}"), im),
                    Err(e) => { eprintln!("Error: {e}"); std::process::exit(1); }
                }
            } else {
                eprintln!("Provide --in <image.png>.");
                std::process::exit(1);
            };

            let title = title_override.unwrap_or(default_title);
            let analysis = match analyze_image(&img, &title, fft_k, prims, png_out.is_some()) {
                Ok(a) => a,
                Err(e) => { eprintln!("Analysis error: {e}"); std::process::exit(1); }
            };

            if let (Some(ref pp), Some(ref bytes)) = (&png_out, &analysis.sheet_png) {
                if let Err(e) = write_with_dirs(pp, bytes) {
                    eprintln!("Failed writing PNG '{}': {e}", pp.display());
                    std::process::exit(1);
                }
            }
            let pretty = serde_json::to_string_pretty(&analysis.report).unwrap();
            if let Some(ref jp) = json_out {
                if let Err(e) = write_with_dirs(jp, pretty.as_bytes()) {
                    eprintln!("Failed writing JSON '{}': {e}", jp.display());
                    std::process::exit(1);
                }
            }
            println!("{pretty}");
        }
        other => {
            eprintln!("Unknown subcommand '{other}'.");
            usage();
            std::process::exit(1);
        }
    }
}
