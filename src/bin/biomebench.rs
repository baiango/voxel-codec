//! Compare generic PPMd7, the biome-aware PPMd7 transform, xz and the
//! field-aware PAQ coder on the `biomes` stream of one or more regions.
//!
//!     cargo run --release --bin biomebench -- [--field] <region>...

use std::path::PathBuf;
use std::process::ExitCode;

use voxel_codec::codec;

fn kb(n: usize) -> String {
    format!("{} B", n)
}

fn main() -> ExitCode {
    let mut field = false;
    let mut paths: Vec<PathBuf> = Vec::new();
    for arg in std::env::args().skip(1) {
        if arg == "--field" {
            field = true;
        } else {
            paths.push(PathBuf::from(arg));
        }
    }
    if paths.is_empty() {
        eprintln!("usage: biomebench [--field] <region-or-dir>...");
        return ExitCode::FAILURE;
    }

    let mut all_ok = true;
    println!(
        "{:<28} {:>10} {:>9} {:>9} {:>9} {:>9} {:>8} {:>9} {:>9}",
        "input", "raw", "xz", "ppmd", "biome", "margin", "order", "biome-enc", "biome-dec"
    );
    for path in &paths {
        let b = match codec::bench_biomes(path, field) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: {}: {e}", path.display());
                all_ok = false;
                continue;
            }
        };
        let margin = b.xz_bytes as i64 - b.biome_bytes as i64;
        let margin_pct = if b.xz_bytes == 0 {
            0.0
        } else {
            100.0 * margin as f64 / b.xz_bytes as f64
        };
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        println!(
            "{:<28} {:>10} {:>9} {:>9} {:>9} {:>7.2}% {:>8} {:>8.1} {:>8.1}",
            name,
            kb(b.raw_bytes),
            kb(b.xz_bytes),
            kb(b.generic_bytes),
            kb(b.biome_bytes),
            margin_pct,
            b.order,
            b.biome_encode_ms,
            b.biome_decode_ms,
        );
        println!(
            "    generic ppmd {} ok={} | token raw {} -> {} | {} | xz {} | mem {} MiB | field {}",
            kb(b.generic_bytes),
            b.generic_ok,
            kb(b.biome_raw_bytes),
            kb(b.biome_bytes),
            if b.biome_bytes < b.xz_bytes {
                format!("WINS vs xz by {} B", margin)
            } else {
                format!("loses vs xz by {} B", -margin)
            },
            kb(b.xz_bytes),
            b.mem / (1 << 20),
            if b.field_measured {
                format!("{} ok={} ({} ms)", kb(b.field_bytes), b.field_ok, b.field_ms)
            } else {
                "not measured".to_string()
            },
        );
        all_ok &= b.generic_ok && b.biome_ok && b.biome_bytes > 0;
        if b.field_measured {
            all_ok &= b.field_ok;
        }
    }
    if all_ok {
        println!("\nall streams encode+decode byte-exactly");
        ExitCode::SUCCESS
    } else {
        println!("\nFAILED: a stream did not round-trip");
        ExitCode::FAILURE
    }
}
