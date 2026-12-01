//! Compare the generic PPMd7 palette stream against the block-aware token
//! transform on one or more region files (or a region directory).
//!
//!     cargo run --release --bin palbench -- <region>...

use std::path::PathBuf;
use std::process::ExitCode;

use voxel_codec::codec;

fn kb(n: usize) -> String {
    format!("{} B", n)
}

fn main() -> ExitCode {
    let paths: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    if paths.is_empty() {
        eprintln!("usage: palbench <region-or-dir>...");
        return ExitCode::FAILURE;
    }

    let mut all_ok = true;
    println!(
        "{:<28} {:>9} {:>9} {:>9} {:>8} {:>9} {:>9} {:>9} {:>9}",
        "input", "raw", "tool", "ppmd", "margin", "gen-enc", "gen-dec", "blk-enc", "blk-dec"
    );
    for path in &paths {
        let b = match codec::bench_palette(path) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: {}: {e}", path.display());
                all_ok = false;
                continue;
            }
        };
        let margin = b.generic_bytes as i64 - b.block_bytes as i64;
        let margin_pct = if b.generic_bytes == 0 {
            0.0
        } else {
            100.0 * margin as f64 / b.generic_bytes as f64
        };
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        println!(
            "{:<28} {:>9} {:>9} {:>9} {:>7.2}% {:>8.1} {:>8.1} {:>8.1} {:>8.1}",
            name,
            kb(b.raw_bytes),
            kb(b.block_raw_bytes),
            kb(b.block_bytes),
            margin_pct,
            b.generic_encode_ms,
            b.generic_decode_ms,
            b.block_encode_ms,
            b.block_decode_ms,
        );
        println!(
            "    generic ppmd {} ok={} | token raw {} -> {} | {} | xz {} | order {} mem {} MiB",
            kb(b.generic_bytes),
            b.generic_ok,
            kb(b.block_raw_bytes),
            kb(b.block_bytes),
            if b.block_bytes < b.generic_bytes {
                format!("WINS by {} B", margin)
            } else {
                format!("loses by {} B", -margin)
            },
            b.xz_bytes,
            b.order,
            b.mem / (1 << 20),
        );
        all_ok &= b.generic_ok && b.block_ok && b.block_bytes > 0;
    }
    if all_ok {
        println!("\nall streams encode+decode byte-exactly");
        ExitCode::SUCCESS
    } else {
        println!("\nFAILED: a stream did not round-trip");
        ExitCode::FAILURE
    }
}
