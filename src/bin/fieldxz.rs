//! Data-aware xz preprocessing benchmark for the dedicated skeleton streams.
//!
//! For an already-dumped raw field stream (see `skelbench --dump-dir`, or the
//! `VOXC_DUMP_SKEL` debug hook) this compares four coders on the same bytes:
//!
//! * `raw+xz`   - `xz -9e` over the raw stream (the baseline skeleton coder),
//! * `raw+ppmd` - generic PPMd7 order 32 over the raw stream,
//! * `tok+xz`   - the field transform (`palette` / `biomes` / `ntok`) followed
//!                by `xz -9e`,
//! * `tok+ppmd` - the same token stream followed by PPMd7.
//!
//! Every path is decoded again and compared with the raw stream, so a row is
//! only reported when it round-trips byte-exactly. The tool is measurement
//! only: it does not touch the archive format.
//!
//! ```sh
//! cargo run --release --bin fieldxz -- palette DUMP/all__palette__stored.bin
//! cargo run --release --bin fieldxz -- biomes  DUMP/all__biomes__stored.bin
//! cargo run --release --bin fieldxz -- nbt     DUMP/skeleton_all.bin
//! cargo run --release --bin fieldxz -- raw     DUMP/skeleton_struct.bin
//! ```

use std::fs;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use ppmd_rust::{Ppmd7Decoder, Ppmd7Encoder};
use voxel_codec::codec::palette_ppmd_mem;
use voxel_codec::nbt::{self, Tag};
use voxel_codec::{biomes, ntok, palette};
use xz2::read::XzDecoder;
use xz2::stream::{Check, Stream};
use xz2::write::XzEncoder;

const PPMD_ORDER: u32 = 32;

fn encode_xz(data: &[u8]) -> io::Result<Vec<u8>> {
    let stream = Stream::new_easy_encoder(9 | (1 << 31), Check::Crc64).map_err(io::Error::other)?;
    let mut enc = XzEncoder::new_stream(Vec::new(), stream);
    enc.write_all(data)?;
    enc.finish()
}

fn decode_xz(data: &[u8], raw_len: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    XzDecoder::new(data).read_to_end(&mut out)?;
    if out.len() != raw_len {
        return Err(io::Error::other("xz: length mismatch"));
    }
    Ok(out)
}

fn encode_ppmd(data: &[u8], mem: u32) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut enc = Ppmd7Encoder::new(&mut out, PPMD_ORDER, mem).map_err(io::Error::other)?;
    enc.write_all(data)?;
    enc.finish(false)?;
    Ok(out)
}

fn decode_ppmd(data: &[u8], mem: u32, raw_len: usize) -> io::Result<Vec<u8>> {
    let mut out = vec![0u8; raw_len];
    let mut dec = Ppmd7Decoder::new(data, PPMD_ORDER, mem).map_err(io::Error::other)?;
    dec.read_exact(&mut out)?;
    Ok(out)
}

#[derive(Default)]
struct Row {
    variant: String,
    token: usize,
    xz: usize,
    xz_ok: bool,
    ppmd: usize,
    ppmd_ok: bool,
    xz_ms: f64,
    ppmd_ms: f64,
}

fn measure(variant: &str, token: &[u8], mem: u32) -> io::Result<Row> {
    let mut row = Row {
        variant: variant.to_string(),
        token: token.len(),
        ..Row::default()
    };
    let t = Instant::now();
    let xz = encode_xz(token)?;
    row.xz_ms = t.elapsed().as_secs_f64() * 1000.0;
    row.xz = xz.len();
    row.xz_ok = decode_xz(&xz, token.len())? == token;
    let t = Instant::now();
    let ppmd = encode_ppmd(token, mem)?;
    row.ppmd_ms = t.elapsed().as_secs_f64() * 1000.0;
    row.ppmd = ppmd.len();
    row.ppmd_ok = decode_ppmd(&ppmd, mem, token.len())? == token;
    Ok(row)
}

fn check_transform(token: &[u8], raw: &[u8], decode: fn(&[u8]) -> Result<Vec<u8>, String>) -> bool {
    match decode(token) {
        Ok(back) => back == raw,
        Err(e) => {
            eprintln!("transform decode failed: {e}");
            false
        }
    }
}

fn kb(n: usize) -> String {
    if std::env::var_os("FIELDXZ_EXACT").is_some() {
        return n.to_string();
    }
    if n >= 1024 * 1024 {
        format!("{:.2} MB", n as f64 / (1024.0 * 1024.0))
    } else if n >= 1024 {
        format!("{:.2} KB", n as f64 / 1024.0)
    } else {
        format!("{n} B")
    }
}

fn print_row(r: &Row, raw_xz: usize, raw_ppmd: usize) -> i64 {
    let best = r.xz.min(r.ppmd);
    let margin = raw_xz as i64 - best as i64;
    let flag = if r.xz_ok && r.ppmd_ok {
        ""
    } else {
        "  ROUNDTRIP FAIL"
    };
    println!(
        "  {:<10} {:>10} {:>10} {:>10} {:>10} {:>+9} {:>+9}  ({:.0}/{:.0} ms){flag}",
        r.variant,
        kb(r.token),
        kb(r.xz),
        kb(r.ppmd),
        kb(best),
        margin,
        raw_ppmd as i64 - best as i64,
        r.xz_ms,
        r.ppmd_ms
    );
    if !r.xz_ok || !r.ppmd_ok {
        return i64::MIN;
    }
    margin
}

/// Split a chunk-skeleton blob into top-level NBT items and return the item
/// slices with their `(xPos, zPos)` when the item is a compound root.
fn chunk_items(raw: &[u8]) -> Option<Vec<(&[u8], i64, i64)>> {
    let mut items = Vec::new();
    let mut pos = 0usize;
    while pos < raw.len() {
        let start = pos;
        if raw[pos] == nbt::TAG_END {
            pos += 1;
            items.push((&raw[start..pos], 0, 0));
            continue;
        }
        let (_, tag) = nbt::parse_named(raw, &mut pos).ok()?;
        let (x, z) = match &tag {
            Tag::Compound(_) => (
                tag.get("xPos").and_then(Tag::as_i64).unwrap_or(0),
                tag.get("zPos").and_then(Tag::as_i64).unwrap_or(0),
            ),
            _ => (0, 0),
        };
        items.push((&raw[start..pos], x, z));
    }
    Some(items)
}

fn order_experiment(raw: &[u8]) -> io::Result<bool> {
    let items = chunk_items(raw).ok_or_else(|| io::Error::other("not a chunk NBT stream"))?;
    let base = encode_xz(raw)?.len();
    let join = |order: &[usize]| -> Vec<u8> {
        let mut out = Vec::with_capacity(raw.len());
        for &i in order {
            out.extend_from_slice(items[i].0);
        }
        out
    };
    let forward: Vec<usize> = (0..items.len()).collect();
    let mut reverse = forward.clone();
    reverse.reverse();
    // Region files order chunks x-fastest (z-major). Sort z-fastest instead:
    // a different, still local, grid order.
    let mut xmajor = forward.clone();
    xmajor.sort_by_key(|&i| (items[i].1, items[i].2));
    for (name, order) in [("reverse", &reverse), ("x-major", &xmajor)] {
        let reordered = join(order);
        debug_assert_eq!(reordered.len(), raw.len());
        let mut sorted = reordered.clone();
        sorted.sort_unstable();
        let mut orig = raw.to_vec();
        orig.sort_unstable();
        assert_eq!(sorted, orig, "reordering must be a byte permutation");
        let z = encode_xz(&reordered)?.len();
        println!(
            "  {:<10} {:>10} {:>+9}",
            name,
            kb(z),
            base as i64 - z as i64
        );
    }
    Ok(true)
}

fn run_stream(kind: &str, path: &PathBuf) -> io::Result<bool> {
    let raw = fs::read(path)?;
    let mem = palette_ppmd_mem(raw.len());
    let name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let xz = encode_xz(&raw)?;
    let xz_ok = decode_xz(&xz, raw.len())? == raw;
    let ppmd = encode_ppmd(&raw, mem)?;
    let ppmd_ok = decode_ppmd(&ppmd, mem, raw.len())? == raw;
    println!(
        "{kind} {name}: raw {} | raw xz {} | raw ppmd {}",
        kb(raw.len()),
        kb(xz.len()),
        kb(ppmd.len())
    );
    println!(
        "  {:<10} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9}",
        "variant", "token", "tok+xz", "tok+ppmd", "best", "vs raw xz", "vs raw ppmd"
    );
    if !xz_ok || !ppmd_ok {
        println!("  raw baseline failed to round-trip");
        return Ok(false);
    }
    if kind == "raw" {
        return Ok(true);
    }
    if kind == "order" {
        return order_experiment(&raw);
    }

    let mut ok = true;
    match kind {
        "palette" => {
            let token = palette::encode(&raw)
                .ok_or_else(|| io::Error::other("palette transform rejected the stream"))?;
            ok &= check_transform(&token, &raw, palette::decode);
            let row = measure("tok", &token, mem)?;
            ok &= print_row(&row, xz.len(), ppmd.len()) != i64::MIN;
        }
        "biomes" => {
            let token = biomes::encode(&raw)
                .ok_or_else(|| io::Error::other("biome transform rejected the stream"))?;
            ok &= check_transform(&token, &raw, biomes::decode);
            let row = measure("tok", &token, mem)?;
            ok &= print_row(&row, xz.len(), ppmd.len()) != i64::MIN;
        }
        "nbt" => {
            for (variant, opts) in [
                ("tok", ntok::Options::default()),
                ("tok+vi", ntok::Options { varint_ints: true }),
            ] {
                let token = ntok::encode_with(&raw, opts)
                    .ok_or_else(|| io::Error::other("NBT token transform rejected the stream"))?;
                ok &= check_transform(&token, &raw, ntok::decode);
                let row = measure(variant, &token, mem)?;
                ok &= print_row(&row, xz.len(), ppmd.len()) != i64::MIN;
            }
        }
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unknown stream kind {other}"),
            ))
        }
    }
    Ok(ok)
}

fn usage() -> ExitCode {
    eprintln!("usage: fieldxz <palette|biomes|nbt|raw|order> <raw-stream.bin>...");
    ExitCode::FAILURE
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let Some(kind) = args.next() else {
        return usage();
    };
    let paths: Vec<PathBuf> = args.map(PathBuf::from).collect();
    if paths.is_empty() {
        return usage();
    }
    let mut ok = true;
    for path in &paths {
        match run_stream(&kind, path) {
            Ok(good) => ok &= good,
            Err(e) => {
                eprintln!("error: {}: {e}", path.display());
                ok = false;
            }
        }
    }
    if !ok {
        println!("\nFAILED: a stream did not round-trip");
        return ExitCode::FAILURE;
    }
    println!("\nall streams encode+decode byte-exactly");
    ExitCode::SUCCESS
}
