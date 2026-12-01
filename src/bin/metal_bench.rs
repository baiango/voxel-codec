//! Metal vs CPU voxel-PAQ bench for the default model (`flags=60`).
//!
//! Reads a region file, collects the same per-section arrays the archive path
//! uses (`codec::collect_vpaq_chunk`), then encodes and decodes every selected
//! chunk on the CPU with `--threads` workers and on the Metal GPU with one
//! thread per chunk. Streams are compared byte for byte and by SHA-256 before
//! timings are reported; a mismatch aborts the run.
//!
//! Usage:
//!   cargo run --release --features metal --bin metal-bench -- \
//!     --chunks 64 --iters 3 --warmup 1 --threads 10 \
//!     --md results/METAL_BENCH.md \
//!     "worlds/New World (2)/dimensions/minecraft/overworld/region/r.0.0.mca"

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use voxel_codec::codec::{self, VpaqChunkArrays};
use voxel_codec::metal::MetalVpaq;
use voxel_codec::paq::{RangeDecoder, RangeEncoder};
use voxel_codec::region;
use voxel_codec::vpaq::{self, Section, VoxelModel, VpaqParams, SECTION_CLASSES};
use voxel_codec::parallel;

const VOL: usize = 4096;

struct Args {
    input: PathBuf,
    chunks: usize,
    iters: usize,
    warmup: usize,
    threads: usize,
    batch: usize,
    csv: Option<PathBuf>,
    md: Option<PathBuf>,
    tag: String,
}

fn usage() -> ! {
    eprintln!(
        "usage: metal-bench [--chunks N] [--iters N] [--warmup N] [--threads N] \
         [--batch N] [--csv PATH] [--md PATH] [--tag TEXT] <file.mca|region-dir>"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        input: PathBuf::new(),
        chunks: 64,
        iters: 3,
        warmup: 1,
        threads: 10,
        batch: 32,
        csv: None,
        md: None,
        tag: String::new(),
    };
    let mut i = 0;
    let mut input: Option<PathBuf> = None;
    while i < args.len() {
        let num = |i: &mut usize, what: &str| -> usize {
            *i += 1;
            let v = args.get(*i).unwrap_or_else(|| usage());
            v.parse()
                .unwrap_or_else(|_| panic!("bad number for {what}: {v}"))
        };
        match args[i].as_str() {
            "--chunks" => a.chunks = num(&mut i, "--chunks"),
            "--iters" => a.iters = num(&mut i, "--iters"),
            "--warmup" => a.warmup = num(&mut i, "--warmup"),
            "--threads" => a.threads = num(&mut i, "--threads"),
            "--batch" => a.batch = num(&mut i, "--batch"),
            "--csv" => {
                i += 1;
                a.csv = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
            }
            "--md" => {
                i += 1;
                a.md = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
            }
            "--tag" => {
                i += 1;
                a.tag = args.get(i).cloned().unwrap_or_else(|| usage());
            }
            "--help" | "-h" => usage(),
            other if other.starts_with('-') => {
                eprintln!("unknown option {other}");
                usage();
            }
            _ => {
                if input.is_some() {
                    usage();
                }
                input = Some(PathBuf::from(&args[i]));
            }
        }
        i += 1;
    }
    a.input = input.unwrap_or_else(|| usage());
    if a.chunks == 0 || a.iters == 0 || a.batch == 0 || a.threads == 0 {
        usage();
    }
    a
}

fn region_file(path: &Path) -> io::Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    let mut regions: Vec<PathBuf> = fs::read_dir(path)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "mca"))
        .collect();
    regions.sort();
    regions
        .into_iter()
        .next()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no .mca file in directory"))
}

struct Selected {
    chunk_index: u16,
    arrays: VpaqChunkArrays,
}

fn collect_chunks(path: &Path, want: usize) -> io::Result<(Vec<Selected>, usize, usize)> {
    let raw = region::read_region(path)?;
    let mut valid: Vec<(u16, VpaqChunkArrays)> = Vec::new();
    for chunk in &raw.chunks {
        if let Some(arrays) = codec::collect_vpaq_chunk(chunk) {
            if arrays.section_count() > 0 {
                valid.push((chunk.index, arrays));
            }
        }
    }
    if valid.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "no chunk with a codable voxel section",
        ));
    }
    let n = if want == 0 { valid.len() } else { want.min(valid.len()) };
    // Spread the sample over the region so the median is not one terrain column.
    let selected: Vec<Selected> = (0..n)
        .map(|i| {
            let at = i * valid.len() / n;
            let (chunk_index, arrays) = &valid[at];
            Selected {
                chunk_index: *chunk_index,
                arrays: arrays.clone(),
            }
        })
        .collect();
    Ok((selected, raw.chunks.len(), valid.len()))
}

struct Flat {
    indices: Vec<u8>,
    palettes: Vec<u16>,
    below: Vec<u8>,
    chunk_sections: Vec<u32>,
}

impl Flat {
    fn build(chunks: &[Selected]) -> Flat {
        let mut f = Flat {
            indices: Vec::new(),
            palettes: Vec::new(),
            below: Vec::new(),
            chunk_sections: vec![0],
        };
        for c in chunks {
            f.indices.extend_from_slice(&c.arrays.indices);
            f.palettes.extend_from_slice(&c.arrays.palettes);
            f.below.extend_from_slice(&c.arrays.below);
            f.chunk_sections.push(f.palettes.len() as u32);
        }
        f
    }
}

fn encode_cpu_chunk(arrays: &VpaqChunkArrays, params: VpaqParams) -> Vec<u8> {
    let mut model = VoxelModel::with_params(params);
    let mut enc = RangeEncoder::new();
    let mut prev_top: Option<vpaq::Layer> = None;
    for si in 0..arrays.section_count() {
        let a = arrays.sections[si] as usize * VOL;
        let sec: &Section = arrays.indices[a..a + VOL].try_into().unwrap();
        let pal = arrays.palettes[si] as usize;
        let below = if arrays.below[si] != 0 {
            prev_top.as_ref()
        } else {
            None
        };
        model.encode_section(sec, pal, &[], below, &mut enc);
        prev_top = Some(vpaq::top_layer(sec));
    }
    enc.finish()
}

fn decode_cpu_chunk(arrays: &VpaqChunkArrays, stream: &[u8], params: VpaqParams) -> Vec<u8> {
    let mut model = VoxelModel::with_params(params);
    let mut dec = RangeDecoder::new(stream);
    let mut prev_top: Option<vpaq::Layer> = None;
    let mut out = vec![0u8; arrays.section_count() * VOL];
    for si in 0..arrays.section_count() {
        let pal = arrays.palettes[si] as usize;
        let below = if arrays.below[si] != 0 {
            prev_top.as_ref()
        } else {
            None
        };
        let mut sec = [0u8; VOL];
        model.decode_section(pal, &[], below, &mut dec, &mut sec);
        out[si * VOL..(si + 1) * VOL].copy_from_slice(&sec);
        prev_top = Some(vpaq::top_layer(&sec));
    }
    out
}

fn cpu_name() -> String {
    std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown CPU".into())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// SHA-256 of a byte slice, so the report can name the exact coded stream.
fn sha256(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(v);
        }
    }
    h.iter().map(|v| format!("{v:08x}")).collect()
}

/// Length-prefixed concatenation of streams, then SHA-256. This is the exact
/// coded payload of the archive for the selected chunks.
fn streams_blob(streams: &[Vec<u8>]) -> Vec<u8> {
    let mut blob = Vec::new();
    for s in streams {
        blob.extend_from_slice(&(s.len() as u32).to_le_bytes());
        blob.extend_from_slice(s);
    }
    blob
}

struct Run {
    streams: Vec<Vec<u8>>,
    times_ms: Vec<f64>,
    decoded: Vec<u8>,
    decode_times_ms: Vec<f64>,
}

fn main() -> io::Result<()> {
    let args = parse_args();
    let region_path = region_file(&args.input)?;
    let (chunks, region_chunks, valid_chunks) = collect_chunks(&region_path, args.chunks)?;
    let flat = Flat::build(&chunks);
    let params = VpaqParams {
        table_bits: std::env::var("VOXC_METAL_TBITS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(VpaqParams::default().table_bits),
        ctx_mask: std::env::var("VOXC_METAL_CTX")
            .ok()
            .and_then(|v| u16::from_str_radix(v.trim_start_matches("0x"), 16).ok())
            .unwrap_or(VpaqParams::default().ctx_mask),
        table_shift: std::env::var("VOXC_METAL_TSHIFT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(VpaqParams::default().table_shift),
        weight_shift: std::env::var("VOXC_METAL_WSHIFT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(VpaqParams::default().weight_shift),
        weight_init: std::env::var("VOXC_METAL_WINIT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(VpaqParams::default().weight_init),
        flags: std::env::var("VOXC_METAL_FLAGS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(VpaqParams::default().flags),
    };
    let n = chunks.len();
    let n_sections = *flat.chunk_sections.last().unwrap() as usize;
    let total_voxels = n_sections * VOL;
    let threads = args.threads;

    eprintln!(
        "region {}: {} chunks, {} codable, selected {} ({} sections, {} voxels)",
        region_path.display(),
        region_chunks,
        valid_chunks,
        n,
        n_sections,
        total_voxels
    );
    eprintln!(
        "model table_bits={} ctx_mask=0x{:04x} table_shift={} weight_shift={} weight_init={} flags={}",
        params.table_bits, params.ctx_mask, params.table_shift, params.weight_shift,
        params.weight_init, params.flags
    );

    // CPU encode. A fresh model per chunk is what `pack --threads N` does.
    eprintln!("CPU encode: {} threads, warmup {} + {} timed ...", threads, args.warmup, args.iters);
    let mut cpu_streams = Vec::new();
    let mut cpu_times = Vec::new();
    for round in 0..args.warmup + args.iters {
        let t = Instant::now();
        let streams = parallel::map_indexed(n, threads, |i| {
            encode_cpu_chunk(&chunks[i].arrays, params)
        });
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if round >= args.warmup {
            cpu_times.push(ms);
            cpu_streams = streams;
        }
    }

    // GPU setup and encode.
    let max_batch = args.batch.min(n);
    let mut metal = MetalVpaq::new(params, max_batch, n_sections)?;
    let info = metal.info();
    eprintln!(
        "Metal: {} ({} cores, unified memory {}, max {} threads/group), batch {}",
        info.name,
        info.core_count.map_or("?".into(), |c| c.to_string()),
        info.unified_memory,
        info.max_threads_per_threadgroup,
        max_batch
    );
    eprintln!("Metal encode: warmup {} + {} timed ...", args.warmup, args.iters);
    let mut gpu_streams = Vec::new();
    let mut gpu_times = Vec::new();
    for round in 0..args.warmup + args.iters {
        let t = Instant::now();
        let streams = metal.encode_chunks(
            &flat.indices,
            &flat.palettes,
            &flat.below,
            &flat.chunk_sections,
        )?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if round >= args.warmup {
            gpu_times.push(ms);
            gpu_streams = streams;
        }
    }

    // Encode parity.
    let mut encode_mismatches = Vec::new();
    for i in 0..n {
        if cpu_streams[i] != gpu_streams[i] {
            let first = cpu_streams[i]
                .iter()
                .zip(gpu_streams[i].iter())
                .position(|(a, b)| a != b)
                .unwrap_or_else(|| cpu_streams[i].len().min(gpu_streams[i].len()));
            encode_mismatches.push(format!(
                "first_diff={first} of {}",
                cpu_streams[i].len().min(gpu_streams[i].len()),
            ));
            encode_mismatches.push(format!(
                "chunk {}: CPU {} B {}, GPU {} B {}",
                chunks[i].chunk_index,
                cpu_streams[i].len(),
                &sha256(&cpu_streams[i])[..16],
                gpu_streams[i].len(),
                &sha256(&gpu_streams[i])[..16],
            ));
        }
    }
    if !encode_mismatches.is_empty() {
        eprintln!("CPU/Metal streams differ; refusing to report timings:");
        for m in &encode_mismatches {
            eprintln!("  {m}");
        }
        std::process::exit(1);
    }

    // CPU decode of the CPU streams.
    eprintln!("CPU decode: {} threads, warmup {} + {} timed ...", threads, args.warmup, args.iters);
    let mut cpu_decoded = Vec::new();
    let mut cpu_dec_times = Vec::new();
    for round in 0..args.warmup + args.iters {
        let t = Instant::now();
        let parts = parallel::map_indexed(n, threads, |i| {
            decode_cpu_chunk(&chunks[i].arrays, &cpu_streams[i], params)
        });
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if round >= args.warmup {
            cpu_dec_times.push(ms);
            cpu_decoded = parts.concat();
        }
    }

    // Metal decode of the same streams.
    eprintln!("Metal decode: warmup {} + {} timed ...", args.warmup, args.iters);
    let refs: Vec<&[u8]> = cpu_streams.iter().map(|s| s.as_slice()).collect();
    let mut gpu_decoded = Vec::new();
    let mut gpu_dec_times = Vec::new();
    for round in 0..args.warmup + args.iters {
        let t = Instant::now();
        let decoded = metal.decode_chunks(&refs, &flat.palettes, &flat.below, &flat.chunk_sections)?;
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        if round >= args.warmup {
            gpu_dec_times.push(ms);
            gpu_decoded = decoded;
        }
    }

    let decode_mismatches = cpu_decoded
        .iter()
        .zip(gpu_decoded.iter())
        .filter(|(a, b)| a != b)
        .count()
        + cpu_decoded.len().abs_diff(gpu_decoded.len());
    if gpu_decoded != flat.indices {
        eprintln!("Metal decode does not reproduce the input indices");
        std::process::exit(1);
    }
    if cpu_decoded != flat.indices {
        eprintln!("CPU decode does not reproduce the input indices");
        std::process::exit(1);
    }

    let cpu_enc_ms = median(cpu_times.clone());
    let gpu_enc_ms = median(gpu_times.clone());
    let cpu_dec_ms = median(cpu_dec_times.clone());
    let gpu_dec_ms = median(gpu_dec_times.clone());
    let cpu_enc_ns = cpu_enc_ms * 1e6 / total_voxels as f64;
    let gpu_enc_ns = gpu_enc_ms * 1e6 / total_voxels as f64;
    let cpu_dec_ns = cpu_dec_ms * 1e6 / total_voxels as f64;
    let gpu_dec_ns = gpu_dec_ms * 1e6 / total_voxels as f64;
    let cpu_blob = streams_blob(&cpu_streams);
    let gpu_blob = streams_blob(&gpu_streams);
    let stream_sha = sha256(&cpu_blob);
    let decoded_sha = sha256(&flat.indices);
    let total_stream: usize = cpu_streams.iter().map(|s| s.len()).sum();
    let per_chunk_shas: Vec<String> = cpu_streams.iter().map(|s| sha256(s)).collect();

    let cpu = cpu_name();
    let core_count = info.core_count.map_or("?".into(), |c| c.to_string());
    let date = std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%d %H:%M UTC"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();

    println!("input             {}", region_path.display());
    println!(
        "selected chunks   {} of {} codable ({} in region)",
        n, valid_chunks, region_chunks
    );
    println!("sections          {n_sections}");
    println!("voxels            {total_voxels} ({} bits)", total_voxels as u64 * 8);
    println!(
        "params            table_bits={} table_shift={} flags={}",
        params.table_bits, params.table_shift, params.flags
    );
    println!("CPU               {cpu} ({threads} threads)");
    println!(
        "GPU               {} ({} cores, unified memory {}, max {} threads/group)",
        info.name, core_count, info.unified_memory, info.max_threads_per_threadgroup
    );
    println!(
        "encode CPU        {:.2} ms  {:.2} ns/voxel  {:.3} ns/bit",
        cpu_enc_ms, cpu_enc_ns, cpu_enc_ns / 8.0
    );
    println!(
        "encode Metal      {:.2} ms  {:.2} ns/voxel  {:.3} ns/bit  ({:.3}x vs CPU)",
        gpu_enc_ms,
        gpu_enc_ns,
        gpu_enc_ns / 8.0,
        gpu_enc_ms / cpu_enc_ms
    );
    println!(
        "decode CPU        {:.2} ms  {:.2} ns/voxel  {:.3} ns/bit",
        cpu_dec_ms, cpu_dec_ns, cpu_dec_ns / 8.0
    );
    println!(
        "decode Metal      {:.2} ms  {:.2} ns/voxel  {:.3} ns/bit  ({:.3}x vs CPU)",
        gpu_dec_ms,
        gpu_dec_ns,
        gpu_dec_ns / 8.0,
        gpu_dec_ms / cpu_dec_ms
    );
    println!("encode parity     {} chunks, byte-identical streams", n);
    println!("decode parity     CPU == Metal == input ({} bytes differ)", decode_mismatches);
    println!("stream bytes      {total_stream} ({:.4} bits/voxel)", total_stream as f64 * 8.0 / total_voxels as f64);
    println!("stream SHA-256    {stream_sha}");
    println!("decoded SHA-256   {decoded_sha}");

    if let Some(path) = &args.csv {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut f = fs::File::create(path)?;
        writeln!(
            f,
            "chunk_index,sections,voxels,stream_bytes,stream_sha256,cpu_encode_ms,metal_encode_ms,cpu_decode_ms,metal_decode_ms"
        )?;
        for (i, c) in chunks.iter().enumerate() {
            let vox = c.arrays.voxels();
            // Per-chunk timings are measured runs divided by the section share
            // of the batch; the aggregate medians above are exact.
            let share = vox as f64 / total_voxels as f64;
            writeln!(
                f,
                "{},{},{},{},{},{:.4},{:.4},{:.4},{:.4}",
                c.chunk_index,
                c.arrays.section_count(),
                vox,
                cpu_streams[i].len(),
                per_chunk_shas[i],
                cpu_enc_ms * share,
                gpu_enc_ms * share,
                cpu_dec_ms * share,
                gpu_dec_ms * share,
            )?;
        }
        println!("csv               {}", path.display());
    }

    let mut md = String::new();
    md.push_str("# Metal vs CPU voxel-PAQ encode/decode\n\n");
    if !args.tag.is_empty() {
        md.push_str(&format!("{}\n\n", args.tag));
    }
    if !date.is_empty() {
        md.push_str(&format!("Run date: {date}.\n\n"));
    }
    md.push_str(&format!(
        "Input `{}`: {} chunks in the region ({} codable), {} spread across it. \
         Both sides used the default model `table_bits={}`, `table_shift={}`, \
         `weight_shift={}`, `weight_init={}`, `flags={}` and the same per-section \
         arrays (palette indices, palette lengths, below-layer flags, cross-section \
         below layer).\n\n",
        region_path.display(),
        region_chunks,
        valid_chunks,
        n,
        params.table_bits,
        params.table_shift,
        params.weight_shift,
        params.weight_init,
        params.flags,
    ));
    md.push_str(&format!(
        "CPU encode/decode uses {threads} workers with a fresh chunk-scope model per chunk, \
         exactly like `pack --threads {threads}`. Metal uses one GPU thread per chunk with \
         the model tables in shared Metal buffers and the same per-chunk reset. Metal \
         batches up to {max_batch} chunks per dispatch. `{}` timed iterations, `{}` warmup; \
         times below are medians. Metal timings include buffer uploads, the model-reset \
         kernel and readback.\n\n",
        args.iters, args.warmup,
    ));
    md.push_str("## Device\n\n| item | value |\n|---|---|\n");
    md.push_str(&format!("| CPU | {cpu} ({threads} workers) |\n"));
    md.push_str(&format!(
        "| GPU | {} |\n| GPU cores | {} |\n| unified memory | {} |\n| max threads/threadgroup | {} |\n\n",
        info.name, core_count, info.unified_memory, info.max_threads_per_threadgroup
    ));
    md.push_str("## Aggregate\n\n| metric | CPU | Metal | Metal / CPU |\n|---|---:|---:|---:|\n");
    md.push_str(&format!(
        "| encode ms | {:.2} | {:.2} | {:.3}x |\n",
        cpu_enc_ms,
        gpu_enc_ms,
        gpu_enc_ms / cpu_enc_ms
    ));
    md.push_str(&format!(
        "| encode ns/voxel | {:.2} | {:.2} | {:.3}x |\n",
        cpu_enc_ns,
        gpu_enc_ns,
        gpu_enc_ns / cpu_enc_ns
    ));
    md.push_str(&format!(
        "| decode ms | {:.2} | {:.2} | {:.3}x |\n",
        cpu_dec_ms,
        gpu_dec_ms,
        gpu_dec_ms / cpu_dec_ms
    ));
    md.push_str(&format!(
        "| decode ns/voxel | {:.2} | {:.2} | {:.3}x |\n\n",
        cpu_dec_ns,
        gpu_dec_ns,
        gpu_dec_ns / cpu_dec_ns
    ));
    md.push_str(&format!(
        "Sections: {n_sections}; voxels: {total_voxels}. Encoded {} B ({:.4} bits/voxel).\n\n",
        total_stream,
        total_stream as f64 * 8.0 / total_voxels as f64
    ));
    md.push_str("## Parity\n\n");
    md.push_str(&format!(
        "* Encode: all {n} chunks are byte-identical between CPU and Metal.\n"
    ));
    md.push_str(
        "* Decode: CPU and Metal both reproduce the input section indices exactly \
         (no differing bytes), so archive payload parity follows: the Metal backend \
         produces the same per-chunk voxel streams, and the archive container is \
         written by the unchanged CPU code.\n",
    );
    md.push_str(&format!(
        "* Coded payload SHA-256 (length-prefixed per-chunk streams): `{stream_sha}`\n"
    ));
    md.push_str(&format!("* Decoded indices SHA-256: `{decoded_sha}`\n\n"));

    if let Some(path) = &args.md {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::File::create(path)?.write_all(md.as_bytes())?;
        println!("md                {}", path.display());
    } else {
        println!("\n{md}");
    }
    Ok(())
}
