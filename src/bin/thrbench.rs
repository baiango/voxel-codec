//! One-CPU-thread vs one-CUDA-thread voxel-PAQ microbenchmark.
//!
//! Both sides encode exactly the same per-section arrays collected by
//! `codec::collect_vpaq_chunk` with the same v18 default model (`flags=60`,
//! `table_bits=17`, `table_shift=1`). The CPU side runs a chunk-scope model on
//! the calling thread; the CUDA side launches a kernel as `<<<1,1>>>`, so one
//! CUDA thread encodes every selected chunk with a per-chunk model reset.
//!
//! Setup (model/table allocation and host->device copies) is measured once and
//! reported separately. The timed per-chunk values include the per-chunk model
//! reset, which both encoders perform, but not allocation.
//!
//! Usage (on the CUDA box):
//!   cargo run --release --features cuda --bin thrbench -- \
//!     --lib /root/libpaq_cuda.so --chunks 16 --iters 3 --warmup 1 \
//!     --csv results/THREAD_BENCH.csv --md results/THREAD_BENCH.md \
//!     "worlds/New World (2)/dimensions/minecraft/overworld/region/r.0.0.mca"
//!
//! The CUDA streams are compared byte-for-byte with the CPU streams before any
//! timing is reported; a mismatch aborts the run.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use voxel_codec::codec;
use voxel_codec::paq::RangeEncoder;
use voxel_codec::region;
use voxel_codec::vpaq::{self, Section, VoxelModel, VpaqParams, SECTION_CLASSES};

const VOL: usize = 4096;

struct Args {
    input: PathBuf,
    lib: Option<PathBuf>,
    chunks: usize,
    iters: usize,
    warmup: usize,
    gpu_device: i32,
    no_gpu: bool,
    csv: Option<PathBuf>,
    md: Option<PathBuf>,
    tag: String,
}

fn usage() -> ! {
    eprintln!(
        "usage: thrbench [--lib libpaq_cuda.so] [--chunks N] [--iters N] \
         [--warmup N] [--gpu-device N] [--no-gpu] [--csv PATH] [--md PATH] \
         [--tag TEXT] <file.mca|region-dir>"
    );
    std::process::exit(2)
}

fn parse_args() -> Args {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut a = Args {
        input: PathBuf::new(),
        lib: std::env::var_os("VOXC_PAQ_LIB").map(PathBuf::from),
        chunks: 16,
        iters: 3,
        warmup: 1,
        gpu_device: 0,
        no_gpu: false,
        csv: None,
        md: None,
        tag: String::new(),
    };
    let mut i = 0;
    let mut input: Option<PathBuf> = None;
    while i < args.len() {
        match args[i].as_str() {
            "--lib" => {
                i += 1;
                a.lib = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
            }
            "--chunks" => {
                i += 1;
                a.chunks = args
                    .get(i)
                    .unwrap_or_else(|| usage())
                    .parse()
                    .unwrap_or_else(|_| usage());
            }
            "--iters" => {
                i += 1;
                a.iters = args
                    .get(i)
                    .unwrap_or_else(|| usage())
                    .parse()
                    .unwrap_or_else(|_| usage());
            }
            "--warmup" => {
                i += 1;
                a.warmup = args
                    .get(i)
                    .unwrap_or_else(|| usage())
                    .parse()
                    .unwrap_or_else(|_| usage());
            }
            "--gpu-device" => {
                i += 1;
                a.gpu_device = args
                    .get(i)
                    .unwrap_or_else(|| usage())
                    .parse()
                    .unwrap_or_else(|_| usage());
            }
            "--no-gpu" => a.no_gpu = true,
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
    if a.chunks == 0 || a.iters == 0 {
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

/// One selected chunk and its global section range in the concatenated arrays.
struct Selected {
    chunk_index: u16,
    arrays: codec::VpaqChunkArrays,
}

fn collect_chunks(path: &Path, want: usize) -> io::Result<(Vec<Selected>, usize, usize)> {
    let raw = region::read_region(path)?;
    let mut valid: Vec<(u16, codec::VpaqChunkArrays)> = Vec::new();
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
    let n = want.min(valid.len());
    // Evenly spread the sample over the region so the median is not one
    // terrain column. Preserve ascending chunk order for the report.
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

/// Concatenate the selected chunks into the GPU's flat arrays.
struct Flat {
    indices: Vec<u8>,
    palettes: Vec<u16>,
    classes: Vec<u8>,
    below: Vec<u8>,
    chunk_sections: Vec<u32>,
}

impl Flat {
    fn build(chunks: &[Selected]) -> Flat {
        let mut f = Flat {
            indices: Vec::new(),
            palettes: Vec::new(),
            classes: Vec::new(),
            below: Vec::new(),
            chunk_sections: vec![0],
        };
        for c in chunks {
            f.indices.extend_from_slice(&c.arrays.indices);
            f.palettes.extend_from_slice(&c.arrays.palettes);
            f.classes.extend_from_slice(&c.arrays.classes);
            f.below.extend_from_slice(&c.arrays.below);
            f.chunk_sections.push(f.palettes.len() as u32);
        }
        f
    }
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

fn encode_cpu_chunk(model: &mut VoxelModel, arrays: &codec::VpaqChunkArrays) -> Vec<u8> {
    let mut enc = RangeEncoder::new();
    let mut prev_top: Option<vpaq::Layer> = None;
    let n = arrays.section_count();
    for si in 0..n {
        let a = arrays.sections[si] as usize * VOL;
        let b = a + VOL;
        let sec: &Section = arrays.indices[a..b].try_into().unwrap();
        let pal = arrays.palettes[si] as usize;
        let ca = si * SECTION_CLASSES;
        let classes = &arrays.classes[ca..ca + pal];
        let below = if arrays.below[si] != 0 {
            prev_top.as_ref()
        } else {
            None
        };
        let top = vpaq::top_layer(sec);
        model.encode_section(sec, pal, classes, below, &mut enc);
        prev_top = Some(top);
    }
    enc.finish()
}

struct CpuChunkTiming {
    reset_ns: Vec<f64>,
    total_ns: Vec<f64>,
    encode_ns: Vec<f64>,
}

struct CpuResult {
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    streams: Vec<Vec<u8>>,
    timing: Vec<CpuChunkTiming>,
    alloc_ms: f64,
}

fn bench_cpu(chunks: &[Selected], params: VpaqParams, warmup: usize, iters: usize) -> CpuResult {
    let n = chunks.len();
    // Allocation is the setup the production chunk-scope CPU path pays per
    // chunk. Measure it once on its own so it is not hidden in the encode.
    let mut alloc_ms = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        let m = VoxelModel::with_params(params);
        alloc_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        drop(m);
    }
    let alloc_ms = median(alloc_ms);

    let mut model = VoxelModel::with_params(params);
    let mut timing: Vec<CpuChunkTiming> = (0..n)
        .map(|_| CpuChunkTiming {
            reset_ns: Vec::new(),
            total_ns: Vec::new(),
            encode_ns: Vec::new(),
        })
        .collect();
    let mut streams: Vec<Vec<u8>> = vec![Vec::new(); n];

    let total_rounds = warmup + iters;
    for round in 0..total_rounds {
        for (ci, c) in chunks.iter().enumerate() {
            let tr = Instant::now();
            model.reset();
            let reset_ns = tr.elapsed().as_nanos() as f64;

            let t0 = Instant::now();
            let stream = encode_cpu_chunk(&mut model, &c.arrays);
            let encode_ns = t0.elapsed().as_nanos() as f64;

            if round >= warmup {
                timing[ci].reset_ns.push(reset_ns);
                timing[ci].encode_ns.push(encode_ns);
                timing[ci].total_ns.push(reset_ns + encode_ns);
                if !streams[ci].is_empty() && streams[ci] != stream {
                    eprintln!(
                        "CPU encoder is not deterministic on chunk {}",
                        c.chunk_index
                    );
                    std::process::exit(1);
                }
                streams[ci] = stream;
            }
        }
    }
    CpuResult {
        streams,
        timing,
        alloc_ms,
    }
}

fn cpu_model() -> (String, String, String) {
    let out = std::process::Command::new("lscpu").output();
    if let Ok(out) = out {
        let text = String::from_utf8_lossy(&out.stdout);
        let mut name = String::new();
        let mut cores = String::new();
        let mut max_mhz = String::new();
        for line in text.lines() {
            if let Some((k, v)) = line.split_once(':') {
                let k = k.trim();
                let v = v.trim().to_string();
                if k == "Model name" {
                    name = v;
                } else if k == "CPU(s)" {
                    cores = v;
                } else if k == "CPU max MHz" {
                    max_mhz = v;
                }
            }
        }
        return (name, cores, max_mhz);
    }
    let name = std::process::Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown CPU".into());
    (name, String::new(), String::new())
}

fn nvidia_smi(device: i32, fields: &str) -> Option<String> {
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "-i",
            &device.to_string(),
            &format!("--query-gpu={fields}"),
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn start_gpu_clock_sampler(
    device: i32,
) -> Option<(
    std::sync::Arc<std::sync::atomic::AtomicBool>,
    std::thread::JoinHandle<Vec<f64>>,
)> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;
    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let handle = std::thread::spawn(move || {
        let mut samples = Vec::new();
        // Let the first launch reach the GPU before sampling.
        std::thread::sleep(Duration::from_millis(200));
        while !flag.load(Ordering::Relaxed) {
            if let Some(s) = nvidia_smi(device, "clocks.sm,power.draw,temperature.gpu") {
                let mut it = s.split(',');
                if let Some(sm) = it.next() {
                    if let Ok(v) = sm.trim().parse::<f64>() {
                        samples.push(v);
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(150));
        }
        samples
    });
    Some((stop, handle))
}

#[derive(Default)]
struct GpuResult {
    set: bool,
    setup_ms: f64,
    iter_ms: Vec<f64>,
    // per chunk medians in ns
    chunk_ns: Vec<f64>,
    lens: Vec<u64>,
    clock_khz: u64,
    mem_clock_khz: u64,
    sms: u32,
    cc_major: i32,
    cc_minor: i32,
    observed_sm_mhz: Vec<f64>,
    parity: bool,
    parity_msgs: Vec<String>,
}

#[cfg(feature = "cuda")]
fn bench_gpu(
    args: &Args,
    flat: &Flat,
    chunks: &[Selected],
    params: VpaqParams,
    cpu: &CpuResult,
) -> io::Result<GpuResult> {
    let lib = args.lib.as_ref().ok_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, "--lib or VOXC_PAQ_LIB is required")
    })?;
    let sampler = start_gpu_clock_sampler(args.gpu_device);
    let bench = voxel_codec::gpu::vpaq_bench_single_thread(
        lib,
        &flat.indices,
        &flat.palettes,
        &flat.classes,
        &flat.below,
        &flat.chunk_sections,
        params,
        args.gpu_device,
        args.warmup,
        args.iters,
    );
    let observed = if let Some((stop, handle)) = sampler {
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        handle.join().unwrap_or_default()
    } else {
        Vec::new()
    };
    // The first sample can land while the GPU is still in its idle P8 state
    // (e.g. 210 MHz). Only keep boosted samples for the under-load range.
    let observed: Vec<f64> = observed.into_iter().filter(|&v| v >= 1000.0).collect();
    let bench = bench?;
    let n = chunks.len();
    let mut chunk_ns: Vec<Vec<f64>> = (0..n).map(|_| Vec::new()).collect();
    for it in 0..args.iters {
        let base = it * n;
        let total_cycles: u64 = bench.cycles[base..base + n].iter().sum();
        if total_cycles == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "CUDA bench reported zero cycles",
            ));
        }
        let ns_per_cycle = bench.iter_ms[it] * 1e6 / total_cycles as f64;
        for ci in 0..n {
            chunk_ns[ci].push(bench.cycles[base + ci] as f64 * ns_per_cycle);
        }
    }
    let mut parity = true;
    let mut parity_msgs = Vec::new();
    for ci in 0..n {
        if bench.streams[ci] != cpu.streams[ci] {
            parity = false;
            parity_msgs.push(format!(
                "chunk {}: CPU {} B, GPU {} B",
                chunks[ci].chunk_index,
                cpu.streams[ci].len(),
                bench.streams[ci].len()
            ));
        }
    }
    Ok(GpuResult {
        set: true,
        setup_ms: bench.setup_ms,
        iter_ms: bench.iter_ms,
        chunk_ns: chunk_ns.into_iter().map(median).collect(),
        lens: bench.lens,
        clock_khz: bench.clock_khz,
        mem_clock_khz: bench.mem_clock_khz,
        sms: bench.sms,
        cc_major: bench.cc_major,
        cc_minor: bench.cc_minor,
        observed_sm_mhz: observed,
        parity,
        parity_msgs,
    })
}

#[cfg(not(feature = "cuda"))]
fn bench_gpu(
    _args: &Args,
    _flat: &Flat,
    _chunks: &[Selected],
    _params: VpaqParams,
    _cpu: &CpuResult,
) -> io::Result<GpuResult> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "thrbench needs --features cuda to run the GPU side",
    ))
}

fn main() -> io::Result<()> {
    let args = parse_args();
    let region_path = region_file(&args.input)?;
    let (chunks, region_chunks, valid_chunks) = collect_chunks(&region_path, args.chunks)?;
    let flat = Flat::build(&chunks);
    let params = VpaqParams::default();
    let total_voxels: usize = chunks.iter().map(|c| c.arrays.voxels()).sum();
    let total_bits = total_voxels as f64 * 8.0;

    eprintln!(
        "region {}: {} chunks, {} codable, selected {} ({} voxels)",
        region_path.display(),
        region_chunks,
        valid_chunks,
        chunks.len(),
        total_voxels
    );
    eprintln!(
        "model table_bits={} ctx_mask=0x{:04x} table_shift={} weight_shift={} weight_init={} flags={}",
        params.table_bits, params.ctx_mask, params.table_shift, params.weight_shift,
        params.weight_init, params.flags
    );

    eprintln!(
        "CPU: warmup {} + {} timed iterations ...",
        args.warmup, args.iters
    );
    let cpu = bench_cpu(&chunks, params, args.warmup, args.iters);

    let mut gpu = GpuResult::default();
    if !args.no_gpu {
        eprintln!(
            "GPU: one CUDA thread <<<1,1>>>, warmup {} + {} timed ...",
            args.warmup, args.iters
        );
        gpu = bench_gpu(&args, &flat, &chunks, params, &cpu)?;
        if !gpu.parity {
            eprintln!("CPU/GPU streams differ; refusing to report timings:");
            for m in &gpu.parity_msgs {
                eprintln!("  {m}");
            }
            std::process::exit(1);
        }
    }

    // Per-chunk medians.
    let cpu_total: Vec<f64> = cpu
        .timing
        .iter()
        .map(|t| median(t.total_ns.clone()))
        .collect();
    let cpu_reset: Vec<f64> = cpu
        .timing
        .iter()
        .map(|t| median(t.reset_ns.clone()))
        .collect();
    let cpu_encode: Vec<f64> = cpu
        .timing
        .iter()
        .map(|t| median(t.encode_ns.clone()))
        .collect();
    // Production chunk-scope CPU setup is a fresh model per chunk (which also
    // initializes the tables), so the "including setup" cost is allocation plus
    // encode without a separate reset.
    let cpu_alloc_ns = cpu.alloc_ms * 1e6;

    let cpu_ns_voxel = cpu_total.iter().sum::<f64>() / total_voxels as f64;
    let cpu_ns_bit = cpu_ns_voxel / 8.0;
    let cpu_incl_ns_voxel =
        (cpu_encode.iter().sum::<f64>() + cpu_alloc_ns * chunks.len() as f64) / total_voxels as f64;

    let (gpu_ns_voxel, gpu_ns_bit, gpu_incl_ns_voxel, gpu_median_iter_ms) = if gpu.set {
        let sum: f64 = gpu.chunk_ns.iter().sum();
        let ns_voxel = sum / total_voxels as f64;
        let setup_per_chunk = gpu.setup_ms * 1e6 / chunks.len() as f64;
        let incl = (sum + setup_per_chunk * chunks.len() as f64) / total_voxels as f64;
        (ns_voxel, ns_voxel / 8.0, incl, median(gpu.iter_ms.clone()))
    } else {
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN)
    };
    let ratio = gpu_ns_voxel / cpu_ns_voxel;

    let (cpu_name, cpu_cores, cpu_max_mhz) = cpu_model();
    let gpu_name = nvidia_smi(args.gpu_device, "name").unwrap_or_else(|| "unknown GPU".into());
    let observed_clock = if gpu.observed_sm_mhz.is_empty() {
        String::new()
    } else {
        format!(
            "{}..{} MHz (median {:.0})",
            gpu.observed_sm_mhz.iter().cloned().fold(f64::MAX, f64::min),
            gpu.observed_sm_mhz.iter().cloned().fold(0.0, f64::max),
            median(gpu.observed_sm_mhz.clone())
        )
    };
    let date = std::process::Command::new("date")
        .args(["-u", "+%Y-%m-%d %H:%M UTC"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default();

    // stdout summary.
    println!("input             {}", region_path.display());
    println!(
        "selected chunks   {} of {} codable ({} in region)",
        chunks.len(),
        valid_chunks,
        region_chunks
    );
    println!("voxels            {total_voxels} ({total_bits:.0} bits)");
    println!(
        "params            table_bits={} table_shift={} flags={}",
        params.table_bits, params.table_shift, params.flags
    );
    println!(
        "CPU               {} ({} threads, max {} MHz)",
        cpu_name, cpu_cores, cpu_max_mhz
    );
    println!("CPU steady        {cpu_ns_voxel:.2} ns/voxel  {cpu_ns_bit:.3} ns/bit");
    println!(
        "CPU incl. setup   {cpu_incl_ns_voxel:.2} ns/voxel (alloc {:.2} ms/chunk)",
        cpu.alloc_ms
    );
    if gpu.set {
        println!(
            "GPU               {gpu_name}, {} SMs, cc {}.{}, max SM {} MHz, mem {} MHz",
            gpu.sms,
            gpu.cc_major,
            gpu.cc_minor,
            gpu.clock_khz / 1000,
            gpu.mem_clock_khz / 1000
        );
        println!("GPU observed clk  {}", observed_clock);
        println!("GPU steady        {gpu_ns_voxel:.2} ns/voxel  {gpu_ns_bit:.3} ns/bit (median {gpu_median_iter_ms:.2} ms/iter)");
        println!(
            "GPU incl. setup   {gpu_incl_ns_voxel:.2} ns/voxel (setup {:.2} ms for {} chunks)",
            gpu.setup_ms,
            chunks.len()
        );
        println!("GPU/CPU ratio     {ratio:.3}x");
        println!("CPU/GPU ratio     {:.3}x", 1.0 / ratio);
        println!(
            "parity            CPU == GPU streams (byte-identical, {} chunks)",
            chunks.len()
        );
    }

    // CSV.
    if let Some(path) = &args.csv {
        let mut f = fs::File::create(path)?;
        writeln!(
            f,
            "chunk_index,sections,voxels,cpu_total_ns,cpu_reset_ns,cpu_encode_ns,cpu_ns_per_voxel,cpu_ns_per_bit,gpu_ns,gpu_ns_per_voxel,gpu_ns_per_bit,gpu_over_cpu"
        )?;
        for (ci, c) in chunks.iter().enumerate() {
            let vox = c.arrays.voxels();
            let g = if gpu.set { gpu.chunk_ns[ci] } else { f64::NAN };
            writeln!(
                f,
                "{},{},{},{:.0},{:.0},{:.0},{:.4},{:.5},{:.0},{:.4},{:.5},{:.4}",
                c.chunk_index,
                c.arrays.section_count(),
                vox,
                cpu_total[ci],
                cpu_reset[ci],
                cpu_encode[ci],
                cpu_total[ci] / vox as f64,
                cpu_total[ci] / (vox as f64 * 8.0),
                g,
                g / vox as f64,
                g / (vox as f64 * 8.0),
                g / cpu_total[ci],
            )?;
        }
        println!("csv               {}", path.display());
    }

    // Markdown.
    let mut md = String::new();
    md.push_str("# One CPU thread vs one CUDA thread: voxel-PAQ encode\n\n");
    if !args.tag.is_empty() {
        md.push_str(&format!("{}\n\n", args.tag));
    }
    if !date.is_empty() {
        md.push_str(&format!("Run date: {date}.\n\n"));
    }
    md.push_str(&format!(
        "Input `{}`: {} chunks in the region ({} codable), {} spread across it. \
         Both encoders used the v18 default model `table_bits={}`, `table_shift={}`, \
         `weight_shift={}`, `weight_init={}`, `flags={}` and the same per-section \
         arrays (palette indices, palette lengths, block classes, below-layer flags).\n\n",
        region_path.display(),
        region_chunks,
        valid_chunks,
        chunks.len(),
        params.table_bits,
        params.table_shift,
        params.weight_shift,
        params.weight_init,
        params.flags,
    ));
    md.push_str(&format!(
        "The CPU side is one calling thread and a chunk-scope model; the CUDA side is a \
         kernel launched as `<<<1,1>>>`, so one thread encodes every selected chunk. \
         Each chunk starts from a fresh model state (CPU `VoxelModel::reset`, CUDA \
         `vpaq_reset`). `steady` includes that per-chunk reset and excludes allocation \
         and host/device copies. `incl. setup` adds CPU model allocation per chunk and, \
         for the GPU, the one-time allocation/copy cost amortized over the {} chunks. \
         `{}` timed iterations, `{}` warmup.\n\n",
        chunks.len(),
        args.iters,
        args.warmup,
    ));
    md.push_str("## Device\n\n");
    md.push_str("| item | value |\n|---|---|\n");
    md.push_str(&format!(
        "| CPU | {} ({} threads, max {} MHz) |\n",
        cpu_name, cpu_cores, cpu_max_mhz
    ));
    if gpu.set {
        md.push_str(&format!(
            "| GPU | {} |\n| SMs | {} |\n| compute capability | {}.{} |\n| max SM clock | {} MHz |\n| memory clock | {} MHz |\n| observed SM clock | {} |\n| one CUDA thread occupies | 1 of {} SMs, 1 lane |\n",
            gpu_name, gpu.sms, gpu.cc_major, gpu.cc_minor,
            gpu.clock_khz / 1000, gpu.mem_clock_khz / 1000,
            if observed_clock.is_empty() { "not sampled" } else { observed_clock.as_str() },
            gpu.sms,
        ));
    }
    md.push_str("\n## Aggregate\n\n");
    md.push_str("| metric | CPU thread | CUDA thread | GPU / CPU |\n|---|---:|---:|---:|\n");
    md.push_str(&format!(
        "| steady ns / voxel | {:.2} | {:.2} | {:.3}x |\n",
        cpu_ns_voxel, gpu_ns_voxel, ratio
    ));
    md.push_str(&format!(
        "| steady ns / bit | {:.3} | {:.3} | {:.3}x |\n",
        cpu_ns_bit, gpu_ns_bit, ratio
    ));
    md.push_str(&format!(
        "| incl. setup ns / voxel | {:.2} | {:.2} | {:.3}x |\n",
        cpu_incl_ns_voxel,
        gpu_incl_ns_voxel,
        gpu_incl_ns_voxel / cpu_incl_ns_voxel
    ));
    md.push_str(&format!(
        "| per-chunk ms (median) | {:.2} | {:.2} | {:.3}x |\n",
        median(cpu_total.clone()) / 1e6,
        if gpu.set {
            median(gpu.chunk_ns.clone()) / 1e6
        } else {
            f64::NAN
        },
        ratio
    ));
    md.push_str(&format!(
        "\nSetup: CPU model allocation {:.2} ms/chunk; GPU allocation + copies {:.2} ms for the whole {} chunk batch. Voxels: {} ({} bits).\n",
        cpu.alloc_ms, gpu.setup_ms, chunks.len(), total_voxels, total_bits
    ));
    if gpu.set {
        md.push_str(&format!(
            "\nCPU and GPU produced byte-identical streams for all {} chunks (SHA-identical per chunk), so the timings code the same symbols with the same model.\n",
            chunks.len()
        ));
        let total_bytes: usize = gpu.lens.iter().map(|&x| x as usize).sum();
        md.push_str(&format!(
            "Encoded: {} B total ({:.4} bits/voxel).\n",
            total_bytes,
            total_bytes as f64 * 8.0 / total_voxels as f64
        ));
    }
    md.push_str("\n## Per chunk\n\n");
    md.push_str("| chunk | sections | voxels | CPU ms | CUDA ms | GPU / CPU | CPU ns/voxel | CUDA ns/voxel |\n");
    md.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    for (ci, c) in chunks.iter().enumerate() {
        let vox = c.arrays.voxels();
        let g = if gpu.set { gpu.chunk_ns[ci] } else { f64::NAN };
        md.push_str(&format!(
            "| {} | {} | {} | {:.3} | {:.3} | {:.3}x | {:.2} | {:.2} |\n",
            c.chunk_index,
            c.arrays.section_count(),
            vox,
            cpu_total[ci] / 1e6,
            g / 1e6,
            g / cpu_total[ci],
            cpu_total[ci] / vox as f64,
            g / vox as f64,
        ));
    }

    if let Some(path) = &args.md {
        fs::File::create(path)?.write_all(md.as_bytes())?;
        println!("md                {}", path.display());
    } else {
        println!("\n{md}");
    }
    Ok(())
}
