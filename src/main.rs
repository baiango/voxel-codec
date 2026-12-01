use std::path::{Path, PathBuf};
use std::process::ExitCode;

use voxel_codec::codec::{
    self, Options, PaqScope, SearchSched, SkeletonCoder, Stats, SKEL_CATEGORIES,
    SKEL_CATEGORY_NAMES,
};
#[cfg(feature = "cuda")]
use voxel_codec::gpu::GpuMode;
use voxel_codec::region;

fn human(n: usize) -> String {
    if n >= 1_000_000_000 {
        format!("{:.2} GB", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.2} MB", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1} KB", n as f64 / 1e3)
    } else {
        format!("{n} B")
    }
}

fn pct(a: usize, b: usize) -> String {
    if b == 0 {
        "-".into()
    } else {
        format!("{:.1}%", 100.0 * a as f64 / b as f64)
    }
}

fn coder_name(o: Options) -> String {
    let scope = match o.paq_scope {
        PaqScope::Chunk => "voxel-aware PAQ, one model per Minecraft chunk",
        PaqScope::Region => "voxel-aware PAQ, one model per region",
    };
    let skeleton = match o.skeleton {
        SkeletonCoder::Zlib => "zlib skeleton",
        SkeletonCoder::Paq => "paq skeleton",
        SkeletonCoder::Xz => "xz skeleton",
    };
    format!("{scope}; {skeleton}")
}

fn report(stats: &Stats, opts: Options) {
    println!("coder             {}", coder_name(opts));
    println!(
        "threads           {}",
        if opts.threads == 0 {
            "1 (serial)".to_string()
        } else {
            opts.threads
                .min(std::thread::available_parallelism().map_or(1, |n| n.get()))
                .to_string()
        }
    );
    if let Some(p) = stats.vpaq_params {
        println!(
            "vpaq model        table=2^{} ctx=0x{:04x} table_shift={} weight_shift={} init={} flags={}",
            p.table_bits, p.ctx_mask, p.table_shift, p.weight_shift, p.weight_init, p.flags
        );
    }
    println!("regions           {}", stats.regions);
    println!("chunks            {}", stats.chunks);
    println!("NBT decompressed  {}", human(stats.nbt_bytes));
    println!("region files      {}", human(stats.region_files));
    println!("zlib payloads     {}", human(stats.on_disk_payload));
    println!(
        "archive           {} ({})",
        human(stats.archive_bytes),
        pct(stats.archive_bytes, stats.region_files)
    );
    if stats.archive_bytes > 0 {
        println!(
            "vs region files   {:.2}x smaller",
            stats.region_files as f64 / stats.archive_bytes as f64
        );
        println!(
            "vs zlib payload   {:.2}x smaller",
            stats.on_disk_payload as f64 / stats.archive_bytes as f64
        );
    }
    if stats.chunks > 0 {
        println!("skeleton (NBT)    {}", human(stats.skeleton_bytes));
        println!("skeleton (coded)  {}", human(stats.skeleton_zlib_bytes));
        if stats.skeleton_token_bytes > 0 {
            println!(
                "skeleton token    {} raw (xz + ntok)",
                human(stats.skeleton_token_bytes)
            );
        }
        let palette_detail = if stats.palette_ppmd_order > 0 {
            let token = if stats.palette_token_bytes > 0 {
                format!(", token {}", human(stats.palette_token_bytes))
            } else {
                String::new()
            };
            format!(
                " order {}, mem {} MiB{}",
                stats.palette_ppmd_order,
                stats.palette_ppmd_mem / (1 << 20),
                token
            )
        } else {
            String::new()
        };
        println!(
            "palette stream    {} raw -> {} coded ({}{})",
            human(stats.palette_raw_bytes),
            human(stats.palette_stream_bytes),
            stats.palette_coder.map(|c| c.name()).unwrap_or("none"),
            palette_detail
        );
        let biome_detail = if stats.biome_ppmd_order > 0 {
            let token = if stats.biome_token_bytes > 0 {
                format!(", token {}", human(stats.biome_token_bytes))
            } else {
                String::new()
            };
            format!(
                " order {}, mem {} MiB{}",
                stats.biome_ppmd_order,
                stats.biome_ppmd_mem / (1 << 20),
                token
            )
        } else {
            String::new()
        };
        println!(
            "biome stream      {} raw -> {} coded ({}{})",
            human(stats.biome_raw_bytes),
            human(stats.biome_stream_bytes),
            stats.biome_coder.map(|c| c.name()).unwrap_or("none"),
            biome_detail
        );
        for cat in 0..SKEL_CATEGORIES {
            println!(
                "  {:<15} {:>10} raw  {:>10} coded",
                SKEL_CATEGORY_NAMES[cat],
                human(stats.skeleton_cat_raw[cat]),
                human(stats.skeleton_cat_coded[cat])
            );
        }
        if stats.heightmap_omitted_chunks + stats.heightmap_kept_chunks > 0 {
            println!(
                "heightmap omit    {}/{} chunks, {} raw saved (map {})",
                stats.heightmap_omitted_chunks,
                stats.heightmap_omitted_chunks + stats.heightmap_kept_chunks,
                human(stats.heightmap_saved_bytes),
                human(stats.heightmap_map_bytes)
            );
            println!(
                "heightmap residual {} exceptions, {} raw -> {} coded",
                stats.heightmap_mismatch_values,
                human(stats.heightmap_residual_raw_bytes),
                human(stats.heightmap_residual_bytes)
            );
        }
        if stats.light_omitted_chunks + stats.light_kept_chunks > 0 {
            println!(
                "light omit        {}/{} chunks, {} raw saved",
                stats.light_omitted_chunks,
                stats.light_omitted_chunks + stats.light_kept_chunks,
                human(stats.light_saved_bytes)
            );
            println!(
                "light residual    {} exceptions (block {}, sky {}), {} raw -> {} coded",
                stats.light_mismatch_values,
                stats.light_block_mismatch_values,
                stats.light_sky_mismatch_values,
                human(stats.light_residual_raw_bytes),
                human(stats.light_residual_bytes)
            );
            println!(
                "light manifest    {} raw -> {} coded",
                human(stats.light_manifest_raw_bytes),
                human(stats.light_manifest_bytes)
            );
        }
        println!("voxel stream      {}", human(stats.vpaq_stream_bytes));
    }
    if stats.encode_ms > 0.0 {
        println!("encode            {:.0} ms", stats.encode_ms);
    }
    if stats.decode_ms > 0.0 {
        println!("decode            {:.0} ms", stats.decode_ms);
    }
}

fn write_csv(path: &Option<PathBuf>, rec: &voxel_codec::csv::Record<'_>) {
    let Some(path) = path else {
        return;
    };
    if let Err(e) = voxel_codec::csv::append(path, rec) {
        eprintln!("warning: cannot append {}: {e}", path.display());
    }
}

fn search_run(
    searched_chunks: usize,
    search_configs: usize,
    search_seed: u64,
    archive_bytes: usize,
    encode_ms: f64,
    search_ms: f64,
    decode_ms: f64,
    mismatches: usize,
) -> voxel_codec::csv::SearchRun {
    voxel_codec::csv::SearchRun {
        searched_chunks,
        search_configs,
        search_seed,
        archive_bytes,
        encode_ms,
        search_ms,
        decode_ms,
        mismatches,
    }
}

/// Append the used-model search CSV (default): one row per selected model,
/// zero-win candidates omitted.
#[allow(clippy::too_many_arguments)]
fn write_used_csv(
    path: &Option<PathBuf>,
    command: &str,
    input: &Path,
    candidates: &[codec::CandidateStat],
    winners: &[codec::WinnerStat],
    run: voxel_codec::csv::SearchRun,
) {
    let Some(path) = path else {
        return;
    };
    if candidates.is_empty() {
        return;
    }
    let rows = voxel_codec::csv::used_models(command, input, candidates, winners, run);
    if let Err(e) = voxel_codec::csv::append_used_models(path, &rows) {
        eprintln!("warning: cannot append {}: {e}", path.display());
    }
}

/// Append the optional full-candidate CSV: every tested candidate plus each
/// distinct final winner.
#[allow(clippy::too_many_arguments)]
fn write_search_csv(
    path: &Option<PathBuf>,
    command: &str,
    input: &Path,
    candidates: &[codec::CandidateStat],
    winners: &[codec::WinnerStat],
    searched: usize,
    configs: usize,
    seed: u64,
) {
    let Some(path) = path else {
        return;
    };
    if candidates.is_empty() {
        return;
    }
    let mut rows = Vec::with_capacity(candidates.len() + winners.len());
    for c in candidates {
        rows.push(voxel_codec::csv::SearchRecord {
            command,
            input,
            row_type: "candidate",
            candidate_id: Some(c.id),
            params: c.params,
            coded_bytes: Some(c.bytes),
            chunks: c.wins,
            cpu_only: c.cpu_only,
            searched_chunks: searched,
            search_configs: configs,
            search_seed: seed,
        });
    }
    for w in winners {
        rows.push(voxel_codec::csv::SearchRecord {
            command,
            input,
            row_type: "winner",
            candidate_id: w.candidate_id,
            params: w.params,
            coded_bytes: None,
            chunks: w.chunks,
            cpu_only: w.params.flags & voxel_codec::vpaq::CPU_ONLY_FLAGS != 0,
            searched_chunks: searched,
            search_configs: configs,
            search_seed: seed,
        });
    }
    if let Err(e) = voxel_codec::csv::append_search(path, &rows) {
        eprintln!("warning: cannot append {}: {e}", path.display());
    }
}

fn params_line(p: voxel_codec::vpaq::VpaqParams) -> String {
    format!(
        "flags={} table=2^{} ctx=0x{:04x} table_shift={} weight_shift={} init={}",
        p.flags, p.table_bits, p.ctx_mask, p.table_shift, p.weight_shift, p.weight_init
    )
}

fn report_search(r: &codec::SearchReport) {
    println!("configs           {}", r.configs.len());
    println!("chunks            {} ({} searched)", r.units, r.searched);
    println!("seed              0x{:x}", r.seed);
    println!("search            {:.0} ms", r.search_ms);
    println!("baseline          {}", params_line(r.baseline));
    println!(
        "{:>3} {:>9} {:>12} {:>8}  params",
        "id", "kind", "bytes", "wins"
    );
    let mut never = 0usize;
    for c in &r.candidates {
        if c.wins == 0 {
            never += 1;
        }
        println!(
            "{:>3} {:>9} {:>12} {:>8}  {}",
            c.id,
            if c.cpu_only { "cpu-only" } else { "gpu" },
            c.bytes,
            c.wins,
            params_line(c.params)
        );
    }
    println!(
        "never won         {}/{} candidates",
        never,
        r.candidates.len()
    );
    println!("winners (final per-chunk choice)");
    for w in &r.winner_distribution {
        println!(
            "  {:>6} chunks  id={}  {}",
            w.chunks,
            w.candidate_id
                .map(|id| id.to_string())
                .unwrap_or_else(|| "baseline".into()),
            params_line(w.params)
        );
    }
}

fn usage() {
    eprintln!(
        "voxel-codec -- structure-aware lossless codec for Minecraft Java worlds\n\
         \n\
         The whole world is packed into one archive; regions share the NBT\n\
         skeleton stream. Use --paq-scope region to give each region its own PAQ\n\
         model and stream.\n\
         \n\
         USAGE:\n\
         \x20 voxel-codec pack   <region-dir|file.mca> <out.voxc> [options]\n\
         \x20 voxel-codec unpack <archive.voxc> <out-region-dir>\n\
         \x20 voxel-codec verify <region-dir|file.mca> [options]\n\
         \x20 voxel-codec compare <region-dir> <decoded-dir>\n\
         \x20 voxel-codec stat   <region-dir|file.mca>\n\
         \x20 voxel-codec search <region-dir|file.mca> [options]\n\
         \x20 voxel-codec dump   <region-dir|file.mca> <boxes.bin>\n\
         \x20 voxel-codec dump-nbt <region-dir|file.mca> <nbt.bin>\n\
         \x20 voxel-codec vpaq-stat <region-dir|file.mca>\n\
         \x20 voxel-codec gpu-search <boxes.bin> --lib <libpaq_cuda.so> [options]\n\
         \n\
         OPTIONS:\n\
         \x20 --coder vpaq              entropy coder (voxel-aware PAQ)\n\
         \x20 --paq-scope chunk|region   PAQ model reset per chunk or per region\n\
         \x20                            (default chunk)\n\
         \x20 --skeleton zlib|xz|paq    codec for non-voxel NBT (default xz;\n\
         \x20                            xz also tries an NBT token stream)\n\
         \x20 --gpu-lib <libpaq_cuda.so>  use CUDA for voxel-PAQ encode/decode/search\n\
         \x20 --gpus <n>                devices to use for --gpu-lib (default 1)\n\
         \x20 --vpaq-search <n>         configs per chunk (default 16, 0 off)\n\
         \x20 --vpaq-search-units <n>   limit chunks searched (default 0 = whole world)\n\
         \x20 --vpaq-search-sched <s>   queue (global atomic job queue, default) or\n\
         \x20                            static (pre-assigned chunk ranges)\n\
         \x20 --vpaq-params <k=v,...>   set table_bits,ctx_mask,table_shift,weight_shift,weight_init,flags\n\
         \x20                            flags bits: 1 APM, 2 class mixer, 4 counts,\n\
         \x20                            8 hash tags, 16 indirect, 32 occupancy,\n\
         \x20                            64 match, 128 two-stage SSE, 256 gradient,\n\
         \x20                            512 block class, 1024 histogram\n\
         \x20                            (default flags=60, table_shift=1)\n\
         \x20                            all flags are supported on the GPU\n\
         \x20 --threads <n>             CPU workers for pack/unpack (default cores, 0 serial)\n\
         \x20 --csv <path>              append one CSV row per pack/unpack/verify run\n\
         \x20                            (or set VOXC_CSV)\n\
         \x20 --search-csv <path>       append one row per used PAQ model (zero-win\n\
         \x20                            search candidates omitted; VOXC_SEARCH_CSV)\n\
         \x20 --search-all-csv <path>   also append every candidate and winner row\n\
         \x20                            (optional; VOXC_SEARCH_ALL_CSV)"
    );
}

fn parse_vpaq_params(
    v: &str,
    mut p: voxel_codec::vpaq::VpaqParams,
) -> Result<voxel_codec::vpaq::VpaqParams, String> {
    for item in v.split(',') {
        let (k, val) = item
            .split_once('=')
            .ok_or_else(|| format!("bad vpaq param {item}"))?;
        let n: i64 = val.parse().map_err(|_| format!("bad value for {k}"))?;
        match k {
            "table_bits" => p.table_bits = n as u8,
            "ctx_mask" => p.ctx_mask = n as u16,
            "table_shift" => p.table_shift = n as u8,
            "weight_shift" => p.weight_shift = n as u8,
            "weight_init" => p.weight_init = n as i32,
            "flags" => p.flags = n as u16,
            _ => return Err(format!("unknown vpaq param {k}")),
        }
    }
    if !p.validate() {
        return Err("invalid voxel-PAQ parameters".into());
    }
    Ok(p)
}

fn parse_options(
    args: &[String],
) -> Result<
    (
        Options,
        Option<PathBuf>,
        Option<PathBuf>,
        Option<PathBuf>,
        Vec<String>,
    ),
    String,
> {
    let mut opts = Options::default();
    let mut csv = None;
    let mut search_csv = None;
    let mut search_all_csv = None;
    let mut pos = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--csv" => {
                i += 1;
                let v = args.get(i).ok_or("--csv needs a path")?;
                csv = Some(PathBuf::from(v));
            }
            "--search-csv" => {
                i += 1;
                let v = args.get(i).ok_or("--search-csv needs a path")?;
                search_csv = Some(PathBuf::from(v));
            }
            "--search-all-csv" => {
                i += 1;
                let v = args.get(i).ok_or("--search-all-csv needs a path")?;
                search_all_csv = Some(PathBuf::from(v));
            }
            "--coder" => {
                i += 1;
                let v = args.get(i).ok_or("--coder needs vpaq")?;
                if v != "vpaq" {
                    return Err(format!("unknown coder {v} (only vpaq is supported)"));
                }
            }
            "--paq-scope" => {
                i += 1;
                let v = args.get(i).ok_or("--paq-scope needs chunk|region")?;
                opts.paq_scope = match v.as_str() {
                    "chunk" => PaqScope::Chunk,
                    "region" => PaqScope::Region,
                    _ => return Err(format!("unknown PAQ scope {v}")),
                };
            }
            "--vpaq-search" => {
                i += 1;
                let v = args.get(i).ok_or("--vpaq-search needs a number")?;
                opts.vpaq_search = v.parse().map_err(|_| "bad --vpaq-search")?;
            }
            "--vpaq-search-chunks" | "--vpaq-search-units" => {
                i += 1;
                let v = args.get(i).ok_or("--vpaq-search-units needs a number")?;
                opts.vpaq_search_chunks = v.parse().map_err(|_| "bad --vpaq-search-units")?;
            }
            "--vpaq-search-sched" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or("--vpaq-search-sched needs static|queue")?;
                opts.vpaq_search_sched = match v.as_str() {
                    "queue" => SearchSched::Queue,
                    "static" => SearchSched::Static,
                    _ => return Err(format!("unknown search scheduler {v}")),
                };
            }
            "--vpaq-params" => {
                i += 1;
                let v = args.get(i).ok_or("--vpaq-params needs k=v,...")?;
                opts.vpaq_params = parse_vpaq_params(v, opts.vpaq_params)?;
                opts.vpaq_search = 0;
            }
            "--gpu-lib" => {
                i += 1;
                let v = args.get(i).ok_or("--gpu-lib needs a path")?;
                std::env::set_var("VOXC_PAQ_LIB", v);
                opts.gpu = true;
            }
            "--gpus" => {
                i += 1;
                let v = args.get(i).ok_or("--gpus needs a number")?;
                std::env::set_var("VOXC_GPUS", v);
            }
            "--threads" => {
                i += 1;
                let v = args.get(i).ok_or("--threads needs a number")?;
                opts.threads = v.parse().map_err(|_| "bad --threads")?;
            }
            "--skeleton" => {
                i += 1;
                let v = args.get(i).ok_or("--skeleton needs zlib|paq")?;
                opts.skeleton = match v.as_str() {
                    "zlib" => SkeletonCoder::Zlib,
                    "xz" => SkeletonCoder::Xz,
                    "paq" => SkeletonCoder::Paq,
                    _ => return Err(format!("unknown skeleton coder {v}")),
                };
            }
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            s => pos.push(s.to_string()),
        }
        i += 1;
    }
    Ok((opts, csv, search_csv, search_all_csv, pos))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
        return ExitCode::FAILURE;
    }
    let cmd = args[0].clone();
    #[cfg(feature = "cuda")]
    if cmd == "gpu-search" {
        return match run_gpu_search(&args[1..]) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if cmd == "gpu-search" {
        eprintln!("gpu-search needs a build with --features cuda");
        return ExitCode::FAILURE;
    }
    let (opts, csv, search_csv, search_all_csv, pos) = match parse_options(&args[1..]) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("error: {e}");
            usage();
            return ExitCode::FAILURE;
        }
    };
    // A path from --csv wins; otherwise benchmark scripts can export VOXC_CSV.
    let csv_path = csv.or_else(|| std::env::var_os("VOXC_CSV").map(PathBuf::from));
    let search_csv_path =
        search_csv.or_else(|| std::env::var_os("VOXC_SEARCH_CSV").map(PathBuf::from));
    let search_all_csv_path =
        search_all_csv.or_else(|| std::env::var_os("VOXC_SEARCH_ALL_CSV").map(PathBuf::from));

    let result = match cmd.as_str() {
        "pack" => {
            if pos.len() != 2 {
                usage();
                return ExitCode::FAILURE;
            }
            let input = PathBuf::from(&pos[0]);
            let out = PathBuf::from(&pos[1]);
            codec::pack(&input, &out, opts).map(|s| {
                report(&s, opts);
                write_csv(
                    &csv_path,
                    &voxel_codec::csv::Record::from_stats("pack", &input, Some(&out), opts, &s, 0),
                );
                write_used_csv(
                    &search_csv_path,
                    "pack",
                    &input,
                    &s.search_candidates,
                    &s.winner_distribution,
                    search_run(
                        s.search_units,
                        s.search_configs as usize,
                        s.search_seed,
                        s.archive_bytes,
                        s.encode_ms,
                        s.search_ms,
                        s.decode_ms,
                        0,
                    ),
                );
                write_search_csv(
                    &search_all_csv_path,
                    "pack",
                    &input,
                    &s.search_candidates,
                    &s.winner_distribution,
                    s.search_units,
                    s.search_configs as usize,
                    s.search_seed,
                );
            })
        }
        "unpack" => {
            if pos.len() != 2 {
                usage();
                return ExitCode::FAILURE;
            }
            let input = PathBuf::from(&pos[0]);
            let out = PathBuf::from(&pos[1]);
            codec::unpack(&input, &out, opts).map(|s| {
                println!("regions           {}", s.regions);
                println!("chunks            {}", s.chunks);
                println!("archive           {}", human(s.archive_bytes));
                println!("NBT decompressed  {}", human(s.nbt_bytes));
                println!("decode            {:.0} ms", s.decode_ms);
                write_csv(
                    &csv_path,
                    &voxel_codec::csv::Record::from_stats(
                        "unpack",
                        &input,
                        Some(&input),
                        opts,
                        &s,
                        0,
                    ),
                );
            })
        }
        "compare" => {
            if pos.len() != 2 {
                usage();
                return ExitCode::FAILURE;
            }
            let input = PathBuf::from(&pos[0]);
            let decoded = PathBuf::from(&pos[1]);
            codec::compare(&input, &decoded).map(|r| {
                println!("files             {}", r.files);
                println!("chunks            {}", r.chunks);
                println!("NBT bytes         {}", human(r.nbt_bytes));
                println!(
                    "mismatches        {}{}",
                    r.mismatches,
                    if r.mismatches == 0 {
                        "  (byte-exact)"
                    } else {
                        ""
                    }
                );
                if r.mismatches != 0 {
                    std::process::exit(1);
                }
            })
        }
        "verify" => {
            if pos.len() != 1 {
                usage();
                return ExitCode::FAILURE;
            }
            let input = PathBuf::from(&pos[0]);
            codec::verify(&input, opts).map(|r| {
                println!("coder             {}", coder_name(opts));
                if let Some(p) = r.vpaq_params {
                    println!(
                        "vpaq model        table=2^{} ctx=0x{:04x} table_shift={} weight_shift={} init={} flags={}",
                        p.table_bits, p.ctx_mask, p.table_shift, p.weight_shift, p.weight_init, p.flags
                    );
                }
                println!("files             {}", r.files);
                println!("chunks            {}", r.chunks);
                println!("NBT bytes         {}", human(r.nbt_bytes));
                println!("archive           {}", human(r.archive_bytes));
                println!("skeleton (NBT)    {}", human(r.skeleton_bytes));
                println!("skeleton (coded)  {}", human(r.skeleton_zlib_bytes));
                if r.skeleton_token_bytes > 0 {
                    println!(
                        "skeleton token    {} raw (xz + ntok)",
                        human(r.skeleton_token_bytes)
                    );
                }
                let palette_detail = if r.palette_ppmd_order > 0 {
                    let token = if r.palette_token_bytes > 0 {
                        format!(", token {}", human(r.palette_token_bytes))
                    } else {
                        String::new()
                    };
                    format!(
                        " order {}, mem {} MiB{}",
                        r.palette_ppmd_order,
                        r.palette_ppmd_mem / (1 << 20),
                        token
                    )
                } else {
                    String::new()
                };
                println!(
                    "palette stream    {} raw -> {} coded ({}{})",
                    human(r.palette_raw_bytes),
                    human(r.palette_stream_bytes),
                    r.palette_coder.map(|c| c.name()).unwrap_or("none"),
                    palette_detail
                );
                let biome_detail = if r.biome_ppmd_order > 0 {
                    let token = if r.biome_token_bytes > 0 {
                        format!(", token {}", human(r.biome_token_bytes))
                    } else {
                        String::new()
                    };
                    format!(
                        " order {}, mem {} MiB{}",
                        r.biome_ppmd_order,
                        r.biome_ppmd_mem / (1 << 20),
                        token
                    )
                } else {
                    String::new()
                };
                println!(
                    "biome stream      {} raw -> {} coded ({}{})",
                    human(r.biome_raw_bytes),
                    human(r.biome_stream_bytes),
                    r.biome_coder.map(|c| c.name()).unwrap_or("none"),
                    biome_detail
                );
                for cat in 0..SKEL_CATEGORIES {
                    println!(
                        "  {:<15} {:>10} raw  {:>10} coded",
                        SKEL_CATEGORY_NAMES[cat],
                        human(r.skeleton_cat_raw[cat]),
                        human(r.skeleton_cat_coded[cat])
                    );
                }
                if r.heightmap_omitted_chunks + r.heightmap_kept_chunks > 0 {
                    println!(
                        "heightmap omit    {}/{} chunks, {} raw saved (map {})",
                        r.heightmap_omitted_chunks,
                        r.heightmap_omitted_chunks + r.heightmap_kept_chunks,
                        human(r.heightmap_saved_bytes),
                        human(r.heightmap_map_bytes)
                    );
                    println!(
                        "heightmap residual {} exceptions, {} raw -> {} coded",
                        r.heightmap_mismatch_values,
                        human(r.heightmap_residual_raw_bytes),
                        human(r.heightmap_residual_bytes)
                    );
                }
                if r.light_omitted_chunks + r.light_kept_chunks > 0 {
                    println!(
                        "light omit        {}/{} chunks, {} raw saved",
                        r.light_omitted_chunks,
                        r.light_omitted_chunks + r.light_kept_chunks,
                        human(r.light_saved_bytes)
                    );
                    println!(
                        "light residual    {} exceptions (block {}, sky {}), {} raw -> {} coded",
                        r.light_mismatch_values,
                        r.light_block_mismatch_values,
                        r.light_sky_mismatch_values,
                        human(r.light_residual_raw_bytes),
                        human(r.light_residual_bytes)
                    );
                    println!(
                        "light manifest    {} raw -> {} coded",
                        human(r.light_manifest_raw_bytes),
                        human(r.light_manifest_bytes)
                    );
                }
                println!(
                    "mismatches        {}{}",
                    r.mismatches,
                    if r.mismatches == 0 { "  (byte-exact)" } else { "" }
                );
                println!("encode            {:.0} ms", r.encode_ms);
                println!("decode            {:.0} ms", r.decode_ms);
                println!("verify wall       {:.0} ms", r.compare_ms);
                write_csv(
                    &csv_path,
                    &voxel_codec::csv::Record::from_verify("verify", &input, opts, &r),
                );
                write_used_csv(
                    &search_csv_path,
                    "verify",
                    &input,
                    &r.search_candidates,
                    &r.winner_distribution,
                    search_run(
                        r.search_units,
                        r.search_configs as usize,
                        r.search_seed,
                        r.archive_bytes,
                        r.encode_ms,
                        r.search_ms,
                        r.decode_ms,
                        r.mismatches,
                    ),
                );
                write_search_csv(
                    &search_all_csv_path,
                    "verify",
                    &input,
                    &r.search_candidates,
                    &r.winner_distribution,
                    r.search_units,
                    r.search_configs as usize,
                    r.search_seed,
                );
                if r.mismatches != 0 {
                    std::process::exit(1);
                }
            })
        }
        "vpaq-stat" => {
            if pos.len() != 1 {
                usage();
                return ExitCode::FAILURE;
            }
            let input = PathBuf::from(&pos[0]);
            codec::vpaq_stat(&input).map(|(bytes, sections, raw)| {
                println!("sections          {sections}");
                println!("index bytes       {}", human(raw));
                println!("voxel-PAQ coded   {}", human(bytes));
                println!(
                    "bits/voxel        {:.3}",
                    8.0 * bytes as f64 / raw.max(1) as f64
                );
            })
        }
        "search" => {
            if pos.len() != 1 {
                usage();
                return ExitCode::FAILURE;
            }
            if opts.vpaq_search == 0 {
                eprintln!("error: search needs --vpaq-search > 0");
                return ExitCode::FAILURE;
            }
            if opts.paq_scope != PaqScope::Chunk {
                eprintln!("error: search supports chunk scope only");
                return ExitCode::FAILURE;
            }
            let input = PathBuf::from(&pos[0]);
            codec::cpu_search(&input, opts).map(|r| {
                report_search(&r);
                write_used_csv(
                    &search_csv_path,
                    "search",
                    &input,
                    &r.candidates,
                    &r.winner_distribution,
                    search_run(
                        r.searched,
                        r.configs.len(),
                        r.seed,
                        0,
                        0.0,
                        r.search_ms,
                        0.0,
                        0,
                    ),
                );
                write_search_csv(
                    &search_all_csv_path,
                    "search",
                    &input,
                    &r.candidates,
                    &r.winner_distribution,
                    r.searched,
                    r.configs.len(),
                    r.seed,
                );
            })
        }
        "dump-nbt" => {
            if pos.len() != 2 {
                usage();
                return ExitCode::FAILURE;
            }
            let input = PathBuf::from(&pos[0]);
            let out = PathBuf::from(&pos[1]);
            codec::dump_nbt(&input, &out).map(|s| {
                println!("chunks            {}", s.chunks);
                println!("NBT bytes         {}", human(s.nbt_bytes));
            })
        }
        "dump" => {
            if pos.len() != 2 {
                usage();
                return ExitCode::FAILURE;
            }
            let input = PathBuf::from(&pos[0]);
            let out = PathBuf::from(&pos[1]);
            codec::dump_boxes(&input, &out).map(|s| {
                println!("chunks            {}", s.chunks);
                println!("boxes             {}", s.boxes);
                println!("symbol bytes      {}", human(s.archive_bytes));
            })
        }
        "stat" => {
            if pos.len() != 1 {
                usage();
                return ExitCode::FAILURE;
            }
            stat(Path::new(&pos[0]))
        }
        _ => {
            usage();
            return ExitCode::FAILURE;
        }
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(feature = "cuda")]
fn run_gpu_search(args: &[String]) -> std::io::Result<()> {
    let mut data: Option<PathBuf> = None;
    let mut lib: Option<PathBuf> = None;
    let mut gpus = 1usize;
    let mut n_configs = 64usize;
    let mut seed = 1234u64;
    let mut max_boxes = 2_000_000u64;
    let mut chunk_boxes = 4096u64;
    let mut out: Option<PathBuf> = None;
    let mut mode = "boxes".to_string();
    let mut offsets_path: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let mut value = |name: &str| -> std::io::Result<String> {
            i += 1;
            args.get(i).cloned().ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("{name} needs a value"),
                )
            })
        };
        match a {
            "--lib" => lib = Some(PathBuf::from(value("--lib")?)),
            "--gpus" => gpus = value("--gpus")?.parse().map_err(bad_num)?,
            "--configs" => n_configs = value("--configs")?.parse().map_err(bad_num)?,
            "--seed" => seed = value("--seed")?.parse().map_err(bad_num)?,
            "--max-boxes" => max_boxes = value("--max-boxes")?.parse().map_err(bad_num)?,
            "--chunk-boxes" => chunk_boxes = value("--chunk-boxes")?.parse().map_err(bad_num)?,
            "--out" => out = Some(PathBuf::from(value("--out")?)),
            "--mode" => mode = value("--mode")?,
            "--offsets" => offsets_path = Some(PathBuf::from(value("--offsets")?)),
            other if other.starts_with("--") => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    format!("unknown option {other}"),
                ))
            }
            other => {
                if data.is_some() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "gpu-search takes one boxes.bin path",
                    ));
                }
                data = Some(PathBuf::from(other));
            }
        }
        i += 1;
    }
    let data_path = data.ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "gpu-search needs a boxes.bin path",
        )
    })?;
    let lib = lib
        .or_else(|| std::env::var("VOXC_PAQ_LIB").ok().map(PathBuf::from))
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "gpu-search needs --lib <libpaq_cuda.so> (or VOXC_PAQ_LIB)",
            )
        })?;
    let gpu_mode = match mode.as_str() {
        "boxes" => GpuMode::Boxes,
        "bytes" => GpuMode::Bytes,
        other => {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("unknown GPU mode {other} (boxes|bytes)"),
            ))
        }
    };
    let item_size: u64 = if gpu_mode == GpuMode::Bytes { 1 } else { 8 };
    let mut bytes = std::fs::read(&data_path)?;
    let mut offsets: Option<Vec<u64>> = None;
    if let Some(p) = &offsets_path {
        let raw = std::fs::read(p)?;
        if raw.len() % 8 != 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "offset file is not a u64 list",
            ));
        }
        let mut v = Vec::with_capacity(raw.len() / 8);
        for c in raw.chunks_exact(8) {
            v.push(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let end = *v.last().unwrap_or(&0);
        let want = (end * item_size) as usize;
        if want > bytes.len() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "offset file points past the data",
            ));
        }
        bytes.truncate(want);
        offsets = Some(v);
    } else {
        let limit = max_boxes.saturating_mul(item_size).min(bytes.len() as u64) as usize;
        bytes.truncate(limit - limit % item_size as usize);
    }
    if bytes.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "empty input stream",
        ));
    }
    let items = bytes.len() as u64 / item_size;
    println!(
        "gpu-search         {} configs, {} GPUs, {} {}s, {} jobs",
        n_configs,
        gpus,
        items,
        if gpu_mode == GpuMode::Bytes {
            "byte"
        } else {
            "box"
        },
        offsets.as_ref().map(|o| o.len() - 1).unwrap_or(0)
    );
    let rows = if let Some(off) = offsets {
        voxel_codec::gpu::random_search_offsets(
            &lib, &bytes, &off, n_configs, seed, gpus, gpu_mode,
        )?
    } else {
        voxel_codec::gpu::random_search(&lib, &bytes, n_configs, seed, chunk_boxes, gpus, gpu_mode)?
    };
    println!("{:>4} {:>12} {:>10}  params", "id", "bytes", "bits/item");
    for r in rows.iter().take(10) {
        println!(
            "{:4} {:12} {:10.4}  tb={} ord={} cross={} blk={} lr={} rate={} w={}",
            r.id,
            r.bytes,
            r.bits_per_item(),
            r.params.table_bits,
            r.params.orders,
            r.params.cross,
            r.params.block_ctx as u8,
            r.params.lr_shift,
            r.params.rate_shift,
            r.params.weight_init
        );
    }
    if let Some(path) = out {
        let mut s =
            String::from("# id bytes bits_per_item table_bits orders cross block lr rate weight\n");
        for r in &rows {
            s.push_str(&format!(
                "{} {} {:.6} {} {} {} {} {} {} {}\n",
                r.id,
                r.bytes,
                r.bits_per_item(),
                r.params.table_bits,
                r.params.orders,
                r.params.cross,
                r.params.block_ctx as u8,
                r.params.lr_shift,
                r.params.rate_shift,
                r.params.weight_init
            ));
        }
        std::fs::write(&path, s)?;
        println!("wrote {}", path.display());
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn bad_num(e: std::num::ParseIntError) -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, e.to_string())
}

fn stat(input: &Path) -> std::io::Result<()> {
    let paths: Vec<PathBuf> = if input.is_file() {
        vec![input.to_path_buf()]
    } else {
        let dir = if input.join("region").is_dir() {
            input.join("region")
        } else {
            input.to_path_buf()
        };
        let mut v: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "mca"))
            .collect();
        v.sort();
        v
    };

    let mut file_bytes = 0usize;
    let mut nbt = 0usize;
    let mut payload = 0usize;
    let mut chunks = 0usize;
    for p in paths {
        let r = region::read_region(&p)?;
        file_bytes += r.file_bytes;
        chunks += r.chunks.len();
        nbt += r.chunks.iter().map(|c| c.nbt.len()).sum::<usize>();
        payload += r.chunks.iter().map(|c| c.on_disk).sum::<usize>();
    }
    println!("chunks            {chunks}");
    println!("NBT decompressed  {}", human(nbt));
    println!("region files      {}", human(file_bytes));
    println!("zlib payloads     {}", human(payload));
    Ok(())
}
