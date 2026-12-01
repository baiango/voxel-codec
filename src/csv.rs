//! CSV instrumentation for pack/unpack/verify runs.
//!
//! One row is appended per successful run. The header is written only when the
//! target file is new (or empty), so a benchmark script can point many runs at
//! the same file. The normal human-readable output is unaffected.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::codec::{
    CandidateStat, Options, PaqScope, StageTimes, Stats, VerifyReport, WinnerStat, SKEL_CATEGORIES,
};
use crate::vpaq::{VpaqParams, CPU_ONLY_FLAGS};

/// Column order is stable: append new columns at the end, never reorder.
pub const HEADER: &str = "timestamp,command,input,archive,scope,threads,\
gpu_devices,worker_sched,search_configs,search_units,seed,model_flags,\
table_bits,ctx_mask,table_shift,weight_shift,weight_init,chunks,nbt_bytes,\
archive_bytes,encode_ms,decode_ms,search_ms,config_chunk_tests,mismatches,\
skel_palette_raw,skel_biomes_raw,skel_heightmaps_raw,skel_block_light_raw,\
skel_sky_light_raw,skel_block_entities_raw,skel_entities_raw,skel_other_raw,\
skel_palette_coded,skel_biomes_coded,skel_heightmaps_coded,skel_block_light_coded,\
skel_sky_light_coded,skel_block_entities_coded,skel_entities_coded,skel_other_coded,\
heightmap_omitted_chunks,heightmap_kept_chunks,heightmap_saved_bytes,\
heightmap_map_bytes,metadata_raw_bytes,metadata_bytes,metadata_coder,\
stage_metadata_ms,stage_skeleton_ms,stage_palette_ms,stage_biome_ms,\
stage_palette_index_ms,stage_biome_index_ms,stage_recompute_ms,\
stage_heightmap_residual_ms,stage_light_residual_ms,stage_nbt_rebuild_ms,\
stage_region_write_ms";

/// Scalar measurements shared by the three instrumented commands.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub chunks: usize,
    pub nbt_bytes: usize,
    pub archive_bytes: usize,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub search_ms: f64,
    pub config_chunk_tests: u64,
    pub mismatches: usize,
    pub search_configs: u32,
    pub search_units: usize,
    pub search_seed: u64,
    pub gpu_devices: usize,
    pub vpaq_params: Option<VpaqParams>,
    pub skeleton_cat_raw: [usize; SKEL_CATEGORIES],
    pub skeleton_cat_coded: [usize; SKEL_CATEGORIES],
    pub heightmap_omitted_chunks: usize,
    pub heightmap_kept_chunks: usize,
    pub heightmap_saved_bytes: usize,
    pub heightmap_map_bytes: usize,
    pub metadata_raw_bytes: usize,
    pub metadata_bytes: usize,
    pub metadata_coder: u8,
    pub stages: StageTimes,
}

impl Metrics {
    pub fn from_stats(s: &Stats, mismatches: usize) -> Self {
        Metrics {
            chunks: s.chunks,
            nbt_bytes: s.nbt_bytes,
            archive_bytes: s.archive_bytes,
            encode_ms: s.encode_ms,
            decode_ms: s.decode_ms,
            search_ms: s.search_ms,
            config_chunk_tests: s.config_chunk_tests,
            mismatches,
            search_configs: s.search_configs,
            search_units: s.search_units,
            search_seed: s.search_seed,
            gpu_devices: s.gpu_devices,
            vpaq_params: s.vpaq_params,
            skeleton_cat_raw: s.skeleton_cat_raw,
            skeleton_cat_coded: s.skeleton_cat_coded,
            heightmap_omitted_chunks: s.heightmap_omitted_chunks,
            heightmap_kept_chunks: s.heightmap_kept_chunks,
            heightmap_saved_bytes: s.heightmap_saved_bytes,
            heightmap_map_bytes: s.heightmap_map_bytes,
            metadata_raw_bytes: s.metadata_raw_bytes,
            metadata_bytes: s.metadata_bytes,
            metadata_coder: s.metadata_coder,
            stages: s.stages.clone(),
        }
    }

    pub fn from_verify(r: &VerifyReport) -> Self {
        Metrics {
            chunks: r.chunks,
            nbt_bytes: r.nbt_bytes,
            archive_bytes: r.archive_bytes,
            encode_ms: r.encode_ms,
            decode_ms: r.decode_ms,
            search_ms: r.search_ms,
            config_chunk_tests: r.config_chunk_tests,
            mismatches: r.mismatches,
            search_configs: r.search_configs,
            search_units: r.search_units,
            search_seed: r.search_seed,
            gpu_devices: r.gpu_devices,
            vpaq_params: r.vpaq_params,
            skeleton_cat_raw: r.skeleton_cat_raw,
            skeleton_cat_coded: r.skeleton_cat_coded,
            heightmap_omitted_chunks: r.heightmap_omitted_chunks,
            heightmap_kept_chunks: r.heightmap_kept_chunks,
            heightmap_saved_bytes: r.heightmap_saved_bytes,
            heightmap_map_bytes: r.heightmap_map_bytes,
            metadata_raw_bytes: r.metadata_raw_bytes,
            metadata_bytes: r.metadata_bytes,
            metadata_coder: r.metadata_coder,
            stages: r.stages.clone(),
        }
    }
}

/// Everything needed to format one CSV row.
pub struct Record<'a> {
    pub command: &'a str,
    pub input: &'a Path,
    /// Archive written (pack) or read (unpack). `None` for verify, whose
    /// archive is a temporary file.
    pub archive: Option<&'a Path>,
    pub opts: Options,
    pub metrics: Metrics,
}

impl<'a> Record<'a> {
    pub fn from_stats(
        command: &'a str,
        input: &'a Path,
        archive: Option<&'a Path>,
        opts: Options,
        stats: &Stats,
        mismatches: usize,
    ) -> Self {
        Record {
            command,
            input,
            archive,
            opts,
            metrics: Metrics::from_stats(stats, mismatches),
        }
    }

    pub fn from_verify(
        command: &'a str,
        input: &'a Path,
        opts: Options,
        report: &VerifyReport,
    ) -> Self {
        Record {
            command,
            input,
            archive: None,
            opts,
            metrics: Metrics::from_verify(report),
        }
    }
}

fn effective_threads(opts: Options) -> usize {
    if opts.threads == 0 {
        1
    } else {
        opts.threads
            .min(std::thread::available_parallelism().map_or(1, |n| n.get()))
    }
}

fn scope_name(scope: PaqScope) -> &'static str {
    match scope {
        PaqScope::Chunk => "chunk",
        PaqScope::Region => "region",
    }
}

/// Quote a field if it contains a comma, quote, CR or LF. Quotes are doubled.
fn escape(field: &str) -> String {
    if field.contains(',') || field.contains('"') || field.contains('\n') || field.contains('\r') {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_string()
    }
}

fn field(out: &mut String, value: &str) {
    out.push_str(&escape(value));
    out.push(',');
}

fn field_num(out: &mut String, value: impl std::fmt::Display) {
    out.push_str(&value.to_string());
    out.push(',');
}

/// Format one data row, without the trailing newline.
pub fn format_row(rec: &Record<'_>) -> String {
    let m = &rec.metrics;
    let p = m.vpaq_params.unwrap_or(rec.opts.vpaq_params);
    let gpu_devices = if m.gpu_devices == 0 {
        "0".to_string()
    } else {
        format!("1:{}", m.gpu_devices)
    };
    let mut s = String::with_capacity(256);
    field(&mut s, &timestamp_now());
    field(&mut s, rec.command);
    field(&mut s, &rec.input.to_string_lossy());
    field(
        &mut s,
        &rec.archive
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default(),
    );
    field(&mut s, scope_name(rec.opts.paq_scope));
    field_num(&mut s, effective_threads(rec.opts));
    field(&mut s, &gpu_devices);
    field(&mut s, rec.opts.vpaq_search_sched.name());
    field_num(&mut s, m.search_configs);
    field_num(&mut s, m.search_units);
    field_num(&mut s, m.search_seed);
    field_num(&mut s, p.flags);
    field_num(&mut s, p.table_bits);
    field(&mut s, &format!("0x{:04x}", p.ctx_mask));
    field_num(&mut s, p.table_shift);
    field_num(&mut s, p.weight_shift);
    field_num(&mut s, p.weight_init);
    field_num(&mut s, m.chunks);
    field_num(&mut s, m.nbt_bytes);
    field_num(&mut s, m.archive_bytes);
    field_num(&mut s, format!("{:.3}", m.encode_ms));
    field_num(&mut s, format!("{:.3}", m.decode_ms));
    field_num(&mut s, format!("{:.3}", m.search_ms));
    field_num(&mut s, m.config_chunk_tests);
    field_num(&mut s, m.mismatches);
    for value in m.skeleton_cat_raw {
        field_num(&mut s, value);
    }
    for value in m.skeleton_cat_coded {
        field_num(&mut s, value);
    }
    field_num(&mut s, m.heightmap_omitted_chunks);
    field_num(&mut s, m.heightmap_kept_chunks);
    field_num(&mut s, m.heightmap_saved_bytes);
    field_num(&mut s, m.heightmap_map_bytes);
    field_num(&mut s, m.metadata_raw_bytes);
    field_num(&mut s, m.metadata_bytes);
    field_num(&mut s, m.metadata_coder);
    field_num(&mut s, format!("{:.3}", m.stages.metadata_ms));
    field_num(&mut s, format!("{:.3}", m.stages.skeleton_ms));
    field_num(&mut s, format!("{:.3}", m.stages.palette_ms));
    field_num(&mut s, format!("{:.3}", m.stages.biome_ms));
    field_num(&mut s, format!("{:.3}", m.stages.palette_index_ms));
    field_num(&mut s, format!("{:.3}", m.stages.biome_index_ms));
    field_num(&mut s, format!("{:.3}", m.stages.recompute_ms));
    field_num(&mut s, format!("{:.3}", m.stages.heightmap_residual_ms));
    field_num(&mut s, format!("{:.3}", m.stages.light_residual_ms));
    field_num(&mut s, format!("{:.3}", m.stages.nbt_rebuild_ms));
    // The last field intentionally has no trailing comma.
    s.push_str(&format!("{:.3}", m.stages.region_write_ms));
    s
}

/// Append one row, creating the file and writing the header when needed.
/// Uses append mode and a single `write_all`, so concurrent writers never
/// truncate each other's rows.
pub fn append(path: &Path, rec: &Record<'_>) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    let mut buf = String::new();
    if file.metadata()?.len() == 0 {
        buf.push_str(HEADER);
        buf.push('\n');
    }
    buf.push_str(&format_row(rec));
    buf.push('\n');
    file.write_all(buf.as_bytes())?;
    file.flush()
}

/// Append rows with a shared header. No-op for an empty slice; otherwise all
/// rows from one run go out in a single `write_all`, so concurrent writers
/// never truncate or interleave each other's rows.
fn append_rows(
    path: &Path,
    header: &str,
    len: usize,
    mut row: impl FnMut(usize) -> String,
) -> io::Result<()> {
    if len == 0 {
        return Ok(());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    let mut buf = String::new();
    if file.metadata()?.len() == 0 {
        buf.push_str(header);
        buf.push('\n');
    }
    for i in 0..len {
        buf.push_str(&row(i));
        buf.push('\n');
    }
    file.write_all(buf.as_bytes())?;
    file.flush()
}

/// RFC3339 UTC timestamp, e.g. `2026-12-01T08:26:00Z`.
fn timestamp_now() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format_epoch(secs)
}

fn format_epoch(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Howard Hinnant's `civil_from_days` (days since 1970-01-01).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Used-model search rows: one row per model the search actually selected.
/// Zero-win candidates are omitted. Column order is stable: append only.
pub const USED_HEADER: &str = "timestamp,command,input,candidate_id,\
flags,table_bits,ctx_mask,table_shift,weight_shift,weight_init,\
chunks_won,chunks_used,searched_chunks,search_configs,archive_bytes,\
encode_ms,search_ms,decode_ms,mismatches,cpu_only,search_seed";

/// Per-run measurements copied onto every used-model row.
#[derive(Clone, Copy, Debug, Default)]
pub struct SearchRun {
    pub searched_chunks: usize,
    pub search_configs: usize,
    pub search_seed: u64,
    pub archive_bytes: usize,
    pub encode_ms: f64,
    pub search_ms: f64,
    pub decode_ms: f64,
    pub mismatches: usize,
}

/// One model selected by a search. `chunks_won` counts search wins (zero for a
/// fixed baseline) and `chunks_used` counts chunks that finally use the model.
#[derive(Clone, Copy)]
pub struct UsedModelRecord<'a> {
    pub command: &'a str,
    pub input: &'a Path,
    /// Candidate index, or `None` for a fixed baseline that is not a candidate.
    pub candidate_id: Option<usize>,
    pub params: VpaqParams,
    pub chunks_won: usize,
    pub chunks_used: usize,
    pub cpu_only: bool,
    pub run: SearchRun,
}

/// Build one record per used model: every final per-chunk winner, plus any
/// candidate that won at least one chunk but is absent from the final
/// distribution (for example after the fixed-baseline fallback). A candidate
/// with no wins and no final chunks is never emitted.
pub fn used_models<'a>(
    command: &'a str,
    input: &'a Path,
    candidates: &[CandidateStat],
    winners: &[WinnerStat],
    run: SearchRun,
) -> Vec<UsedModelRecord<'a>> {
    let mut rows: Vec<UsedModelRecord<'a>> = Vec::new();
    let mut covered: Vec<VpaqParams> = Vec::new();
    for w in winners {
        let cand = w
            .candidate_id
            .and_then(|id| candidates.iter().find(|c| c.id == id))
            .or_else(|| candidates.iter().find(|c| c.params == w.params));
        rows.push(UsedModelRecord {
            command,
            input,
            candidate_id: w.candidate_id.or_else(|| cand.map(|c| c.id)),
            params: w.params,
            chunks_won: cand.map_or(0, |c| c.wins),
            chunks_used: w.chunks,
            cpu_only: w.params.flags & CPU_ONLY_FLAGS != 0,
            run,
        });
        covered.push(w.params);
    }
    for c in candidates.iter().filter(|c| c.wins > 0) {
        if covered.contains(&c.params) {
            continue;
        }
        rows.push(UsedModelRecord {
            command,
            input,
            candidate_id: Some(c.id),
            params: c.params,
            chunks_won: c.wins,
            chunks_used: 0,
            cpu_only: c.cpu_only,
            run,
        });
    }
    rows
}

/// Format one used-model row, without the trailing newline.
pub fn format_used_model_row(rec: &UsedModelRecord<'_>) -> String {
    let p = rec.params;
    let run = rec.run;
    let mut s = String::with_capacity(224);
    field(&mut s, &timestamp_now());
    field(&mut s, rec.command);
    field(&mut s, &rec.input.to_string_lossy());
    match rec.candidate_id {
        Some(id) => field_num(&mut s, id),
        None => field(&mut s, ""),
    }
    field_num(&mut s, p.flags);
    field_num(&mut s, p.table_bits);
    field(&mut s, &format!("0x{:04x}", p.ctx_mask));
    field_num(&mut s, p.table_shift);
    field_num(&mut s, p.weight_shift);
    field_num(&mut s, p.weight_init);
    field_num(&mut s, rec.chunks_won);
    field_num(&mut s, rec.chunks_used);
    field_num(&mut s, run.searched_chunks);
    field_num(&mut s, run.search_configs);
    field_num(&mut s, run.archive_bytes);
    field_num(&mut s, format!("{:.3}", run.encode_ms));
    field_num(&mut s, format!("{:.3}", run.search_ms));
    field_num(&mut s, format!("{:.3}", run.decode_ms));
    field_num(&mut s, run.mismatches);
    field_num(&mut s, u8::from(rec.cpu_only));
    // The last field intentionally has no trailing comma.
    s.push_str(&run.search_seed.to_string());
    s
}

/// Append used-model rows, writing the header only when the file is new or
/// empty. All rows from one run go out in a single `write_all`.
pub fn append_used_models(path: &Path, recs: &[UsedModelRecord<'_>]) -> io::Result<()> {
    append_rows(path, USED_HEADER, recs.len(), |i| {
        format_used_model_row(&recs[i])
    })
}

/// Full-candidate search rows: one row per tested candidate and one row per
/// distinct final winner. Only written when the caller asks for the optional
/// full-candidate file; the normal search CSV is used-model-only.
/// `row_type` is `candidate` or `winner`. Column order is stable: append only.
pub const SEARCH_HEADER: &str = "timestamp,command,input,row_type,candidate_id,\
flags,table_bits,ctx_mask,table_shift,weight_shift,weight_init,\
coded_bytes,chunks_won,cpu_only,searched_chunks,search_configs,search_seed";

/// One row in the per-candidate search CSV.
#[derive(Clone, Copy)]
pub struct SearchRecord<'a> {
    pub command: &'a str,
    pub input: &'a Path,
    /// `candidate` or `winner`.
    pub row_type: &'a str,
    /// Candidate index. `None` for a baseline victory that is not a candidate.
    pub candidate_id: Option<usize>,
    pub params: VpaqParams,
    /// Summed coded bytes; `None` for winner-distribution rows.
    pub coded_bytes: Option<u64>,
    /// Candidate wins, or the number of chunks using this winner.
    pub chunks: usize,
    pub cpu_only: bool,
    pub searched_chunks: usize,
    pub search_configs: usize,
    pub search_seed: u64,
}

/// Format one search row, without the trailing newline.
pub fn format_search_row(rec: &SearchRecord<'_>) -> String {
    let p = rec.params;
    let mut s = String::with_capacity(192);
    field(&mut s, &timestamp_now());
    field(&mut s, rec.command);
    field(&mut s, &rec.input.to_string_lossy());
    field(&mut s, rec.row_type);
    match rec.candidate_id {
        Some(id) => field_num(&mut s, id),
        None => field(&mut s, ""),
    }
    field_num(&mut s, p.flags);
    field_num(&mut s, p.table_bits);
    field(&mut s, &format!("0x{:04x}", p.ctx_mask));
    field_num(&mut s, p.table_shift);
    field_num(&mut s, p.weight_shift);
    field_num(&mut s, p.weight_init);
    match rec.coded_bytes {
        Some(bytes) => field_num(&mut s, bytes),
        None => field(&mut s, ""),
    }
    field_num(&mut s, rec.chunks);
    field_num(&mut s, u8::from(rec.cpu_only));
    field_num(&mut s, rec.searched_chunks);
    field_num(&mut s, rec.search_configs);
    // The last field intentionally has no trailing comma.
    s.push_str(&rec.search_seed.to_string());
    s
}

/// Append full-candidate search rows, creating the file and writing the header
/// when needed. See [`append_rows`] for the write guarantees.
pub fn append_search(path: &Path, recs: &[SearchRecord<'_>]) -> io::Result<()> {
    append_rows(path, SEARCH_HEADER, recs.len(), |i| {
        format_search_row(&recs[i])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_formatting() {
        assert_eq!(format_epoch(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_epoch(1_700_000_000), "2023-11-14T22:13:20Z");
    }

    #[test]
    fn escapes_csv_fields() {
        assert_eq!(escape("plain"), "plain");
        assert_eq!(escape("a,b"), "\"a,b\"");
        assert_eq!(escape("say \"hi\""), "\"say \"\"hi\"\"\"");
    }
}
