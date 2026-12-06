//! Archive codec: a whole Anvil world -> one compact file, and back.
//!
//! The world is encoded as one archive. Region files are not independent
//! containers any more: the block-state palette and the NBT skeleton stream are
//! shared, which is what lets cross-region redundancy pay.
//!
//! Layout, per chunk:
//! * Every `sections[].block_states.data` long array is decoded to 4096 local
//!   palette indices and coded with the voxel-aware PAQ model.
//! * Every section's `block_states` compound is moved to a dedicated palette
//!   stream, PPMd7-coded with order 32 and 7-Zip's reduced memory. A placeholder
//!   keeps its exact position in the section field order, and decode restores
//!   the palettes before the voxel stream is read.
//! * Everything else in the chunk NBT -- biomes, light, heightmaps, entities,
//!   block entities -- stays in a byte-exact xz NBT skeleton. Standard 9-bit
//!   heightmaps are replaced by values recomputed from the decoded blocks plus a
//!   sparse/RLE coded residual, then restored on unpack.
//!
//! Entropy layer:
//! * `vpaq`: a 3-D context-mixing bitwise coder (see `vpaq.rs`, `paq.rs`).
//!   `--paq-scope chunk` resets the model and flushes a separate stream per
//!   Minecraft chunk; `--paq-scope region` does the same per region.
//!
//! A section's `data` is only replaced when the encoder has proved that the
//! canonical repack of the recovered indices equals the original long array;
//! otherwise it is left untouched. A chunk whose NBT does not round-trip is
//! stored raw. Decoding therefore reproduces every decompressed chunk exactly.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use std::sync::atomic::{AtomicU64, Ordering};

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use ppmd_rust::{Ppmd7Decoder, Ppmd7Encoder};
use xz2::read::XzDecoder;
use xz2::stream::{Check, MtStreamBuilder, Stream};
use xz2::write::XzEncoder;

use crate::greedy::VOL;
use crate::hres;
use crate::lres;
use crate::nbt::{self, Tag};
use crate::range::{RangeDecoder, RangeEncoder};
use crate::region::{self, Header, OutChunk};
use crate::vpaq::{Layer, Section, VpaqParams, CPU_ONLY_FLAGS, FLAG_BLOCK_CLASS};

const MAGIC: &[u8; 4] = b"VOXC";
/// v24 compresses the archive header tables (voxel-PAQ parameters, region
/// table, chunk table, stream lengths and the heightmap mask table) as one
/// metadata blob, and moves the stream lengths next to those tables.
const VERSION: u8 = 29;
const VPAQ: &str = "__data_vpaq";

/// 7-Zip's PPMd ultra preset uses order 32. Its `CEncProps::Normalize`
/// reduces the 256 MiB default to the smallest power of two that covers
/// 16x the input, which is exactly what `7zz -m0=PPMd:o32` does for a
/// single file. The chosen memory is stored in the archive.
const PALETTE_PPMD_ORDER: u32 = 32;
const PALETTE_PPMD_DEFAULT_MEM: u64 = 1 << 28;
// Bounds for untrusted archive metadata. A legitimate world is far below
// these; they keep a tiny crafted archive from sizing large tables.
const MAX_REGIONS: usize = 4096;
const MAX_CHUNKS: usize = 1 << 20;
const MAX_STREAMS: usize = 1 << 20;
const MAX_LIGHT_ENTRIES: usize = 8 << 20;
const MAX_SKELETON_RAW: usize = 1 << 30;
const MAX_PALETTE_RAW: usize = 256 << 20;
const MAX_BIOME_RAW: usize = 128 << 20;
const MAX_METADATA_RAW: usize = 512 << 20;
const MAX_LIGHT_MANIFEST_RAW: usize = 64 << 20;
const MAX_PPMD_MEM: u32 = 1 << 28;

/// Vanilla order of the Heightmaps compound keys in the chunks this codec has
/// seen. Heightmap fields are only removed when the remaining keys are already
/// in this order, so restore can put each field back at the exact byte position
/// without storing per-chunk offsets.
const HEIGHTMAP_ORDER: [&str; 6] = [
    "OCEAN_FLOOR",
    "MOTION_BLOCKING_NO_LEAVES",
    "MOTION_BLOCKING",
    "WORLD_SURFACE",
    "OCEAN_FLOOR_WG",
    "WORLD_SURFACE_WG",
];
const HEIGHTMAP_COUNT: usize = HEIGHTMAP_ORDER.len();

fn heightmap_rank(key: &str) -> Option<usize> {
    HEIGHTMAP_ORDER.iter().position(|k| *k == key)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaqScope {
    /// Reset the model and flush a stream for every Minecraft chunk (one
    /// 16 x height x 16 column, not a 16^3 section). Maximum parallelism and
    /// random access; the model pays a warm-up cost per chunk.
    Chunk,
    /// One model and stream per region.
    Region,
}

/// Coder used for the dedicated palette/block-state stream. PPMd7 over the
/// block-aware token stream is the only encoder choice; xz is the fallback when
/// the transform cannot reproduce the input exactly. Generic PPMd7 and xz are
/// kept as decode-only coders for older archives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaletteCoder {
    /// Generic PPMd7 over the raw concatenated `block_states` tags
    /// (decode-only for older archives).
    Ppmd7,
    /// xz over the raw stream.
    Xz,
    /// PPMd7 over the block-aware token stream (see `palette.rs`).
    Ppmd7Block,
}

impl PaletteCoder {
    pub fn name(self) -> &'static str {
        match self {
            PaletteCoder::Ppmd7 => "ppmd7",
            PaletteCoder::Xz => "xz",
            PaletteCoder::Ppmd7Block => "ppmd7+block",
        }
    }
}

/// Coder used for the dedicated `biomes` stream. PPMd7 over the biome-aware
/// token stream is the only encoder choice; xz is the fallback when the
/// transform cannot reproduce the input exactly. Generic PPMd7 and xz remain
/// decode-only coders for older archives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BiomeCoder {
    /// Generic PPMd7 over the raw concatenated `biomes` tags
    /// (decode-only for older archives).
    Ppmd7,
    /// xz over the raw stream.
    Xz,
    /// PPMd7 over the biome-aware token stream (see `biomes.rs`).
    Ppmd7Biome,
}

impl BiomeCoder {
    pub fn name(self) -> &'static str {
        match self {
            BiomeCoder::Ppmd7 => "ppmd7",
            BiomeCoder::Xz => "xz",
            BiomeCoder::Ppmd7Biome => "ppmd7+biome",
        }
    }
}

/// How the (config, chunk) search jobs are distributed over the usable GPUs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchSched {
    /// One global atomic job queue shared by every device (default).
    Queue,
    /// Contiguous chunk ranges pre-assigned to devices (the old behaviour).
    Static,
}

impl SearchSched {
    pub fn name(self) -> &'static str {
        match self {
            SearchSched::Queue => "queue",
            SearchSched::Static => "static",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoxelCodec {
    Paq,
    Cnn,
    /// Per-voxel PAQ + CNN mixer (CPU).
    Hybrid,
}

impl Default for VoxelCodec {
    fn default() -> Self { VoxelCodec::Paq }
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub paq_scope: PaqScope,
    /// Voxel stream coder: the existing voxel-PAQ or the full causal CNN.
    pub voxel_codec: VoxelCodec,
    /// External CNN model pack (CNNP). None uses the embedded single model.
    pub cnn_model_pack: Option<&'static str>,
    /// CNN models to try per chunk; the smallest stream wins. Stored id is 1 byte.
    pub cnn_try: usize,
    /// Score every Nth voxel when picking the CNN model (1 = exact).
    pub cnn_score_stride: usize,
    /// Encode the per-chunk PAQ streams with the CUDA library named by
    /// `VOXC_PAQ_LIB`. Requires the `cuda` feature and chunk scope.
    pub gpu: bool,
    /// Voxel-PAQ model parameters.
    pub vpaq_params: VpaqParams,
    /// True when `--vpaq-params` explicitly set `ctx_mask`. Hybrid otherwise
    /// uses `HYBRID_CTX_MASK`; plain PAQ always uses the full mask.
    pub vpaq_ctx_mask_explicit: bool,
    /// With `gpu`, test this many voxel-PAQ configurations on each searched
    /// chunk and encode each chunk with its winner. Zero uses `vpaq_params`.
    pub vpaq_search: u32,
    /// Number of chunks used for the configuration search; zero means every
    /// chunk in the world.
    pub vpaq_search_chunks: u32,
    /// Distribute search jobs through one global atomic queue or with the old
    /// pre-assigned chunk ranges.
    pub vpaq_search_sched: SearchSched,
    /// CPU worker threads for pack/unpack. Zero forces serial execution; the
    /// default is the number of available cores. Independent chunks (chunk
    /// scope) or regions (region scope) are processed in parallel and
    /// reassembled in archive order, so the bytes do not depend on this.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            paq_scope: PaqScope::Chunk,
            voxel_codec: VoxelCodec::Paq,
            cnn_model_pack: None,
            cnn_try: 1,
            cnn_score_stride: 4,
            gpu: false,
            vpaq_params: VpaqParams::default(),
            vpaq_ctx_mask_explicit: false,
            vpaq_search: 16,
            vpaq_search_chunks: 0,
            vpaq_search_sched: SearchSched::Queue,
            threads: crate::parallel::available(),
        }
    }
}

/// Wall-clock time spent in each non-voxel-PAQ stage, in milliseconds. The
/// fields are filled by the command that performs the work: `pack` records the
/// encode side, `unpack` the decode side. Unrelated stages stay zero.
#[derive(Default, Clone, Debug)]
pub struct StageTimes {
    /// Archive metadata blob: decompress on decode, compress on encode.
    pub metadata_ms: f64,
    /// NBT skeleton stream: xz decompress on decode, xz compress on encode.
    pub skeleton_ms: f64,
    /// Palette stream PPMd7 decode/encode (token transform included).
    pub palette_ms: f64,
    /// Biome stream PPMd7 decode/encode (token transform included).
    pub biome_ms: f64,
    /// Decode-only: walk the palette stream to make per-chunk records.
    pub palette_index_ms: f64,
    /// Decode-only: scan skeleton placeholders to make per-chunk biome records.
    pub biome_index_ms: f64,
    /// Decode: parallel voxel decode + heightmap/light recompute. Encode: the
    /// per-chunk voxel coding pass (CPU parallel, or the GPU kernel on the
    /// CUDA path). On the CUDA path the side streams overlap it, so the stage
    /// times can sum to more than the encode wall time.
    pub recompute_ms: f64,
    /// Heightmap residual stream decode (decode only).
    pub heightmap_residual_ms: f64,
    /// Light residual + manifest decode/encode.
    pub light_residual_ms: f64,
    /// Rebuild chunk NBT from the prepared documents (decode only).
    pub nbt_rebuild_ms: f64,
    /// Rebuild region files, i.e. zlib recompress + write (decode only).
    pub region_write_ms: f64,
}

#[derive(Default, Clone)]
pub struct Stats {
    pub region_files: usize,
    pub regions: usize,
    pub chunks: usize,
    pub nbt_bytes: usize,
    pub on_disk_payload: usize,
    pub skeleton_bytes: usize,
    pub skeleton_zlib_bytes: usize,
    /// Size of the NBT token stream when the skeleton uses `xz + ntok`
    /// (zero when raw xz, zlib or PAQ is used).
    pub skeleton_token_bytes: usize,
    /// Raw dedicated palette stream: concatenated named `block_states` tags.
    pub palette_raw_bytes: usize,
    /// Coded dedicated palette stream.
    pub palette_stream_bytes: usize,
    /// Size of the block-aware token stream fed to PPMd7 (zero when unused).
    pub palette_token_bytes: usize,
    /// Coder chosen for the palette stream.
    pub palette_coder: Option<PaletteCoder>,
    /// PPMd7 order and reduced memory actually used (zero for xz fallback).
    pub palette_ppmd_order: u32,
    pub palette_ppmd_mem: u32,
    /// Raw dedicated `biomes` stream: concatenated named `biomes` tags.
    pub biome_raw_bytes: usize,
    /// Coded dedicated `biomes` stream.
    pub biome_stream_bytes: usize,
    /// Size of the biome-aware token stream fed to PPMd7 (zero when unused).
    pub biome_token_bytes: usize,
    /// Coder chosen for the biome stream.
    pub biome_coder: Option<BiomeCoder>,
    /// PPMd7 order and reduced memory actually used for the biome stream.
    pub biome_ppmd_order: u32,
    pub biome_ppmd_mem: u32,
    /// Chunks with at least one heightmap recomputed and removed.
    pub heightmap_omitted_chunks: usize,
    /// Chunks that had heightmaps and kept every one of them.
    pub heightmap_kept_chunks: usize,
    /// Raw skeleton bytes removed by heightmap omission.
    pub heightmap_saved_bytes: usize,
    /// Bytes in the compressed block-state -> heightmap mask table.
    pub heightmap_map_bytes: usize,
    /// Stored heightmap columns that differed from the recomputed value.
    pub heightmap_mismatch_values: usize,
    /// Raw size of the coded heightmap residual records.
    pub heightmap_residual_raw_bytes: usize,
    /// Coded size of the heightmap residual stream.
    pub heightmap_residual_bytes: usize,
    /// Chunks with at least one standard light array recomputed and removed.
    pub light_omitted_chunks: usize,
    /// Chunks that kept every light array.
    pub light_kept_chunks: usize,
    /// Raw skeleton bytes removed by light omission.
    pub light_saved_bytes: usize,
    /// Stored light nibbles that differed from the recomputed value.
    pub light_mismatch_values: usize,
    pub light_block_mismatch_values: usize,
    pub light_sky_mismatch_values: usize,
    /// Raw size of the coded light residual records.
    pub light_residual_raw_bytes: usize,
    /// Raw size of the light manifest (chunk masks and array positions).
    pub light_manifest_raw_bytes: usize,
    /// Coded size of the light manifest.
    pub light_manifest_bytes: usize,
    /// Coded size of all light data: manifest plus both nibble streams.
    pub light_residual_bytes: usize,
    /// Bytes in the coded voxel-PAQ streams.
    pub vpaq_stream_bytes: usize,
    pub archive_bytes: usize,
    /// Raw size of the combined v24 metadata blob (voxel-PAQ parameters, region
    /// table, chunk table, stream lengths, heightmap mask table).
    pub metadata_raw_bytes: usize,
    /// Stored metadata section: coder byte, raw/coded lengths and payload.
    pub metadata_bytes: usize,
    /// Metadata coder: 0 raw, 1 zlib -9, 2 xz -9e.
    pub metadata_coder: u8,
    pub vpaq_variants: usize,
    pub vpaq_params: Option<VpaqParams>,
    pub encode_ms: f64,
    pub decode_ms: f64,
    /// Wall-clock breakdown of the non-voxel-PAQ stages.
    pub stages: StageTimes,
    /// Time spent in the GPU configuration search, if one ran.
    pub search_ms: f64,
    /// Number of (config, unit) combinations tested by the search.
    pub config_chunk_tests: u64,
    pub search_configs: u32,
    pub search_units: usize,
    pub search_seed: u64,
    /// Devices used for GPU encode/decode/search; zero means CPU-only.
    pub gpu_devices: usize,
    /// One row per tested search configuration. Empty when no search ran.
    pub search_candidates: Vec<CandidateStat>,
    /// How many chunks ended up using each distinct model after the fixed
    /// baseline fallback. Empty when no search ran.
    pub winner_distribution: Vec<WinnerStat>,
}

/// One configuration candidate measured by the voxel-PAQ search.
#[derive(Clone, Debug, Default)]
pub struct CandidateStat {
    /// Position in the search candidate list.
    pub id: usize,
    pub params: VpaqParams,
    /// Coded bytes for this candidate, summed over every searched chunk.
    pub bytes: u64,
    /// Searched chunks where this candidate produced the smallest stream.
    pub wins: usize,
    /// True when the configuration enables a model the CUDA kernels do not
    /// implement. A CPU search can test these; the GPU search masks them out.
    pub cpu_only: bool,
}

/// One distinct model chosen by the search, with the number of chunks that
/// ended up using it after the fixed-baseline fallback.
#[derive(Clone, Debug, Default)]
pub struct WinnerStat {
    pub params: VpaqParams,
    /// Index in the candidate list, or `None` when the fixed baseline won and
    /// differs from every candidate.
    pub candidate_id: Option<usize>,
    pub chunks: usize,
}

/// Result of a CPU-side configuration search. It mirrors the measurement part
/// of the GPU search without touching the archive format.
#[derive(Clone, Debug, Default)]
pub struct SearchReport {
    /// Total chunks in the input.
    pub units: usize,
    /// Chunks actually tested.
    pub searched: usize,
    pub configs: Vec<VpaqParams>,
    pub candidates: Vec<CandidateStat>,
    pub winner_distribution: Vec<WinnerStat>,
    pub seed: u64,
    pub search_ms: f64,
    pub config_chunk_tests: u64,
    pub baseline: VpaqParams,
}

/// Group per-chunk model choices into a winner distribution sorted by chunk
/// count (descending) and then candidate id. Ties in the count keep the lower
/// id first; baseline-only winners sort after candidates.
fn summarize_winners(params: &[VpaqParams], candidates: &[CandidateStat]) -> Vec<WinnerStat> {
    let mut counts: Vec<(VpaqParams, usize)> = Vec::new();
    for &p in params {
        if let Some(entry) = counts.iter_mut().find(|(q, _)| *q == p) {
            entry.1 += 1;
        } else {
            counts.push((p, 1));
        }
    }
    let mut out: Vec<WinnerStat> = counts
        .into_iter()
        .map(|(params, chunks)| WinnerStat {
            candidate_id: candidates.iter().find(|c| c.params == params).map(|c| c.id),
            params,
            chunks,
        })
        .collect();
    out.sort_by(|a, b| {
        b.chunks
            .cmp(&a.chunks)
            .then_with(|| a.candidate_id.cmp(&b.candidate_id))
    });
    out
}

#[derive(Clone)]
struct ChunkRec {
    index: u16,
    compression: u8,
    raw: bool,
    /// Bitmask of heightmap types removed from the skeleton.
    heightmap_mask: u8,
    /// Bitmask of standard light arrays removed from section compounds.
    light_mask: u8,
    nbt_len: u32,
    skel_len: u32,
    /// Number of named `block_states` tags moved to the palette stream.
    palette_entries: u16,
    /// CNN model id; 0 for PAQ or the first/only model.
    cnn_model: u8,
}

struct RegionRec {
    x: i32,
    z: i32,
    timestamps: [u32; region::CHUNKS_PER_REGION],
    first_chunk: u32,
    n_chunks: u32,
}

fn region_dir(path: &Path) -> io::Result<PathBuf> {
    if path.is_dir() {
        let direct = path
            .read_dir()?
            .filter_map(|e| e.ok())
            .any(|e| e.path().extension().is_some_and(|x| x == "mca"));
        if direct {
            return Ok(path.to_path_buf());
        }
        let nested = path.join("region");
        if nested.is_dir() {
            return Ok(nested);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::NotFound,
        format!("{} is not a region directory", path.display()),
    ))
}

fn region_paths(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "mca"))
        .collect();
    v.sort();
    Ok(v)
}

#[inline]
fn packed_bits(n: usize) -> u32 {
    debug_assert!(n >= 2);
    let ceil = (usize::BITS - (n - 1).leading_zeros()).max(4);
    ceil.min(32)
}

#[inline]
fn longs_for(bits: u32) -> usize {
    let per_long = 64 / bits as usize;
    VOL.div_ceil(per_long)
}

/// A local palette index stored in a section buffer. Voxel-PAQ sections use
/// `u8` because their palettes never exceed 256 entries; the box experiment
/// keeps `u16` for arbitrary palettes.
trait PackedIndex: Copy + PartialEq {
    fn from_packed(v: u64) -> Self;
    fn packed(self) -> u64;
}

impl PackedIndex for u8 {
    fn from_packed(v: u64) -> Self {
        v as u8
    }
    fn packed(self) -> u64 {
        self as u64
    }
}

impl PackedIndex for u16 {
    fn from_packed(v: u64) -> Self {
        v as u16
    }
    fn packed(self) -> u64 {
        self as u64
    }
}

fn unpack_indices<T: PackedIndex>(data: &[i64], bits: u32, out: &mut [T; VOL]) -> bool {
    let per_long = 64 / bits as usize;
    let mask = (1u64 << bits) - 1;
    for (i, slot) in out.iter_mut().enumerate() {
        let li = i / per_long;
        if li >= data.len() {
            return false;
        }
        let off = ((i % per_long) * bits as usize) as u32;
        let v = (data[li] as u64) >> off;
        *slot = T::from_packed(v & mask);
    }
    true
}

fn pack_indices<T: PackedIndex>(indices: &[T; VOL], bits: u32) -> Vec<i64> {
    let per_long = 64 / bits as usize;
    let mut words = vec![0u64; longs_for(bits)];
    for (i, &idx) in indices.iter().enumerate() {
        let li = i / per_long;
        let off = ((i % per_long) * bits as usize) as u32;
        words[li] |= idx.packed() << off;
    }
    words.into_iter().map(|w| w as i64).collect()
}

/// The y ordering of a section and the top layer of the previous coded
/// section. A below layer is used only when the immediately preceding section
/// in the chunk is at `Y = current Y - 1` and was coded.
#[derive(Default)]
struct BelowTracker {
    y: Option<i64>,
    top: Option<Layer>,
}

impl BelowTracker {
    fn layer(&self, y: Option<i64>) -> Option<&Layer> {
        match (self.y, y, self.top.as_ref()) {
            (Some(prev), Some(cur), Some(top)) if prev.checked_add(1) == Some(cur) => Some(top),
            _ => None,
        }
    }

    fn advance(&mut self, y: Option<i64>, top: Option<Layer>) {
        self.y = y;
        self.top = top;
    }
}

fn section_y(section: &Tag) -> Option<i64> {
    section.get("Y").and_then(Tag::as_i64)
}

/// Map each local palette entry to the coarse block class used by
/// `FLAG_BLOCK_CLASS`. Entries without a parseable block-state key fall back to
/// `other`; encoder and decoder both read the palette from the stored NBT, so
/// the fallback is symmetric.
/// Block name as the model's vocabulary sees it: the `Name` field, or the
/// value of a legacy empty-key compound (Sunrise writes air that way). The
/// training tokenizer applies the same rule.
fn palette_name(tag: &Tag) -> Option<String> {
    match tag {
        Tag::Str(s) => Some(s.clone()),
        Tag::Int(n) => Some(format!("id:{n}")),
        Tag::Compound(items) => {
            if let Some((_, v)) = items.iter().find(|(k, _)| k.is_empty()) {
                v.as_str().map(|s| s.to_string())
            } else if let Some((_, v)) = items.iter().find(|(k, _)| k == "Name") {
                v.as_str().map(|s| s.to_string())
            } else if items.iter().any(|(k, _)| k == "id") {
                // Property-bearing entries (the `id` + `properties` form) are
                // the empty vocabulary token in the trainer, not their name.
                Some(String::new())
            } else {
                None
            }
        }
        _ => None,
    }
}

fn palette_classes(palette: &[Tag]) -> Vec<u8> {
    palette
        .iter()
        .map(|t| {
            nbt::block_state_key(t)
                .map_or(crate::vpaq::CLASS_OTHER, |k| crate::vpaq::block_class(&k))
        })
        .collect()
}

/// Decide whether a section's `block_states.data` long array can be moved to the
/// voxel stream. Returns the data field index, the unpacked indices, the index
/// bit width and the palette length. `plan_vpaq` and the palette-stream
/// benchmark both use this so they replace exactly the same sections.
fn section_data_index(items: &[(String, Tag)]) -> Option<(usize, [u8; VOL], u32, usize)> {
    let palette_list = match items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
    {
        Some(p) if p.len() >= 2 && p.len() <= 256 => p,
        _ => return None,
    };
    let palette_len = palette_list.len();
    let data_idx = items
        .iter()
        .position(|(k, t)| k == "data" && matches!(t, Tag::LongArray(_)))?;
    let bits = packed_bits(palette_len);
    let data = match &items[data_idx].1 {
        Tag::LongArray(v) => v,
        _ => unreachable!(),
    };
    if data.len() != longs_for(bits) {
        return None;
    }
    let mut indices = [0u8; VOL];
    if !unpack_indices(data, bits, &mut indices) {
        return None;
    }
    if indices.iter().any(|&i| i as usize >= palette_len) {
        return None;
    }
    if pack_indices(&indices, bits) != *data {
        return None;
    }
    Some((data_idx, indices, bits, palette_len))
}

fn plan_vpaq(
    section: &mut Tag,
    model: &mut crate::vpaq::VoxelModel,
    enc: &mut RangeEncoder,
    below: Option<&Layer>,
) -> Option<Layer> {
    let bc = section.get_mut("block_states")?;
    let Tag::Compound(items) = bc else {
        return None;
    };
    let (data_idx, indices, _bits, palette_len) = section_data_index(items)?;
    let palette_list = match items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
    {
        Some(p) => p,
        None => return None,
    };
    let classes = if model.params().flags & FLAG_BLOCK_CLASS != 0 {
        palette_classes(palette_list)
    } else {
        Vec::new()
    };
    let top = crate::vpaq::top_layer(&indices);
    model.encode_section(&indices, palette_len, &classes, below, enc);
    items[data_idx] = (VPAQ.to_string(), Tag::Byte(0));
    Some(top)
}

/// Validate a section and append its indices for the GPU voxel-PAQ path.
fn collect_vpaq(
    section: &mut Tag,
    indices_out: &mut Vec<u8>,
    palettes: &mut Vec<u16>,
    classes_out: &mut Vec<u8>,
    below_out: &mut Vec<u8>,
    below: bool,
) -> bool {
    let Some(bc) = section.get_mut("block_states") else {
        return false;
    };
    let Tag::Compound(items) = bc else {
        return false;
    };
    let palette_list = match items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
    {
        Some(p) if p.len() >= 2 && p.len() <= 256 => p,
        _ => return false,
    };
    let palette_len = palette_list.len();
    let classes = palette_classes(palette_list);
    let Some(data_idx) = items
        .iter()
        .position(|(k, t)| k == "data" && matches!(t, Tag::LongArray(_)))
    else {
        return false;
    };
    let bits = packed_bits(palette_len);
    let data = match &items[data_idx].1 {
        Tag::LongArray(v) => v,
        _ => unreachable!(),
    };
    if data.len() != longs_for(bits) {
        return false;
    }
    let mut indices = [0u8; VOL];
    if !unpack_indices(data, bits, &mut indices) {
        return false;
    }
    if indices.iter().any(|&i| i as usize >= palette_len) {
        return false;
    }
    if pack_indices(&indices, bits) != *data {
        return false;
    }
    indices_out.extend_from_slice(&indices);
    palettes.push(palette_len as u16);
    let mut padded = [0u8; crate::vpaq::SECTION_CLASSES];
    padded[..classes.len()].copy_from_slice(&classes);
    classes_out.extend_from_slice(&padded);
    below_out.push(below as u8);
    items[data_idx] = (VPAQ.to_string(), Tag::Byte(0));
    true
}

/// Section arrays for one chunk's voxel-PAQ model, in the exact shape the GPU
/// path gathers (`collect_chunk_gpu`). Both the CPU benchmark and the CUDA
/// kernel encode these same arrays, so the per-thread comparison uses identical
/// input, palette lengths and block-class / below-layer side information.
///
/// This does not touch the archive format and is not used by `pack`.
#[derive(Clone, Debug, Default)]
pub struct VpaqChunkArrays {
    /// 4096 local palette indices per coded section, in section order.
    pub indices: Vec<u8>,
    /// Palette length per coded section.
    pub palettes: Vec<u16>,
    /// `vpaq::SECTION_CLASSES` block classes per coded section.
    pub classes: Vec<u8>,
    /// One byte per coded section: 1 when the section immediately below it was
    /// coded and is at `Y - 1`, so its top layer supplies the below neighbour.
    pub below: Vec<u8>,
    /// Coded-section offsets into `indices`, always `[0, ..., n_sections]`.
    pub sections: Vec<u32>,
}

impl VpaqChunkArrays {
    pub fn section_count(&self) -> usize {
        self.palettes.len()
    }

    pub fn voxels(&self) -> usize {
        self.palettes.len() * 4096
    }

    pub fn bits(&self) -> u64 {
        self.voxels() as u64 * 8
    }
}

/// Parse one chunk and collect the voxel-PAQ section arrays. Sections without a
/// codable `block_states` are skipped exactly like `plan_vpaq` / the GPU
/// collector do.
pub fn collect_vpaq_chunk(chunk: &region::RawChunk) -> Option<VpaqChunkArrays> {
    let mut doc = nbt::parse(&chunk.nbt).ok()?;
    let sections = doc.root.get_mut("sections")?.as_list_mut()?;
    let mut out = VpaqChunkArrays {
        sections: vec![0],
        ..VpaqChunkArrays::default()
    };
    let mut prev_y = None;
    let mut prev_coded = false;
    for section in sections.iter_mut() {
        let y = section_y(section);
        let below = prev_coded && matches!((prev_y, y), (Some(p), Some(c)) if p + 1 == c);
        let coded = collect_vpaq(
            section,
            &mut out.indices,
            &mut out.palettes,
            &mut out.classes,
            &mut out.below,
            below,
        );
        if coded {
            out.sections.push(out.palettes.len() as u32);
        }
        prev_y = y;
        prev_coded = coded;
    }
    Some(out)
}

fn restore_section(
    section: &mut Tag,
    decoder: &mut VoxelSource<'_>,
    below: Option<&Layer>,
    cnn_model: u8,
) -> Result<Option<Layer>, String> {
    let Some(bc) = section.get_mut("block_states") else {
        return Ok(None);
    };
    let Tag::Compound(items) = bc else {
        return Ok(None);
    };
    let Some(pos) = items
        .iter()
        .position(|(k, t)| k == VPAQ && matches!(t, Tag::Byte(_)))
    else {
        return Ok(None);
    };
    let palette_list = items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
        .ok_or("missing palette")?;
    if palette_list.len() < 2 || palette_list.len() > 256 {
        return Err("voxel-PAQ data with an out-of-range palette".into());
    }
    let indices = {
        let classes = if decoder.needs_block_classes() {
            palette_classes(palette_list)
        } else {
            Vec::new()
        };
        let names: Vec<Option<String>> = palette_list.iter().map(palette_name).collect();
        decoder.decode_voxel(palette_list.len(), &classes, below, &names, cnn_model)?
    };
    let bits = packed_bits(palette_list.len());
    items[pos] = (
        "data".to_string(),
        Tag::LongArray(pack_indices(&indices, bits)),
    );
    Ok(Some(crate::vpaq::top_layer(&indices)))
}

// ------------------------------------------------------------- voxel source

/// A decoded voxel stream: either a range-coded section stream (Rust or one
/// chunk at a time) or the whole world's decoded indices from the GPU pass.
enum VoxelSource<'a> {
    Coded {
        model: crate::vpaq::VoxelModel,
        decoder: RangeDecoder<'a>,
    },
    Cnn {
        decoder: RangeDecoder<'a>,
        pack: &'a crate::cnn::ModelPack,
    },
    Hybrid {
        model: crate::vpaq::VoxelModel,
        decoder: RangeDecoder<'a>,
        pack: &'a crate::cnn::ModelPack,
    },
    Predecoded {
        data: &'a [u8],
        pos: usize,
    },
}

impl VoxelSource<'_> {
    /// Whether the decoded model needs the palette's block classes. The
    /// predecoded GPU buffer never does: the GPU pass already applied them.
    fn needs_block_classes(&self) -> bool {
        matches!(self, VoxelSource::Coded { model, .. } | VoxelSource::Hybrid { model, .. }
            if model.params().flags & FLAG_BLOCK_CLASS != 0)
    }

    fn decode_voxel(
        &mut self,
        palette_len: usize,
        palette_classes: &[u8],
        below: Option<&Layer>,
        palette_names: &[Option<String>],
        cnn_model: u8,
    ) -> Result<Section, String> {
        match self {
            VoxelSource::Coded { model, decoder } => {
                let mut out = [0u8; VOL];
                model.decode_section(palette_len, palette_classes, below, decoder, &mut out);
                Ok(out)
            }
            VoxelSource::Cnn { decoder, pack } => {
                let mut map = [crate::cnn::air_id(); 256];
                for (i, n) in palette_names.iter().enumerate() {
                    if let Some(n) = n {
                        if let Some(g) = crate::cnn::global_id(n) {
                            map[i] = g;
                        }
                    }
                }
                let model = pack.models.get(cnn_model as usize)
                    .ok_or_else(|| "bad CNN model id".to_string())?;
                crate::cnn::decode_section_with(model, decoder, palette_len, &map)
                    .ok_or_else(|| "invalid CNN voxel stream".to_string())
            }
            VoxelSource::Hybrid { model, decoder, pack } => {
                let mut map = [crate::cnn::air_id(); 256];
                for (i, n) in palette_names.iter().enumerate() {
                    if let Some(n) = n {
                        if let Some(g) = crate::cnn::global_id(n) {
                            map[i] = g;
                        }
                    }
                }
                let cnn = pack.models.get(cnn_model as usize)
                    .ok_or_else(|| "bad CNN model id".to_string())?;
                let (freq, group) = crate::cnn::read_section_table(decoder, palette_len, &map)
                    .ok_or_else(|| "invalid hybrid CNN table".to_string())?;
                let mut mix = crate::cnn::CnnMixer::new(cnn, palette_len, &map, freq, group);
                let mut out = [0u8; VOL];
                model.decode_section_fused(
                    palette_len,
                    palette_classes,
                    below,
                    decoder,
                    &mut out,
                    &mut mix,
                );
                Ok(out)
            }
            VoxelSource::Predecoded { data, pos } => {
                let end = pos.checked_add(VOL).ok_or("voxel buffer overflow")?;
                if end > data.len() {
                    return Err("voxel buffer is shorter than the section count".into());
                }
                let mut out = [0u8; VOL];
                out.copy_from_slice(&data[*pos..end]);
                *pos = end;
                Ok(out)
            }
        }
    }
}

// -------------------------------------------------------------------- pack

#[cfg(feature = "cuda")]
fn gpu_ranges(units: &[u32], gpus: usize) -> Vec<(usize, usize)> {
    let n = units.len().saturating_sub(1);
    if n == 0 {
        return Vec::new();
    }
    let g = gpus.max(1).min(n);
    let total = units[n] as u64;
    let mut out = Vec::with_capacity(g);
    let mut start = 0usize;
    for d in 1..=g {
        let target = total * d as u64 / g as u64;
        let mut end = if d == g { n } else { start };
        while end < n && (units[end] as u64) < target {
            end += 1;
        }
        if end == start && start < n {
            end += 1;
        }
        out.push((start, end));
        start = end;
    }
    out.retain(|(a, b)| a < b);
    out
}

#[cfg(feature = "cuda")]
fn encode_multi(
    lib: &Path,
    indices: &[u8],
    palettes: &[u16],
    classes: &[u8],
    below: &[u8],
    units: &[u32],
    params: &[VpaqParams],
    gpus: usize,
) -> io::Result<Vec<Vec<u8>>> {
    if gpus <= 1 {
        return crate::gpu::vpaq_encode_chunks(
            lib, indices, palettes, classes, below, units, params, 0,
        );
    }
    let ranges = gpu_ranges(units, gpus);
    let parts: Vec<io::Result<Vec<Vec<u8>>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .iter()
            .enumerate()
            .map(|(d, &(a, b))| {
                let ia = units[a] as usize;
                let ib = units[b] as usize;
                let idx = &indices[ia * 4096..ib * 4096];
                let pal = &palettes[ia..ib];
                let cls =
                    &classes[ia * crate::vpaq::SECTION_CLASSES..ib * crate::vpaq::SECTION_CLASSES];
                let bel = &below[ia..ib];
                let local: Vec<u32> = units[a..=b].iter().map(|v| v - units[a]).collect();
                let par = &params[a..b];
                let lib = lib.to_path_buf();
                scope.spawn(move || {
                    crate::gpu::vpaq_encode_chunks(&lib, idx, pal, cls, bel, &local, par, d as i32)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::new();
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn search_multi(
    lib: &Path,
    indices: &[u8],
    palettes: &[u16],
    classes: &[u8],
    below: &[u8],
    units: &[u32],
    configs: &[crate::vpaq::VpaqParams],
    max_units: usize,
    gpus: usize,
    sched: SearchSched,
) -> io::Result<crate::gpu::VpaqSearch> {
    if sched == SearchSched::Queue {
        let devices: Vec<i32> = (0..gpus.max(1) as i32).collect();
        return crate::gpu::vpaq_search_queue(
            lib, indices, palettes, classes, below, units, configs, max_units, &devices,
        );
    }
    let n = units.len() - 1;
    if gpus <= 1 || max_units != 0 {
        return crate::gpu::vpaq_search(
            lib, indices, palettes, classes, below, units, configs, max_units, 0,
        );
    }
    let ranges = gpu_ranges(units, gpus);
    let parts: Vec<io::Result<crate::gpu::VpaqSearch>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .iter()
            .enumerate()
            .map(|(d, &(a, b))| {
                let ia = units[a] as usize;
                let ib = units[b] as usize;
                let idx = &indices[ia * 4096..ib * 4096];
                let pal = &palettes[ia..ib];
                let cls =
                    &classes[ia * crate::vpaq::SECTION_CLASSES..ib * crate::vpaq::SECTION_CLASSES];
                let bel = &below[ia..ib];
                let local: Vec<u32> = units[a..=b].iter().map(|v| v - units[a]).collect();
                let lib = lib.to_path_buf();
                scope.spawn(move || {
                    crate::gpu::vpaq_search(&lib, idx, pal, cls, bel, &local, configs, 0, d as i32)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut best = Vec::with_capacity(n);
    let mut ids = Vec::with_capacity(n);
    let mut global = None;
    let mut global_bytes = u64::MAX;
    let mut candidate_bytes = vec![0u64; configs.len()];
    let mut candidate_wins = vec![0usize; configs.len()];
    let mut devices = Vec::new();
    for (p, &(a, _)) in parts.into_iter().zip(ranges.iter()) {
        let p = p?;
        ids.extend(p.ids.iter().map(|&i| i + a));
        devices.extend(p.devices);
        best.extend(p.best);
        for (total, add) in candidate_bytes.iter_mut().zip(&p.candidate_bytes) {
            *total += *add;
        }
        for (total, add) in candidate_wins.iter_mut().zip(&p.candidate_wins) {
            *total += *add;
        }
        if p.global_bytes < global_bytes {
            global_bytes = p.global_bytes;
            global = Some(p.global);
        }
    }
    Ok(crate::gpu::VpaqSearch {
        units: n,
        ids,
        best,
        global: global.unwrap_or_default(),
        global_bytes,
        candidate_bytes,
        candidate_wins,
        devices,
        queue: None,
    })
}

#[cfg(feature = "cuda")]
fn decode_multi(
    lib: &Path,
    streams: &[&[u8]],
    palettes: &[u16],
    classes: &[u8],
    below: &[u8],
    units: &[u32],
    params: &[VpaqParams],
    gpus: usize,
) -> io::Result<Vec<u8>> {
    if gpus <= 1 {
        return crate::gpu::vpaq_decode_chunks(
            lib, streams, palettes, classes, below, units, params, 0,
        );
    }
    let ranges = gpu_ranges(units, gpus);
    let parts: Vec<io::Result<Vec<u8>>> = std::thread::scope(|scope| {
        let handles: Vec<_> = ranges
            .iter()
            .enumerate()
            .map(|(d, &(a, b))| {
                let ia = units[a] as usize;
                let ib = units[b] as usize;
                let local_streams: Vec<&[u8]> = streams[a..b].to_vec();
                let pal = &palettes[ia..ib];
                let cls =
                    &classes[ia * crate::vpaq::SECTION_CLASSES..ib * crate::vpaq::SECTION_CLASSES];
                let bel = &below[ia..ib];
                let local: Vec<u32> = units[a..=b].iter().map(|v| v - units[a]).collect();
                let par = &params[a..b];
                let lib = lib.to_path_buf();
                scope.spawn(move || {
                    crate::gpu::vpaq_decode_chunks(
                        &lib,
                        &local_streams,
                        pal,
                        cls,
                        bel,
                        &local,
                        par,
                        d as i32,
                    )
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::new();
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

/// Serialize a parsed chunk exactly like `nbt::write`, while moving every
/// section `block_states` compound and `biomes` tag to its own stream. An empty
/// compound placeholder stays at the original position, so key order is
/// preserved and decode can splice the exact named tag back in.
fn write_skeleton_split(doc: &nbt::Document) -> (Vec<u8>, Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let mut out = Vec::new();
    let mut palettes = Vec::new();
    let mut biomes = Vec::new();

    out.push(doc.root.type_id());
    nbt::write_string(&mut out, &doc.root_name);

    let Tag::Compound(items) = &doc.root else {
        // `parse` only produces compound roots; keep a safe fallback.
        nbt::write_payload(&mut out, &doc.root);
        return (out, palettes, biomes);
    };

    for (key, value) in items {
        if key == "sections" {
            out.push(value.type_id());
            nbt::write_string(&mut out, key);

            if let Tag::List { elem_type, items } = value {
                out.push(*elem_type);
                out.extend_from_slice(&(items.len() as i32).to_be_bytes());

                for section in items {
                    if let Tag::Compound(fields) = section {
                        for (field, value) in fields {
                            if field == "block_states" && matches!(value, Tag::Compound(_)) {
                                // Keep the field name in place (so section key
                                // order is preserved) but move the complete
                                // named tag to the palette stream. This is the
                                // exact stream 7-Zip was verified on.
                                let mut named = Vec::new();
                                nbt::write_named(&mut named, field, value);
                                palettes.push(named);
                                nbt::write_named(&mut out, field, &Tag::Compound(Vec::new()));
                            } else if field == "biomes" {
                                // Same split as the palette: the exact named
                                // tag moves to its own stream and the field
                                // position keeps an empty compound placeholder.
                                let mut named = Vec::new();
                                nbt::write_named(&mut named, field, value);
                                biomes.push(named);
                                nbt::write_named(&mut out, field, &Tag::Compound(Vec::new()));
                            } else {
                                nbt::write_named(&mut out, field, value);
                            }
                        }
                        out.push(nbt::TAG_END);
                    } else {
                        nbt::write_payload(&mut out, section);
                    }
                }
            } else {
                nbt::write_payload(&mut out, value);
            }
        } else {
            nbt::write_named(&mut out, key, value);
        }
    }

    if doc.root.type_id() == nbt::TAG_COMPOUND {
        out.push(nbt::TAG_END);
    }
    (out, palettes, biomes)
}

/// 7-Zip `CEncProps::Normalize` for PPMd, with the ultra level's 256 MiB
/// default. `raw_len` is the size of the single stream being compressed.
pub fn palette_ppmd_mem(raw_len: usize) -> u32 {
    let reduce = raw_len as u64;
    let mut mem = PALETTE_PPMD_DEFAULT_MEM;
    if mem / 16 > reduce {
        for i in 16..32 {
            let m = 1u64 << i;
            if reduce <= m / 16 {
                if mem > m {
                    mem = m;
                }
                break;
            }
        }
    }
    mem as u32
}

fn encode_palette_ppmd(data: &[u8], order: u32, mem: u32) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut enc = Ppmd7Encoder::new(&mut out, order, mem).map_err(io::Error::other)?;
    enc.write_all(data)?;
    // 7-Zip's PPMd7 coder does not write an end marker; the raw length bounds
    // the decoder. `finish(false)` matches that behaviour byte for byte.
    enc.finish(false)?;
    Ok(out)
}

fn decode_palette_ppmd(data: &[u8], order: u32, mem: u32, raw_len: usize) -> io::Result<Vec<u8>> {
    let mut out = vec![0u8; raw_len];
    let mut dec = Ppmd7Decoder::new(data, order, mem).map_err(io::Error::other)?;
    dec.read_exact(&mut out)?;
    Ok(out)
}

fn encode_palette_xz(data: &[u8]) -> io::Result<Vec<u8>> {
    let stream = Stream::new_easy_encoder(9 | (1 << 31), Check::Crc64).map_err(io::Error::other)?;
    let mut enc = XzEncoder::new_stream(Vec::new(), stream);
    enc.write_all(data)?;
    enc.finish()
}

/// Fixed block size for the skeleton's multithreaded xz stream. Block
/// boundaries depend only on this size, never on the worker count, so the
/// archive bytes stay identical for `--threads 0` and `--threads N`.
const SKEL_XZ_BLOCK: u64 = 8 << 20;

/// Multithreaded xz -9e. Each block is independent, so this trades a little
/// cross-block context for parallel compression; the block size is fixed.
fn encode_skeleton_xz_mt(data: &[u8], threads: u32) -> io::Result<Vec<u8>> {
    let mut builder = MtStreamBuilder::new();
    builder
        .preset(9 | (1 << 31))
        .threads(threads.max(1))
        .block_size(SKEL_XZ_BLOCK)
        .check(Check::Crc64)
        .timeout_ms(300);
    let stream = builder.encoder().map_err(io::Error::other)?;
    let mut enc = XzEncoder::new_stream(Vec::new(), stream);
    enc.write_all(data)?;
    enc.finish()
}

/// Encode a skeleton blob: try raw `xz -9e` and the NBT token stream
/// token stream (`src/ntok.rs`) followed by `xz -9e`, keep the smaller, and
/// return `(coder code, bytes, token length)`. Code 2 is raw xz, code 3 is
/// xz + ntok; both are exact. The two candidate streams are compressed in
/// parallel on a fixed multithreaded xz block layout.
fn encode_skeleton_stream(raw: &[u8], threads: usize) -> io::Result<(u8, Vec<u8>, usize)> {
    let token = crate::ntok::encode(raw);
    let total = threads.max(1);
    let mt = (total / 2).max(1) as u32;
    let (xz, token_z) = match &token {
        Some(t) if total > 1 => std::thread::scope(|scope| {
            let a = scope.spawn(|| encode_skeleton_xz_mt(raw, mt));
            let b = scope.spawn(|| encode_skeleton_xz_mt(t, mt));
            (a.join().unwrap(), b.join().unwrap())
        }),
        Some(t) => (
            encode_skeleton_xz_mt(raw, 1),
            encode_skeleton_xz_mt(t, 1),
        ),
        None => (
            encode_skeleton_xz_mt(raw, total as u32),
            Ok(Vec::new()),
        ),
    };
    let xz = xz?;
    let token_z = token_z?;
    if let Some(t) = token {
        if token_z.len() < xz.len() {
            return Ok((3, token_z, t.len()));
        }
    }
    Ok((2, xz, 0))
}

/// Decode skeleton coders kept for older archives: code 0 is zlib, code 2 is
/// raw xz and code 3 is xz over the NBT token stream.
/// Largest expansion ratio accepted for any archive stream. Legitimate
/// streams stay well below this (the skeleton is ~30x, palettes ~80x), so a
/// declared output far above the coded size is a decompression bomb.
const MAX_STREAM_RATIO: usize = 4096;

fn checked_raw_len(raw_len: usize, coded_len: usize) -> io::Result<usize> {
    checked_raw_len_ratio(raw_len, coded_len, MAX_STREAM_RATIO)
}

/// Palette and biome streams compress ~70-170x on the benchmark worlds. A
/// 1024x ceiling still admits highly repetitive worlds but rejects the
/// multi-thousand-x streams used to justify large PPMd arenas.
const MAX_PALETTE_STREAM_RATIO: usize = 1024;

fn checked_raw_len_ratio(raw_len: usize, coded_len: usize, ratio: usize) -> io::Result<usize> {
    let limit = coded_len.saturating_mul(ratio).max(1 << 20);
    if raw_len > limit {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("declared stream length {raw_len} exceeds {limit} for {coded_len} coded bytes"),
        ));
    }
    Ok(raw_len)
}

fn decode_skeleton(coder: u8, raw_len: usize, z: &[u8]) -> io::Result<Vec<u8>> {
    let raw_len = checked_raw_len(raw_len, z.len())?;
    let limit = (raw_len as u64).saturating_add(1);
    let out = match coder {
        0 => {
            let mut v = Vec::new();
            ZlibDecoder::new(z).take(limit).read_to_end(&mut v)?;
            v
        }
        2 => {
            let mut v = Vec::new();
            XzDecoder::new(z).take(limit).read_to_end(&mut v)?;
            v
        }
        3 => {
            let mut v = Vec::new();
            XzDecoder::new(z).take(limit).read_to_end(&mut v)?;
            crate::ntok::decode(&v)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
        }
        _ => return Err(bad()),
    };
    if out.len() != raw_len {
        return Err(bad());
    }
    Ok(out)
}

fn decode_palette_xz(data: &[u8], raw_len: usize) -> io::Result<Vec<u8>> {
    let limit = (raw_len as u64).saturating_add(1);
    let mut out = Vec::new();
    XzDecoder::new(data).take(limit).read_to_end(&mut out)?;
    if out.len() != raw_len {
        return Err(bad());
    }
    Ok(out)
}

/// Rebuild the exact raw palette stream that `pack` hands to the palette coder,
/// without running the (slow) voxel encoder. The `block_states.data` long array
/// is replaced by the `__data_vpaq` sentinel under the same predicate `plan_vpaq`
/// uses, so this produces the byte-identical stream. Used by `palbench` and the
/// palette tests.
/// Per-block-state bitmask of the heightmap types the block satisfies. Bit
/// `ty` is set when the block was seen at the stored `HEIGHTMAP_ORDER[ty]`
/// boundary and never above one in this archive. The table is learned during
/// pack and written to the archive; chunks are only allowed to drop a
/// heightmap after recomputation with this exact table matches the stored
/// bytes.
#[derive(Clone, Default)]
struct HeightmapModel {
    masks: HashMap<String, u8>,
}

impl HeightmapModel {
    fn mask(&self, key: &str) -> u8 {
        self.masks.get(key).copied().unwrap_or(0)
    }

    fn sorted_entries(&self) -> Vec<(String, u8)> {
        let mut entries: Vec<(String, u8)> =
            self.masks.iter().map(|(k, m)| (k.clone(), *m)).collect();
        entries.sort();
        entries
    }
}

fn is_air_key(key: &str) -> bool {
    matches!(
        key,
        "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air"
    )
}

/// Walk every block state in a chunk, calling `f(column, world_y, block_key)`.
/// Column is `z * 16 + x`. Returns false if any section cannot be decoded
/// exactly, in which case the chunk must keep its stored heightmaps.
fn walk_blocks(doc: &nbt::Document, mut f: impl FnMut(usize, i32, &str)) -> bool {
    let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) else {
        return true;
    };
    let mut keys: Vec<String> = Vec::new();
    for section in sections {
        let Some(y) = section.get("Y").and_then(Tag::as_i64) else {
            return false;
        };
        if !(-1024..=1024).contains(&y) {
            return false;
        }
        let y = y as i32;
        let Some(bc) = section.get("block_states") else {
            continue;
        };
        let Some(palette) = bc.get("palette").and_then(Tag::as_list) else {
            return false;
        };
        if palette.is_empty() {
            return false;
        }
        keys.clear();
        keys.reserve(palette.len());
        for entry in palette {
            let Some(key) = nbt::block_state_key(entry) else {
                return false;
            };
            keys.push(key);
        }

        match bc.get("data").and_then(Tag::as_long_array) {
            None => {
                // A single palette entry means the whole section is that state.
                if palette.len() != 1 {
                    return false;
                }
                let key = keys[0].as_str();
                for z in 0..16usize {
                    for x in 0..16usize {
                        let col = z * 16 + x;
                        for ly in 0..16i32 {
                            f(col, y * 16 + ly, key);
                        }
                    }
                }
            }
            Some(data) => {
                if palette.len() < 2 {
                    return false;
                }
                let bits = packed_bits(palette.len());
                if data.len() != longs_for(bits) {
                    return false;
                }
                let mut indices = [0u16; VOL];
                if !unpack_indices(data, bits, &mut indices) {
                    return false;
                }
                for (i, &idx) in indices.iter().enumerate() {
                    let idx = idx as usize;
                    if idx >= keys.len() {
                        return false;
                    }
                    let col = i % 256;
                    let world_y = y * 16 + (i / 256) as i32;
                    f(col, world_y, keys[idx].as_str());
                }
            }
        }
    }
    true
}

/// Lowest section start in a chunk. Vanilla 1.18+ worlds use -64, but deriving
/// it from the chunk keeps the recomputation independent of that constant. The
/// same function runs at pack and unpack, so the result is symmetric.
fn chunk_min_y(doc: &nbt::Document) -> Option<i32> {
    let sections = doc.root.get("sections").and_then(Tag::as_list)?;
    let mut min = None;
    for section in sections {
        let y = section.get("Y").and_then(Tag::as_i64)?;
        if !(-1024..=1024).contains(&y) {
            return None;
        }
        let y = y as i32 * 16;
        min = Some(min.map_or(y, |m: i32| m.min(y)));
    }
    min
}

/// Decode a 9-bit heightmap long array (37 longs, 256 columns). Other widths
/// are left alone by the omission pass.
fn decode_heightmap_9(raw: &[i64]) -> Option<[u16; 256]> {
    if raw.len() != 37 {
        return None;
    }
    let mut out = [0u16; 256];
    for (i, slot) in out.iter_mut().enumerate() {
        let li = i / 7;
        let off = (i % 7) * 9;
        *slot = (((raw[li] as u64) >> off) & 0x1ff) as u16;
    }
    Some(out)
}

fn pack_heightmap_9(values: &[i32; 256]) -> Option<Vec<i64>> {
    let mut words = vec![0u64; 37];
    for (i, &v) in values.iter().enumerate() {
        if !(0..=0x1ff).contains(&v) {
            return None;
        }
        words[i / 7] |= (v as u64) << ((i % 7) * 9);
    }
    Some(words.into_iter().map(|w| w as i64).collect())
}

/// Recompute every heightmap type from the decoded blocks. Returns None if a
/// section cannot be decoded exactly. Values use the Minecraft convention
/// `y - min_y + 1`, with 0 meaning no matching block in the column.
fn compute_heightmap_values(
    doc: &nbt::Document,
    model: &HeightmapModel,
) -> Option<[[i32; 256]; HEIGHTMAP_COUNT]> {
    let min_y = chunk_min_y(doc)?;
    let mut tops = [[min_y - 1; 256]; HEIGHTMAP_COUNT];
    let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) else {
        // No sections means an all-air column: every heightmap is 0.
        return Some([[0; 256]; HEIGHTMAP_COUNT]);
    };
    let mut masks: Vec<u8> = Vec::new();
    for section in sections {
        let y = section.get("Y").and_then(Tag::as_i64)?;
        if !(-1024..=1024).contains(&y) {
            return None;
        }
        let y = y as i32;
        let Some(bc) = section.get("block_states") else {
            continue;
        };
        let palette = bc.get("palette").and_then(Tag::as_list)?;
        if palette.is_empty() {
            return None;
        }
        masks.clear();
        masks.reserve(palette.len());
        for entry in palette {
            let key = nbt::block_state_key(entry)?;
            masks.push(model.mask(&key));
        }
        match bc.get("data").and_then(Tag::as_long_array) {
            None => {
                if palette.len() != 1 {
                    return None;
                }
                let mask = masks[0];
                let top_y = y * 16 + 15;
                for ty in 0..HEIGHTMAP_COUNT {
                    if mask & (1 << ty) == 0 {
                        continue;
                    }
                    for col in 0..256 {
                        if top_y > tops[ty][col] {
                            tops[ty][col] = top_y;
                        }
                    }
                }
            }
            Some(data) => {
                if palette.len() < 2 {
                    return None;
                }
                let bits = packed_bits(palette.len());
                if data.len() != longs_for(bits) {
                    return None;
                }
                let mut indices = [0u16; VOL];
                if !unpack_indices(data, bits, &mut indices) {
                    return None;
                }
                for (i, &idx) in indices.iter().enumerate() {
                    let idx = idx as usize;
                    if idx >= masks.len() {
                        return None;
                    }
                    let mask = masks[idx];
                    if mask == 0 {
                        continue;
                    }
                    let col = i % 256;
                    let world_y = y * 16 + (i / 256) as i32;
                    for (ty, top) in tops.iter_mut().enumerate() {
                        if mask & (1 << ty) != 0 && world_y > top[col] {
                            top[col] = world_y;
                        }
                    }
                }
            }
        }
    }
    let mut values = [[0i32; 256]; HEIGHTMAP_COUNT];
    for ty in 0..HEIGHTMAP_COUNT {
        for col in 0..256 {
            values[ty][col] = tops[ty][col] - min_y + 1;
        }
    }
    Some(values)
}

/// Whether a Heightmaps compound is a subsequence of the canonical order.
fn canonical_heightmap_order(items: &[(String, Tag)]) -> bool {
    let mut last: Option<usize> = None;
    for (key, _) in items {
        let Some(rank) = heightmap_rank(key) else {
            return false;
        };
        if last.is_some_and(|prev| rank <= prev) {
            return false;
        }
        last = Some(rank);
    }
    true
}

const LIGHT_ARRAY_BYTES: usize = 2048;
const LIGHT_VOXELS: usize = 4096;
const LIGHT_TYPES: usize = 2;
/// Fixed number of independent residual streams per light type. A fixed count
/// (not derived from `--threads`) keeps archives byte-identical for any worker
/// count; decode runs the shards in parallel and the streams are contiguous
/// slices of archive order, so only the adaptive-model reset cost changes.
const LIGHT_SHARDS: usize = 8;
const LIGHT_NAMES: [&str; LIGHT_TYPES] = ["BlockLight", "SkyLight"];

#[derive(Clone, Copy, Default)]
struct LightProps {
    emission: u8,
    opacity: u8,
}

fn key_base(key: &str) -> &str {
    let base = key.split('[').next().unwrap_or(key);
    base.strip_prefix("minecraft:").unwrap_or(base)
}

fn key_prop<'a>(key: &'a str, name: &str) -> Option<&'a str> {
    let props = key.split_once('[')?.1.strip_suffix(']')?;
    for prop in props.split(',') {
        let (k, v) = prop.split_once('=')?;
        if k == name {
            return Some(v);
        }
    }
    None
}

fn light_props(key: &str) -> LightProps {
    let name = key_base(key);
    let lit = key_prop(key, "lit") != Some("false");
    let berries = key_prop(key, "berries") == Some("true");
    let emission = match name {
        "lava"
        | "glowstone"
        | "sea_lantern"
        | "shroomlight"
        | "jack_o_lantern"
        | "beacon"
        | "conduit"
        | "end_gateway"
        | "fire"
        | "soul_fire"
        | "campfire"
        | "soul_campfire"
        | "lantern"
        | "soul_lantern"
        | "respawn_anchor"
        | "ochre_froglight"
        | "verdant_froglight"
        | "pearlescent_froglight" => 15,
        "torch" | "wall_torch" => 14,
        "cave_vines" | "cave_vines_plant" => {
            if berries {
                14
            } else {
                0
            }
        }
        "crying_obsidian" => 10,
        "soul_torch" | "soul_wall_torch" => 10,
        "redstone_ore" | "deepslate_redstone_ore" => {
            if lit {
                9
            } else {
                0
            }
        }
        "glow_lichen" => 7,
        "redstone_torch" | "redstone_wall_torch" => {
            if lit {
                7
            } else {
                0
            }
        }
        "sculk_catalyst" => 6,
        "amethyst_cluster" => 5,
        "magma_block" => 3,
        "sculk_sensor" | "calibrated_sculk_sensor" => 1,
        "light" => key_prop(key, "level")
            .and_then(|v| v.parse().ok())
            .unwrap_or(15),
        _ => 0,
    };

    let opacity = if matches!(
        name,
        "air" | "cave_air" | "void_air" | "glass" | "tinted_glass" | "glass_pane"
    ) || name.ends_with("_glass")
        || name.ends_with("_glass_pane")
        || name.contains("torch")
        || name.ends_with("_rail")
        || name == "rail"
        || name.ends_with("_button")
        || name.ends_with("_lever")
        || name.ends_with("_pressure_plate")
        || name.ends_with("_sign")
        || name.ends_with("_banner")
        || name.ends_with("_carpet")
        || name.ends_with("_sapling")
        || name.ends_with("_flower")
        || name == "flower_pot"
        || name == "ladder"
        || name == "chain"
        || name == "vine"
        || name == "glow_lichen"
        || name == "sculk_vein"
        || name == "sugar_cane"
        || name == "short_grass"
        || name == "tall_grass"
        || name == "fern"
        || name == "large_fern"
        || name == "dead_bush"
        || name == "brown_mushroom"
        || name == "red_mushroom"
        || name == "crimson_fungus"
        || name == "warped_fungus"
    {
        0
    } else if name == "lava" {
        15
    } else if name == "water" || name == "bubble_column" {
        1
    } else if name == "ice" || name == "packed_ice" || name == "blue_ice" || name == "frosted_ice" {
        3
    } else if name.ends_with("_leaves")
        || name.ends_with("_stairs")
        || name.ends_with("_slab")
        || name.ends_with("_fence")
        || name.ends_with("_fence_gate")
        || name.ends_with("_wall")
        || name.ends_with("_door")
        || name.ends_with("_trapdoor")
        || name.ends_with("_pane")
        || name == "cobweb"
        || name == "slime_block"
        || name == "honey_block"
        || name == "sculk"
    {
        1
    } else if name == "snow" {
        0
    } else {
        15
    };

    LightProps { emission, opacity }
}

fn light_nibble(raw: &[i8], i: usize) -> u8 {
    ((raw[i / 2] as u8) >> ((i & 1) * 4)) & 0x0f
}

fn pack_light_nibbles(values: &[u8]) -> Vec<i8> {
    values
        .chunks_exact(2)
        .map(|p| (p[0] | (p[1] << 4)) as i8)
        .collect()
}

fn push_light_neighbours(index: usize, n: usize, out: &mut [usize; 6]) -> usize {
    let x = index % 16;
    let z = (index / 16) % 16;
    let mut k = 0;
    if x > 0 {
        out[k] = index - 1;
        k += 1;
    }
    if x < 15 {
        out[k] = index + 1;
        k += 1;
    }
    if z > 0 {
        out[k] = index - 16;
        k += 1;
    }
    if z < 15 {
        out[k] = index + 16;
        k += 1;
    }
    if index >= 256 {
        out[k] = index - 256;
        k += 1;
    }
    if index + 256 < n {
        out[k] = index + 256;
        k += 1;
    }
    k
}

/// Build the per-voxel opacity/emission grid of a chunk from its block states.
/// Returns `(lowest section Y, section count, emission, opacity)`.
fn chunk_light_grid(doc: &nbt::Document) -> Option<(i32, usize, Vec<u8>, Vec<u8>)> {
    let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) else {
        return Some((0, 0, Vec::new(), Vec::new()));
    };
    if sections.is_empty() {
        return Some((0, 0, Vec::new(), Vec::new()));
    }
    let mut ys = Vec::with_capacity(sections.len());
    for section in sections {
        let y = section.get("Y").and_then(Tag::as_i64)?;
        if !(-1024..=1024).contains(&y) {
            return None;
        }
        ys.push(y as i32);
    }
    let mut sorted = ys.clone();
    sorted.sort_unstable();
    sorted.dedup();
    if sorted.len() != ys.len() {
        return None;
    }
    let min_y = sorted[0];
    let max_y = *sorted.last().unwrap();
    let ny = (max_y - min_y + 1) as usize;
    if ny > 256 {
        return None;
    }
    let mut emission = vec![0u8; ny * LIGHT_VOXELS];
    let mut opacity = vec![0u8; ny * LIGHT_VOXELS];
    for (section, &y) in sections.iter().zip(ys.iter()) {
        let off = (y - min_y) as usize * LIGHT_VOXELS;
        let Some(bc) = section.get("block_states") else {
            continue;
        };
        let palette = bc.get("palette").and_then(Tag::as_list)?;
        if palette.is_empty() {
            return None;
        }
        let mut props = Vec::with_capacity(palette.len());
        for entry in palette {
            props.push(light_props(&nbt::block_state_key(entry)?));
        }
        match bc.get("data").and_then(Tag::as_long_array) {
            None => {
                if palette.len() != 1 {
                    return None;
                }
                emission[off..off + LIGHT_VOXELS].fill(props[0].emission);
                opacity[off..off + LIGHT_VOXELS].fill(props[0].opacity);
            }
            Some(data) => {
                if palette.len() < 2 {
                    return None;
                }
                let bits = packed_bits(palette.len());
                if data.len() != longs_for(bits) {
                    return None;
                }
                let mut indices = [0u16; VOL];
                if !unpack_indices(data, bits, &mut indices) {
                    return None;
                }
                for (i, &idx) in indices.iter().enumerate() {
                    let p = props.get(idx as usize)?;
                    emission[off + i] = p.emission;
                    opacity[off + i] = p.opacity;
                }
            }
        }
    }
    Some((min_y, ny, emission, opacity))
}

fn propagate_light(mut light: Vec<u8>, opacity: &[u8]) -> Vec<u8> {
    let n = light.len();
    if n == 0 {
        return light;
    }
    let mut buckets: [Vec<u32>; 16] = std::array::from_fn(|_| Vec::new());
    for (i, &v) in light.iter().enumerate() {
        if v > 1 {
            buckets[v as usize].push(i as u32);
        }
    }
    let mut neighbours = [0usize; 6];
    for level in (1..=15usize).rev() {
        while let Some(i) = buckets[level].pop() {
            let i = i as usize;
            if light[i] as usize != level {
                continue;
            }
            let k = push_light_neighbours(i, n, &mut neighbours);
            for &j in &neighbours[..k] {
                if opacity[j] >= 15 {
                    continue;
                }
                let dec = opacity[j].max(1) as usize;
                let nl = level.saturating_sub(dec);
                if nl > light[j] as usize {
                    light[j] = nl as u8;
                    if nl > 1 {
                        buckets[nl].push(j as u32);
                    }
                }
            }
        }
    }
    light
}

fn compute_block_light(opacity: &[u8], emission: &[u8]) -> Vec<u8> {
    propagate_light(emission.to_vec(), opacity)
}

fn compute_sky_light(opacity: &[u8], ny: usize) -> Vec<u8> {
    let n = ny * LIGHT_VOXELS;
    let mut light = vec![0u8; n];
    if n == 0 {
        return light;
    }
    for z in 0..16usize {
        for x in 0..16usize {
            for wy in (0..ny * 16).rev() {
                let i = wy * 256 + z * 16 + x;
                if opacity[i] != 0 {
                    break;
                }
                light[i] = 15;
            }
        }
    }
    // Direct-sky cells hold 15; the common propagation fills the shadowed cells.
    propagate_light(light, opacity)
}

/// Recomputed light plus the side data the dedicated light-residual model uses
/// for context. `top[col]` is the highest world y with direct sky in that
/// column, or one below the chunk when the column never sees sky.
struct LightData {
    values: [Vec<u8>; LIGHT_TYPES],
    emission: Vec<u8>,
    top: Vec<i32>,
    min_y: i32,
    ys: Vec<i32>,
}

fn compute_light_data(doc: &nbt::Document) -> Option<LightData> {
    let (min_y, ny, emission, opacity) = chunk_light_grid(doc)?;
    let ys = doc
        .root
        .get("sections")
        .and_then(Tag::as_list)
        .map(|sections| {
            sections
                .iter()
                .filter_map(|section| section.get("Y").and_then(Tag::as_i64).map(|y| y as i32))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    if ny == 0 {
        return Some(LightData {
            values: [Vec::new(), Vec::new()],
            emission,
            top: vec![min_y * 16 - 1; 256],
            min_y,
            ys,
        });
    }
    let block = compute_block_light(&opacity, &emission);
    let sky = compute_sky_light(&opacity, ny);
    let mut top = vec![min_y * 16 - 1; 256];
    for col in 0..256 {
        for cy in (0..ny * 16).rev() {
            if sky[cy * 256 + col] == 15 {
                top[col] = min_y * 16 + cy as i32;
                break;
            }
        }
    }
    Some(LightData {
        values: [block, sky],
        emission,
        top,
        min_y,
        ys,
    })
}

const RESIDUAL_SPARSE: u8 = 1;
const RESIDUAL_RLE: u8 = 2;
const RESIDUAL_DENSE: u8 = 3;

#[inline]
fn put_var_u32(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[inline]
fn get_var_u32(r: &mut Rd<'_>) -> io::Result<u32> {
    let mut v = 0u32;
    for shift in (0..35).step_by(7) {
        let b = r.u8()?;
        v |= ((b & 0x7f) as u32) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(bad())
}

#[inline]
fn zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
fn unzigzag(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

/// Replace every standard 9-bit heightmap with a recomputation plus a residual
/// record. Returns `(type bitmask, raw skeleton bytes removed, record, old
/// payload size, mismatching columns)`. Nonstandard keys stay untouched, and
/// explicit insertion positions preserve key order when the compound is not in
/// canonical form. `values` must have been computed before section data was
/// replaced by voxel sentinels.
fn omit_heightmaps(
    doc: &mut nbt::Document,
    values: &[[i32; 256]; HEIGHTMAP_COUNT],
) -> Option<(u8, usize, hres::ChunkRecord, usize, usize)> {
    let Some(Tag::Compound(items)) = doc.root.get_mut("Heightmaps") else {
        return None;
    };
    let canonical = canonical_heightmap_order(items);
    let original_len = items.len();
    let mut occurrences = [0u8; HEIGHTMAP_COUNT];
    for (key, _) in items.iter() {
        if let Some(ty) = heightmap_rank(key) {
            occurrences[ty] += 1;
        }
    }

    let mut mask = 0u8;
    let mut saved = 0usize;
    let mut positions = [0u8; HEIGHTMAP_COUNT];
    let mut stored = [None::<[u16; 256]>; HEIGHTMAP_COUNT];
    let mut kept = Vec::with_capacity(original_len);
    for (pos, (key, value)) in std::mem::take(items).into_iter().enumerate() {
        let mut removed = false;
        if let Some(ty) = heightmap_rank(&key) {
            if occurrences[ty] == 1 {
                if let Tag::LongArray(raw) = &value {
                    if let Some(arr) = decode_heightmap_9(raw) {
                        mask |= 1 << ty;
                        positions[ty] = pos as u8;
                        stored[ty] = Some(arr);
                        saved += 1 + 2 + key.len() + 4 + raw.len() * 8;
                        removed = true;
                    }
                }
            }
        }
        if !removed {
            kept.push((key, value));
        }
    }
    *items = kept;
    if mask == 0 {
        return None;
    }

    let mut record = hres::ChunkRecord {
        canonical,
        positions,
        stored,
        mode: [0; HEIGHTMAP_COUNT],
    };
    // Size of the old per-chunk byte record, kept for the statistics report.
    let mut raw_len =
        1 + if canonical {
            0
        } else {
            mask.count_ones() as usize
        } + 1;
    let mut mismatches = 0usize;
    for ty in 0..HEIGHTMAP_COUNT {
        if mask & (1 << ty) == 0 {
            continue;
        }
        let arr = stored[ty].expect("removed heightmap has stored values");
        let (mode, payload) = hres::analyze(&arr, &values[ty]);
        record.mode[ty] = mode;
        if mode != 0 {
            raw_len += payload;
            for (col, &v) in arr.iter().enumerate() {
                mismatches += (v as i32 != values[ty][col]) as usize;
            }
        }
    }
    Some((mask, saved, record, raw_len, mismatches))
}

/// Reinsert omitted heightmaps from their decoded stored arrays. `None` for a
/// type means the stored array is exactly the recomputed one.
fn restore_heightmaps(
    doc: &mut nbt::Document,
    mask: u8,
    record: &hres::ChunkRecord,
    computed: &[[i32; 256]; HEIGHTMAP_COUNT],
) -> Result<(), String> {
    if mask == 0 {
        return Ok(());
    }
    let mut values = [[0i32; 256]; HEIGHTMAP_COUNT];
    for ty in 0..HEIGHTMAP_COUNT {
        if mask & (1 << ty) == 0 {
            continue;
        }
        values[ty] = match &record.stored[ty] {
            Some(arr) => std::array::from_fn(|col| arr[col] as i32),
            None => computed[ty],
        };
    }

    let Some(Tag::Compound(items)) = doc.root.get_mut("Heightmaps") else {
        return Err("heightmaps were omitted but Heightmaps is missing".into());
    };
    let mut rebuilt = Vec::with_capacity(items.len() + mask.count_ones() as usize);
    if record.canonical {
        let mut remaining = std::mem::take(items);
        for ty in 0..HEIGHTMAP_COUNT {
            if mask & (1 << ty) == 0 {
                continue;
            }
            let raw =
                pack_heightmap_9(&values[ty]).ok_or("recomputed heightmap is out of range")?;
            let pos = remaining
                .iter()
                .position(|(key, _)| heightmap_rank(key).is_some_and(|rank| rank > ty))
                .unwrap_or(remaining.len());
            remaining.insert(pos, (HEIGHTMAP_ORDER[ty].to_string(), Tag::LongArray(raw)));
        }
        rebuilt = remaining;
    } else {
        let mut removed: Vec<(usize, usize)> = (0..HEIGHTMAP_COUNT)
            .filter(|&ty| mask & (1 << ty) != 0)
            .map(|ty| (record.positions[ty] as usize, ty))
            .collect();
        removed.sort_by_key(|(pos, _)| *pos);
        let original_len = removed.len() + items.len();
        let mut remaining = std::mem::take(items).into_iter();
        let mut next_removed = 0usize;
        for pos in 0..original_len {
            if next_removed < removed.len() && removed[next_removed].0 == pos {
                let ty = removed[next_removed].1;
                let raw =
                    pack_heightmap_9(&values[ty]).ok_or("recomputed heightmap is out of range")?;
                rebuilt.push((HEIGHTMAP_ORDER[ty].to_string(), Tag::LongArray(raw)));
                next_removed += 1;
            } else {
                let Some(item) = remaining.next() else {
                    return Err("heightmap insertion position is out of range".into());
                };
                rebuilt.push(item);
            }
        }
        if next_removed != removed.len() || remaining.next().is_some() {
            return Err("heightmap insertion positions do not match".into());
        }
    }
    *items = rebuilt;
    Ok(())
}

/// Learn the per-block-state heightmap masks from every chunk that has a
/// decodable heightmap. A bit is set only when the key was seen at that
/// heightmap's stored boundary and never above one. Conflicts stay out; those
/// chunks simply keep their original bytes.
fn light_rank(key: &str) -> Option<usize> {
    LIGHT_NAMES.iter().position(|name| *name == key)
}

fn choose_light_payload(sparse: Vec<u8>, rle: Vec<u8>, dense: Vec<u8>) -> Vec<u8> {
    if rle.len() < sparse.len() && rle.len() <= dense.len() {
        rle
    } else if dense.len() < sparse.len() {
        dense
    } else {
        sparse
    }
}

/// Residual for one 2048-byte light array (4096 nibbles). Zero arrays cost one
/// mode byte; excess light is coded as sparse columns, equal-value runs, or a
/// dense delta list, whichever is smallest before the PAQ pass.
fn encode_light_residual(raw: &[i8], computed: &[u8]) -> (Vec<u8>, usize) {
    debug_assert_eq!(raw.len(), LIGHT_ARRAY_BYTES);
    debug_assert_eq!(computed.len(), LIGHT_VOXELS);
    let mut diff = Vec::with_capacity(LIGHT_VOXELS);
    let mut nonzero = 0usize;
    for (i, &value) in computed.iter().enumerate() {
        let d = light_nibble(raw, i) as i32 - value as i32;
        nonzero += (d != 0) as usize;
        diff.push(d);
    }
    if nonzero == 0 {
        return (vec![0], 0);
    }

    let mut sparse = Vec::new();
    sparse.push(RESIDUAL_SPARSE);
    put_var_u32(&mut sparse, nonzero as u32);
    for (i, &d) in diff.iter().enumerate() {
        if d != 0 {
            put_var_u32(&mut sparse, i as u32);
            put_var_u32(&mut sparse, zigzag(d));
        }
    }

    let mut rle = Vec::new();
    rle.push(RESIDUAL_RLE);
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < diff.len() {
        let d = diff[i];
        let start = i;
        i += 1;
        while i < diff.len() && diff[i] == d {
            i += 1;
        }
        runs.push((i - start, d));
    }
    put_var_u32(&mut rle, runs.len() as u32);
    for (len, d) in runs {
        put_var_u32(&mut rle, len as u32);
        put_var_u32(&mut rle, zigzag(d));
    }

    let mut dense = Vec::with_capacity(1 + LIGHT_VOXELS);
    dense.push(RESIDUAL_DENSE);
    for &d in &diff {
        put_var_u32(&mut dense, zigzag(d));
    }

    (choose_light_payload(sparse, rle, dense), nonzero)
}

fn apply_light_residual(values: &mut [u8], record: &mut Rd<'_>) -> Result<(), String> {
    let mode = record.u8().map_err(|e| e.to_string())?;
    let add = |value: u8, d: i32| -> Result<u8, String> {
        let v = value as i32 + d;
        if (0..=15).contains(&v) {
            Ok(v as u8)
        } else {
            Err("light residual out of range".into())
        }
    };
    match mode {
        0 => {}
        RESIDUAL_SPARSE => {
            let n = get_var_u32(record).map_err(|e| e.to_string())? as usize;
            if n > values.len() {
                return Err("bad sparse light residual".into());
            }
            for _ in 0..n {
                let i = get_var_u32(record).map_err(|e| e.to_string())? as usize;
                let d = unzigzag(get_var_u32(record).map_err(|e| e.to_string())?);
                if i >= values.len() {
                    return Err("sparse light residual index out of range".into());
                }
                values[i] = add(values[i], d)?;
            }
        }
        RESIDUAL_RLE => {
            let runs = get_var_u32(record).map_err(|e| e.to_string())? as usize;
            let mut i = 0usize;
            for _ in 0..runs {
                let len = get_var_u32(record).map_err(|e| e.to_string())? as usize;
                let d = unzigzag(get_var_u32(record).map_err(|e| e.to_string())?);
                let end = i.checked_add(len).ok_or("bad light RLE")?;
                if end > values.len() {
                    return Err("bad light RLE".into());
                }
                for value in &mut values[i..end] {
                    *value = add(*value, d)?;
                }
                i = end;
            }
            if i != values.len() {
                return Err("light RLE does not cover the array".into());
            }
        }
        RESIDUAL_DENSE => {
            for value in values.iter_mut() {
                let d = unzigzag(get_var_u32(record).map_err(|e| e.to_string())?);
                *value = add(*value, d)?;
            }
        }
        _ => return Err("bad light residual mode".into()),
    }
    Ok(())
}

/// Remove standard 2048-byte light arrays from every section and return the
/// chunk's `(type mask, raw saved, record, mismatching nibbles)`.
fn omit_light(
    doc: &mut nbt::Document,
    values: &[Vec<u8>; LIGHT_TYPES],
    min_section_y: i32,
) -> Option<(
    u8,
    usize,
    Vec<u8>,
    [Vec<LightArrayOut>; LIGHT_TYPES],
    [usize; LIGHT_TYPES],
)> {
    let ys: Vec<i32> = doc
        .root
        .get("sections")
        .and_then(Tag::as_list)?
        .iter()
        .map(|section| section.get("Y").and_then(Tag::as_i64).map(|y| y as i32))
        .collect::<Option<Vec<_>>>()?;
    let sections = doc.root.get_mut("sections").and_then(Tag::as_list_mut)?;
    if sections.len() != ys.len() {
        return None;
    }

    let mut fields: [Vec<(usize, usize)>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());
    let mut payloads: [Vec<u8>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());
    let mut arrays: [Vec<LightArrayOut>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());
    let mut mask = 0u8;
    let mut saved = 0usize;
    let mut mismatches = [0usize; LIGHT_TYPES];

    for (si, section) in sections.iter_mut().enumerate() {
        let Tag::Compound(items) = section else {
            continue;
        };
        let mut counts = [0u8; LIGHT_TYPES];
        for (key, _) in items.iter() {
            if let Some(ty) = light_rank(key) {
                counts[ty] += 1;
            }
        }
        let off = (ys[si] - min_section_y) as usize * LIGHT_VOXELS;
        if off + LIGHT_VOXELS > values[0].len() {
            return None;
        }
        let mut kept = Vec::with_capacity(items.len());
        for (pos, (key, value)) in std::mem::take(items).into_iter().enumerate() {
            let mut removed = false;
            if let Some(ty) = light_rank(&key) {
                if counts[ty] == 1 {
                    if let Tag::ByteArray(raw) = &value {
                        if raw.len() == LIGHT_ARRAY_BYTES {
                            let computed = &values[ty][off..off + LIGHT_VOXELS];
                            let (payload, changed) = encode_light_residual(raw, computed);
                            let mut diff = Vec::with_capacity(LIGHT_VOXELS);
                            for (i, &value) in computed.iter().enumerate() {
                                diff.push(light_nibble(raw, i) as i8 - value as i8);
                            }
                            arrays[ty].push(LightArrayOut { si, pos, diff });
                            fields[ty].push((si, pos));
                            payloads[ty].extend_from_slice(&payload);
                            mask |= 1 << ty;
                            saved += 1 + 2 + key.len() + 4 + raw.len();
                            mismatches[ty] += changed;
                            removed = true;
                        }
                    }
                }
            }
            if !removed {
                kept.push((key, value));
            }
        }
        *items = kept;
    }
    if mask == 0 {
        return None;
    }

    let mut record = Vec::new();
    record.push(mask);
    for ty in 0..LIGHT_TYPES {
        if mask & (1 << ty) == 0 {
            continue;
        }
        put_var_u32(&mut record, fields[ty].len() as u32);
        for &(si, pos) in &fields[ty] {
            put_var_u32(&mut record, si as u32);
            put_var_u32(&mut record, pos as u32);
        }
    }
    for ty in 0..LIGHT_TYPES {
        if mask & (1 << ty) != 0 {
            record.extend_from_slice(&payloads[ty]);
        }
    }
    Some((mask, saved, record, arrays, mismatches))
}

/// Recompute both light types, apply the per-section residual, and put each
/// array back at its original position inside the section compound.
fn restore_light_with_values(
    doc: &mut nbt::Document,
    record: &[u8],
    values: &[Vec<u8>; LIGHT_TYPES],
    min_y: i32,
) -> Result<(), String> {
    let ys: Vec<i32> = doc
        .root
        .get("sections")
        .and_then(Tag::as_list)
        .ok_or("light sections missing")?
        .iter()
        .map(|section| {
            section
                .get("Y")
                .and_then(Tag::as_i64)
                .map(|y| y as i32)
                .ok_or("bad section Y")
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut r = Rd::new(record);
    let mask = r.u8().map_err(|e| e.to_string())?;
    if mask & !((1 << LIGHT_TYPES) - 1) != 0 {
        return Err("bad light residual mask".into());
    }
    let mut metas: [Vec<(usize, usize)>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());
    for ty in 0..LIGHT_TYPES {
        if mask & (1 << ty) == 0 {
            continue;
        }
        let n = get_var_u32(&mut r).map_err(|e| e.to_string())? as usize;
        metas[ty].reserve(n);
        for _ in 0..n {
            let si = get_var_u32(&mut r).map_err(|e| e.to_string())? as usize;
            let pos = get_var_u32(&mut r).map_err(|e| e.to_string())? as usize;
            if si >= ys.len() {
                return Err("light section index out of range".into());
            }
            metas[ty].push((si, pos));
        }
    }
    let mut inserts: Vec<(usize, usize, usize, Vec<i8>)> = Vec::new();
    for ty in 0..LIGHT_TYPES {
        if mask & (1 << ty) == 0 {
            continue;
        }
        for &(si, pos) in &metas[ty] {
            let off = (ys[si] - min_y) as usize * LIGHT_VOXELS;
            if off + LIGHT_VOXELS > values[ty].len() {
                return Err("light section outside recomputed grid".into());
            }
            let mut arr = values[ty][off..off + LIGHT_VOXELS].to_vec();
            apply_light_residual(&mut arr, &mut r)?;
            inserts.push((si, pos, ty, pack_light_nibbles(&arr)));
        }
    }
    if r.p != record.len() {
        return Err("trailing light residual bytes".into());
    }
    inserts.sort_by_key(|(si, pos, _, _)| (*si, *pos));
    let sections = doc
        .root
        .get_mut("sections")
        .and_then(Tag::as_list_mut)
        .ok_or("light sections missing")?;
    for (si, pos, ty, payload) in inserts {
        let Tag::Compound(items) = &mut sections[si] else {
            return Err("light section is not a compound".into());
        };
        if pos > items.len() {
            return Err("light insertion position out of range".into());
        }
        items.insert(pos, (LIGHT_NAMES[ty].to_string(), Tag::ByteArray(payload)));
    }
    Ok(())
}

fn train_heightmap_model(
    raw_regions: &[(i32, i32, region::RawRegion)],
    threads: usize,
) -> HeightmapModel {
    let chunks: Vec<&region::RawChunk> = raw_regions
        .iter()
        .flat_map(|(_, _, raw)| raw.chunks.iter())
        .collect();
    let parts =
        crate::parallel::map_indexed(chunks.len(), threads, |i| train_heightmap_chunk(chunks[i]));
    let empty = || std::array::from_fn(|_| HashMap::new());
    let mut counts: [HashMap<String, (u32, u32)>; HEIGHTMAP_COUNT] = empty();
    for part in parts {
        for ty in 0..HEIGHTMAP_COUNT {
            for (key, (yes, no)) in part[ty].iter() {
                let e = counts[ty].entry(key.clone()).or_insert((0, 0));
                e.0 = e.0.saturating_add(*yes);
                e.1 = e.1.saturating_add(*no);
            }
        }
    }
    let mut masks: HashMap<String, u8> = HashMap::new();
    for ty in 0..HEIGHTMAP_COUNT {
        for (key, (yes, no)) in counts[ty].drain() {
            if yes > 0 && no == 0 {
                *masks.entry(key).or_insert(0) |= 1 << ty;
            }
        }
    }
    HeightmapModel { masks }
}

fn train_heightmap_chunk(
    chunk: &region::RawChunk,
) -> [HashMap<String, (u32, u32)>; HEIGHTMAP_COUNT] {
    let empty = || std::array::from_fn(|_| HashMap::new());
    let Ok(doc) = nbt::parse(&chunk.nbt) else {
        return empty();
    };
    let stored: [Option<[u16; 256]>; HEIGHTMAP_COUNT] = std::array::from_fn(|ty| {
        doc.root
            .get("Heightmaps")
            .and_then(|h| h.get(HEIGHTMAP_ORDER[ty]))
            .and_then(Tag::as_long_array)
            .and_then(decode_heightmap_9)
    });
    if stored.iter().all(Option::is_none) {
        return empty();
    }
    let Some(min_y) = chunk_min_y(&doc) else {
        return empty();
    };
    let mut counts: [HashMap<String, (u32, u32)>; HEIGHTMAP_COUNT] = empty();
    let ok = walk_blocks(&doc, |col, y, key| {
        if is_air_key(key) {
            return;
        }
        for (ty, st) in stored.iter().enumerate() {
            let Some(st) = st else {
                continue;
            };
            let boundary = st[col] as i32 - 1 + min_y;
            if y > boundary {
                counts[ty].entry(key.to_string()).or_insert((0, 0)).1 += 1;
            } else if y == boundary {
                counts[ty].entry(key.to_string()).or_insert((0, 0)).0 += 1;
            }
        }
    });
    if ok {
        counts
    } else {
        empty()
    }
}

/// Result of turning one raw chunk into a skeleton plus (optionally) its coded
/// voxel stream or the indices the GPU path needs. Every field is produced
/// independently of the other chunks, so a worker can own one of these.
#[derive(Default)]
struct HeightmapOut {
    present: bool,
    saved: usize,
    /// Per-chunk order metadata and stored arrays, empty when no standard
    /// heightmap was removed.
    record: Option<hres::ChunkRecord>,
    /// Recomputed heights that the residual is relative to. The dedicated
    /// model uses them as context on both sides.
    computed: Option<Box<[[i32; 256]; hres::TYPES]>>,
    /// Size of the old sparse/RLE/dense payloads, for the statistics report.
    raw_len: usize,
    mismatches: usize,
}

struct LightArrayOut {
    si: usize,
    pos: usize,
    diff: Vec<i8>,
}

struct LightChunkModel {
    arrays: [Vec<LightArrayOut>; LIGHT_TYPES],
    /// The light context is recomputed from this chunk when the stream is
    /// built, instead of retaining ~300 KB per chunk during encode.
    ri: usize,
    ci: usize,
}

/// Encode one type's arrays: the count, a contiguous flag, and either one base
/// section + position or the explicit pairs. The order of the arrays is only
/// preserved in the explicit form; the contiguous form is a base+i sequence.
fn push_light_layout(blob: &mut Vec<u8>, list: &[LightArrayOut]) {
    let contiguous = !list.is_empty()
        && list
            .iter()
            .enumerate()
            .all(|(k, a)| a.pos == list[0].pos && a.si == list[0].si + k);
    put_var_u32(blob, (list.len() as u32) << 1 | contiguous as u32);
    if contiguous {
        put_var_u32(blob, list[0].si as u32);
        put_var_u32(blob, list[0].pos as u32);
    } else {
        for a in list {
            put_var_u32(blob, a.si as u32);
            put_var_u32(blob, a.pos as u32);
        }
    }
}

/// The metadata half of a v17 light record: type mask and every removed
/// array's `(section index, field position)`, without payloads. It is a compact
/// deterministic varint format, then zlib/xz-compressed by the container:
/// per chunk the mask, the sky arrays (contiguous sections share one base) and
/// the block arrays. Block light is usually a subset of the sky sections at one
/// field position, so it becomes a 32-bit section bitmap plus position
/// exceptions; anything else falls back to explicit pairs.
fn push_light_meta(blob: &mut Vec<u8>, mask: u8, arrays: &[Vec<LightArrayOut>; LIGHT_TYPES]) {
    blob.push(mask);
    if mask & 0b10 != 0 {
        push_light_layout(blob, &arrays[1]);
    }
    if mask & 0b01 == 0 {
        return;
    }
    let block = &arrays[0];
    let sky = if mask & 0b10 != 0 {
        &arrays[1][..]
    } else {
        &[][..]
    };
    let mut indices = Vec::with_capacity(block.len());
    let mut subset = !sky.is_empty() && block.len() <= 32;
    if subset {
        let mut next = 0usize;
        for a in block {
            while next < sky.len() && sky[next].si != a.si {
                next += 1;
            }
            if next == sky.len() {
                subset = false;
                break;
            }
            indices.push(next);
            next += 1;
        }
    }
    if subset {
        blob.push(0);
        let pos0 = block[0].pos;
        put_var_u32(blob, pos0 as u32);
        let mut bits = 0u32;
        for &idx in &indices {
            bits |= 1 << idx;
        }
        blob.extend_from_slice(&bits.to_le_bytes());
        let exceptions: Vec<&LightArrayOut> = block.iter().filter(|a| a.pos != pos0).collect();
        put_var_u32(blob, exceptions.len() as u32);
        for a in exceptions {
            put_var_u32(blob, a.si as u32);
            put_var_u32(blob, a.pos as u32);
        }
    } else {
        blob.push(1);
        put_var_u32(blob, block.len() as u32);
        for a in block {
            put_var_u32(blob, a.si as u32);
            put_var_u32(blob, a.pos as u32);
        }
    }
}

const MANIFEST_RAW: u8 = 0;
const MANIFEST_ZLIB: u8 = 1;
const MANIFEST_XZ: u8 = 2;

/// Pick the smallest of raw, zlib -9 and xz -9e. Used for the light manifest
/// and the v24 combined metadata blob (header tables + heightmap mask table).
/// The choice is stored so decode is deterministic; all three are exact.
fn compress_small(raw: &[u8]) -> io::Result<(u8, Vec<u8>)> {
    if raw.is_empty() {
        return Ok((MANIFEST_RAW, Vec::new()));
    }
    let mut best = (MANIFEST_RAW, raw.to_vec());
    let mut z = ZlibEncoder::new(Vec::new(), Compression::new(9));
    z.write_all(raw)?;
    let z = z.finish()?;
    if z.len() < best.1.len() {
        best = (MANIFEST_ZLIB, z);
    }
    let stream = Stream::new_easy_encoder(9 | (1 << 31), Check::Crc64).map_err(io::Error::other)?;
    let mut xz = XzEncoder::new_stream(Vec::new(), stream);
    xz.write_all(raw)?;
    let xz = xz.finish()?;
    if xz.len() < best.1.len() {
        best = (MANIFEST_XZ, xz);
    }
    Ok(best)
}

fn decompress_small(coder: u8, raw_len: usize, coded: &[u8]) -> io::Result<Vec<u8>> {
    let raw_len = checked_raw_len(raw_len, coded.len())?;
    let limit = (raw_len as u64).saturating_add(1);
    let mut out = Vec::with_capacity(raw_len);
    match coder {
        MANIFEST_RAW => out.extend_from_slice(coded),
        MANIFEST_ZLIB => {
            ZlibDecoder::new(coded).take(limit).read_to_end(&mut out)?;
        }
        MANIFEST_XZ => {
            XzDecoder::new(coded).take(limit).read_to_end(&mut out)?;
        }
        _ => return Err(bad()),
    }
    if out.len() != raw_len {
        return Err(bad());
    }
    Ok(out)
}

#[derive(Default)]
struct LightOut {
    present: bool,
    saved: usize,
    /// v17-style sparse/RLE/dense record, kept for the statistics report.
    residual: Vec<u8>,
    mismatches: [usize; LIGHT_TYPES],
    mask: u8,
    arrays: [Vec<LightArrayOut>; LIGHT_TYPES],
}

struct ChunkOut {
    rec: ChunkRec,
    skel: Vec<u8>,
    /// Exact `block_states` compound payloads, in section order.
    palettes: Vec<Vec<u8>>,
    /// Exact `biomes` named tags, in section order.
    biomes: Vec<Vec<u8>>,
    heightmap: HeightmapOut,
    light: LightOut,
    /// Range-coded stream for the CPU chunk scope. A region-scope stream is
    /// shared by all of a region's chunks and returned by `encode_region_cpu`.
    stream: Option<Vec<u8>>,
    cnn_model: u8,
    vpaq_indices: Vec<u8>,
    vpaq_palettes: Vec<u16>,
    vpaq_classes: Vec<u8>,
    vpaq_below: Vec<u8>,
}

/// Parse one chunk, let `code` rewrite its section data, and serialise the
/// byte-exact skeleton. Order inside the chunk is preserved; the callback is
/// where a chunk-scope model or the GPU collector runs.
fn rewrite_chunk<F>(
    chunk: &region::RawChunk,
    model: &HeightmapModel,
    mut code: F,
) -> (
    ChunkRec,
    Vec<u8>,
    Vec<Vec<u8>>,
    Vec<Vec<u8>>,
    HeightmapOut,
    LightOut,
)
where
    F: FnMut(&mut Vec<Tag>),
{
    let mut rec = ChunkRec {
        index: chunk.index,
        compression: chunk.compression,
        raw: true,
        heightmap_mask: 0,
        light_mask: 0,
        nbt_len: chunk.nbt.len() as u32,
        skel_len: 0,
        palette_entries: 0,
        cnn_model: 0,
    };

    let parsed = nbt::parse(&chunk.nbt).ok().filter(|doc| {
        // Prove the tree is byte-exact before trusting it.
        nbt::write(doc) == chunk.nbt
    });

    if let Some(mut doc) = parsed {
        // Heightmaps are recomputed from the original block data, before the
        // callback replaces coded sections with voxel sentinels.
        let recomputed = compute_heightmap_values(&doc, model);
        let recomputed_light = compute_light_data(&doc);
        let heightmap_present = HEIGHTMAP_ORDER.iter().any(|ty| {
            doc.root
                .get("Heightmaps")
                .and_then(|h| h.get(*ty))
                .is_some()
        });
        let light_present =
            doc.root
                .get("sections")
                .and_then(Tag::as_list)
                .is_some_and(|sections| {
                    sections
                        .iter()
                        .any(|section| LIGHT_NAMES.iter().any(|name| section.get(name).is_some()))
                });
        if let Some(sections) = doc.root.get_mut("sections").and_then(Tag::as_list_mut) {
            code(sections);
        }
        let mut heightmap = HeightmapOut {
            present: heightmap_present,
            ..HeightmapOut::default()
        };
        if let Some(values) = recomputed {
            if let Some((mask, saved, record, raw_len, mismatches)) =
                omit_heightmaps(&mut doc, &values)
            {
                rec.heightmap_mask = mask;
                heightmap.saved = saved;
                heightmap.record = Some(record);
                heightmap.computed = Some(Box::new(values));
                heightmap.raw_len = raw_len;
                heightmap.mismatches = mismatches;
            }
        }
        let mut light = LightOut {
            present: light_present,
            ..LightOut::default()
        };
        if let Some(data) = recomputed_light {
            if let Some((mask, saved, residual, arrays, mismatches)) =
                omit_light(&mut doc, &data.values, data.min_y)
            {
                rec.light_mask = mask;
                light.saved = saved;
                light.residual = residual;
                light.mask = mask;
                light.arrays = arrays;
                light.mismatches = mismatches;
            }
        }
        let (skel, palettes, biomes) = write_skeleton_split(&doc);
        rec.raw = false;
        rec.skel_len = skel.len() as u32;
        debug_assert!(palettes.len() <= u16::MAX as usize);
        rec.palette_entries = palettes.len() as u16;
        (rec, skel, palettes, biomes, heightmap, light)
    } else {
        rec.skel_len = chunk.nbt.len() as u32;
        (
            rec,
            chunk.nbt.clone(),
            Vec::new(),
            Vec::new(),
            HeightmapOut::default(),
            LightOut::default(),
        )
    }
}

/// Encode one chunk with its own model and stream (chunk scope).
/// One section's CNN inputs: the local indices, palette length and local->global
/// name map. Collected once, then encoded with each candidate model.
struct CnnPlan {
    section: usize,
    data_idx: usize,
    indices: [u8; VOL],
    palette_len: usize,
    map: [u8; 256],
}

fn cnn_plan(section: &Tag, si: usize) -> Option<CnnPlan> {
    let bc = section.get("block_states")?;
    let Tag::Compound(items) = bc else { return None; };
    let (data_idx, indices, _bits, palette_len) = section_data_index(items)?;
    let palette_list = items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)?;
    if palette_len < 2 || palette_len > 256 {
        return None;
    }
    let mut map = [crate::cnn::air_id(); 256];
    for (i, t) in palette_list.iter().enumerate() {
        if let Some(name) = palette_name(t) {
            if let Some(g) = crate::cnn::global_id(&name) {
                map[i] = g;
            }
        }
    }
    Some(CnnPlan { section: si, data_idx, indices, palette_len, map })
}

/// Sections of a raw chunk that the CNN would encode. Used by the CUDA
/// scorer; the encoder builds the same plans again in `rewrite_chunk`.
fn cnn_plans_for_chunk(chunk: &region::RawChunk) -> Vec<CnnPlan> {
    let Ok(doc) = nbt::parse(&chunk.nbt) else {
        return Vec::new();
    };
    let mut plans = Vec::new();
    if let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) {
        for (si, section) in sections.iter().enumerate() {
            if let Some(plan) = cnn_plan(section, si) {
                plans.push(plan);
            }
        }
    }
    plans
}

fn cnn_placeholder_tag(section: &mut Tag, p: &CnnPlan) {
    let Some(bc) = section.get_mut("block_states") else { return; };
    let Tag::Compound(items) = bc else { return; };
    if p.data_idx < items.len() {
        items[p.data_idx] = (VPAQ.to_string(), Tag::Byte(0));
    }
}

fn cnn_placeholder(sections: &mut [Tag], p: &CnnPlan) {
    if let Some(section) = sections.get_mut(p.section) {
        cnn_placeholder_tag(section, p);
    }
}

/// Encode one section with the embedded single model (region scope).
fn plan_cnn(section: &mut Tag, enc: &mut RangeEncoder) -> bool {
    let Some(plan) = cnn_plan(section, 0) else { return false; };
    crate::cnn::encode_section_local(&plan.indices, plan.palette_len, &plan.map, enc);
    let Some(bc) = section.get_mut("block_states") else { return false; };
    let Tag::Compound(items) = bc else { return false; };
    if plan.data_idx < items.len() {
        items[plan.data_idx] = (VPAQ.to_string(), Tag::Byte(0));
    }
    true
}

/// Chunk scope: collect the sections once, try `try_n` pack models, keep the
/// smallest stream and store its id in the chunk record.
fn encode_chunk_cnn(
    chunk: &region::RawChunk,
    model: &HeightmapModel,
    pack: &crate::cnn::ModelPack,
    try_n: usize,
    forced: Option<u8>,
) -> ChunkOut {
    let mut best: Option<(u8, Vec<u8>)> = None;
    let (rec, skel, palettes, biomes, heightmap, light) =
        rewrite_chunk(chunk, model, |sections| {
            let plans: Vec<CnnPlan> = sections
                .iter()
                .enumerate()
                .filter_map(|(si, s)| cnn_plan(s, si))
                .collect();
            let (first, n) = match forced {
                Some(m) => (m as usize, 1usize),
                None => (0usize, try_n.clamp(1, pack.models.len())),
            };
            for m in first..first + n {
                let mut enc = RangeEncoder::new();
                for p in &plans {
                    crate::cnn::encode_section_with(
                        &pack.models[m], &p.indices, p.palette_len, &p.map, &mut enc,
                    );
                }
                let bytes = enc.finish();
                if best.as_ref().map_or(true, |(_, b)| bytes.len() < b.len()) {
                    best = Some((m as u8, bytes));
                }
            }
            for p in &plans {
                cnn_placeholder(sections, p);
            }
        });
    let (cnn_model, stream) = best.unwrap_or((0, Vec::new()));
    let mut rec = rec;
    rec.cnn_model = cnn_model;
    ChunkOut {
        rec,
        skel,
        palettes,
        biomes,
        heightmap,
        light,
        stream: Some(stream),
        cnn_model,
        vpaq_indices: Vec::new(),
        vpaq_palettes: Vec::new(),
        vpaq_classes: Vec::new(),
        vpaq_below: Vec::new(),
    }
}

/// Chunk scope with the voxel stream already range-encoded on the GPU.
fn encode_chunk_cnn_stream(
    chunk: &region::RawChunk,
    model: &HeightmapModel,
    stream: Vec<u8>,
    cnn_model: u8,
) -> ChunkOut {
    let (mut rec, skel, palettes, biomes, heightmap, light) =
        rewrite_chunk(chunk, model, |sections| {
            let plans: Vec<CnnPlan> = sections
                .iter()
                .enumerate()
                .filter_map(|(si, s)| cnn_plan(s, si))
                .collect();
            for p in &plans {
                cnn_placeholder(sections, p);
            }
        });
    rec.cnn_model = cnn_model;
    ChunkOut {
        rec,
        skel,
        palettes,
        biomes,
        heightmap,
        light,
        stream: Some(stream),
        cnn_model,
        vpaq_indices: Vec::new(),
        vpaq_palettes: Vec::new(),
        vpaq_classes: Vec::new(),
        vpaq_below: Vec::new(),
    }
}

/// Chunk scope: PAQ and CNN per voxel, with the PAQ model in y,z,x order so
/// its contexts and the CNN's causal taps share the same traversal.
fn encode_chunk_hybrid(
    chunk: &region::RawChunk,
    params: VpaqParams,
    model: &HeightmapModel,
    pack: &crate::cnn::ModelPack,
) -> ChunkOut {
    let cm = &pack.models[0];
    let mut paq = crate::vpaq::VoxelModel::with_params(params);
    let mut enc = RangeEncoder::new();
    let (rec, skel, palettes, biomes, heightmap, light) =
        rewrite_chunk(chunk, model, |sections| {
            let mut below = BelowTracker::default();
            for (si, section) in sections.iter_mut().enumerate() {
                let y = section_y(section);
                let layer = below.layer(y);
                let plan = cnn_plan(section, si);
                let top = if let Some(p) = &plan {
                    let (freq, group) = crate::cnn::write_section_table(
                        &p.indices,
                        p.palette_len,
                        &p.map,
                        &mut enc,
                    );
                    let logits = cm.precompute_logits(&p.indices, &p.map);
                    let mut mix = crate::cnn::CnnMixer::new_precomputed(
                        cm,
                        p.palette_len,
                        &p.map,
                        freq,
                        group,
                        logits,
                    );
                    paq.encode_section_fused(
                        &p.indices,
                        p.palette_len,
                        &[],
                        layer,
                        &mut enc,
                        &mut mix,
                    );
                    cnn_placeholder_tag(section, p);
                    Some(crate::vpaq::top_layer(&p.indices))
                } else {
                    None
                };
                below.advance(y, top);
            }
        });
    ChunkOut {
        rec,
        skel,
        palettes,
        biomes,
        heightmap,
        light,
        stream: Some(enc.finish()),
        cnn_model: 0,
        vpaq_indices: Vec::new(),
        vpaq_palettes: Vec::new(),
        vpaq_classes: Vec::new(),
        vpaq_below: Vec::new(),
    }
}

fn encode_region_cnn(chunks: &[region::RawChunk], model: &HeightmapModel) -> (Vec<ChunkOut>, Vec<u8>) {
    let mut enc = RangeEncoder::new();
    let out = chunks
        .iter()
        .map(|chunk| {
            let (rec, skel, palettes, biomes, heightmap, light) =
                rewrite_chunk(chunk, model, |sections| {
                    for section in sections {
                        plan_cnn(section, &mut enc);
                    }
                });
            ChunkOut {
                rec,
                skel,
                palettes,
                biomes,
                heightmap,
                light,
                stream: None,
                cnn_model: 0,
                vpaq_indices: Vec::new(),
                vpaq_palettes: Vec::new(),
                vpaq_classes: Vec::new(),
                vpaq_below: Vec::new(),
            }
        })
        .collect();
    (out, enc.finish())
}

fn encode_chunk_cpu(
    chunk: &region::RawChunk,
    params: VpaqParams,
    model: &HeightmapModel,
    codec: VoxelCodec,
    cnn_pack: Option<&crate::cnn::ModelPack>,
    cnn_try: usize,
    cnn_forced: Option<u8>,
) -> ChunkOut {
    if codec == VoxelCodec::Cnn {
        return encode_chunk_cnn(chunk, model, cnn_pack.expect("CNN pack"), cnn_try, cnn_forced);
    }
    if codec == VoxelCodec::Hybrid {
        return encode_chunk_hybrid(chunk, params, model, cnn_pack.expect("hybrid CNN pack"));
    }
    let mut vpaq_model = crate::vpaq::VoxelModel::with_params(params);
    let mut enc = RangeEncoder::new();
    let (rec, skel, palettes, biomes, heightmap, light) =
        rewrite_chunk(chunk, model, |sections| {
            let mut below = BelowTracker::default();
            for section in sections {
                let y = section_y(section);
                let layer = below.layer(y);
                let top = plan_vpaq(section, &mut vpaq_model, &mut enc, layer);
                below.advance(y, top);
            }
        });
    ChunkOut {
        rec,
        skel,
        palettes,
        biomes,
        heightmap,
        light,
        stream: Some(enc.finish()),
        cnn_model: 0,
        vpaq_indices: Vec::new(),
        vpaq_palettes: Vec::new(),
        vpaq_classes: Vec::new(),
        vpaq_below: Vec::new(),
    }
}

/// Encode every chunk of one region with one shared model and one stream
/// (region scope). The region is the parallel unit because the model must see
/// its chunks in order.
fn encode_region_cpu(
    chunks: &[region::RawChunk],
    params: VpaqParams,
    model: &HeightmapModel,
    codec: VoxelCodec,
    _cnn_pack: Option<&crate::cnn::ModelPack>,
    _cnn_try: usize,
) -> (Vec<ChunkOut>, Vec<u8>) {
    if codec == VoxelCodec::Cnn {
        return encode_region_cnn(chunks, model);
    }
    let mut vpaq_model = crate::vpaq::VoxelModel::with_params(params);
    let mut enc = RangeEncoder::new();
    let out = chunks
        .iter()
        .map(|chunk| {
            let (rec, skel, palettes, biomes, heightmap, light) =
                rewrite_chunk(chunk, model, |sections| {
                    let mut below = BelowTracker::default();
                    for section in sections {
                        let y = section_y(section);
                        let layer = below.layer(y);
                        let top = plan_vpaq(section, &mut vpaq_model, &mut enc, layer);
                        below.advance(y, top);
                    }
                });
            ChunkOut {
                rec,
                skel,
                palettes,
                biomes,
                heightmap,
                light,
                stream: None,
                cnn_model: 0,
                vpaq_indices: Vec::new(),
                vpaq_palettes: Vec::new(),
                vpaq_classes: Vec::new(),
                vpaq_below: Vec::new(),
            }
        })
        .collect();
    (out, enc.finish())
}

/// Collect one chunk's section indices for the GPU search/encode path. This is
/// still CPU work (NBT parse plus unpacking packed long arrays).
#[cfg(feature = "cuda")]
fn collect_chunk_gpu(chunk: &region::RawChunk, model: &HeightmapModel) -> ChunkOut {
    let mut indices = Vec::new();
    let mut palettes = Vec::new();
    let mut classes = Vec::new();
    let mut below_flags = Vec::new();
    let (rec, skel, palette_entries, biome_entries, heightmap, light) =
        rewrite_chunk(chunk, model, |sections| {
            let mut prev_y = None;
            let mut prev_coded = false;
            for section in sections {
                let y = section_y(section);
                let below = prev_coded && matches!((prev_y, y), (Some(p), Some(c)) if p + 1 == c);
                let coded = collect_vpaq(
                    section,
                    &mut indices,
                    &mut palettes,
                    &mut classes,
                    &mut below_flags,
                    below,
                );
                prev_y = y;
                prev_coded = coded;
            }
        });
    ChunkOut {
        rec,
        skel,
        palettes: palette_entries,
        biomes: biome_entries,
        heightmap,
        light,
        stream: None,
        cnn_model: 0,
        vpaq_indices: indices,
        vpaq_palettes: palettes,
        vpaq_classes: classes,
        vpaq_below: below_flags,
    }
}

/// Sample `nvidia-smi` while the search kernels run. Returns average SM
/// utilisation per GPU. A/B runs use this to report both GPUs' busy time.
#[cfg(feature = "cuda")]
type UtilSamples = Vec<(i32, f64)>;

#[cfg(feature = "cuda")]
fn start_gpu_util() -> Option<(
    std::sync::Arc<std::sync::atomic::AtomicBool>,
    std::thread::JoinHandle<UtilSamples>,
)> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    let stop = Arc::new(AtomicBool::new(false));
    let flag = stop.clone();
    let handle = std::thread::spawn(move || {
        let mut sum: HashMap<i32, (f64, u64)> = HashMap::new();
        std::thread::sleep(Duration::from_millis(150));
        while !flag.load(Ordering::Relaxed) {
            if let Ok(out) = std::process::Command::new("nvidia-smi")
                .args([
                    "--query-gpu=index,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ])
                .output()
            {
                for line in String::from_utf8_lossy(&out.stdout).lines() {
                    let mut it = line.split(',');
                    let (Some(i), Some(u)) = (it.next(), it.next()) else {
                        continue;
                    };
                    if let (Ok(i), Ok(u)) = (i.trim().parse::<i32>(), u.trim().parse::<f64>()) {
                        let e = sum.entry(i).or_insert((0.0, 0));
                        e.0 += u;
                        e.1 += 1;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        let mut v: Vec<(i32, f64)> = sum
            .into_iter()
            .map(|(i, (s, n))| (i, s / n.max(1) as f64))
            .collect();
        v.sort_by_key(|x| x.0);
        v
    });
    Some((stop, handle))
}

#[cfg(feature = "cuda")]
fn report_search_devices(devices: &[crate::gpu::DeviceSearchInfo]) {
    for (i, d) in devices.iter().enumerate() {
        eprintln!(
            "vpaq device {}     warp={} sms={} max_warps/sm={} sched={} configs/warp={} chunks/warp={}",
            i,
            d.warp_size,
            d.sms,
            d.max_warps_per_sm,
            if d.packed { "packed" } else { "flat" },
            d.configs_per_warp,
            d.chunks_per_warp
        );
    }
}

#[cfg(feature = "cuda")]
fn report_queue_metrics(q: &crate::gpu::QueueMetrics, search_s: f64) {
    if q.device_jobs.is_empty() {
        return;
    }
    let total_jobs: u64 = q.device_jobs.iter().sum();
    let max_ms = q.device_ms.iter().copied().fold(0.0f64, f64::max);
    let min_ms = q.device_ms.iter().copied().fold(f64::MAX, f64::min);
    let mut busy_s = Vec::with_capacity(q.device_jobs.len());
    let mut idle_pct = Vec::with_capacity(q.device_jobs.len());
    for i in 0..q.device_jobs.len() {
        let hz = q.device_clock_khz.get(i).copied().unwrap_or(0) as f64 * 1000.0;
        let busy = if hz > 0.0 {
            q.device_busy_cycles.get(i).copied().unwrap_or(0) as f64 / hz
        } else {
            0.0
        };
        let slots = q.device_slots.get(i).copied().unwrap_or(0) as f64;
        let wall = q.device_ms.get(i).copied().unwrap_or(0.0) / 1000.0;
        busy_s.push(busy);
        idle_pct.push(if slots > 0.0 && wall > 0.0 {
            (100.0 * (1.0 - busy / (slots * wall))).clamp(0.0, 100.0)
        } else {
            0.0
        });
    }
    let aggregate_wall_s: f64 = q.device_ms.iter().map(|v| v / 1000.0).sum();
    let clock_khz: f64 = q
        .device_clock_khz
        .iter()
        .map(|&v| v as f64)
        .fold(0.0, f64::max);
    let worker_atomic_us = if q.worker_claims > 0 && clock_khz > 0.0 {
        q.worker_atomic_cycles as f64 / (clock_khz * 1000.0) * 1e6
    } else {
        0.0
    };
    let worker_atomic_pct = if aggregate_wall_s > 0.0 {
        100.0 * (worker_atomic_us / 1e6) / aggregate_wall_s
    } else {
        0.0
    };
    let global_atomic_pct = if search_s > 0.0 {
        100.0 * (q.global_atomic_ms / 1000.0) / search_s
    } else {
        0.0
    };
    let jobs_s: Vec<String> = q
        .device_jobs
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            format!(
                "gpu{i}={n} ({:.1}%)",
                100.0 * n as f64 / total_jobs.max(1) as f64
            )
        })
        .collect();
    let busy_text: Vec<String> = busy_s
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            format!(
                "gpu{i}={s:.1}s wall={:.1}s slots={} idle={:.1}%",
                q.device_ms.get(i).copied().unwrap_or(0.0) / 1000.0,
                q.device_slots.get(i).copied().unwrap_or(0),
                idle_pct[i]
            )
        })
        .collect();
    let batch_text: Vec<String> = q
        .device_batch_jobs
        .iter()
        .enumerate()
        .map(|(i, &n)| format!("gpu{i}={n}"))
        .collect();
    eprintln!(
        "vpaq queue jobs    {} (batch {} jobs/worker, ranges: {}): {}",
        total_jobs,
        q.batch,
        batch_text.join(", "),
        jobs_s.join(", ")
    );
    eprintln!(
        "vpaq queue busy    {}; last-wave idle {}",
        busy_text.join(", "),
        if max_ms > min_ms {
            format!("{:.1}s across GPUs", (max_ms - min_ms) / 1000.0)
        } else {
            "0.0s".into()
        }
    );
    eprintln!(
        "vpaq queue atomics global {} fetches, {:.3} ms, {:.5}% of search; worker {} claims, {:.2} us summed, {:.3} us mean, {:.4}% of GPU wall",
        q.global_claims,
        q.global_atomic_ms,
        global_atomic_pct,
        q.worker_claims,
        worker_atomic_us,
        if q.worker_claims > 0 {
            worker_atomic_us / q.worker_claims as f64
        } else {
            0.0
        },
        worker_atomic_pct
    );
}

/// Coded side streams: everything that does not depend on the voxel-PAQ
/// result. They are independent of the per-chunk streams, so pack can run
/// them on the CPU while the GPU is encoding voxels.
struct SideStreams {
    skeleton_coder: u8,
    skeleton_z: Vec<u8>,
    skeleton_token_len: usize,
    palette_coder: PaletteCoder,
    palette_z: Vec<u8>,
    palette_order: u32,
    palette_mem: u32,
    palette_token_len: usize,
    biome_coder: BiomeCoder,
    biome_z: Vec<u8>,
    biome_order: u32,
    biome_mem: u32,
    biome_token_len: usize,
    heightmap_residual_z: Vec<u8>,
    light_manifest_coder: u8,
    light_manifest_z: Vec<u8>,
    light_k: [usize; LIGHT_TYPES],
    light_streams: [Vec<Vec<u8>>; LIGHT_TYPES],
    skeleton_ms: f64,
    palette_ms: f64,
    biome_ms: f64,
    heightmap_ms: f64,
    light_ms: f64,
}

fn encode_side_streams(
    skeleton_blob: Vec<u8>,
    palette_blob: Vec<u8>,
    biome_blob: Vec<u8>,
    heightmap_chunks: Vec<(u8, hres::ChunkRecord, Box<[[i32; 256]; hres::TYPES]>)>,
    light_meta_blob: Vec<u8>,
    light_chunks: Vec<LightChunkModel>,
    raw_regions: Vec<(i32, i32, region::RawRegion)>,
    threads: usize,
) -> io::Result<SideStreams> {
    let mut lap = Instant::now();

    // Compress the non-palette skeleton as one stream so chunks and regions
    // share context. Always try the NBT token transform (`src/ntok.rs`) and
    // keep whichever xz stream is smaller. The archive stores which one was
    // used, so raw xz remains a decode fallback. The legacy zlib (0)
    // skeleton coder is decode-only for older archives.
    let (skeleton_coder, skeleton_z, skeleton_token_len) =
        encode_skeleton_stream(&skeleton_blob, threads)?;
    let skeleton_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();

    // The palette/block-state stream gets PPMd7 order 32 with 7-Zip's reduced
    // memory over the block-aware token stream. xz remains the fallback when
    // the transform cannot reproduce the input exactly. Generic PPMd7 over the
    // raw stream is decode-only for older archives: it never beat the token
    // stream.
    let (palette_coder, palette_z, palette_order, palette_mem, palette_token_len) =
        if palette_blob.is_empty() {
            (PaletteCoder::Xz, Vec::new(), 0, 0, 0)
        } else {
            let mem = palette_ppmd_mem(palette_blob.len());
            let block = crate::palette::encode(&palette_blob).and_then(|token| {
                let coded = encode_palette_ppmd(&token, PALETTE_PPMD_ORDER, mem).ok()?;
                Some((coded, token.len()))
            });
            match block {
                Some((coded, token_len)) => (
                    PaletteCoder::Ppmd7Block,
                    coded,
                    PALETTE_PPMD_ORDER,
                    mem,
                    token_len,
                ),
                None => (PaletteCoder::Xz, encode_palette_xz(&palette_blob)?, 0, 0, 0),
            }
        };
    let palette_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();

    // The `biomes` stream follows the same policy: biome-aware PPMd7 tokens,
    // with xz as the fallback when the transform cannot reproduce the input.
    // Generic PPMd7 over the raw stream is decode-only for older archives.
    let (biome_coder, biome_z, biome_order, biome_mem, biome_token_len) =
        if biome_blob.is_empty() {
            (BiomeCoder::Xz, Vec::new(), 0, 0, 0)
        } else {
            let mem = palette_ppmd_mem(biome_blob.len());
            let biome = crate::biomes::encode(&biome_blob).and_then(|token| {
                let coded = encode_palette_ppmd(&token, PALETTE_PPMD_ORDER, mem).ok()?;
                Some((coded, token.len()))
            });
            match biome {
                Some((coded, token_len)) => (
                    BiomeCoder::Ppmd7Biome,
                    coded,
                    PALETTE_PPMD_ORDER,
                    mem,
                    token_len,
                ),
                None => (BiomeCoder::Xz, encode_palette_xz(&biome_blob)?, 0, 0, 0),
            }
        };
    let biome_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();

    // Chunks with no residual collapse into one zero run, so an exact region
    // costs a few bits. Mismatching chunks are coded column by column with the
    // heightmap-aware model in `hres`.
    let heightmap_residual_z = if heightmap_chunks.is_empty() {
        Vec::new()
    } else {
        let mut enc = hres::HeightmapEncoder::new();
        for (mask, record, computed) in &heightmap_chunks {
            enc.encode_chunk(&hres::ChunkInput {
                mask: *mask,
                computed: computed.as_ref(),
                record,
            })
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        }
        enc.finish()
    };
    let heightmap_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();

    let (light_manifest_coder, light_manifest_z) = compress_small(&light_meta_blob)?;
    // Separate block- and sky-light models, each split into LIGHT_SHARDS
    // contiguous independent streams so decode can run them in parallel. Array
    // order within a shard is archive order, type by type, matching the
    // manifest. The shard boundaries are a pure function of the array count, so
    // the bytes do not depend on --threads.
    let mut light_flat: [Vec<(usize, usize)>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());
    for ty in 0..LIGHT_TYPES {
        for (ci, chunk) in light_chunks.iter().enumerate() {
            for ai in 0..chunk.arrays[ty].len() {
                light_flat[ty].push((ci, ai));
            }
        }
    }
    let mut light_k = [0usize; LIGHT_TYPES];
    let mut light_tasks: Vec<(u8, usize, usize)> = Vec::new();
    for ty in 0..LIGHT_TYPES {
        let total = light_flat[ty].len();
        let k = LIGHT_SHARDS.min(total);
        light_k[ty] = k;
        for s in 0..k {
            light_tasks.push((ty as u8, s * total / k, (s + 1) * total / k));
        }
    }
    let flat_ref = &light_flat;
    let chunk_ref = &light_chunks;
    let shard_streams = crate::parallel::try_map_indexed(
        light_tasks.len(),
        threads,
        |ti| -> io::Result<Vec<u8>> {
            let (ty, start, end) = light_tasks[ti];
            let mut enc = lres::LightEncoder::new(ty);
            let mut cur_ci = usize::MAX;
            let mut cur_light: Option<LightData> = None;
            for idx in start..end {
                let (ci, ai) = flat_ref[ty as usize][idx];
                if ci != cur_ci {
                    let lc = &chunk_ref[ci];
                    let raw_chunk = &raw_regions[lc.ri].2.chunks[lc.ci];
                    let doc = nbt::parse(&raw_chunk.nbt).map_err(|e| {
                        io::Error::new(io::ErrorKind::InvalidData, e.to_string())
                    })?;
                    let light = compute_light_data(&doc).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidData, "cannot recompute light")
                    })?;
                    cur_light = Some(light);
                    cur_ci = ci;
                }
                let light = cur_light.as_ref().expect("light context");
                let chunk = &chunk_ref[ci];
                let array = &chunk.arrays[ty as usize][ai];
                let section_y = light.ys.get(array.si).copied().ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidData, "bad light section")
                })?;
                let off = (section_y - light.min_y) as usize * LIGHT_VOXELS;
                let ctx = lres::ArrayCtx {
                    ty,
                    values: &light.values[ty as usize],
                    emission: &light.emission,
                    top: &light.top,
                    min_y: light.min_y,
                    section_y,
                    off,
                };
                enc.encode_array(&ctx, &array.diff)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            }
            Ok(enc.finish())
        },
    )?;
    let mut light_streams: [Vec<Vec<u8>>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());
    let mut shard_iter = shard_streams.into_iter();
    for ty in 0..LIGHT_TYPES {
        for _ in 0..light_k[ty] {
            light_streams[ty].push(shard_iter.next().expect("missing light shard"));
        }
    }
    let light_ms = lap.elapsed().as_secs_f64() * 1000.0;

    Ok(SideStreams {
        skeleton_coder,
        skeleton_z,
        skeleton_token_len,
        palette_coder,
        palette_z,
        palette_order,
        palette_mem,
        palette_token_len,
        biome_coder,
        biome_z,
        biome_order,
        biome_mem,
        biome_token_len,
        heightmap_residual_z,
        light_manifest_coder,
        light_manifest_z,
        light_k,
        light_streams,
        skeleton_ms,
        palette_ms,
        biome_ms,
        heightmap_ms,
        light_ms,
    })
}

/// Apply the hybrid-only default context mask unless the caller set one
/// explicitly with `--vpaq-params ctx_mask=...`.
fn apply_hybrid_ctx_mask(opts: &mut Options) {
    if opts.voxel_codec == VoxelCodec::Hybrid && !opts.vpaq_ctx_mask_explicit {
        opts.vpaq_params.ctx_mask = crate::vpaq::HYBRID_CTX_MASK;
    }
}

/// Compress a region directory (or one `.mca`) into one archive.
pub fn pack(input: &Path, archive: &Path, opts: Options) -> io::Result<Stats> {
    let mut opts = opts;
    apply_hybrid_ctx_mask(&mut opts);
    let t0 = Instant::now();
    let mut stages = StageTimes::default();
    let mut lap;
    if opts.vpaq_params.flags & !crate::vpaq::ENCODE_FLAGS != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "legacy voxel-PAQ model flags are decode-only; new archives use the default flags",
        ));
    }
    if std::env::var_os("VOXC_PAQ_TEMPLATE").is_some() {
        if opts.gpu {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the template PAQ prototype is CPU-only",
            ));
        }
        opts.vpaq_params.flags |= crate::vpaq::FLAG_TEMPLATE;
    }
    if opts.voxel_codec == VoxelCodec::Hybrid {
        if opts.gpu {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the hybrid PAQ/CNN codec is CPU-only",
            ));
        }
        if opts.paq_scope != PaqScope::Chunk {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "the hybrid PAQ/CNN codec needs chunk scope",
            ));
        }
    }
    let paths = if input.is_file() {
        vec![input.to_path_buf()]
    } else {
        region_paths(&region_dir(input)?)?
    };
    if paths.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no .mca files found",
        ));
    }
    if let Some(parent) = archive.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    // Reading and decompressing a region does not depend on any other region.
    // Keep the sorted path order for the archive tables.
    let mut targets: Vec<(i32, i32, PathBuf)> = Vec::new();
    for path in &paths {
        if let Some((x, z)) = region::region_coords(path) {
            targets.push((x, z, path.clone()));
        }
    }
    let nbt_budget = std::sync::atomic::AtomicUsize::new(0);
    let raws = crate::parallel::try_map_indexed(targets.len(), opts.threads, |i| {
        region::read_region_budget(
            &targets[i].2,
            &nbt_budget,
            region::MAX_TOTAL_NBT,
        )
    })?;
    let raw_regions: Vec<(i32, i32, region::RawRegion)> = targets
        .into_iter()
        .zip(raws)
        .map(|((x, z, _), raw)| (x, z, raw))
        .collect();

    let cnn_pack = if matches!(opts.voxel_codec, VoxelCodec::Cnn | VoxelCodec::Hybrid) {
        if opts.paq_scope == PaqScope::Region && opts.cnn_model_pack.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CNN model packs need --paq-scope chunk",
            ));
        }
        let pack = match opts.cnn_model_pack {
            Some(p) => crate::cnn::ModelPack::load(Path::new(p))?,
            None => crate::cnn::single_pack_owned(),
        };
        if pack.models.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CNN model pack has no models",
            ));
        }
        Some(pack)
    } else {
        None
    };
    let cnn_try = opts.cnn_try.max(1).min(cnn_pack.as_ref().map_or(1, |p| p.models.len()));
    let cnn_pack_ref = cnn_pack.as_ref();
    let gpu_chunk =
        opts.gpu && opts.voxel_codec == VoxelCodec::Paq && opts.paq_scope == PaqScope::Chunk;
    #[cfg(not(feature = "cuda"))]
    if gpu_chunk {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "GPU VPAQ needs a build with --features cuda",
        ));
    }

    // Heightmaps are recomputed from the decoded blocks. The per-key type mask
    // is learned from the stored arrays first; a chunk field is only dropped
    // when the recomputation is byte-identical.
    let model = train_heightmap_model(&raw_regions, opts.threads);

    let mut stats = Stats {
        search_seed: env_seed("VOXC_VPAQ_SEED", DEFAULT_VPAQ_SEED),
        ..Stats::default()
    };
    for (_, _, raw) in &raw_regions {
        stats.region_files += raw.file_bytes;
        stats.regions += 1;
        for chunk in &raw.chunks {
            stats.chunks += 1;
            stats.nbt_bytes += chunk.nbt.len();
            stats.on_disk_payload += chunk.on_disk;
        }
    }

    // Flatten chunks in archive order. A chunk-scope unit is one chunk; a
    // region-scope unit is one whole region, because its model is shared.
    let mut jobs: Vec<(usize, &region::RawChunk)> = Vec::with_capacity(stats.chunks);
    for (ri, (_, _, raw)) in raw_regions.iter().enumerate() {
        for chunk in &raw.chunks {
            jobs.push((ri, chunk));
        }
    }

    // CUDA model scoring: rank the --cnn-try candidates by ideal bits on the
    // GPU, then range-encode only the winner on the CPU.
    #[allow(unused_mut)]
    let mut cnn_best: Option<Vec<u8>> = None;
    #[allow(unused_mut)]
    let mut cnn_gpu_streams: Option<Vec<Vec<u8>>> = None;
    #[cfg(feature = "cuda")]
    if opts.voxel_codec == VoxelCodec::Cnn && opts.gpu {
        if opts.paq_scope != PaqScope::Chunk {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CNN GPU encode needs chunk scope",
            ));
        }
        let pack_bytes = match opts.cnn_model_pack {
            Some(p) => std::fs::read(p)?,
            None => crate::cnn::single_pack_bytes(),
        };
        let lib_path = gpu_lib_path().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "CNN GPU encode needs --gpu-lib (or VOXC_PAQ_LIB)",
            )
        })?;
        // Build plans and encode in batches. A 70k-chunk world would
        // otherwise need a 7 GB section-index table on top of the NBT.
        const BATCH: usize = 2048;
        let mut all_models = vec![0u8; jobs.len()];
        let mut all_streams: Vec<Vec<u8>> = Vec::with_capacity(jobs.len());
        for (bi, batch) in jobs.chunks(BATCH).enumerate() {
            let base = bi * BATCH;
            let mut indices: Vec<u8> = Vec::new();
            let mut plens: Vec<u16> = Vec::new();
            let mut maps: Vec<[u8; 256]> = Vec::new();
            let mut secs: Vec<u32> = vec![0];
            for (_, raw) in batch {
                for plan in cnn_plans_for_chunk(raw) {
                    indices.extend_from_slice(&plan.indices);
                    plens.push(plan.palette_len as u16);
                    maps.push(plan.map);
                }
                secs.push(plens.len() as u32);
            }
            let models = if cnn_try > 1 {
                crate::cnn_gpu::score(
                    &pack_bytes,
                    &indices,
                    &plens,
                    &maps,
                    &secs,
                    cnn_try,
                    &lib_path,
                    0,
                    opts.cnn_score_stride,
                )?
            } else {
                vec![0u8; batch.len()]
            };
            let streams = crate::cnn_gpu::encode_chunks(
                &pack_bytes,
                &indices,
                &plens,
                &maps,
                &secs,
                &models,
                &lib_path,
                0,
            )?;
            all_models[base..base + batch.len()].copy_from_slice(&models);
            all_streams.extend(streams);
        }
        cnn_best = Some(all_models);
        cnn_gpu_streams = Some(all_streams);
    }
    #[cfg(not(feature = "cuda"))]
    if opts.voxel_codec == VoxelCodec::Cnn && opts.gpu {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CNN GPU encode needs a build with --features cuda",
        ));
    }

    let mut region_chunk_outs: Vec<Vec<ChunkOut>> =
        (0..raw_regions.len()).map(|_| Vec::new()).collect();
    let mut region_streams: Vec<Vec<u8>> = Vec::new();

    #[cfg(feature = "cuda")]
    let gpu_outs = if gpu_chunk {
        Some(crate::parallel::map_indexed(
            jobs.len(),
            opts.threads,
            |i| collect_chunk_gpu(jobs[i].1, &model),
        ))
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let gpu_outs: Option<Vec<ChunkOut>> = None;

    lap = Instant::now();
    if let Some(outs) = gpu_outs {
        for ((ri, _), out) in jobs.iter().zip(outs) {
            region_chunk_outs[*ri].push(out);
        }
    } else if opts.paq_scope == PaqScope::Region {
        let parts = crate::parallel::map_indexed(raw_regions.len(), opts.threads, |ri| {
            encode_region_cpu(&raw_regions[ri].2.chunks, opts.vpaq_params, &model, opts.voxel_codec, cnn_pack_ref, cnn_try)
        });
        for (ri, (outs, stream)) in parts.into_iter().enumerate() {
            region_chunk_outs[ri] = outs;
            region_streams.push(stream);
        }
    } else {
        let outs = if let Some(streams) = cnn_gpu_streams.as_ref() {
            let models = cnn_best.as_ref().expect("GPU CNN encode has model ids");
            crate::parallel::map_indexed(jobs.len(), opts.threads, |i| {
                encode_chunk_cnn_stream(jobs[i].1, &model, streams[i].clone(), models[i])
            })
        } else {
            crate::parallel::map_indexed(jobs.len(), opts.threads, |i| {
                encode_chunk_cpu(
                    jobs[i].1,
                    opts.vpaq_params,
                    &model,
                    opts.voxel_codec,
                    cnn_pack_ref,
                    cnn_try,
                    cnn_best.as_ref().map(|v| v[i]),
                )
            })
        };
        for ((ri, _), out) in jobs.iter().zip(outs) {
            region_chunk_outs[*ri].push(out);
        }
    }

    let mut regions: Vec<RegionRec> = Vec::with_capacity(raw_regions.len());
    let mut chunks: Vec<ChunkRec> = Vec::with_capacity(stats.chunks);
    let mut skeleton_blob: Vec<u8> = Vec::new();
    let mut palette_blob: Vec<u8> = Vec::new();
    let mut biome_blob: Vec<u8> = Vec::new();
    let mut vpaq_streams: Vec<Vec<u8>> = Vec::new();
    let mut vpaq_indices: Vec<u8> = Vec::new();
    let mut vpaq_palettes: Vec<u16> = Vec::new();
    let mut vpaq_classes: Vec<u8> = Vec::new();
    let mut vpaq_below: Vec<u8> = Vec::new();
    let mut vpaq_chunk_sections: Vec<u32> = vec![0];
    let mut heightmap_chunks: Vec<(u8, hres::ChunkRecord, Box<[[i32; 256]; hres::TYPES]>)> =
        Vec::new();
    let mut light_residual_blob: Vec<u8> = Vec::new();
    let mut light_meta_blob: Vec<u8> = Vec::new();
    let mut light_chunks: Vec<LightChunkModel> = Vec::new();

    for (ri, (x, z, raw)) in raw_regions.iter().enumerate() {
        let first_chunk = chunks.len() as u32;
        let outs = std::mem::take(&mut region_chunk_outs[ri]);
        debug_assert_eq!(outs.len(), raw.chunks.len());
        for (ci, (mut out, _raw_chunk)) in outs.into_iter().zip(raw.chunks.iter()).enumerate() {
            if out.heightmap.present {
                if out.rec.heightmap_mask != 0 {
                    stats.heightmap_omitted_chunks += 1;
                    stats.heightmap_saved_bytes += out.heightmap.saved;
                    stats.heightmap_mismatch_values += out.heightmap.mismatches;
                    stats.heightmap_residual_raw_bytes += out.heightmap.raw_len;
                    let record = out
                        .heightmap
                        .record
                        .take()
                        .expect("omitted heightmap has a record");
                    let computed = out
                        .heightmap
                        .computed
                        .take()
                        .expect("omitted heightmap has recomputed values");
                    heightmap_chunks.push((out.rec.heightmap_mask, record, computed));
                } else {
                    stats.heightmap_kept_chunks += 1;
                }
            }
            if out.light.present {
                if out.rec.light_mask != 0 {
                    stats.light_omitted_chunks += 1;
                    stats.light_saved_bytes += out.light.saved;
                    stats.light_block_mismatch_values += out.light.mismatches[0];
                    stats.light_sky_mismatch_values += out.light.mismatches[1];
                    stats.light_mismatch_values += out.light.mismatches.iter().sum::<usize>();
                    put_var_u32(&mut light_residual_blob, out.light.residual.len() as u32);
                    light_residual_blob.extend_from_slice(&out.light.residual);
                    push_light_meta(&mut light_meta_blob, out.rec.light_mask, &out.light.arrays);
                    light_chunks.push(LightChunkModel {
                        arrays: std::mem::take(&mut out.light.arrays),
                        ri,
                        ci,
                    });
                } else {
                    stats.light_kept_chunks += 1;
                }
            }
            skeleton_blob.extend_from_slice(&out.skel);
            stats.skeleton_bytes += out.rec.skel_len as usize;
            for entry in &out.palettes {
                palette_blob.extend_from_slice(entry);
            }
            for entry in &out.biomes {
                biome_blob.extend_from_slice(entry);
            }
            chunks.push(out.rec);
            vpaq_indices.extend_from_slice(&out.vpaq_indices);
            vpaq_palettes.extend_from_slice(&out.vpaq_palettes);
            vpaq_classes.extend_from_slice(&out.vpaq_classes);
            vpaq_below.extend_from_slice(&out.vpaq_below);
            vpaq_chunk_sections.push(vpaq_palettes.len() as u32);
            if let Some(stream) = out.stream {
                vpaq_streams.push(stream);
            }
        }
        regions.push(RegionRec {
            x: *x,
            z: *z,
            timestamps: raw.header.timestamps,
            first_chunk,
            n_chunks: chunks.len() as u32 - first_chunk,
        });
    }
    if opts.paq_scope == PaqScope::Region {
        vpaq_streams = region_streams;
    }
    stages.recompute_ms = lap.elapsed().as_secs_f64() * 1000.0;

    // The heightmap mask table only needs the model, so build it before the
    // side streams and keep it for the metadata writer.
    let heightmap_entries = model.sorted_entries();
    let heightmap_table_raw = {
        let mut raw = Vec::new();
        raw.extend_from_slice(&(heightmap_entries.len() as u32).to_le_bytes());
        for (key, mask) in &heightmap_entries {
            raw.extend_from_slice(&(key.len() as u16).to_le_bytes());
            raw.extend_from_slice(key.as_bytes());
            raw.push(*mask);
        }
        raw
    };
    // The table travels inside the v24 metadata blob. Keep the reported map
    // size comparable to earlier versions by measuring its standalone coder.
    let heightmap_map_coded = compress_small(&heightmap_table_raw)?;
    stats.heightmap_map_bytes = 1 + 8 + heightmap_map_coded.1.len();

    // The skeleton, palette, biome and light streams do not depend on the
    // voxel streams. Run them on the CPU while the GPU encodes the voxels;
    // on the CPU path they simply run after the voxel pass.
    let skeleton_raw_len = skeleton_blob.len();
    let palette_raw_len = palette_blob.len();
    let biome_raw_len = biome_blob.len();
    let light_meta_len = light_meta_blob.len();
    let light_residual_raw_len = light_residual_blob.len();
    let threads = opts.threads;
    let side_thread = std::thread::spawn(move || {
        encode_side_streams(
            skeleton_blob,
            palette_blob,
            biome_blob,
            heightmap_chunks,
            light_meta_blob,
            light_chunks,
            raw_regions,
            threads,
        )
    });

    let voxel_started = Instant::now();

    // A voxel-PAQ stream is one unit: a Minecraft chunk or a whole region.
    // Both configuration search and encoding use the same unit list.
    #[allow(unused_variables)]
    let vpaq_units: Vec<u32> = vpaq_chunk_sections.clone();
    #[allow(unused_mut)]
    let mut vpaq_chunk_params: Vec<VpaqParams> = Vec::new();
    if opts.gpu && opts.voxel_codec == VoxelCodec::Paq && opts.paq_scope == PaqScope::Chunk {
        #[cfg(not(feature = "cuda"))]
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "GPU VPAQ needs a build with --features cuda",
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let lib = gpu_lib_path().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    "no CUDA library: pass --gpu-lib or build with --features cuda and nvcc",
                )
            })?;
            let gpus: usize = std::env::var("VOXC_GPUS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| crate::gpu::vpaq_device_count(&lib).unwrap_or(1));
            stats.gpu_devices = gpus;
            if gpus > 1 {
                // The FFI function is device-parameterised but this build
                // currently launches one call; split by hand if needed.
            }
            let baseline_params = opts.vpaq_params;
            if opts.vpaq_search > 0 {
                let seed = stats.search_seed;
                let sms = crate::gpu::vpaq_device_sms(&lib, 0)?;
                let cores = sms * 128;
                // A (config, chunk) pair is one job. The world, not a chunk
                // count, determines the job space; the device determines how
                // many of those jobs run at once. 64 configs is already
                // enough diversity for this model family.
                let want = opts.vpaq_search as usize;
                let configs: Vec<VpaqParams> = crate::vpaq::search_configs(want, seed);
                let util = start_gpu_util();
                let search_started = Instant::now();
                let search_res = search_multi(
                    &lib,
                    &vpaq_indices,
                    &vpaq_palettes,
                    &vpaq_classes,
                    &vpaq_below,
                    &vpaq_units,
                    &configs,
                    opts.vpaq_search_chunks as usize,
                    gpus,
                    opts.vpaq_search_sched,
                );
                let search_ms = search_started.elapsed().as_secs_f64() * 1000.0;
                let util_samples = if let Some((stop, handle)) = util {
                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    handle.join().ok()
                } else {
                    None
                };
                let search = search_res?;
                report_search_devices(&search.devices);
                stats.search_configs = configs.len() as u32;
                stats.search_units = search.units;
                stats.search_ms = search_ms;
                stats.search_candidates = configs
                    .iter()
                    .enumerate()
                    .map(|(id, &params)| CandidateStat {
                        id,
                        params,
                        bytes: search.candidate_bytes.get(id).copied().unwrap_or(0),
                        wins: search.candidate_wins.get(id).copied().unwrap_or(0),
                        cpu_only: params.flags & CPU_ONLY_FLAGS != 0,
                    })
                    .collect();
                if let Some(q) = search.queue.as_ref() {
                    report_queue_metrics(q, search_ms / 1000.0);
                }
                if let Some(samples) = util_samples {
                    let text: Vec<String> = samples
                        .iter()
                        .map(|(i, u)| format!("gpu{i}={u:.0}%"))
                        .collect();
                    if !text.is_empty() {
                        eprintln!("vpaq gpu util      {} (search window)", text.join(", "));
                    }
                }
                let mut pv = vec![search.global; chunks.len()];
                for (pos, (&id, &p)) in search.ids.iter().zip(&search.best).enumerate() {
                    let _ = pos;
                    pv[id] = p;
                }
                // Unsampled chunks inherit the nearest sampled chunk's winner.
                for (c, slot) in pv.iter_mut().enumerate() {
                    if let Err(i) = search.ids.binary_search(&c) {
                        let j = if i == 0 {
                            0
                        } else if i >= search.ids.len() {
                            search.ids.len() - 1
                        } else if c - search.ids[i - 1] <= search.ids[i] - c {
                            i - 1
                        } else {
                            i
                        };
                        *slot = search.best[j];
                    }
                }
                vpaq_chunk_params = pv;
                let mut distinct = search.best.clone();
                distinct.sort_by_key(|p| format!("{p:?}"));
                distinct.dedup();
                let jobs = configs.len() * search.units;
                stats.config_chunk_tests = jobs as u64;
                let workers = search
                    .queue
                    .as_ref()
                    .map(|q| q.device_slots.iter().sum::<usize>())
                    .unwrap_or(cores);
                let per_min = if search_ms > 0.0 {
                    jobs as f64 * 60_000.0 / search_ms
                } else {
                    0.0
                };
                eprintln!(
                    "vpaq search        {} configs per chunk on {} chunks ({} jobs, {} {}) -> {} distinct winners, global {:?}, {} B",
                    configs.len(),
                    search.units,
                    jobs,
                    workers,
                    if opts.vpaq_search_sched == SearchSched::Queue {
                        "worker threads, global atomic queue"
                    } else {
                        "cores, static chunk ranges"
                    },
                    distinct.len(),
                    search.global,
                    search.global_bytes
                );
                eprintln!("vpaq search sched  {}", opts.vpaq_search_sched.name());
                eprintln!(
                    "vpaq search speed  {:.1} s, {:.0} config-chunk tests/min",
                    search_ms / 1000.0,
                    per_min
                );
                let mut counts: HashMap<String, (usize, VpaqParams)> = HashMap::new();
                for p in &search.best {
                    counts.entry(format!("{p:?}")).or_insert((0, *p)).0 += 1;
                }
                let mut top: Vec<_> = counts.into_values().collect();
                top.sort_by_key(|v| std::cmp::Reverse(v.0));
                for (n, p) in top.into_iter().take(5) {
                    eprintln!(
                        "  {:>4} chunks  table=2^{} ctx=0x{:04x} ts={} ws={} init={}",
                        n, p.table_bits, p.ctx_mask, p.table_shift, p.weight_shift, p.weight_init
                    );
                }
            } else {
                vpaq_chunk_params = vec![opts.vpaq_params; chunks.len()];
            }
            if vpaq_chunk_params.is_empty() {
                vpaq_chunk_params = vec![baseline_params; chunks.len()];
            }
            let tuned = encode_multi(
                &lib,
                &vpaq_indices,
                &vpaq_palettes,
                &vpaq_classes,
                &vpaq_below,
                &vpaq_units,
                &vpaq_chunk_params,
                gpus,
            )?;
            if opts.vpaq_search > 0 {
                // Never regress against the fixed model: encode the baseline
                // too and keep whichever stream is smaller for each chunk.
                let base_params = vec![baseline_params; chunks.len()];
                let base = encode_multi(
                    &lib,
                    &vpaq_indices,
                    &vpaq_palettes,
                    &vpaq_classes,
                    &vpaq_below,
                    &vpaq_units,
                    &base_params,
                    gpus,
                )?;
                vpaq_streams = Vec::with_capacity(tuned.len());
                for (i, (t, b)) in tuned.into_iter().zip(base).enumerate() {
                    if t.len() <= b.len() {
                        vpaq_streams.push(t);
                    } else {
                        vpaq_streams.push(b);
                        vpaq_chunk_params[i] = baseline_params;
                    }
                }
            } else {
                vpaq_streams = tuned;
            }
        }
    }
    if !stats.search_candidates.is_empty() && !vpaq_chunk_params.is_empty() {
        stats.winner_distribution = summarize_winners(&vpaq_chunk_params, &stats.search_candidates);
    }
    let vpaq_archive_params = if opts.paq_scope == PaqScope::Chunk {
        if vpaq_chunk_params.is_empty() {
            vpaq_chunk_params = vec![opts.vpaq_params; chunks.len()];
        }
        vpaq_chunk_params
    } else {
        vec![opts.vpaq_params; regions.len()]
    };
    stats.vpaq_params = vpaq_archive_params.first().copied();
    let mut distinct = vpaq_archive_params.clone();
    distinct.sort_by_key(|p| format!("{p:?}"));
    distinct.dedup();
    stats.vpaq_variants = distinct.len();

    stages.recompute_ms += voxel_started.elapsed().as_secs_f64() * 1000.0;
    stats.vpaq_stream_bytes = vpaq_streams.iter().map(|s| s.len()).sum();

    let side = side_thread
        .join()
        .map_err(|_| io::Error::other("side-stream worker panicked"))??;
    let SideStreams {
        skeleton_coder,
        skeleton_z,
        skeleton_token_len,
        palette_coder,
        palette_z,
        palette_order,
        palette_mem,
        palette_token_len,
        biome_coder,
        biome_z,
        biome_order,
        biome_mem,
        biome_token_len,
        heightmap_residual_z,
        light_manifest_coder,
        light_manifest_z,
        light_k,
        light_streams,
        skeleton_ms,
        palette_ms,
        biome_ms,
        heightmap_ms,
        light_ms,
    } = side;

    stats.skeleton_token_bytes = skeleton_token_len;
    stats.skeleton_zlib_bytes = skeleton_z.len();
    stats.palette_raw_bytes = palette_raw_len;
    stats.palette_stream_bytes = palette_z.len();
    stats.palette_token_bytes = palette_token_len;
    stats.palette_coder = Some(palette_coder);
    stats.palette_ppmd_order = palette_order;
    stats.palette_ppmd_mem = palette_mem;
    stats.biome_raw_bytes = biome_raw_len;
    stats.biome_stream_bytes = biome_z.len();
    stats.biome_token_bytes = biome_token_len;
    stats.biome_coder = Some(biome_coder);
    stats.biome_ppmd_order = biome_order;
    stats.biome_ppmd_mem = biome_mem;
    stats.heightmap_residual_bytes = heightmap_residual_z.len();
    stats.light_residual_raw_bytes = light_residual_raw_len;
    stats.light_manifest_raw_bytes = light_meta_len;
    stats.light_manifest_bytes = light_manifest_z.len();
    stats.light_residual_bytes = light_manifest_z.len()
        + light_streams.iter().flatten().map(|s| s.len()).sum::<usize>();
    stages.skeleton_ms = skeleton_ms;
    stages.palette_ms = palette_ms;
    stages.biome_ms = biome_ms;
    stages.heightmap_residual_ms = heightmap_ms;
    stages.light_residual_ms = light_ms;
    lap = Instant::now();

    // v24 header tables travel as one metadata blob: voxel-PAQ parameters,
    // the region table (including all 1024 timestamps per region), the chunk
    // table, the voxel stream lengths and the heightmap mask table. The blob
    // is coded with whichever of raw, zlib -9 and xz -9e is smallest.
    let mut meta_raw: Vec<u8> = Vec::new();
    write_vpaq_params(&mut meta_raw, &vpaq_archive_params)?;
    put_u32(&mut meta_raw, regions.len() as u32)?;
    for r in &regions {
        meta_raw.extend_from_slice(&r.x.to_le_bytes());
        meta_raw.extend_from_slice(&r.z.to_le_bytes());
        for &ts in &r.timestamps {
            meta_raw.extend_from_slice(&ts.to_le_bytes());
        }
        put_u32(&mut meta_raw, r.first_chunk)?;
        put_u32(&mut meta_raw, r.n_chunks)?;
    }
    put_u32(&mut meta_raw, chunks.len() as u32)?;
    for c in &chunks {
        meta_raw.extend_from_slice(&c.index.to_le_bytes());
        let flags =
            (c.raw as u8) | (c.heightmap_mask << 1) | if c.light_mask != 0 { 0x80 } else { 0 };
        meta_raw.extend_from_slice(&[c.compression, flags]);
        put_u32(&mut meta_raw, c.nbt_len)?;
        put_u32(&mut meta_raw, c.skel_len)?;
        meta_raw.extend_from_slice(&c.palette_entries.to_le_bytes());
        meta_raw.push(c.cnn_model);
    }
    put_u32(&mut meta_raw, vpaq_streams.len() as u32)?;
    for s in &vpaq_streams {
        put_u64(&mut meta_raw, s.len() as u64)?;
    }
    meta_raw.extend_from_slice(&heightmap_table_raw);
    let (meta_coder, meta_z) = compress_small(&meta_raw)?;
    stats.metadata_raw_bytes = meta_raw.len();
    stats.metadata_bytes = 1 + 8 + 8 + meta_z.len();
    stats.metadata_coder = meta_coder;
    stages.metadata_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();

    let mut w = BufWriter::new(File::create(archive)?);
    w.write_all(MAGIC)?;
    w.write_all(&[VERSION])?;
    w.write_all(&[match opts.paq_scope {
        PaqScope::Chunk => 0,
        PaqScope::Region => 1,
    }])?;
    w.write_all(&[match opts.voxel_codec {
        VoxelCodec::Paq => 0,
        VoxelCodec::Cnn => 1,
        VoxelCodec::Hybrid => 2,
    }])?;
    put_u64(&mut w, cnn_pack_ref.map_or(0, |p| p.hash))?;
    w.write_all(&[skeleton_coder])?;
    w.write_all(&[meta_coder])?;
    put_u64(&mut w, meta_raw.len() as u64)?;
    put_u64(&mut w, meta_z.len() as u64)?;
    w.write_all(&meta_z)?;

    put_u64(&mut w, skeleton_raw_len as u64)?;
    put_u64(&mut w, skeleton_z.len() as u64)?;
    w.write_all(&skeleton_z)?;

    w.write_all(&[match palette_coder {
        PaletteCoder::Ppmd7 => 0,
        PaletteCoder::Xz => 1,
        PaletteCoder::Ppmd7Block => 2,
    }])?;
    put_u32(&mut w, palette_order)?;
    put_u32(&mut w, palette_mem)?;
    put_u64(&mut w, palette_raw_len as u64)?;
    // Length of the token stream PPMd sees, before inverse transform. Zero for
    // the raw-PPMd and xz coders.
    put_u64(&mut w, palette_token_len as u64)?;
    put_u64(&mut w, palette_z.len() as u64)?;
    w.write_all(&palette_z)?;

    w.write_all(&[match biome_coder {
        BiomeCoder::Ppmd7 => 0,
        BiomeCoder::Xz => 1,
        BiomeCoder::Ppmd7Biome => 2,
    }])?;
    put_u32(&mut w, biome_order)?;
    put_u32(&mut w, biome_mem)?;
    put_u64(&mut w, biome_raw_len as u64)?;
    put_u64(&mut w, biome_token_len as u64)?;
    put_u64(&mut w, biome_z.len() as u64)?;
    w.write_all(&biome_z)?;

    put_u64(&mut w, heightmap_residual_z.len() as u64)?;
    w.write_all(&heightmap_residual_z)?;

    w.write_all(&[light_manifest_coder])?;
    put_u64(&mut w, light_meta_len as u64)?;
    put_u64(&mut w, light_manifest_z.len() as u64)?;
    w.write_all(&light_manifest_z)?;

    // Light residual: per type, a shard count, one length per shard, then the
    // shard payloads in shard order.
    for ty in 0..LIGHT_TYPES {
        w.write_all(&[light_k[ty] as u8])?;
        for s in &light_streams[ty] {
            put_u64(&mut w, s.len() as u64)?;
        }
        for s in &light_streams[ty] {
            w.write_all(s)?;
        }
    }

    // Stream lengths live in the metadata blob.
    for s in &vpaq_streams {
        w.write_all(s)?;
    }
    w.flush()?;

    stats.archive_bytes = fs::metadata(archive)?.len() as usize;
    stats.encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    stages.region_write_ms = lap.elapsed().as_secs_f64() * 1000.0;
    stats.stages = stages;
    Ok(stats)
}

// ------------------------------------------------------------------ unpack

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn new(b: &'a [u8]) -> Self {
        Rd { b, p: 0 }
    }
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        let e = self.p.checked_add(n).ok_or_else(bad)?;
        if e > self.b.len() {
            return Err(bad());
        }
        let s = &self.b[self.p..e];
        self.p = e;
        Ok(s)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

fn bad() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "truncated or corrupt archive")
}

struct ArchiveRegion {
    x: i32,
    z: i32,
    timestamps: [u32; region::CHUNKS_PER_REGION],
    first: usize,
    n: usize,
}

struct ArchiveChunk {
    index: u16,
    compression: u8,
    raw: bool,
    heightmap_mask: u8,
    has_light: bool,
    nbt_len: u32,
    skel_len: u32,
    palette_entries: u16,
    cnn_model: u8,
}

fn read_archive_chunk(r: &mut Rd<'_>) -> io::Result<ArchiveChunk> {
    let index = r.u16()?;
    if index as usize >= region::CHUNKS_PER_REGION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "chunk index {index} is outside the {}-slot Anvil table",
                region::CHUNKS_PER_REGION
            ),
        ));
    }
    let compression = r.u8()?;
    let flags = r.u8()?;
    let raw = flags & 1 != 0;
    let heightmap_mask = (flags >> 1) & 0x3f;
    let has_light = flags & 0x80 != 0;
    let nbt_len = r.u32()?;
    let skel_len = r.u32()?;
    let palette_entries = r.u16()?;
    let cnn_model = r.u8()?;
    Ok(ArchiveChunk {
        index,
        compression,
        raw,
        heightmap_mask,
        has_light,
        nbt_len,
        skel_len,
        palette_entries,
        cnn_model,
    })
}

fn read_regions(r: &mut Rd<'_>) -> io::Result<Vec<ArchiveRegion>> {
    let n = r.u32()? as usize;
    // One record is 8 + 1024*4 + 8 bytes; a count that cannot fit in the
    // remaining metadata is corrupt, and accepting it would pre-allocate and
    // later write one file per declared region.
    let remaining = r.b.len().saturating_sub(r.p);
    if n > MAX_REGIONS || n > remaining / (8 + region::CHUNKS_PER_REGION * 4 + 8) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("declared {n} regions but only {remaining} metadata bytes remain"),
        ));
    }
    let mut regions = Vec::with_capacity(n);
    for _ in 0..n {
        let x = r.i32()?;
        let z = r.i32()?;
        let mut timestamps = [0u32; region::CHUNKS_PER_REGION];
        for slot in &mut timestamps {
            *slot = r.u32()?;
        }
        let first = r.u32()? as usize;
        let n_chunks = r.u32()? as usize;
        regions.push(ArchiveRegion {
            x,
            z,
            timestamps,
            first,
            n: n_chunks,
        });
    }
    Ok(regions)
}

fn read_chunks(r: &mut Rd<'_>) -> io::Result<Vec<ArchiveChunk>> {
    let n = r.u32()? as usize;
    // Each chunk record needs at least 16 bytes (index, flags, lengths,
    // palette entry count); reject counts the remaining bytes cannot hold.
    let remaining = r.b.len().saturating_sub(r.p);
    if n > MAX_CHUNKS || n > remaining / 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("declared {n} chunks but only {remaining} metadata bytes remain"),
        ));
    }
    let mut chunks = Vec::with_capacity(n);
    for _ in 0..n {
        chunks.push(read_archive_chunk(r)?);
    }
    Ok(chunks)
}

/// Decode the block-state -> heightmap mask table from the metadata blob.
fn parse_heightmap_table(r: &mut Rd<'_>) -> io::Result<HeightmapModel> {
    let n_keys = r.u32()? as usize;
    // Each entry needs a u16 length plus at least one byte of key.
    let remaining = r.b.len().saturating_sub(r.p);
    if n_keys > remaining / 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("declared {n_keys} heightmap keys but only {remaining} bytes remain"),
        ));
    }
    let mut masks = HashMap::with_capacity(n_keys);
    for _ in 0..n_keys {
        let len = r.u16()? as usize;
        let bytes = r.take(len)?;
        let key = String::from_utf8(bytes.to_vec())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "bad heightmap key"))?;
        let mask = r.u8()?;
        if mask == 0 || mask & !((1 << HEIGHTMAP_COUNT) - 1) != 0 {
            return Err(bad());
        }
        masks.insert(key, mask);
    }
    Ok(HeightmapModel { masks })
}

#[derive(Default)]
struct LightMeta {
    mask: u8,
    arrays: [Vec<(usize, usize)>; LIGHT_TYPES],
}

/// A chunk after voxel restoration, kept until the dedicated heightmap and
/// light residual streams have been decoded. Heightmaps and light are
/// recomputed once here and reused when the decoded residuals are applied.
enum PreparedChunk {
    Raw(Vec<u8>),
    Ready {
        doc: nbt::Document,
        heightmap: Option<Box<[[i32; 256]; hres::TYPES]>>,
        light: Option<LightData>,
    },
}

/// Put the exact named `block_states` tags back into the empty placeholders
/// before any voxel decode reads the palettes.
fn restore_palettes(doc: &mut nbt::Document, stream: &[u8]) -> Result<(), String> {
    let mut pos = 0usize;
    if let Some(sections) = doc.root.get_mut("sections").and_then(Tag::as_list_mut) {
        for section in sections {
            let Tag::Compound(fields) = section else {
                continue;
            };
            for (key, value) in fields.iter_mut() {
                if key == "block_states" && matches!(value, Tag::Compound(v) if v.is_empty()) {
                    let (name, tag) =
                        nbt::parse_named(stream, &mut pos).map_err(|e| e.to_string())?;
                    if name != "block_states" {
                        return Err("palette stream has an unexpected field".into());
                    }
                    *value = tag;
                }
            }
        }
    }
    if pos != stream.len() {
        return Err("unused palette stream bytes".into());
    }
    Ok(())
}

/// Put every moved `biomes` tag back at its exact section position. The
/// skeleton only holds empty compound placeholders there, so the restore is a
/// positional walk in stream order.
fn restore_biomes(doc: &mut nbt::Document, stream: &[u8]) -> Result<(), String> {
    let mut pos = 0usize;
    if let Some(sections) = doc.root.get_mut("sections").and_then(Tag::as_list_mut) {
        for section in sections {
            let Tag::Compound(fields) = section else {
                continue;
            };
            for (key, value) in fields.iter_mut() {
                if key == "biomes" && matches!(value, Tag::Compound(v) if v.is_empty()) {
                    let (name, tag) =
                        nbt::parse_named(stream, &mut pos).map_err(|e| e.to_string())?;
                    if name != "biomes" {
                        return Err("biome stream has an unexpected field".into());
                    }
                    *value = tag;
                }
            }
        }
    }
    if pos != stream.len() {
        return Err("unused biome stream bytes".into());
    }
    Ok(())
}

/// Optional per-stage profiling inside the parallel prepare pass. The counters
/// hold summed CPU nanoseconds; `unpack` divides by the worker count and prints
/// them when `VOXC_PROFILE` is set.
static PROF_NBT_NS: AtomicU64 = AtomicU64::new(0);
static PROF_RESTORE_NS: AtomicU64 = AtomicU64::new(0);
static PROF_HEIGHT_NS: AtomicU64 = AtomicU64::new(0);
static PROF_LIGHT_NS: AtomicU64 = AtomicU64::new(0);

fn prof_reset() {
    for c in [&PROF_NBT_NS, &PROF_RESTORE_NS, &PROF_HEIGHT_NS, &PROF_LIGHT_NS] {
        c.store(0, Ordering::Relaxed);
    }
}

fn prof_ms(c: &AtomicU64) -> f64 {
    c.load(Ordering::Relaxed) as f64 / 1e6
}

fn prepare_chunk(
    rec: &ArchiveChunk,
    skel: &[u8],
    palette_record: Option<&[u8]>,
    biome_record: Option<&[u8]>,
    source: Option<&mut VoxelSource<'_>>,
    model: &HeightmapModel,
) -> Result<PreparedChunk, String> {
    if rec.raw {
        return Ok(PreparedChunk::Raw(skel.to_vec()));
    }
    let t = Instant::now();
    let mut doc = nbt::parse(skel).map_err(|e| e.to_string())?;
    restore_palettes(&mut doc, palette_record.ok_or("missing palette record")?)?;
    restore_biomes(&mut doc, biome_record.ok_or("missing biome record")?)?;
    PROF_NBT_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let t = Instant::now();
    {
        let source = source.ok_or("missing voxel stream")?;
        if let Some(sections) = doc.root.get_mut("sections").and_then(Tag::as_list_mut) {
            let mut below = BelowTracker::default();
            for section in sections {
                let y = section_y(section);
                let layer = below.layer(y);
                let top = restore_section(section, source, layer, rec.cnn_model)?;
                below.advance(y, top);
            }
        }
    }
    PROF_RESTORE_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let t = Instant::now();
    let heightmap = if rec.heightmap_mask != 0 {
        Some(Box::new(
            compute_heightmap_values(&doc, model).ok_or("cannot recompute heightmaps")?,
        ))
    } else {
        None
    };
    PROF_HEIGHT_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let t = Instant::now();
    let light = if rec.has_light {
        Some(compute_light_data(&doc).ok_or("cannot recompute light")?)
    } else {
        None
    };
    PROF_LIGHT_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Ok(PreparedChunk::Ready {
        doc,
        heightmap,
        light,
    })
}

fn finish_prepared(
    prepared: PreparedChunk,
    rec: &ArchiveChunk,
    light_record: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    match prepared {
        PreparedChunk::Raw(bytes) => Ok(bytes),
        PreparedChunk::Ready { mut doc, light, .. } => {
            if rec.has_light {
                let record = light_record.ok_or("missing light residual")?;
                let light = light.ok_or("missing recomputed light")?;
                restore_light_with_values(&mut doc, record, &light.values, light.min_y)?;
            }
            Ok(nbt::write(&doc))
        }
    }
}

fn checked_nbt_len(rec: &ArchiveChunk, nbt: Vec<u8>) -> io::Result<Vec<u8>> {
    if nbt.len() != rec.nbt_len as usize {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "chunk {} decoded to {} bytes, expected {}",
                rec.index,
                nbt.len(),
                rec.nbt_len
            ),
        ));
    }
    Ok(nbt)
}

/// Decompress one archive into a directory of `.mca` files.
pub fn unpack(archive: &Path, out_dir: &Path, opts: Options) -> io::Result<Stats> {
    let t0 = Instant::now();
    let mut stages = StageTimes::default();
    let mut lap = Instant::now();
    let buf = fs::read(archive)?;
    let mut r = Rd::new(&buf);
    if r.take(4)? != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a voxel-codec archive",
        ));
    }
    let version = r.u8()?;
    if version != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported archive version",
        ));
    }
    let scope = match r.u8()? {
        0 => PaqScope::Chunk,
        1 => PaqScope::Region,
        _ => return Err(bad()),
    };
    let codec = match r.u8()? {
        0 => VoxelCodec::Paq,
        1 => VoxelCodec::Cnn,
        2 => VoxelCodec::Hybrid,
        _ => return Err(bad()),
    };
    if codec == VoxelCodec::Hybrid && scope != PaqScope::Chunk {
        return Err(bad());
    }
    if codec == VoxelCodec::Hybrid && opts.gpu {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "the hybrid PAQ/CNN codec is CPU-only",
        ));
    }
    let pack_hash64 = r.u64()?;
    let cnn_pack: Option<crate::cnn::ModelPack> = if matches!(codec, VoxelCodec::Cnn | VoxelCodec::Hybrid) {
        let pack = match opts.cnn_model_pack {
            Some(p) => crate::cnn::ModelPack::load(Path::new(p))?,
            None => crate::cnn::single_pack_owned(),
        };
        if pack.hash != pack_hash64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "archive CNN model pack does not match the supplied pack",
            ));
        }
        Some(pack)
    } else {
        None
    };
    let skeleton_coder = r.u8()?;
    if skeleton_coder > 3 {
        return Err(bad());
    }

    // The voxel-PAQ parameters, region table, chunk table, voxel stream
    // lengths and heightmap mask table are stored in one coded metadata blob.
    let meta_coder = r.u8()?;
    let meta_raw_len = r.u64()? as usize;
    let meta_z_len = r.u64()? as usize;
    // Reject absurd raw lengths before allocating; the tables compress to
    // a few percent, so even a 0.1% ratio stays far below this bound.
    if meta_raw_len > buf.len().saturating_mul(4096).max(1 << 20)
        || meta_raw_len > MAX_METADATA_RAW
    {
        return Err(bad());
    }
    let meta_z = r.take(meta_z_len)?;
    let metadata_raw_len = meta_raw_len;
    let metadata_bytes = 1 + 8 + 8 + meta_z_len;
    let metadata_coder = meta_coder;
    let meta_raw = decompress_small(meta_coder, meta_raw_len, meta_z)?;
    let mut m = Rd::new(&meta_raw);
    let vpaq_params = read_vpaq_params(&mut m)?;
    let regions = read_regions(&mut m)?;
    let chunks = read_chunks(&mut m)?;

    let n_streams = m.u32()? as usize;
    // Each stream length needs 8 bytes in the metadata that is still available.
    let remaining = m.b.len().saturating_sub(m.p);
    if n_streams > MAX_STREAMS || n_streams > remaining / 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("declared {n_streams} streams but only {remaining} metadata bytes remain"),
        ));
    }
    let mut lens = Vec::with_capacity(n_streams);
    for _ in 0..n_streams {
        lens.push(m.u64()? as usize);
    }

    let heightmap_model = parse_heightmap_table(&mut m)?;
    if m.p != meta_raw.len() {
        return Err(bad());
    }
    stages.metadata_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();
    let n_chunks = chunks.len();
    let n_regions = regions.len();

    let skel_raw_len = r.u64()? as usize;
    let skel_z_len = r.u64()? as usize;
    let skel_z = r.take(skel_z_len)?;
    if skel_raw_len > MAX_SKELETON_RAW {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("skeleton stream {skel_raw_len} exceeds the {MAX_SKELETON_RAW}-byte limit"),
        ));
    }
    checked_raw_len(skel_raw_len, skel_z.len())?;
    let skeleton = decode_skeleton(skeleton_coder, skel_raw_len, skel_z)?;
    stages.skeleton_ms = lap.elapsed().as_secs_f64() * 1000.0;

    let palette_coder = match r.u8()? {
        0 => PaletteCoder::Ppmd7,
        1 => PaletteCoder::Xz,
        2 => PaletteCoder::Ppmd7Block,
        _ => return Err(bad()),
    };
    let palette_order = r.u32()?;
    let palette_mem = r.u32()?;
    let palette_raw_len = r.u64()? as usize;
    let palette_token_len = r.u64()? as usize;
    if palette_raw_len > MAX_PALETTE_RAW || palette_token_len > MAX_PALETTE_RAW {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("palette stream exceeds the {MAX_PALETTE_RAW}-byte limit"),
        ));
    }
    let expected_mem = if palette_raw_len == 0 {
        0
    } else {
        palette_ppmd_mem(palette_raw_len)
    };
    if palette_mem > MAX_PPMD_MEM || palette_mem != expected_mem {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "palette PPMd arena {palette_mem} does not match {expected_mem} for {palette_raw_len} bytes"
            ),
        ));
    }
    let palette_z_len = r.u64()? as usize;
    let palette_z = r.take(palette_z_len)?;
    checked_raw_len_ratio(palette_raw_len, palette_z.len(), MAX_PALETTE_STREAM_RATIO)?;
    checked_raw_len_ratio(palette_token_len, palette_z.len(), MAX_PALETTE_STREAM_RATIO)?;
    let palette_raw = if palette_raw_len == 0 {
        Vec::new()
    } else {
        match palette_coder {
            PaletteCoder::Ppmd7 => {
                decode_palette_ppmd(palette_z, palette_order, palette_mem, palette_raw_len)?
            }
            PaletteCoder::Xz => decode_palette_xz(palette_z, palette_raw_len)?,
            PaletteCoder::Ppmd7Block => {
                let token =
                    decode_palette_ppmd(palette_z, palette_order, palette_mem, palette_token_len)?;
                crate::palette::decode(&token)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            }
        }
    };
    if palette_raw.len() != palette_raw_len {
        return Err(bad());
    }
    stages.palette_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();
    let mut palette_records: Vec<Option<(usize, usize)>> = Vec::with_capacity(n_chunks);
    let mut pos = 0usize;
    for c in &chunks {
        let start = pos;
        for _ in 0..c.palette_entries {
            let (name, _) = nbt::parse_named(&palette_raw, &mut pos)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            if name != "block_states" {
                return Err(bad());
            }
        }
        palette_records.push(Some((start, pos)));
    }
    if pos != palette_raw.len() {
        return Err(bad());
    }
    stages.palette_index_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();

    let biome_coder = match r.u8()? {
        0 => BiomeCoder::Ppmd7,
        1 => BiomeCoder::Xz,
        2 => BiomeCoder::Ppmd7Biome,
        _ => return Err(bad()),
    };
    let biome_order = r.u32()?;
    let biome_mem = r.u32()?;
    let biome_raw_len = r.u64()? as usize;
    let biome_token_len = r.u64()? as usize;
    if biome_raw_len > MAX_BIOME_RAW || biome_token_len > MAX_BIOME_RAW {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("biome stream exceeds the {MAX_BIOME_RAW}-byte limit"),
        ));
    }
    let expected_mem = if biome_raw_len == 0 {
        0
    } else {
        palette_ppmd_mem(biome_raw_len)
    };
    if biome_mem > MAX_PPMD_MEM || biome_mem != expected_mem {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "biome PPMd arena {biome_mem} does not match {expected_mem} for {biome_raw_len} bytes"
            ),
        ));
    }
    let biome_z_len = r.u64()? as usize;
    let biome_z = r.take(biome_z_len)?;
    checked_raw_len_ratio(biome_raw_len, biome_z.len(), MAX_PALETTE_STREAM_RATIO)?;
    checked_raw_len_ratio(biome_token_len, biome_z.len(), MAX_PALETTE_STREAM_RATIO)?;
    let biome_raw = if biome_raw_len == 0 {
        Vec::new()
    } else {
        match biome_coder {
            BiomeCoder::Ppmd7 => {
                decode_palette_ppmd(biome_z, biome_order, biome_mem, biome_raw_len)?
            }
            BiomeCoder::Xz => decode_palette_xz(biome_z, biome_raw_len)?,
            BiomeCoder::Ppmd7Biome => {
                let token =
                    decode_palette_ppmd(biome_z, biome_order, biome_mem, biome_token_len)?;
                crate::biomes::decode(&token)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            }
        }
    };
    if biome_raw.len() != biome_raw_len {
        return Err(bad());
    }
    stages.biome_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();

    let model = heightmap_model;

    let heightmap_residual_z_len = r.u64()? as usize;
    let heightmap_residual_z = r.take(heightmap_residual_z_len)?;

    let light_manifest_coder = r.u8()?;
    let light_manifest_raw_len = r.u64()? as usize;
    let light_manifest_z_len = r.u64()? as usize;
    if light_manifest_raw_len > MAX_LIGHT_MANIFEST_RAW {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "light manifest {light_manifest_raw_len} exceeds the {MAX_LIGHT_MANIFEST_RAW}-byte limit"
            ),
        ));
    }
    let light_manifest_z = r.take(light_manifest_z_len)?;
    let light_manifest_raw = decompress_small(
        light_manifest_coder,
        light_manifest_raw_len,
        light_manifest_z,
    )?;
    let mut light_metas: Vec<Option<LightMeta>> = (0..n_chunks).map(|_| None).collect();
    let mut lmr = Rd::new(&light_manifest_raw);
    let limit = n_chunks.saturating_mul(256).min(MAX_LIGHT_ENTRIES);
    let mut total_entries = 0usize;
    for (i, c) in chunks.iter().enumerate() {
        if !c.has_light {
            continue;
        }
        let mask = lmr.u8()?;
        if mask == 0 || mask & !((1 << LIGHT_TYPES) - 1) != 0 {
            return Err(bad());
        }
        let mut meta = LightMeta {
            mask,
            ..LightMeta::default()
        };
        if mask & 0b10 != 0 {
            let head = get_var_u32(&mut lmr)? as usize;
            let n = head >> 1;
            let contiguous = head & 1 != 0;
            let remaining = lmr.b.len().saturating_sub(lmr.p);
            if n == 0 || n > limit {
                return Err(bad());
            }
            total_entries = total_entries.checked_add(n).ok_or_else(bad)?;
            if total_entries > MAX_LIGHT_ENTRIES {
                return Err(bad());
            }
            if contiguous {
                let base = get_var_u32(&mut lmr)? as usize;
                let pos = get_var_u32(&mut lmr)? as usize;
                if base.checked_add(n).map_or(true, |e| e > limit) {
                    return Err(bad());
                }
                for k in 0..n {
                    meta.arrays[1].push((base + k, pos));
                }
            } else {
                if n > remaining / 2 {
                    return Err(bad());
                }
                meta.arrays[1].try_reserve(n).map_err(|_| bad())?;
                for _ in 0..n {
                    let si = get_var_u32(&mut lmr)? as usize;
                    let pos = get_var_u32(&mut lmr)? as usize;
                    meta.arrays[1].push((si, pos));
                }
            }
        }
        if mask & 0b01 != 0 {
            match lmr.u8()? {
                0 => {
                    if mask & 0b10 == 0 {
                        return Err(bad());
                    }
                    let pos0 = get_var_u32(&mut lmr)? as usize;
                    let bitmap = u32::from_le_bytes(lmr.take(4)?.try_into().unwrap());
                    let n_exc = get_var_u32(&mut lmr)? as usize;
                    let remaining = lmr.b.len().saturating_sub(lmr.p);
                    if n_exc > limit || n_exc > remaining / 2 {
                        return Err(bad());
                    }
                    total_entries = total_entries.checked_add(n_exc).ok_or_else(bad)?;
                    if total_entries > MAX_LIGHT_ENTRIES {
                        return Err(bad());
                    }
                    let mut exceptions = Vec::new();
                    exceptions.try_reserve(n_exc).map_err(|_| bad())?;
                    for _ in 0..n_exc {
                        let si = get_var_u32(&mut lmr)? as usize;
                        let pos = get_var_u32(&mut lmr)? as usize;
                        exceptions.push((si, pos));
                    }
                    let sky_len = meta.arrays[1].len();
                    if sky_len > 32 {
                        return Err(bad());
                    }
                    let valid = if sky_len == 32 {
                        u32::MAX
                    } else {
                        (1u32 << sky_len) - 1
                    };
                    if bitmap & !valid != 0 {
                        return Err(bad());
                    }
                    let [block, sky] = &mut meta.arrays;
                    for (idx, &(si, _)) in sky.iter().enumerate() {
                        if bitmap & (1 << idx) != 0 {
                            let pos = exceptions
                                .iter()
                                .find_map(|&(s, p)| (s == si).then_some(p))
                                .unwrap_or(pos0);
                            block.push((si, pos));
                        }
                    }
                    if block.is_empty() {
                        return Err(bad());
                    }
                }
                1 => {
                    let n = get_var_u32(&mut lmr)? as usize;
                    let remaining = lmr.b.len().saturating_sub(lmr.p);
                    if n == 0 || n > limit || n > remaining / 2 {
                        return Err(bad());
                    }
                    total_entries = total_entries.checked_add(n).ok_or_else(bad)?;
                    if total_entries > MAX_LIGHT_ENTRIES {
                        return Err(bad());
                    }
                    meta.arrays[0].try_reserve(n).map_err(|_| bad())?;
                    for _ in 0..n {
                        let si = get_var_u32(&mut lmr)? as usize;
                        let pos = get_var_u32(&mut lmr)? as usize;
                        meta.arrays[0].push((si, pos));
                    }
                }
                _ => return Err(bad()),
            }
        }
        light_metas[i] = Some(meta);
    }
    if lmr.p != light_manifest_raw.len() {
        return Err(bad());
    }

    // Light residual: per type a shard count, one length per shard, then the
    // shard payloads.
    let mut light_k = [0usize; LIGHT_TYPES];
    let mut light_streams: [Vec<&[u8]>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());
    for ty in 0..LIGHT_TYPES {
        let n = r.u8()? as usize;
        if n > LIGHT_SHARDS {
            return Err(bad());
        }
        light_k[ty] = n;
        let mut lens = Vec::with_capacity(n);
        for _ in 0..n {
            lens.push(r.u64()? as usize);
        }
        for len in lens {
            light_streams[ty].push(r.take(len)?);
        }
    }

    let want = match scope {
        PaqScope::Region => n_regions,
        PaqScope::Chunk => n_chunks,
    };
    if n_streams != want {
        return Err(bad());
    }
    if vpaq_params.len() != want && vpaq_params.len() != 1 {
        return Err(bad());
    }
    let rest_len = r.b.len() - r.p;
    let mut rest = r.take(rest_len)?;
    let mut stream_slices: Vec<&[u8]> = Vec::with_capacity(n_streams);
    for &len in &lens {
        if rest.len() < len {
            return Err(bad());
        }
        let (a, b) = rest.split_at(len);
        stream_slices.push(a);
        rest = b;
    }

    let mut stats = Stats {
        archive_bytes: buf.len(),
        regions: n_regions,
        chunks: n_chunks,
        palette_raw_bytes: palette_raw_len,
        palette_stream_bytes: palette_z_len,
        palette_token_bytes: palette_token_len,
        palette_coder: Some(palette_coder),
        palette_ppmd_order: palette_order,
        palette_ppmd_mem: palette_mem,
        biome_raw_bytes: biome_raw_len,
        biome_stream_bytes: biome_z_len,
        biome_token_bytes: biome_token_len,
        biome_coder: Some(biome_coder),
        biome_ppmd_order: biome_order,
        biome_ppmd_mem: biome_mem,
        vpaq_params: vpaq_params.first().copied(),
        metadata_raw_bytes: metadata_raw_len,
        metadata_bytes,
        metadata_coder,
        search_seed: env_seed("VOXC_VPAQ_SEED", DEFAULT_VPAQ_SEED),
        ..Stats::default()
    };
    // The GPU decoder needs every chunk's palette lengths before it can run.
    // This prepass only walks the sentinel sections; the real restoration below
    // still does its own parse.
    #[allow(unused_mut)]
    let mut gpu_vpaq: Option<(Vec<u8>, Vec<u32>)> = None;
    #[cfg(feature = "cuda")]
    if codec == VoxelCodec::Paq
        && scope == PaqScope::Chunk
        && std::env::var("VOXC_GPU_DECODE").as_deref() != Ok("0")
    {
        if let Some(lib) = gpu_lib_path() {
            let need_classes = vpaq_params.iter().any(|p| p.flags & FLAG_BLOCK_CLASS != 0);
            let mut palettes: Vec<u16> = Vec::new();
            let mut classes: Vec<u8> = Vec::new();
            let mut below_flags: Vec<u8> = Vec::new();
            let mut sec_off: Vec<u32> = vec![0];
            let mut scan = 0usize;
            for (gci, c) in chunks.iter().enumerate() {
                let end = scan.checked_add(c.skel_len as usize).ok_or_else(bad)?;
                if end > skeleton.len() {
                    return Err(bad());
                }
                let skel = &skeleton[scan..end];
                scan = end;
                if !c.raw {
                    let mut doc = nbt::parse(skel)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
                    let (pa, pb) = palette_records[gci].ok_or_else(bad)?;
                    restore_palettes(&mut doc, &palette_raw[pa..pb])
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    if let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) {
                        let mut prev_y = None;
                        let mut prev_coded = false;
                        for section in sections {
                            let y = section_y(section);
                            let mut coded = false;
                            if let Some(Tag::Compound(items)) = section.get("block_states") {
                                let sentinel = items
                                    .iter()
                                    .any(|(k, t)| k == VPAQ && matches!(t, Tag::Byte(_)));
                                if sentinel {
                                    let Some(palette) = items
                                        .iter()
                                        .find(|(k, _)| k == "palette")
                                        .map(|(_, v)| v)
                                        .and_then(Tag::as_list)
                                    else {
                                        return Err(bad());
                                    };
                                    let len = palette.len();
                                    if !(2..=256).contains(&len) {
                                        return Err(bad());
                                    }
                                    let below = prev_coded
                                        && matches!((prev_y, y), (Some(p), Some(c)) if p + 1 == c);
                                    palettes.push(len as u16);
                                    let mut padded = [0u8; crate::vpaq::SECTION_CLASSES];
                                    if need_classes {
                                        let cls = palette_classes(palette);
                                        padded[..cls.len()].copy_from_slice(&cls);
                                    }
                                    classes.extend_from_slice(&padded);
                                    below_flags.push(below as u8);
                                    coded = true;
                                }
                            }
                            prev_y = y;
                            prev_coded = coded;
                        }
                    }
                }
                sec_off.push(palettes.len() as u32);
            }
            if sec_off.len() == n_chunks + 1 {
                let units: Vec<u32> = if scope == PaqScope::Chunk {
                    sec_off.clone()
                } else {
                    let mut v = Vec::with_capacity(regions.len() + 1);
                    v.push(0u32);
                    for reg in &regions {
                        v.push(sec_off[reg.first + reg.n]);
                    }
                    v
                };
                let decode_params: Vec<VpaqParams> = if vpaq_params.len() == 1 {
                    vec![vpaq_params[0]; n_chunks]
                } else {
                    vpaq_params.clone()
                };
                let gpus: usize = std::env::var("VOXC_GPUS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or_else(|| crate::gpu::vpaq_device_count(&lib).unwrap_or(1));
                stats.gpu_devices = gpus;
                // Chunks are decoded one per lane, so a warp must not mix model
                // configurations. Group equal configurations and pad each group
                // to a whole warp; padding entries are decoded and discarded.
                // Cost ordering only pays when warps outnumber SMs: below that
                // every warp gets its own SM and the permutation just adds
                // copies. The env override forces it either way.
                let auto_cost_order = {
                    let warp = crate::gpu::vpaq_device_warp_size(&lib, 0)?.max(1);
                    let sms = crate::gpu::vpaq_device_sms(&lib, 0)?.max(1);
                    n_chunks.div_ceil(warp) > sms
                };
                let cost_order = match std::env::var("VOXC_GPU_ORDER") {
                    Ok(v) if v == "1" => true,
                    Ok(v) if v == "0" => false,
                    Ok(v) => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!("VOXC_GPU_ORDER must be 0 or 1, got {v:?}"),
                        ))
                    }
                    Err(std::env::VarError::NotPresent) => auto_cost_order,
                    Err(e) => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            e.to_string(),
                        ))
                    }
                };
                let group_enabled =
                    std::env::var("VOXC_GPU_GROUP").as_deref() != Ok("0");
                let reorder = scope == PaqScope::Chunk
                    && n_chunks > 1
                    && group_enabled
                    && (cost_order || decode_params.windows(2).any(|w| w[0] != w[1]));
                let decoded = if !reorder {
                    decode_multi(
                        &lib,
                        &stream_slices,
                        &palettes,
                        &classes,
                        &below_flags,
                        &units,
                        &decode_params,
                        gpus,
                    )?
                } else {
                    let warp = crate::gpu::vpaq_device_warp_size(&lib, 0)
                        .unwrap_or(32)
                        .max(1);
                    let mut order: Vec<usize> = (0..n_chunks).collect();
                    order.sort_by(|&a, &b| {
                        let (x, y) = (&decode_params[a], &decode_params[b]);
                        let kx = (x.flags, x.table_bits, x.ctx_mask, x.table_shift, x.weight_shift, x.weight_init);
                        let ky = (y.flags, y.table_bits, y.ctx_mask, y.table_shift, y.weight_shift, y.weight_init);
                        let cfg = kx.cmp(&ky);
                        if cfg != std::cmp::Ordering::Equal || !cost_order {
                            return cfg;
                        }
                        // Most expensive chunks first, so a warp does not mix
                        // 3.7 KiB streams with 50 B streams.
                        stream_slices[b]
                            .len()
                            .cmp(&stream_slices[a].len())
                            .then_with(|| a.cmp(&b))
                    });
                    let mut padded: Vec<usize> = Vec::with_capacity(n_chunks + warp);
                    let mut start = 0usize;
                    while start < order.len() {
                        let mut end = start + 1;
                        while end < order.len()
                            && decode_params[order[end]] == decode_params[order[start]]
                        {
                            end += 1;
                        }
                        padded.extend_from_slice(&order[start..end]);
                        let pad = (warp - (end - start) % warp) % warp;
                        if pad > 0 {
                            padded.extend(std::iter::repeat(order[end - 1]).take(pad));
                        }
                        start = end;
                    }
                    let stride = crate::vpaq::SECTION_CLASSES;
                    let mut pal2 = Vec::with_capacity(palettes.len());
                    let mut cls2 = Vec::with_capacity(classes.len());
                    let mut bel2 = Vec::with_capacity(below_flags.len());
                    let mut units2 = vec![0u32];
                    for &c in &padded {
                        let a = units[c] as usize;
                        let b = units[c + 1] as usize;
                        pal2.extend_from_slice(&palettes[a..b]);
                        cls2.extend_from_slice(&classes[a * stride..b * stride]);
                        bel2.extend_from_slice(&below_flags[a..b]);
                        units2.push(pal2.len() as u32);
                    }
                    let streams2: Vec<&[u8]> = padded.iter().map(|&c| stream_slices[c]).collect();
                    let params2: Vec<VpaqParams> = padded.iter().map(|&c| decode_params[c]).collect();
                    let reordered = decode_multi(
                        &lib,
                        &streams2,
                        &pal2,
                        &cls2,
                        &bel2,
                        &units2,
                        &params2,
                        gpus,
                    )?;
                    let mut out = vec![0u8; units[n_chunks] as usize * 4096];
                    let mut seen = vec![false; n_chunks];
                    for (p, &c) in padded.iter().enumerate() {
                        if seen[c] {
                            continue;
                        }
                        seen[c] = true;
                        let a = units[c] as usize * 4096;
                        let b = units[c + 1] as usize * 4096;
                        let na = units2[p] as usize * 4096;
                        let nb = units2[p + 1] as usize * 4096;
                        if b - a != nb - na {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "GPU decode grouping mapped chunk {c} to {na}..{nb} ({} bytes) but its original section range is {a}..{b} ({} bytes); refusing to copy mismatched lengths",
                                    nb - na,
                                    b - a
                                ),
                            ));
                        }
                        if nb > reordered.len() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "GPU decode grouping returned {} decoded bytes, but chunk {c} needs the range {na}..{nb}",
                                    reordered.len()
                                ),
                            ));
                        }
                        out[a..b].copy_from_slice(&reordered[na..nb]);
                    }
                    out
                };
                gpu_vpaq = Some((decoded, sec_off));
            }
        }
    }

    #[allow(unused_mut)]
    let mut gpu_cnn: Option<(Vec<u8>, Vec<u32>)> = None;
    #[cfg(feature = "cuda")]
    if codec == VoxelCodec::Cnn && opts.gpu && scope == PaqScope::Region {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CNN GPU decode needs chunk scope",
        ));
    }
    #[cfg(feature = "cuda")]
    if codec == VoxelCodec::Cnn && opts.gpu && scope == PaqScope::Chunk {
        let Some(pack_path) = opts.cnn_model_pack else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "CNN GPU decode needs --cnn-model-pack",
            ));
        };
        let pack_bytes = std::fs::read(pack_path)?;
        let lib_path = gpu_lib_path().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                "CNN GPU decode needs --gpu-lib (or VOXC_PAQ_LIB)",
            )
        })?;
        let mut skel_offsets = Vec::with_capacity(n_chunks + 1);
        skel_offsets.push(0usize);
        for c in &chunks {
            let end = skel_offsets
                .last()
                .copied()
                .unwrap()
                .checked_add(c.skel_len as usize)
                .ok_or_else(bad)?;
            if end > skeleton.len() {
                return Err(bad());
            }
            skel_offsets.push(end);
        }
        let prepass_started = Instant::now();
        let per_chunk = crate::parallel::try_map_indexed(
            n_chunks,
            opts.threads,
            |gci| -> io::Result<(Vec<u16>, Vec<[u8; 256]>)> {
                let c = &chunks[gci];
                let mut plens: Vec<u16> = Vec::new();
                let mut maps: Vec<[u8; 256]> = Vec::new();
                if !c.raw {
                    let skel = &skeleton[skel_offsets[gci]..skel_offsets[gci + 1]];
                    let mut doc = nbt::parse(skel)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
                    let (pa, pb) = palette_records[gci].ok_or_else(bad)?;
                    restore_palettes(&mut doc, &palette_raw[pa..pb])
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    if let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) {
                        for section in sections {
                            let Some(Tag::Compound(items)) = section.get("block_states") else {
                                continue;
                            };
                            if !items.iter().any(|(k, t)| k == VPAQ && matches!(t, Tag::Byte(_))) {
                                continue;
                            }
                            let Some(palette) = items
                                .iter()
                                .find(|(k, _)| k == "palette")
                                .map(|(_, v)| v)
                                .and_then(Tag::as_list)
                            else {
                                return Err(bad());
                            };
                            let len = palette.len();
                            if !(2..=256).contains(&len) {
                                return Err(bad());
                            }
                            let mut map = [crate::cnn::air_id(); 256];
                            for (i, t) in palette.iter().enumerate() {
                                let name = palette_name(t);
                                if let Some(name) = name {
                                    if let Some(g) = crate::cnn::global_id(&name) {
                                        map[i] = g;
                                    }
                                }
                            }
                            plens.push(len as u16);
                            maps.push(map);
                        }
                    }
                }
                Ok((plens, maps))
            },
        )?;
        if std::env::var("VOXC_PROFILE").is_ok() {
            eprintln!("cnn prepass {:?}", prepass_started.elapsed());
        }
        let mut maps: Vec<[u8; 256]> = Vec::new();
        let mut plens: Vec<u16> = Vec::new();
        let mut models: Vec<u8> = Vec::with_capacity(n_chunks);
        let mut secs: Vec<u32> = Vec::with_capacity(n_chunks + 1);
        secs.push(0);
        for (gci, (cl, cm)) in per_chunk.into_iter().enumerate() {
            models.push(chunks[gci].cnn_model);
            plens.extend(cl);
            maps.extend(cm);
            secs.push(plens.len() as u32);
        }
        let jobs: Vec<crate::cnn_gpu::Job<'_>> = (0..n_chunks)
            .map(|gci| {
                let a = secs[gci] as usize;
                let b = secs[gci + 1] as usize;
                crate::cnn_gpu::Job {
                    model: models[gci],
                    stream: stream_slices[gci],
                    palette_lens: &plens[a..b],
                    maps: &maps[a..b],
                }
            })
            .collect();
        let kernel_started = Instant::now();
        let decoded = crate::cnn_gpu::decode(&pack_bytes, &jobs, &lib_path, 0)?;
        if std::env::var("VOXC_PROFILE").is_ok() {
            eprintln!("cnn kernel {:?}", kernel_started.elapsed());
        }
        gpu_cnn = Some((decoded, secs));
    }
    #[cfg(not(feature = "cuda"))]
    if codec == VoxelCodec::Cnn && opts.gpu {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "CNN GPU decode needs a build with --features cuda",
        ));
    }

    if regions
        .iter()
        .any(|r| r.first.checked_add(r.n).map_or(true, |e| e > chunks.len()))
    {
        return Err(bad());
    }

    // Slice every chunk's skeleton up front, so workers only read shared data.
    let mut skel_offsets = Vec::with_capacity(n_chunks + 1);
    skel_offsets.push(0usize);
    for c in &chunks {
        let end = skel_offsets
            .last()
            .copied()
            .unwrap()
            .checked_add(c.skel_len as usize)
            .ok_or_else(bad)?;
        if end > skeleton.len() {
            return Err(bad());
        }
        skel_offsets.push(end);
    }
    stats.skeleton_bytes = skel_offsets[n_chunks];

    // The biome stream has no per-chunk count table: every non-raw skeleton
    // carries one placeholder per moved `biomes` field, so a cheap scan finds
    // each chunk's slice without adding bytes to the archive.
    // Counting biomes needs a full skeleton parse per chunk; do that in
    // parallel, then walk the biome stream serially (parse_named only skips
    // the payloads, so this part is cheap).
    let biome_count_started = Instant::now();
    let biome_counts = crate::parallel::try_map_indexed(n_chunks, opts.threads, |i| -> io::Result<usize> {
        if chunks[i].raw {
            return Ok(0usize);
        }
        let skel = &skeleton[skel_offsets[i]..skel_offsets[i + 1]];
        let doc = nbt::parse(skel)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
        let mut count = 0usize;
        if let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) {
            for section in sections {
                if let Tag::Compound(fields) = section {
                    count += fields.iter().filter(|(k, _)| k == "biomes").count();
                }
            }
        }
        Ok(count)
    })?;
    if std::env::var("VOXC_PROFILE").is_ok() {
        eprintln!("biome count {:?}", biome_count_started.elapsed());
    }
    let biome_scan_started = Instant::now();
    let mut biome_records: Vec<Option<(usize, usize)>> = Vec::with_capacity(n_chunks);
    let mut biome_pos = 0usize;
    for (i, count) in biome_counts.iter().enumerate() {
        if chunks[i].raw {
            biome_records.push(None);
            continue;
        }
        let start = biome_pos;
        for _ in 0..*count {
            let name = nbt::skip_named(&biome_raw, &mut biome_pos)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
            if name != "biomes" {
                return Err(bad());
            }
        }
        biome_records.push(Some((start, biome_pos)));
    }
    if biome_pos != biome_raw.len() {
        return Err(bad());
    }
    if std::env::var("VOXC_PROFILE").is_ok() {
        eprintln!("biome scan {:?}", biome_scan_started.elapsed());
    }
    stages.biome_index_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();

    fs::create_dir_all(out_dir)?;
    let threads = opts.threads;

    let gpu_chunk_for = |gci: usize| -> Option<&[u8]> {
        gpu_vpaq.as_ref().map(|(data, offs)| {
            let a = offs[gci] as usize * 4096;
            let b = offs[gci + 1] as usize * 4096;
            &data[a..b]
        })
    };
    let palette_record_for =
        |gci: usize| -> Option<&[u8]> { palette_records[gci].map(|(a, b)| &palette_raw[a..b]) };
    let biome_record_for =
        |gci: usize| -> Option<&[u8]> { biome_records[gci].map(|(a, b)| &biome_raw[a..b]) };

    // Decode voxel streams and recompute light once. The dedicated residual
    // stream needs the recomputed light as context, so this pass must finish
    // before that stream can be read.
    prof_reset();
    let mut prepared_slots: Vec<Option<PreparedChunk>> = (0..n_chunks).map(|_| None).collect();
    if scope == PaqScope::Region {
        let parts = crate::parallel::try_map_indexed(
            n_regions,
            threads,
            |ri| -> io::Result<Vec<PreparedChunk>> {
                let reg = &regions[ri];
                let region_params = if vpaq_params.len() == 1 {
                    vpaq_params[0]
                } else {
                    vpaq_params[ri]
                };
                let mut source = if codec == VoxelCodec::Cnn {
                    VoxelSource::Cnn { decoder: RangeDecoder::new(stream_slices[ri]), pack: cnn_pack.as_ref().unwrap() }
                } else {
                    VoxelSource::Coded {
                        model: crate::vpaq::VoxelModel::with_params(region_params),
                        decoder: RangeDecoder::new(stream_slices[ri]),
                    }
                };
                let mut out = Vec::with_capacity(reg.n);
                for gci in reg.first..reg.first + reg.n {
                    let c = &chunks[gci];
                    let skel = &skeleton[skel_offsets[gci]..skel_offsets[gci + 1]];
                    out.push(
                        prepare_chunk(
                            c,
                            skel,
                            palette_record_for(gci),
                            biome_record_for(gci),
                            Some(&mut source),
                            &model,
                        )
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?,
                    );
                }
                Ok(out)
            },
        )?;
        for (ri, list) in parts.into_iter().enumerate() {
            let reg = &regions[ri];
            for (gci, prepared) in (reg.first..reg.first + reg.n).zip(list) {
                prepared_slots[gci] = Some(prepared);
            }
        }
    } else {
        let parts = crate::parallel::try_map_indexed(n_chunks, threads, |gci| {
            let c = &chunks[gci];
            let skel = &skeleton[skel_offsets[gci]..skel_offsets[gci + 1]];
            let mut source = if codec == VoxelCodec::Cnn {
                if let Some((data, offs)) = &gpu_cnn {
                    VoxelSource::Predecoded { data, pos: offs[gci] as usize * VOL }
                } else {
                    VoxelSource::Cnn { decoder: RangeDecoder::new(stream_slices[gci]), pack: cnn_pack.as_ref().unwrap() }
                }
            } else if codec == VoxelCodec::Hybrid {
                let chunk_params = if vpaq_params.len() == 1 {
                    vpaq_params[0]
                } else {
                    vpaq_params[gci]
                };
                VoxelSource::Hybrid {
                    model: crate::vpaq::VoxelModel::with_params(chunk_params),
                    decoder: RangeDecoder::new(stream_slices[gci]),
                    pack: cnn_pack.as_ref().unwrap(),
                }
            } else if let Some(data) = gpu_chunk_for(gci) {
                VoxelSource::Predecoded { data, pos: 0 }
            } else {
                let chunk_params = if vpaq_params.len() == 1 {
                    vpaq_params[0]
                } else {
                    vpaq_params[gci]
                };
                VoxelSource::Coded {
                    model: crate::vpaq::VoxelModel::with_params(chunk_params),
                    decoder: RangeDecoder::new(stream_slices[gci]),
                }
            };
            prepare_chunk(
                c,
                skel,
                palette_record_for(gci),
                biome_record_for(gci),
                Some(&mut source),
                &model,
            )
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
        })?;
        for (slot, prepared) in prepared_slots.iter_mut().zip(parts) {
            *slot = Some(prepared);
        }
    }
    stages.recompute_ms = lap.elapsed().as_secs_f64() * 1000.0;
    if std::env::var_os("VOXC_PROFILE").is_some() {
        eprintln!(
            "profile prepare   nbt {:.2}s restore {:.2}s height {:.2}s light {:.2}s (CPU sum)",
            prof_ms(&PROF_NBT_NS) / 1000.0,
            prof_ms(&PROF_RESTORE_NS) / 1000.0,
            prof_ms(&PROF_HEIGHT_NS) / 1000.0,
            prof_ms(&PROF_LIGHT_NS) / 1000.0,
        );
    }
    lap = Instant::now();
    // The heightmap residual shares one adaptive model over the archive, so it
    // is decoded once, in archive order, after every chunk has its voxel widths
    // and recomputed heights. Applying the stored arrays is cheap and needs no
    // block walk, so only this short pass is serial.
    let heightmap_indices: Vec<usize> = chunks
        .iter()
        .enumerate()
        .filter(|(_, c)| c.heightmap_mask != 0)
        .map(|(i, _)| i)
        .collect();
    if !heightmap_indices.is_empty() {
        let mut decoder = hres::HeightmapDecoder::new();
        let mut reader = RangeDecoder::new(heightmap_residual_z);
        let total = heightmap_indices.len();
        for (pos, &gci) in heightmap_indices.iter().enumerate() {
            let computed = match prepared_slots[gci].as_ref() {
                Some(PreparedChunk::Ready {
                    heightmap: Some(values),
                    ..
                }) => **values,
                _ => return Err(bad()),
            };
            let record = decoder
                .decode_chunk(
                    chunks[gci].heightmap_mask,
                    &computed,
                    total - pos,
                    &mut reader,
                )
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let Some(PreparedChunk::Ready { doc, .. }) = prepared_slots[gci].as_mut() else {
                return Err(bad());
            };
            restore_heightmaps(doc, chunks[gci].heightmap_mask, &record, &computed)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        }
    }
    stages.heightmap_residual_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();

    // Start each chunk record with its v17 metadata. Payloads are appended by
    // the dedicated decoders below, in the same order `restore_light` expects.
    let mut light_records: Vec<Option<Vec<u8>>> = (0..n_chunks).map(|_| None).collect();
    for (i, meta) in light_metas.iter().enumerate() {
        let Some(meta) = meta else {
            continue;
        };
        let mut record = Vec::new();
        record.push(meta.mask);
        for ty in 0..LIGHT_TYPES {
            if meta.mask & (1 << ty) == 0 {
                continue;
            }
            put_var_u32(&mut record, meta.arrays[ty].len() as u32);
            for &(si, pos) in &meta.arrays[ty] {
                put_var_u32(&mut record, si as u32);
                put_var_u32(&mut record, pos as u32);
            }
        }
        light_records[i] = Some(record);
    }

    // Flatten the manifest in archive order, exactly as the encoder did, then
    // decode the independent light-residual shards in parallel.
    let mut light_flat: [Vec<(usize, usize)>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());
    for ty in 0..LIGHT_TYPES {
        for (i, meta) in light_metas.iter().enumerate() {
            let Some(meta) = meta else {
                continue;
            };
            for ai in 0..meta.arrays[ty].len() {
                light_flat[ty].push((i, ai));
            }
        }
    }
    let mut light_tasks: Vec<(u8, usize, usize, &[u8])> = Vec::new();
    for ty in 0..LIGHT_TYPES {
        let total = light_flat[ty].len();
        let k = LIGHT_SHARDS.min(total);
        if light_k[ty] != k || light_streams[ty].len() != k {
            return Err(bad());
        }
        for s in 0..k {
            light_tasks.push((
                ty as u8,
                s * total / k,
                (s + 1) * total / k,
                light_streams[ty][s],
            ));
        }
    }
    let flat_ref = &light_flat;
    let metas_ref = &light_metas;
    let slots_ref = &prepared_slots;
    let shard_payloads = crate::parallel::try_map_indexed(light_tasks.len(), threads, |ti| {
        let (ty, start, end, stream) = light_tasks[ti];
        let tyu = ty as usize;
        let mut decoder = lres::LightDecoder::new(ty);
        let mut reader = RangeDecoder::new(stream);
        let mut out: Vec<(usize, Vec<u8>)> = Vec::with_capacity(end - start);
        for idx in start..end {
            let (ci, ai) = flat_ref[tyu][idx];
            let meta = metas_ref[ci].as_ref().ok_or_else(bad)?;
            let (si, _pos) = *meta.arrays[tyu].get(ai).ok_or_else(bad)?;
            let Some(PreparedChunk::Ready {
                light: Some(data), ..
            }) = slots_ref[ci].as_ref()
            else {
                return Err(bad());
            };
            let Some(&section_y) = data.ys.get(si) else {
                return Err(bad());
            };
            if section_y < data.min_y {
                return Err(bad());
            }
            let off = (section_y - data.min_y) as usize * LIGHT_VOXELS;
            if off + LIGHT_VOXELS > data.values[tyu].len() {
                return Err(bad());
            }
            let ctx = lres::ArrayCtx {
                ty,
                values: &data.values[tyu],
                emission: &data.emission,
                top: &data.top,
                min_y: data.min_y,
                section_y,
                off,
            };
            let payload = decoder
                .decode_array(&ctx, &mut reader)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            out.push((idx, payload));
        }
        Ok(out)
    })?;
    let mut light_payloads: [Vec<Vec<u8>>; LIGHT_TYPES] =
        std::array::from_fn(|ty| vec![Vec::new(); light_flat[ty].len()]);
    for ((ty, _, _, _), out) in light_tasks.iter().zip(shard_payloads) {
        for (idx, payload) in out {
            light_payloads[*ty as usize][idx] = payload;
        }
    }
    for ty in 0..LIGHT_TYPES {
        for (idx, &(ci, _ai)) in light_flat[ty].iter().enumerate() {
            light_records[ci]
                .as_mut()
                .ok_or_else(bad)?
                .extend_from_slice(&light_payloads[ty][idx]);
        }
    }
    stages.light_residual_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();

    let prepared: Vec<std::sync::Mutex<Option<PreparedChunk>>> = prepared_slots
        .into_iter()
        .map(std::sync::Mutex::new)
        .collect();

    let decoded = crate::parallel::try_map_indexed(n_chunks, threads, |gci| {
        let prepared = prepared[gci].lock().unwrap().take().ok_or_else(bad)?;
        let nbt = finish_prepared(prepared, &chunks[gci], light_records[gci].as_deref())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        checked_nbt_len(&chunks[gci], nbt)
    })?;
    stats.nbt_bytes = decoded.iter().map(|nbt| nbt.len()).sum();
    stages.nbt_rebuild_ms = lap.elapsed().as_secs_f64() * 1000.0;
    lap = Instant::now();

    crate::parallel::try_map_indexed(n_regions, threads, |ri| {
        let reg = &regions[ri];
        let outs: Vec<OutChunk<'_>> = (reg.first..reg.first + reg.n)
            .map(|gci| OutChunk {
                index: chunks[gci].index,
                compression: chunks[gci].compression,
                nbt: &decoded[gci],
            })
            .collect();
        let path = out_dir.join(region::region_filename(reg.x, reg.z));
        region::write_region(&path, &header_for(reg.timestamps), &outs).map(|_| ())
    })?;

    stats.decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    stages.region_write_ms = lap.elapsed().as_secs_f64() * 1000.0;
    stats.stages = stages;
    Ok(stats)
}

const DEFAULT_VPAQ_SEED: u64 = 0x5EED_1234;

/// Library path for the CUDA voxel-PAQ kernels: `VOXC_PAQ_LIB` first, then the
/// library `build.rs` compiled for the `cuda` feature.
fn gpu_lib_path() -> Option<PathBuf> {
    std::env::var_os("VOXC_PAQ_LIB")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| option_env!("VOXC_CUDA_LIB").filter(|v| !v.is_empty()).map(PathBuf::from))
}

fn env_seed(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn write_vpaq_params(w: &mut impl Write, ps: &[VpaqParams]) -> io::Result<()> {
    let uniform = ps.first().copied();
    let ps: &[VpaqParams] = if ps.iter().all(|p| Some(*p) == uniform) {
        &ps[..ps.len().min(1)]
    } else {
        ps
    };
    put_u32(w, ps.len() as u32)?;
    for p in ps {
        w.write_all(&[p.table_bits, p.table_shift, p.weight_shift])?;
        w.write_all(&p.flags.to_le_bytes())?;
        w.write_all(&p.ctx_mask.to_le_bytes())?;
        w.write_all(&(p.weight_init as u16).to_le_bytes())?;
    }
    Ok(())
}

fn read_vpaq_params(r: &mut Rd<'_>) -> io::Result<Vec<VpaqParams>> {
    let n = r.u32()? as usize;
    // Each parameter block is 8 bytes.
    let remaining = r.b.len().saturating_sub(r.p);
    if n > remaining / 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("declared {n} voxel-PAQ parameter blocks but only {remaining} bytes remain"),
        ));
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let p = VpaqParams {
            table_bits: r.u8()?,
            table_shift: r.u8()?,
            weight_shift: r.u8()?,
            flags: r.u16()?,
            ctx_mask: r.u16()?,
            weight_init: r.u16()? as i32,
        };
        if !p.validate() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bad voxel-PAQ params",
            ));
        }
        out.push(p);
    }
    Ok(out)
}

fn header_for(timestamps: [u32; region::CHUNKS_PER_REGION]) -> Header {
    Header {
        locations: [0; region::CHUNKS_PER_REGION],
        timestamps,
    }
}

fn put_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}
fn put_u64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[derive(Default)]
pub struct VerifyReport {
    pub files: usize,
    pub chunks: usize,
    pub mismatches: usize,
    pub nbt_bytes: usize,
    pub archive_bytes: usize,
    pub skeleton_bytes: usize,
    pub skeleton_zlib_bytes: usize,
    pub skeleton_token_bytes: usize,
    pub palette_raw_bytes: usize,
    pub palette_stream_bytes: usize,
    pub palette_token_bytes: usize,
    pub palette_coder: Option<PaletteCoder>,
    pub palette_ppmd_order: u32,
    pub palette_ppmd_mem: u32,
    pub biome_raw_bytes: usize,
    pub biome_stream_bytes: usize,
    pub biome_token_bytes: usize,
    pub biome_coder: Option<BiomeCoder>,
    pub biome_ppmd_order: u32,
    pub biome_ppmd_mem: u32,
    pub heightmap_omitted_chunks: usize,
    pub heightmap_kept_chunks: usize,
    pub heightmap_saved_bytes: usize,
    pub heightmap_map_bytes: usize,
    pub heightmap_mismatch_values: usize,
    pub heightmap_residual_raw_bytes: usize,
    pub heightmap_residual_bytes: usize,
    pub light_omitted_chunks: usize,
    pub light_kept_chunks: usize,
    pub light_saved_bytes: usize,
    pub light_mismatch_values: usize,
    pub light_block_mismatch_values: usize,
    pub light_sky_mismatch_values: usize,
    pub light_residual_raw_bytes: usize,
    pub light_manifest_raw_bytes: usize,
    pub light_manifest_bytes: usize,
    pub light_residual_bytes: usize,
    pub vpaq_variants: usize,
    pub vpaq_params: Option<VpaqParams>,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub compare_ms: f64,
    pub search_ms: f64,
    pub config_chunk_tests: u64,
    pub search_configs: u32,
    pub search_units: usize,
    pub search_seed: u64,
    pub gpu_devices: usize,
    pub metadata_raw_bytes: usize,
    pub metadata_bytes: usize,
    pub metadata_coder: u8,
    /// Decode-side wall-clock breakdown of the non-voxel-PAQ stages.
    pub stages: StageTimes,
    pub search_candidates: Vec<CandidateStat>,
    pub winner_distribution: Vec<WinnerStat>,
}

/// Pack the whole input, unpack it, and compare every decompressed chunk byte
/// for byte. Timestamps and the present-chunk set are compared too.
pub fn verify(input: &Path, opts: Options) -> io::Result<VerifyReport> {
    let t_cmp = Instant::now();
    // Private, randomly named directory; TempDir removes it on every exit path.
    let tmp = tempfile::Builder::new()
        .prefix("voxel-codec-")
        .tempdir()
        .map_err(|e| io::Error::new(e.kind(), format!("cannot create temp dir: {e}")))?;
    let archive = tmp.path().join("archive.voxc");
    let out_dir = tmp.path().join("decoded");
    let s = pack(input, &archive, opts.clone())?;
    let d = unpack(&archive, &out_dir, opts)?;

    let cmp = compare(input, &out_dir)?;
    let mut rep = VerifyReport {
        encode_ms: s.encode_ms,
        decode_ms: d.decode_ms,
        archive_bytes: s.archive_bytes,
        skeleton_bytes: s.skeleton_bytes,
        skeleton_zlib_bytes: s.skeleton_zlib_bytes,
        skeleton_token_bytes: s.skeleton_token_bytes,
        palette_raw_bytes: s.palette_raw_bytes,
        palette_stream_bytes: s.palette_stream_bytes,
        palette_token_bytes: s.palette_token_bytes,
        palette_coder: s.palette_coder,
        palette_ppmd_order: s.palette_ppmd_order,
        palette_ppmd_mem: s.palette_ppmd_mem,
        biome_raw_bytes: s.biome_raw_bytes,
        biome_stream_bytes: s.biome_stream_bytes,
        biome_token_bytes: s.biome_token_bytes,
        biome_coder: s.biome_coder,
        biome_ppmd_order: s.biome_ppmd_order,
        biome_ppmd_mem: s.biome_ppmd_mem,
        heightmap_omitted_chunks: s.heightmap_omitted_chunks,
        heightmap_kept_chunks: s.heightmap_kept_chunks,
        heightmap_saved_bytes: s.heightmap_saved_bytes,
        heightmap_map_bytes: s.heightmap_map_bytes,
        heightmap_mismatch_values: s.heightmap_mismatch_values,
        heightmap_residual_raw_bytes: s.heightmap_residual_raw_bytes,
        heightmap_residual_bytes: s.heightmap_residual_bytes,
        light_omitted_chunks: s.light_omitted_chunks,
        light_kept_chunks: s.light_kept_chunks,
        light_saved_bytes: s.light_saved_bytes,
        light_mismatch_values: s.light_mismatch_values,
        light_block_mismatch_values: s.light_block_mismatch_values,
        light_sky_mismatch_values: s.light_sky_mismatch_values,
        light_residual_raw_bytes: s.light_residual_raw_bytes,
        light_manifest_raw_bytes: s.light_manifest_raw_bytes,
        light_manifest_bytes: s.light_manifest_bytes,
        light_residual_bytes: s.light_residual_bytes,
        vpaq_params: s.vpaq_params,
        vpaq_variants: s.vpaq_variants,
        search_ms: s.search_ms,
        config_chunk_tests: s.config_chunk_tests,
        search_configs: s.search_configs,
        search_units: s.search_units,
        search_seed: s.search_seed,
        gpu_devices: s.gpu_devices,
        metadata_raw_bytes: s.metadata_raw_bytes,
        metadata_bytes: s.metadata_bytes,
        metadata_coder: s.metadata_coder,
        stages: d.stages.clone(),
        search_candidates: s.search_candidates.clone(),
        winner_distribution: s.winner_distribution.clone(),
        files: cmp.files,
        chunks: cmp.chunks,
        mismatches: cmp.mismatches,
        nbt_bytes: cmp.nbt_bytes,
        ..VerifyReport::default()
    };
    rep.compare_ms = t_cmp.elapsed().as_secs_f64() * 1000.0;
    Ok(rep)
}

/// Result of comparing an original region directory with one that was decoded
/// from an archive. Used by `verify` and by the A/B benchmark, which compares
/// the already-written archive instead of packing it a second time.
#[derive(Default)]
pub struct CompareReport {
    pub files: usize,
    pub chunks: usize,
    pub mismatches: usize,
    pub nbt_bytes: usize,
}

pub fn compare(input: &Path, decoded_dir: &Path) -> io::Result<CompareReport> {
    let paths: Vec<PathBuf> = if input.is_file() {
        vec![input.to_path_buf()]
    } else {
        region_paths(&region_dir(input)?)?
    };
    let mut rep = CompareReport::default();
    for path in paths {
        let Some((x, z)) = region::region_coords(&path) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{} is not named r.<x>.<z>.mca; cannot compare it with a decoded region",
                    path.display()
                ),
            ));
        };
        let orig = region::read_region(&path)?;
        let back = region::read_region(&decoded_dir.join(region::region_filename(x, z)))?;
        rep.files += 1;
        rep.chunks += orig.chunks.len();
        rep.nbt_bytes += orig.chunks.iter().map(|c| c.nbt.len()).sum::<usize>();
        if orig.header.timestamps != back.header.timestamps {
            rep.mismatches += 1;
        }
        let mut by_index: HashMap<u16, &[u8]> = HashMap::new();
        for c in &back.chunks {
            by_index.insert(c.index, &c.nbt);
        }
        for c in &orig.chunks {
            match by_index.get(&c.index) {
                Some(nbt) if *nbt == c.nbt.as_slice() => {}
                _ => rep.mismatches += 1,
            }
        }
        if orig.chunks.len() != back.chunks.len() {
            rep.mismatches += 1;
        }
    }
    Ok(rep)
}

/// One section's decoded inputs, shared by every candidate in a CPU search.
#[derive(Clone)]
struct SectionPlan {
    indices: Section,
    palette_len: usize,
    classes: Vec<u8>,
    below: Option<Layer>,
}

/// A chunk decoded once so a CPU search can re-encode it under many models
/// without re-parsing the NBT for every candidate.
#[derive(Clone, Default)]
struct ChunkPlan {
    sections: Vec<SectionPlan>,
}

/// Decode one section exactly the way `plan_vpaq` would, but without coding it.
fn plan_section_inputs(section: &Tag, below: Option<&Layer>) -> Option<(SectionPlan, Layer)> {
    let bc = section.get("block_states")?;
    let Tag::Compound(items) = bc else {
        return None;
    };
    let palette_list = items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)?;
    if palette_list.len() < 2 || palette_list.len() > 256 {
        return None;
    }
    let data = items
        .iter()
        .find(|(k, t)| k == "data" && matches!(t, Tag::LongArray(_)))
        .map(|(_, t)| t)?;
    let Tag::LongArray(data) = data else {
        return None;
    };
    let palette_len = palette_list.len();
    let bits = packed_bits(palette_len);
    if data.len() != longs_for(bits) {
        return None;
    }
    let mut indices = [0u8; VOL];
    if !unpack_indices(data, bits, &mut indices) {
        return None;
    }
    if indices.iter().any(|&i| i as usize >= palette_len) {
        return None;
    }
    if pack_indices(&indices, bits) != *data {
        return None;
    }
    let classes = palette_classes(palette_list);
    let top = crate::vpaq::top_layer(&indices);
    Some((
        SectionPlan {
            indices,
            palette_len,
            classes,
            below: below.copied(),
        },
        top,
    ))
}

/// Parse one raw chunk into the per-section inputs a voxel model needs. A
/// chunk that cannot be parsed byte-exactly yields an empty plan, matching
/// the full-world collector, where it contributes no coded sections.
fn collect_chunk_plan(chunk: &region::RawChunk) -> ChunkPlan {
    let Some(doc) = nbt::parse(&chunk.nbt)
        .ok()
        .filter(|doc| nbt::write(doc) == chunk.nbt)
    else {
        return ChunkPlan::default();
    };
    let mut plan = ChunkPlan::default();
    if let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) {
        let mut below = BelowTracker::default();
        for section in sections {
            let y = section_y(section);
            let layer = below.layer(y);
            let (sec, top) = match plan_section_inputs(section, layer) {
                Some((sec, top)) => (Some(sec), Some(top)),
                None => (None, None),
            };
            if let Some(sec) = sec {
                plan.sections.push(sec);
            }
            below.advance(y, top);
        }
    }
    plan
}

/// Coded voxel-stream length for one chunk under one model. The skeleton is
/// not part of this stream, so this is directly comparable to the CUDA
/// search's per-(config, chunk) size.
fn encode_plan(plan: &ChunkPlan, params: VpaqParams) -> u64 {
    let mut model = crate::vpaq::VoxelModel::with_params(params);
    let mut enc = RangeEncoder::new();
    for section in &plan.sections {
        model.encode_section(
            &section.indices,
            section.palette_len,
            &section.classes,
            section.below.as_ref(),
            &mut enc,
        );
    }
    enc.finish().len() as u64
}

/// Run the same candidate set as the CUDA search on the CPU. This is the
/// measurement path for hosts without CUDA; it never writes an archive and
/// never changes the fixed default model.
pub fn cpu_search(input: &Path, opts: Options) -> io::Result<SearchReport> {
    let started = Instant::now();
    let paths = if input.is_file() {
        vec![input.to_path_buf()]
    } else {
        region_paths(&region_dir(input)?)?
    };
    if paths.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no .mca files found",
        ));
    }

    // The GPU sampler walks the flattened chunk list and picks evenly spaced
    // units. Reproduce that here so the two search modes report the same ids.
    let mut region_chunks = Vec::with_capacity(paths.len());
    let mut total = 0usize;
    for path in &paths {
        let n = region::chunk_count(path)?;
        region_chunks.push(n);
        total += n;
    }
    let max_units = opts.vpaq_search_chunks as usize;
    let units = if max_units == 0 {
        total
    } else {
        max_units.min(total)
    };
    let sample_ids: Vec<usize> = if units == 0 {
        Vec::new()
    } else {
        (0..units).map(|i| i * total / units).collect()
    };

    let seed = env_seed("VOXC_VPAQ_SEED", DEFAULT_VPAQ_SEED);
    let want = opts.vpaq_search.max(1) as usize;
    let configs = crate::vpaq::search_configs(want, seed);
    let baseline = opts.vpaq_params;
    let ncfg = configs.len();
    let n_all = ncfg + 1;

    let mut candidate_bytes = vec![0u64; ncfg];
    let mut candidate_wins = vec![0usize; ncfg];
    let mut chosen_params: Vec<VpaqParams> = Vec::new();
    let mut searched = 0usize;
    let mut base = 0usize;
    let mut sample_pos = 0usize;

    for (path, &region_n) in paths.iter().zip(&region_chunks) {
        if region_n == 0 {
            continue;
        }
        let raw = region::read_region(path)?;
        let mut local_samples = Vec::new();
        while sample_pos < sample_ids.len() && sample_ids[sample_pos] < base + region_n {
            local_samples.push(sample_ids[sample_pos] - base);
            sample_pos += 1;
        }
        if local_samples.is_empty() {
            base += region_n;
            continue;
        }
        let plans: Vec<ChunkPlan> =
            crate::parallel::map_indexed(local_samples.len(), opts.threads, |i| {
                collect_chunk_plan(&raw.chunks[local_samples[i]])
            });
        let jobs = plans.len() * n_all;
        let sizes = crate::parallel::map_indexed(jobs, opts.threads, |job| {
            let u = job / n_all;
            let c = job % n_all;
            let params = if c == ncfg { baseline } else { configs[c] };
            encode_plan(&plans[u], params)
        });
        searched += plans.len();
        for u in 0..plans.len() {
            let row = &sizes[u * n_all..(u + 1) * n_all];
            let mut best = 0usize;
            for c in 1..ncfg {
                if row[c] < row[best] {
                    best = c;
                }
            }
            for c in 0..ncfg {
                candidate_bytes[c] += row[c];
            }
            candidate_wins[best] += 1;
            // The pack path keeps the tuned stream unless the fixed baseline
            // is strictly smaller. Record that final choice, not just the
            // search winner.
            let chosen = if row[ncfg] < row[best] {
                baseline
            } else {
                configs[best]
            };
            chosen_params.push(chosen);
        }
        base += region_n;
    }

    let candidates: Vec<CandidateStat> = configs
        .iter()
        .enumerate()
        .map(|(id, &params)| CandidateStat {
            id,
            params,
            bytes: candidate_bytes[id],
            wins: candidate_wins[id],
            cpu_only: params.flags & CPU_ONLY_FLAGS != 0,
        })
        .collect();
    let winner_distribution = summarize_winners(&chosen_params, &candidates);

    Ok(SearchReport {
        units: total,
        searched,
        configs,
        candidates,
        winner_distribution,
        seed,
        search_ms: started.elapsed().as_secs_f64() * 1000.0,
        config_chunk_tests: (ncfg * searched) as u64,
        baseline,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_ctx_mask_default_and_override() {
        let mut opts = Options {
            voxel_codec: VoxelCodec::Hybrid,
            ..Options::default()
        };
        apply_hybrid_ctx_mask(&mut opts);
        assert_eq!(opts.vpaq_params.ctx_mask, crate::vpaq::HYBRID_CTX_MASK);

        let mut opts = Options {
            voxel_codec: VoxelCodec::Hybrid,
            vpaq_ctx_mask_explicit: true,
            vpaq_params: VpaqParams {
                ctx_mask: 0xffff,
                ..VpaqParams::default()
            },
            ..Options::default()
        };
        apply_hybrid_ctx_mask(&mut opts);
        assert_eq!(opts.vpaq_params.ctx_mask, 0xffff);

        let mut opts = Options {
            voxel_codec: VoxelCodec::Paq,
            ..Options::default()
        };
        apply_hybrid_ctx_mask(&mut opts);
        assert_eq!(opts.vpaq_params.ctx_mask, 0xffff);
    }

    #[test]
    fn declared_stream_sizes_are_bounded() {
        // A 65 KB archive cannot declare a 4 GiB stream.
        assert!(checked_raw_len(4 << 30, 65_000).is_err());
        // A realistic 80x palette ratio still passes.
        assert!(checked_raw_len(3_237_643, 44_099).is_ok());
    }

    #[test]
    fn region_and_chunk_counts_must_fit_the_metadata() {
        // Ten bytes cannot describe 200,000 regions.
        let buf = [0u8; 10];
        let mut r = Rd::new(&buf);
        let mut with_count = Vec::new();
        with_count.extend_from_slice(&200_000u32.to_le_bytes());
        with_count.extend_from_slice(&buf);
        let mut r2 = Rd::new(&with_count);
        assert!(read_regions(&mut r2).is_err());

        let mut chunks = Vec::new();
        chunks.extend_from_slice(&1_000_000u32.to_le_bytes());
        chunks.extend_from_slice(&buf);
        let mut r3 = Rd::new(&chunks);
        assert!(read_chunks(&mut r3).is_err());
        let _ = &mut r;
    }

    #[test]
    fn chunk_index_is_validated_against_the_anvil_table() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&2000u16.to_le_bytes()); // index
        bytes.push(2); // compression
        bytes.push(1); // flags
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&16u32.to_le_bytes());
        bytes.extend_from_slice(&1u16.to_le_bytes());
        let mut r = Rd::new(&bytes);
        assert!(read_archive_chunk(&mut r).is_err());
    }

    #[test]
    fn palette_ppmd_reduced_memory_matches_7zip() {
        // 7zz -m0=PPMd:o32 on the r.0.0 palette stream reports mem26.
        assert_eq!(palette_ppmd_mem(3_237_643), 1 << 26);
        assert_eq!(palette_ppmd_mem(1_000_000), 1 << 24);
    }

    #[test]
    fn palette_stream_coders_round_trip() {
        let mut data = Vec::new();
        for i in 0..600u32 {
            data.extend_from_slice(b"\x0a\x00\x0dblock_states\x08\x00\x07palette");
            data.extend_from_slice(&i.to_le_bytes());
            data.extend_from_slice(b"minecraft:stone\x00");
        }
        let mem = palette_ppmd_mem(data.len());
        let ppmd = encode_palette_ppmd(&data, PALETTE_PPMD_ORDER, mem).unwrap();
        assert_eq!(
            decode_palette_ppmd(&ppmd, PALETTE_PPMD_ORDER, mem, data.len()).unwrap(),
            data
        );
        let xz = encode_palette_xz(&data).unwrap();
        assert_eq!(decode_palette_xz(&xz, data.len()).unwrap(), data);
    }

    #[test]
    fn palette_block_coder_round_trips() {
        // A realistic repeated palette stream: the block-aware transform plus
        // PPMd must decode byte-exactly and beat generic PPMd.
        let mut data = Vec::new();
        for _ in 0..200u32 {
            let palette = Tag::List {
                elem_type: nbt::TAG_STRING,
                items: vec![
                    Tag::Str("minecraft:oak_stairs[facing=north,half=bottom]".into()),
                    Tag::Str("minecraft:stone".into()),
                    Tag::Str("somemod:custom_block".into()),
                ],
            };
            let fields = vec![
                ("palette".to_string(), palette),
                ("__data_vpaq".to_string(), Tag::Byte(0)),
            ];
            nbt::write_named(&mut data, "block_states", &Tag::Compound(fields));
        }
        let token = crate::palette::encode(&data).expect("transform");
        let mem = palette_ppmd_mem(data.len());
        let coded = encode_palette_ppmd(&token, PALETTE_PPMD_ORDER, mem).unwrap();
        let token_back = decode_palette_ppmd(&coded, PALETTE_PPMD_ORDER, mem, token.len()).unwrap();
        let raw_back = crate::palette::decode(&token_back).unwrap();
        assert_eq!(raw_back, data);

        let generic = encode_palette_ppmd(&data, PALETTE_PPMD_ORDER, mem).unwrap();
        assert!(
            coded.len() < generic.len(),
            "block transform should win here"
        );
    }

    #[test]
    fn skeleton_ntok_xz_round_trips() {
        // A synthetic skeleton with the repeating keys, strings and section
        // placeholders of real chunks. The token stream should win, but the
        // contract under test is exact round-trip and a raw-xz fallback.
        let mut raw = Vec::new();
        for i in 0..400i32 {
            let root = Tag::Compound(vec![
                ("DataVersion".into(), Tag::Int(5023)),
                ("xPos".into(), Tag::Int(i)),
                ("zPos".into(), Tag::Int(-i)),
                ("yPos".into(), Tag::Int(-4)),
                ("Status".into(), Tag::Str("minecraft:full".into())),
                ("LastUpdate".into(), Tag::Long(1_234_567_890 + i as i64)),
                (
                    "sections".into(),
                    Tag::List {
                        elem_type: nbt::TAG_COMPOUND,
                        items: (0..24)
                            .map(|y| {
                                Tag::Compound(vec![
                                    ("Y".into(), Tag::Byte(y as i8 - 4)),
                                    ("block_states".into(), Tag::Compound(vec![])),
                                    ("biomes".into(), Tag::Compound(vec![])),
                                ])
                            })
                            .collect(),
                    },
                ),
                (
                    "block_entities".into(),
                    Tag::List {
                        elem_type: nbt::TAG_COMPOUND,
                        items: vec![],
                    },
                ),
                (
                    "entities".into(),
                    Tag::List {
                        elem_type: nbt::TAG_COMPOUND,
                        items: vec![],
                    },
                ),
            ]);
            nbt::write_named(&mut raw, "", &root);
        }
        let (code, z, token_len) = encode_skeleton_stream(&raw, 4).unwrap();
        assert_eq!(decode_skeleton(code, raw.len(), &z).unwrap(), raw);
        assert_eq!(code, 3, "NBT token stream should win on this input");
        assert!(token_len > 0);

        // The xz-only fallback stays decodable.
        let xz = encode_skeleton_xz_mt(&raw, 1).unwrap();
        assert_eq!(decode_skeleton(2, raw.len(), &xz).unwrap(), raw);

        // Non-NBT data falls back to raw xz.
        let (code, z, token_len) = encode_skeleton_stream(b"not an nbt stream", 4).unwrap();
        assert_eq!(code, 2);
        assert_eq!(token_len, 0);
        assert_eq!(
            decode_skeleton(code, b"not an nbt stream".len(), &z).unwrap(),
            b"not an nbt stream"
        );
    }

    #[test]
    fn legacy_zlib_skeleton_still_decodes() {
        // Skeleton coder 0 (zlib) is decode-only. The encoder is gone, but the
        // decode fallback must keep working.
        let raw = b"legacy skeleton bytes that must round-trip exactly".repeat(20);
        let mut z = ZlibEncoder::new(Vec::new(), Compression::new(9));
        z.write_all(&raw).unwrap();
        let zlib = z.finish().unwrap();
        assert_eq!(decode_skeleton(0, raw.len(), &zlib).unwrap(), raw);

        assert!(decode_skeleton(1, raw.len(), &zlib).is_err());
        assert!(decode_skeleton(4, raw.len(), &zlib).is_err());
        assert!(decode_skeleton(0, raw.len() + 1, &zlib).is_err());
    }

    /// Build the v24 metadata blob the way `pack` does, for table round-trip
    /// tests with zero, one and several regions.
    fn meta_blob(n_regions: usize, n_chunks: usize) -> Vec<u8> {
        let mut raw = Vec::new();
        write_vpaq_params(&mut raw, &[VpaqParams::default()]).unwrap();
        put_u32(&mut raw, n_regions as u32).unwrap();
        for i in 0..n_regions {
            raw.extend_from_slice(&(i as i32).to_le_bytes());
            raw.extend_from_slice(&(-(i as i32)).to_le_bytes());
            for slot in 0..region::CHUNKS_PER_REGION {
                let ts = if slot % 257 == 0 {
                    i as u32 * 1000 + slot as u32
                } else {
                    0
                };
                raw.extend_from_slice(&ts.to_le_bytes());
            }
            put_u32(&mut raw, (i * n_chunks) as u32).unwrap();
            put_u32(&mut raw, n_chunks as u32).unwrap();
        }
        put_u32(&mut raw, n_chunks as u32).unwrap();
        for c in 0..n_chunks {
            raw.extend_from_slice(&(c as u16).to_le_bytes());
            raw.extend_from_slice(&[2, 0]);
            put_u32(&mut raw, 10 + c as u32).unwrap();
            put_u32(&mut raw, 20 + c as u32).unwrap();
            raw.extend_from_slice(&1u16.to_le_bytes());
            raw.push(0); // cnn_model
        }
        put_u32(&mut raw, 2).unwrap();
        put_u64(&mut raw, 5).unwrap();
        put_u64(&mut raw, 7).unwrap();
        put_u32(&mut raw, 1).unwrap();
        raw.extend_from_slice(&(15u16).to_le_bytes());
        raw.extend_from_slice(b"MOTION_BLOCKING");
        raw.push(0b101);
        raw
    }

    fn check_meta_blob(raw: &[u8], n_regions: usize, n_chunks: usize) {
        let mut r = Rd::new(raw);
        assert_eq!(read_vpaq_params(&mut r).unwrap(), vec![VpaqParams::default()]);
        let regions = read_regions(&mut r).unwrap();
        assert_eq!(regions.len(), n_regions);
        for (i, reg) in regions.iter().enumerate() {
            assert_eq!((reg.x, reg.z), (i as i32, -(i as i32)));
            for (slot, &ts) in reg.timestamps.iter().enumerate() {
                let want = if slot % 257 == 0 {
                    i as u32 * 1000 + slot as u32
                } else {
                    0
                };
                assert_eq!(ts, want);
            }
            assert_eq!(reg.first, i * n_chunks);
            assert_eq!(reg.n, n_chunks);
        }
        let chunks = read_chunks(&mut r).unwrap();
        assert_eq!(chunks.len(), n_chunks);
        for (c, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.index, c as u16);
            assert_eq!((chunk.compression, chunk.raw), (2, false));
            assert_eq!(chunk.nbt_len, 10 + c as u32);
            assert_eq!(chunk.skel_len, 20 + c as u32);
            assert_eq!(chunk.palette_entries, 1);
        }
        assert_eq!(r.u32().unwrap(), 2);
        assert_eq!(r.u64().unwrap(), 5);
        assert_eq!(r.u64().unwrap(), 7);
        let hm = parse_heightmap_table(&mut r).unwrap();
        assert_eq!(hm.masks.len(), 1);
        assert_eq!(hm.mask("MOTION_BLOCKING"), 0b101);
        assert_eq!(r.p, raw.len());
    }

    #[test]
    fn metadata_blob_round_trips_empty_single_and_multi_region_tables() {
        for (n_regions, n_chunks) in [(0, 0), (1, 1), (1, 4), (3, 2)] {
            let raw = meta_blob(n_regions, n_chunks);
            check_meta_blob(&raw, n_regions, n_chunks);

            let (coder, coded) = compress_small(&raw).unwrap();
            let decoded = decompress_small(coder, raw.len(), &coded).unwrap();
            assert_eq!(decoded, raw, "metadata coder {coder}");

            // Every coder stays decodable, even when it did not win.
            let mut z = ZlibEncoder::new(Vec::new(), Compression::new(9));
            z.write_all(&raw).unwrap();
            let z = z.finish().unwrap();
            assert_eq!(decompress_small(MANIFEST_ZLIB, raw.len(), &z).unwrap(), raw);
            let xz = encode_palette_xz(&raw).unwrap();
            assert_eq!(decompress_small(MANIFEST_XZ, raw.len(), &xz).unwrap(), raw);
        }
    }

    #[test]
    #[ignore]
    fn hybrid_cnn_paq_roundtrip() {
        let dir = std::env::var("VOXC_HYBRID_DIR").unwrap_or_else(|_| "/tmp/nw3r1".into());
        let path = {
            let p = Path::new(&dir);
            if p.is_file() { p.to_path_buf() } else {
                let mut v: Vec<_> = fs::read_dir(p).expect("hybrid dir")
                    .filter_map(|e| e.ok()).map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|x| x == "mca")).collect();
                v.sort(); v.into_iter().next().expect("no .mca")
            }
        };
        let raw = region::read_region(&path).expect("read region");
        let pack = crate::cnn::single_pack_owned();
        let cm = &pack.models[0];
        let (mut total, mut chunks) = (0usize, 0usize);
        for chunk in &raw.chunks {
            let plans = cnn_plans_for_chunk(chunk);
            if plans.is_empty() { continue; }
            let mut paq = crate::vpaq::VoxelModel::new();
            let mut enc = RangeEncoder::new();
            let mut below: Option<crate::vpaq::Layer> = None;
            for plan in &plans {
                let (freq, group) = crate::cnn::write_section_table(
                    &plan.indices, plan.palette_len, &plan.map, &mut enc,
                );
                let mut mix = crate::cnn::CnnMixer::new(
                    cm, plan.palette_len, &plan.map, freq, group,
                );
                paq.encode_section_fused(
                    &plan.indices, plan.palette_len, &[], below.as_ref(), &mut enc, &mut mix,
                );
                below = Some(crate::vpaq::top_layer(&plan.indices));
            }
            let bytes = enc.finish();
            total += bytes.len();
            chunks += 1;

            let mut dec = RangeDecoder::new(&bytes);
            let mut paq = crate::vpaq::VoxelModel::new();
            let mut below: Option<crate::vpaq::Layer> = None;
            for plan in &plans {
                let (freq, group) = crate::cnn::read_section_table(
                    &mut dec, plan.palette_len, &plan.map,
                ).expect("cnn table");
                let mut mix = crate::cnn::CnnMixer::new(
                    cm, plan.palette_len, &plan.map, freq, group,
                );
                let mut out = [0u8; VOL];
                paq.decode_section_fused(
                    plan.palette_len, &[], below.as_ref(), &mut dec, &mut out, &mut mix,
                );
                assert_eq!(out, plan.indices, "hybrid section mismatch");
                below = Some(crate::vpaq::top_layer(&out));
            }
        }
        eprintln!("hybrid_roundtrip chunks={chunks} bytes={total}");
    }

    /// Measure the hybrid voxel stream on held-out chunks of one region.
    /// Used by `scripts/cnn_size_sweep.sh` to compare CNN widths; it encodes
    /// and decodes the same chunks so the output also verifies exactness.
    ///
    ///   VOXC_VAL_DIR=r.0.-1.mca VOXC_VAL_SLOTS=1,2,3 \
    ///     cargo test --release cnn_size_val_stream -- --ignored --nocapture
    #[test]
    #[ignore]
    fn cnn_size_val_stream() {
        let path = std::env::var("VOXC_VAL_DIR").expect("VOXC_VAL_DIR");
        let slots: Option<Vec<u16>> = std::env::var("VOXC_VAL_SLOTS").ok().map(|s| {
            s.split(',')
                .filter(|x| !x.is_empty())
                .map(|x| x.parse().expect("slot id"))
                .collect()
        });
        let paq_only = std::env::var_os("VOXC_VAL_PAQ").is_some();
        let raw = region::read_region(Path::new(&path)).expect("read region");
        let pack = crate::cnn::single_pack_owned();
        let cm = &pack.models[0];
        let mut params = VpaqParams::default();
        params.ctx_mask = crate::vpaq::HYBRID_CTX_MASK;

        let (mut total, mut chunks, mut sections, mut enc_ns, mut dec_ns) =
            (0usize, 0usize, 0usize, 0u128, 0u128);
        for chunk in &raw.chunks {
            if slots.as_ref().is_some_and(|s| !s.contains(&chunk.index)) {
                continue;
            }
            let plans = cnn_plans_for_chunk(chunk);
            if plans.is_empty() {
                continue;
            }
            let t0 = Instant::now();
            let mut paq = crate::vpaq::VoxelModel::with_params(params);
            let mut enc = RangeEncoder::new();
            let mut below: Option<crate::vpaq::Layer> = None;
            for plan in &plans {
                if paq_only {
                    paq.encode_section_fused(
                        &plan.indices, plan.palette_len, &[], below.as_ref(), &mut enc,
                        &mut NoMix,
                    );
                } else {
                    let (freq, group) = crate::cnn::write_section_table(
                        &plan.indices, plan.palette_len, &plan.map, &mut enc,
                    );
                    let mut mix = crate::cnn::CnnMixer::new(
                        cm, plan.palette_len, &plan.map, freq, group,
                    );
                    paq.encode_section_fused(
                        &plan.indices, plan.palette_len, &[], below.as_ref(), &mut enc,
                        &mut mix,
                    );
                }
                below = Some(crate::vpaq::top_layer(&plan.indices));
            }
            let bytes = enc.finish();
            enc_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            let mut dec = RangeDecoder::new(&bytes);
            let mut paq = crate::vpaq::VoxelModel::with_params(params);
            let mut below: Option<crate::vpaq::Layer> = None;
            for plan in &plans {
                let mut out = [0u8; VOL];
                if paq_only {
                    paq.decode_section_fused(
                        plan.palette_len, &[], below.as_ref(), &mut dec, &mut out,
                        &mut NoMix,
                    );
                } else {
                    let (freq, group) = crate::cnn::read_section_table(
                        &mut dec, plan.palette_len, &plan.map,
                    ).expect("cnn table");
                    let mut mix = crate::cnn::CnnMixer::new(
                        cm, plan.palette_len, &plan.map, freq, group,
                    );
                    paq.decode_section_fused(
                        plan.palette_len, &[], below.as_ref(), &mut dec, &mut out, &mut mix,
                    );
                }
                assert_eq!(out, plan.indices, "val section mismatch");
                below = Some(crate::vpaq::top_layer(&out));
            }
            dec_ns += t1.elapsed().as_nanos();

            total += bytes.len();
            chunks += 1;
            sections += plans.len();
        }
        eprintln!(
            "cnn_size mode={} chunks={chunks} sections={sections} stream_bytes={total} \
             encode_ms={:.1} decode_ms={:.1}",
            if paq_only { "paq" } else { "hybrid" },
            enc_ns as f64 / 1e6,
            dec_ns as f64 / 1e6,
        );
    }

    /// A `Fuse` that leaves PAQ untouched, for the PAQ-only baseline.
    struct NoMix;

    impl crate::vpaq::Fuse for NoMix {
        fn p0(&mut self, _x: usize, _y: usize, _z: usize, _b: usize, _p: u32, paq_p0: i32) -> i32 {
            paq_p0
        }
        fn after(&mut self, _x: usize, _y: usize, _z: usize, _bit: u8) {}
    }

    #[test]
    #[ignore]
    fn hybrid_cnn_paq_oracle() {
        // Run with:
        //   VOXC_HYBRID_DIR=/tmp/nw3r1 cargo test --release hybrid_cnn_paq_oracle -- --ignored --nocapture
        let dir = std::env::var("VOXC_HYBRID_DIR").unwrap_or_else(|_| "/tmp/nw3r1".into());
        let max_chunks: usize = std::env::var("VOXC_HYBRID_CHUNKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64);
        let stride: usize = std::env::var("VOXC_HYBRID_STRIDE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(4)
            .max(1);
        let path = {
            let p = Path::new(&dir);
            if p.is_file() {
                p.to_path_buf()
            } else {
                let mut v: Vec<_> = fs::read_dir(p)
                    .expect("hybrid dir")
                    .filter_map(|e| e.ok())
                    .map(|e| e.path())
                    .filter(|p| p.extension().is_some_and(|x| x == "mca"))
                    .collect();
                v.sort();
                v.into_iter().next().expect("no .mca in hybrid dir")
            }
        };
        let raw = region::read_region(&path).expect("read region");
        let pack = crate::cnn::single_pack_owned();
        let cmodel = &pack.models[0];
        let mut pparams = crate::vpaq::VpaqParams::default();
        if std::env::var_os("VOXC_HYBRID_TEMPLATE").is_some() {
            pparams.flags |= crate::vpaq::FLAG_TEMPLATE;
            pparams.weight_init = 4096;
            pparams.table_shift = 2;
        }

        let mut samples: Vec<(f32, f32, u8, u8, bool)> = Vec::new();
        let mut used_chunks = 0usize;
        for chunk in &raw.chunks {
            if used_chunks >= max_chunks {
                break;
            }
            let plans = cnn_plans_for_chunk(chunk);
            if plans.is_empty() {
                continue;
            }
            let train = used_chunks < max_chunks / 2;
            let mut paq = crate::vpaq::VoxelModel::with_params(pparams);
            let mut enc = RangeEncoder::new();
            let mut below: Option<crate::vpaq::Layer> = None;
            for plan in &plans {
                let mut pt = Vec::new();
                paq.encode_section_trace(
                    &plan.indices,
                    plan.palette_len,
                    &[],
                    below.as_ref(),
                    &mut enc,
                    Some(&mut pt),
                    None,
                    true,
                );
                let ct = crate::cnn::trace_section(
                    cmodel,
                    &plan.indices,
                    plan.palette_len,
                    &plan.map,
                );
                let mut pp = vec![2048i32; VOL * 8];
                let mut cp = vec![2048i32; VOL * 8];
                for &(v, b, p) in &pt {
                    pp[v as usize * 8 + b as usize] = p;
                }
                for &(v, b, p) in &ct {
                    cp[v as usize * 8 + b as usize] = p;
                }
                for v in 0..VOL {
                    let sym = plan.indices[v];
                    for b in 0..8usize {
                        // Subsample to keep the oracle vector small; stride 1
                        // uses every bit.
                        if (v + b) % stride != 0 {
                            continue;
                        }
                        let bit = (sym >> (7 - b)) & 1;
                        let p = (pp[v * 8 + b] as f32 / 4096.0).clamp(1e-6, 1.0 - 1e-6);
                        let c = (cp[v * 8 + b] as f32 / 4096.0).clamp(1e-6, 1.0 - 1e-6);
                        samples.push((p, c, bit, b as u8, train));
                    }
                }
                below = Some(crate::vpaq::top_layer(&plan.indices));
            }
            used_chunks += 1;
        }

        let logit = |p: f64| (p / (1.0 - p)).ln();
        let sigmoid = |z: f64| 1.0 / (1.0 + (-z).exp());
        let mut w0 = [1.0f64; 8];
        let mut w1 = [0.0f64; 8];
        let mut bias = [0.0f64; 8];
        let lr = 0.01f64;
        for _ in 0..8 {
            for &(p, c, bit, bpos, train) in &samples {
                if !train {
                    continue;
                }
                let k = bpos as usize;
                let x0 = logit(p as f64);
                let x1 = logit(c as f64);
                let y = if bit == 0 { 1.0 } else { 0.0 };
                let d = sigmoid(w0[k] * x0 + w1[k] * x1 + bias[k]) - y;
                w0[k] -= lr * d * x0;
                w1[k] -= lr * d * x1;
                bias[k] -= lr * d;
            }
        }

        let (mut n, mut bp, mut bc, mut bf) = (0usize, 0f64, 0f64, 0f64);
        for &(p, c, bit, bpos, train) in &samples {
            if train {
                continue;
            }
            let k = bpos as usize;
            let x0 = logit(p as f64);
            let x1 = logit(c as f64);
            let pf = sigmoid(w0[k] * x0 + w1[k] * x1 + bias[k]);
            let cost = |q: f64| {
                let q = q.clamp(1e-12, 1.0 - 1e-12);
                if bit == 0 { -q.log2() } else { -(1.0 - q).log2() }
            };
            bp += cost(p as f64);
            bc += cost(c as f64);
            bf += cost(pf);
            n += 1;
        }
        eprintln!(
            "hybrid chunks={used_chunks} samples={} val_bits={n} w1_mean={:.3}",
            samples.len(),
            w1.iter().sum::<f64>() / 8.0
        );
        eprintln!(
            "bits/bit paq={:.6} cnn={:.6} fused={:.6} gain_vs_best={:.3}%",
            bp / n as f64,
            bc / n as f64,
            bf / n as f64,
            100.0 * (1.0 - bf / bp.min(bc)),
        );
        eprintln!("w0={w0:?}");
        eprintln!("w1={w1:?}");
        eprintln!("bias={bias:?}");
    }

    #[test]
    fn empty_metadata_blob_is_raw_and_truncated_coded_blobs_fail() {
        let (coder, coded) = compress_small(&[]).unwrap();
        assert_eq!(coder, MANIFEST_RAW);
        assert!(coded.is_empty());
        assert!(decompress_small(coder, 0, &coded).unwrap().is_empty());

        let raw = meta_blob(2, 3);
        let xz = encode_palette_xz(&raw).unwrap();
        assert!(decompress_small(MANIFEST_XZ, raw.len() + 1, &xz).is_err());
        assert!(decompress_small(MANIFEST_XZ, raw.len(), &xz[..xz.len() / 2]).is_err());
        assert!(decompress_small(MANIFEST_XZ, raw.len(), &xz[..xz.len() - 1]).is_err());
        assert!(decompress_small(3, raw.len(), &xz).is_err());
    }
}
