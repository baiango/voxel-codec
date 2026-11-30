//! Archive codec: a whole Anvil world -> one compact file, and back.
//!
//! The world is encoded as one archive. Region files are not independent
//! containers any more: the block-state palette, the Huffman tables (or the
//! PAQ model's starting state) and the NBT skeleton stream are shared, which is
//! what lets cross-region redundancy pay.
//!
//! Layout, per chunk:
//! * `sections[].block_states.data` is decoded to 4096 global block ids,
//!   decomposed into greedy 3-D boxes, and replaced with a sentinel. Air (id 0)
//!   is not stored; the decoder starts from an all-air section.
//! * Everything else in the chunk NBT -- biomes, light, heightmaps, entities,
//!   block entities, original palettes -- stays in a byte-exact NBT skeleton.
//!
//! Entropy layer:
//! * `huffman`: eight static canonical Huffman streams, one per box field,
//!   tables shared by the whole world.
//! * `paq`: a context-mixing bitwise coder (see `paq.rs`). `--paq-scope chunk`
//!   resets the model and flushes a separate stream per chunk; `--paq-scope
//!   region` does the same per region.
//!
//! A section's `data` is only replaced when the encoder has proved that the
//! canonical repack of the recovered indices equals the original long array;
//! otherwise it is left untouched. A chunk whose NBT does not round-trip is
//! stored raw. Decoding therefore reproduces every decompressed chunk exactly.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use xz2::read::XzDecoder;
use xz2::stream::{Check, Stream};
use xz2::write::XzEncoder;

use crate::greedy::{self, Box3, VOL};
use crate::huff::{self, BoxDecoder, BoxEncoder, Codebook, FIELDS, NSYM};
use crate::nbt::{self, Tag};
use crate::paq::{PaqModel, PaqParams, RangeDecoder, RangeEncoder};
use crate::region::{self, Header, OutChunk};
use crate::vpaq::VpaqParams;

const MAGIC: &[u8; 4] = b"VOXC";
const VERSION: u8 = 9;
const SENTINEL: &str = "__data_boxes";
const RLE1: &str = "__data_rle1";
const RLE2: &str = "__data_rle2";
const RLE2Y: &str = "__data_rle2y";
const RLE2Z: &str = "__data_rle2z";
const IDX: &str = "__data_idx";
const IDXY: &str = "__data_idxy";
const IDXZ: &str = "__data_idxz";
const IDXD: &str = "__data_idxd";
const IDXDZ: &str = "__data_idxdz";
const VPAQ: &str = "__data_vpaq";

/// The model configuration implemented by the CUDA encoder: the PAQ core
/// without APM, 15-bit tables. Rust uses the same `PaqParams` to decode.
pub const GPU_PARAMS: PaqParams = PaqParams {
    table_bits: 15,
    orders: 5,
    cross: 4,
    block_ctx: true,
    lr_shift: 13,
    rate_shift: 2,
    weight_init: 8192,
    apm: false,
    apm_blend: 0,
    apm_rate_shift: 6,
    match_model: false,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntropyCoder {
    Huffman,
    Paq,
    Vpaq,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transform {
    None,
    Boxes,
    Rle1,
    Rle2,
    Rle2Y,
    Rle2Z,
    Idx,
    IdxY,
    IdxZ,
    IdxD,
    IdxDZ,
    Vpaq,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkeletonCoder {
    Zlib,
    Paq,
    Xz,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub coder: EntropyCoder,
    pub paq_scope: PaqScope,
    /// How the non-voxel NBT skeleton is compressed. PAQ usually wins here and
    /// is slow; zlib is the fast choice.
    pub skeleton: SkeletonCoder,
    /// Section transform. `None` keeps the complete NBT; the transform variants
    /// are opt-in because xz over complete NBT was smaller on the real world.
    pub transform: Transform,
    /// Encode the per-chunk PAQ streams with the CUDA library named by
    /// `VOXC_PAQ_LIB`. Requires the `cuda` feature, boxes, and chunk scope.
    pub gpu: bool,
    /// Voxel-PAQ model parameters. Ignored unless `coder == Vpaq`.
    pub vpaq_params: VpaqParams,
    /// With `gpu`, test this many voxel-PAQ configurations on each searched
    /// chunk and encode each chunk with its winner. Zero uses `vpaq_params`.
    pub vpaq_search: u32,
    /// Number of chunks used for the configuration search; zero means every
    /// chunk in the world.
    pub vpaq_search_chunks: u32,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            coder: EntropyCoder::Vpaq,
            paq_scope: PaqScope::Chunk,
            skeleton: SkeletonCoder::Xz,
            transform: Transform::Vpaq,
            gpu: false,
            vpaq_params: VpaqParams::default(),
            vpaq_search: 16,
            vpaq_search_chunks: 0,
        }
    }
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
    pub boxes: usize,
    pub box_stream_bytes: usize,
    pub table_bytes: usize,
    pub archive_bytes: usize,
    pub vpaq_variants: usize,
    pub vpaq_params: Option<VpaqParams>,
    pub encode_ms: f64,
    pub decode_ms: f64,
}

impl Stats {
    pub fn add(&mut self, o: &Stats) {
        self.region_files += o.region_files;
        self.regions += o.regions;
        self.chunks += o.chunks;
        self.nbt_bytes += o.nbt_bytes;
        self.on_disk_payload += o.on_disk_payload;
        self.skeleton_bytes += o.skeleton_bytes;
        self.skeleton_zlib_bytes += o.skeleton_zlib_bytes;
        self.boxes += o.boxes;
        self.box_stream_bytes += o.box_stream_bytes;
        self.table_bytes += o.table_bytes;
        self.archive_bytes += o.archive_bytes;
        if o.vpaq_params.is_some() {
            self.vpaq_params = o.vpaq_params;
            self.vpaq_variants = o.vpaq_variants;
        }
        self.encode_ms += o.encode_ms;
        self.decode_ms += o.decode_ms;
    }
}

struct Interner {
    map: HashMap<String, u16>,
    names: Vec<String>,
}

impl Interner {
    fn new() -> Self {
        let mut it = Interner {
            map: HashMap::new(),
            names: Vec::new(),
        };
        it.id("minecraft:air");
        it
    }
    fn id(&mut self, name: &str) -> u16 {
        if let Some(&id) = self.map.get(name) {
            return id;
        }
        let id = self.names.len() as u16;
        self.map.insert(name.to_string(), id);
        self.names.push(name.to_string());
        id
    }
}

#[derive(Clone)]
struct ChunkRec {
    index: u16,
    compression: u8,
    raw: bool,
    nbt_len: u32,
    skel_len: u32,
}

struct RegionRec {
    x: i32,
    z: i32,
    timestamps: [u32; region::CHUNKS_PER_REGION],
    first_chunk: u32,
    n_chunks: u32,
    first_section: usize,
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

fn unpack_indices(data: &[i64], bits: u32, out: &mut [u16; VOL]) -> bool {
    let per_long = 64 / bits as usize;
    let mask = (1u64 << bits) - 1;
    for (i, slot) in out.iter_mut().enumerate() {
        let li = i / per_long;
        if li >= data.len() {
            return false;
        }
        let off = ((i % per_long) * bits as usize) as u32;
        let v = (data[li] as u64) >> off;
        *slot = (v & mask) as u16;
    }
    true
}

fn pack_indices(indices: &[u16; VOL], bits: u32) -> Vec<i64> {
    let per_long = 64 / bits as usize;
    let mut words = vec![0u64; longs_for(bits)];
    for (i, &idx) in indices.iter().enumerate() {
        let li = i / per_long;
        let off = ((i % per_long) * bits as usize) as u32;
        words[li] |= (idx as u64) << off;
    }
    words.into_iter().map(|w| w as i64).collect()
}

fn palette_ids(palette: &[Tag], interner: &mut Interner) -> Option<Vec<u16>> {
    let mut ids = Vec::with_capacity(palette.len());
    for entry in palette {
        ids.push(interner.id(&nbt::block_state_key(entry)?));
    }
    Some(ids)
}

struct SectionPlan {
    data_idx: usize,
    boxes: Vec<Box3>,
}

fn plan_section(section: &mut Tag, interner: &mut Interner) -> Option<SectionPlan> {
    let bc = section.get_mut("block_states")?;
    let Tag::Compound(items) = bc else {
        return None;
    };

    let palette_len = match items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
    {
        Some(p) if p.len() >= 2 => p.len(),
        _ => return None,
    };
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

    let palette: Vec<u16> = items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
        .and_then(|p| palette_ids(p, interner))?;

    let mut indices = [0u16; VOL];
    if !unpack_indices(data, bits, &mut indices) {
        return None;
    }
    if indices.iter().any(|&i| i as usize >= palette_len) {
        return None;
    }
    if pack_indices(&indices, bits) != *data {
        return None;
    }
    // The decoder maps each global id back to the *first* palette slot with
    // that id. If a malformed palette has duplicates and the data uses a later
    // slot, restoring would not reproduce the original array: leave it raw.
    let mut first_local = vec![u16::MAX; interner.names.len()];
    for (local, &gid) in palette.iter().enumerate() {
        if first_local[gid as usize] == u16::MAX {
            first_local[gid as usize] = local as u16;
        }
    }
    if indices
        .iter()
        .any(|&i| first_local[palette[i as usize] as usize] != i)
    {
        return None;
    }

    let mut blocks = [0u16; VOL];
    for (b, &i) in blocks.iter_mut().zip(indices.iter()) {
        *b = palette[i as usize];
    }

    let boxes = greedy::encode(&blocks);
    let mut back = [0u16; VOL];
    greedy::decode(&boxes, &mut back);
    if back != blocks {
        return None;
    }
    Some(SectionPlan { data_idx, boxes })
}

fn morton_coord(m: usize) -> (usize, usize, usize) {
    let mut c = [0usize; 3];
    for b in 0..12 {
        let bit = (m >> b) & 1;
        c[b % 3] |= bit << (b / 3);
    }
    (c[0], c[1], c[2])
}

fn ordered_indices(indices: &[u16; VOL], order: u8) -> [u16; VOL] {
    let mut out = [0u16; VOL];
    match order {
        1 => {
            let mut k = 0;
            for z in 0..greedy::SEC {
                for x in 0..greedy::SEC {
                    for y in 0..greedy::SEC {
                        out[k] = indices[greedy::idx(x, y, z)];
                        k += 1;
                    }
                }
            }
        }
        2 => {
            for (m, slot) in out.iter_mut().enumerate() {
                let (x, y, z) = morton_coord(m);
                *slot = indices[greedy::idx(x, y, z)];
            }
        }
        _ => out.copy_from_slice(indices),
    }
    out
}

fn unordered_indices(ordered: &[u16; VOL], order: u8, out: &mut [u16; VOL]) {
    match order {
        1 => {
            let mut k = 0;
            for z in 0..greedy::SEC {
                for x in 0..greedy::SEC {
                    for y in 0..greedy::SEC {
                        out[greedy::idx(x, y, z)] = ordered[k];
                        k += 1;
                    }
                }
            }
        }
        2 => {
            for (m, &v) in ordered.iter().enumerate() {
                let (x, y, z) = morton_coord(m);
                out[greedy::idx(x, y, z)] = v;
            }
        }
        _ => out.copy_from_slice(ordered),
    }
}

fn rle_encode(indices: &[u16; VOL], mode: u8, order: u8) -> Option<Vec<u8>> {
    let ordered = ordered_indices(indices, order);
    let (max_run, max_idx) = if mode == 1 {
        (16usize, 15u16)
    } else {
        (256usize, 255u16)
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < VOL {
        let v = ordered[i];
        if v > max_idx {
            return None;
        }
        let mut n = 1;
        while i + n < VOL && ordered[i + n] == v && n < max_run {
            n += 1;
        }
        if mode == 1 {
            out.push((((n - 1) as u8) << 4) | v as u8);
        } else {
            out.push((n - 1) as u8);
            out.push(v as u8);
        }
        i += n;
    }
    Some(out)
}

/// Replace a section's packed indices with a 1-byte or 2-byte run stream.
fn plan_rle(section: &mut Tag, mode: u8, order: u8, key: &str) -> bool {
    let Some(bc) = section.get_mut("block_states") else {
        return false;
    };
    let Tag::Compound(items) = bc else {
        return false;
    };
    let limit = if mode == 1 { 16 } else { 256 };
    let palette_len = match items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
    {
        Some(p) if p.len() >= 2 && p.len() <= limit => p.len(),
        _ => return false,
    };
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
    let mut indices = [0u16; VOL];
    if !unpack_indices(data, bits, &mut indices) {
        return false;
    }
    if indices.iter().any(|&i| i as usize >= palette_len) {
        return false;
    }
    if pack_indices(&indices, bits) != *data {
        return false;
    }
    let Some(bytes) = rle_encode(&indices, mode, order) else {
        return false;
    };
    items[data_idx] = (
        key.to_string(),
        Tag::ByteArray(bytes.into_iter().map(|b| b as i8).collect()),
    );
    true
}

/// Replace `data` with one byte per voxel (local palette index), optionally
/// reordered by a spatial scan.
fn plan_idx(section: &mut Tag, order: u8, key: &str) -> bool {
    let Some(bc) = section.get_mut("block_states") else {
        return false;
    };
    let Tag::Compound(items) = bc else {
        return false;
    };
    let palette_len = match items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
    {
        Some(p) if p.len() >= 2 && p.len() <= 256 => p.len(),
        _ => return false,
    };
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
    let mut indices = [0u16; VOL];
    if !unpack_indices(data, bits, &mut indices) {
        return false;
    }
    if indices.iter().any(|&i| i as usize >= palette_len) {
        return false;
    }
    if pack_indices(&indices, bits) != *data {
        return false;
    }
    let ordered = ordered_indices(&indices, order);
    items[data_idx] = (
        key.to_string(),
        Tag::ByteArray(ordered.iter().map(|&v| v as i8).collect()),
    );
    true
}

/// Like `plan_idx`, but stores the difference from the previous voxel in the
/// scan order. Runs become zeros.
fn plan_idx_delta(section: &mut Tag, order: u8, key: &str) -> bool {
    let Some(bc) = section.get_mut("block_states") else {
        return false;
    };
    let Tag::Compound(items) = bc else {
        return false;
    };
    let palette_len = match items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
    {
        Some(p) if p.len() >= 2 && p.len() <= 256 => p.len(),
        _ => return false,
    };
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
    let mut indices = [0u16; VOL];
    if !unpack_indices(data, bits, &mut indices) {
        return false;
    }
    if indices.iter().any(|&i| i as usize >= palette_len) {
        return false;
    }
    if pack_indices(&indices, bits) != *data {
        return false;
    }
    let ordered = ordered_indices(&indices, order);
    let mut prev = 0u8;
    let mut bytes = Vec::with_capacity(VOL);
    for &v in &ordered {
        let v = v as u8;
        bytes.push(v.wrapping_sub(prev));
        prev = v;
    }
    items[data_idx] = (
        key.to_string(),
        Tag::ByteArray(bytes.into_iter().map(|b| b as i8).collect()),
    );
    true
}

/// Encode a section's indices with the voxel-aware PAQ model and replace its
/// packed data with a marker. Used by `--coder vpaq`.
fn plan_vpaq(
    section: &mut Tag,
    model: &mut crate::vpaq::VoxelModel,
    enc: &mut RangeEncoder,
) -> bool {
    let Some(bc) = section.get_mut("block_states") else {
        return false;
    };
    let Tag::Compound(items) = bc else {
        return false;
    };
    let palette_len = match items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
    {
        Some(p) if p.len() >= 2 && p.len() <= 256 => p.len(),
        _ => return false,
    };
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
    let mut indices = [0u16; VOL];
    if !unpack_indices(data, bits, &mut indices) {
        return false;
    }
    if indices.iter().any(|&i| i as usize >= palette_len) {
        return false;
    }
    if pack_indices(&indices, bits) != *data {
        return false;
    }
    model.encode_section(&indices, palette_len, enc);
    items[data_idx] = (VPAQ.to_string(), Tag::Byte(0));
    true
}

/// Validate a section and append its indices for the GPU voxel-PAQ path.
fn collect_vpaq(section: &mut Tag, indices_out: &mut Vec<u8>, palettes: &mut Vec<u16>) -> bool {
    let Some(bc) = section.get_mut("block_states") else {
        return false;
    };
    let Tag::Compound(items) = bc else {
        return false;
    };
    let palette_len = match items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
    {
        Some(p) if p.len() >= 2 && p.len() <= 256 => p.len(),
        _ => return false,
    };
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
    let mut indices = [0u16; VOL];
    if !unpack_indices(data, bits, &mut indices) {
        return false;
    }
    if indices.iter().any(|&i| i as usize >= palette_len) {
        return false;
    }
    if pack_indices(&indices, bits) != *data {
        return false;
    }
    indices_out.extend(indices.iter().map(|&v| v as u8));
    palettes.push(palette_len as u16);
    items[data_idx] = (VPAQ.to_string(), Tag::Byte(0));
    true
}

fn restore_section(
    section: &mut Tag,
    palette: &HashMap<String, u16>,
    global_names: &[String],
    decoder: &mut BoxSource<'_>,
) -> Result<usize, String> {
    let Some(bc) = section.get_mut("block_states") else {
        return Ok(0);
    };
    let Tag::Compound(items) = bc else {
        return Ok(0);
    };
    if let Some(pos) = items
        .iter()
        .position(|(k, t)| k == VPAQ && matches!(t, Tag::Byte(_)))
    {
        let palette_list = items
            .iter()
            .find(|(k, _)| k == "palette")
            .map(|(_, v)| v)
            .and_then(Tag::as_list)
            .ok_or("missing palette")?;
        if palette_list.len() < 2 || palette_list.len() > 256 {
            return Err("voxel-PAQ data with an out-of-range palette".into());
        }
        let indices = decoder.decode_voxel(palette_list.len())?;
        let bits = packed_bits(palette_list.len());
        items[pos] = (
            "data".to_string(),
            Tag::LongArray(pack_indices(&indices, bits)),
        );
        return Ok(0);
    }
    for (key, order) in [(IDXD, 0u8), (IDXDZ, 2)] {
        let Some(pos) = items
            .iter()
            .position(|(k, t)| k == key && matches!(t, Tag::ByteArray(_)))
        else {
            continue;
        };
        let palette_list = items
            .iter()
            .find(|(k, _)| k == "palette")
            .map(|(_, v)| v)
            .and_then(Tag::as_list)
            .ok_or("missing palette")?;
        if palette_list.len() < 2 || palette_list.len() > 256 {
            return Err("delta index stream with an out-of-range palette".into());
        }
        let bytes = match &items[pos].1 {
            Tag::ByteArray(v) => v,
            _ => unreachable!(),
        };
        if bytes.len() != VOL {
            return Err("bad delta index stream length".into());
        }
        let mut ordered = [0u16; VOL];
        let mut prev = 0u8;
        for (i, &b) in bytes.iter().enumerate() {
            let v = prev.wrapping_add(b as u8);
            prev = v;
            if v as usize >= palette_list.len() {
                return Err("delta index out of palette range".into());
            }
            ordered[i] = v as u16;
        }
        let mut indices = [0u16; VOL];
        unordered_indices(&ordered, order, &mut indices);
        let bits = packed_bits(palette_list.len());
        items[pos] = (
            "data".to_string(),
            Tag::LongArray(pack_indices(&indices, bits)),
        );
        return Ok(0);
    }
    for (key, order) in [(IDX, 0u8), (IDXY, 1), (IDXZ, 2)] {
        let Some(pos) = items
            .iter()
            .position(|(k, t)| k == key && matches!(t, Tag::ByteArray(_)))
        else {
            continue;
        };
        let palette_list = items
            .iter()
            .find(|(k, _)| k == "palette")
            .map(|(_, v)| v)
            .and_then(Tag::as_list)
            .ok_or("missing palette")?;
        if palette_list.len() < 2 || palette_list.len() > 256 {
            return Err("index stream with an out-of-range palette".into());
        }
        let bytes = match &items[pos].1 {
            Tag::ByteArray(v) => v,
            _ => unreachable!(),
        };
        if bytes.len() != VOL {
            return Err("bad index stream length".into());
        }
        let mut ordered = [0u16; VOL];
        for (i, &b) in bytes.iter().enumerate() {
            let v = b as u8 as u16;
            if v as usize >= palette_list.len() {
                return Err("index out of palette range".into());
            }
            ordered[i] = v;
        }
        let mut indices = [0u16; VOL];
        unordered_indices(&ordered, order, &mut indices);
        let bits = packed_bits(palette_list.len());
        items[pos] = (
            "data".to_string(),
            Tag::LongArray(pack_indices(&indices, bits)),
        );
        return Ok(0);
    }
    for (key, mode, order) in [(RLE1, 1u8, 0u8), (RLE2, 2, 0), (RLE2Y, 2, 1), (RLE2Z, 2, 2)] {
        let Some(pos) = items
            .iter()
            .position(|(k, t)| k == key && matches!(t, Tag::ByteArray(_)))
        else {
            continue;
        };
        let palette_list = items
            .iter()
            .find(|(k, _)| k == "palette")
            .map(|(_, v)| v)
            .and_then(Tag::as_list)
            .ok_or("missing palette")?;
        let limit = if mode == 1 { 16 } else { 256 };
        if palette_list.len() < 2 || palette_list.len() > limit {
            return Err("RLE run data with an out-of-range palette".into());
        }
        let bytes = match &items[pos].1 {
            Tag::ByteArray(v) => v,
            _ => unreachable!(),
        };
        let mut ordered = [0u16; VOL];
        let mut at = 0usize;
        if mode == 1 {
            for &b in bytes {
                let b = b as u8;
                let n = ((b >> 4) + 1) as usize;
                let v = (b & 0xF) as u16;
                if v as usize >= palette_list.len() || at + n > VOL {
                    return Err("bad 1-byte RLE run".into());
                }
                for _ in 0..n {
                    ordered[at] = v;
                    at += 1;
                }
            }
        } else {
            if bytes.len() % 2 != 0 {
                return Err("odd 2-byte RLE stream".into());
            }
            for pair in bytes.chunks_exact(2) {
                let n = (pair[0] as u8 as usize) + 1;
                let v = pair[1] as u8 as u16;
                if v as usize >= palette_list.len() || at + n > VOL {
                    return Err("bad 2-byte RLE run".into());
                }
                for _ in 0..n {
                    ordered[at] = v;
                    at += 1;
                }
            }
        }
        if at != VOL {
            return Err("RLE stream does not cover the section".into());
        }
        let bits = packed_bits(palette_list.len());
        let mut indices = [0u16; VOL];
        unordered_indices(&ordered, order, &mut indices);
        items[pos] = (
            "data".to_string(),
            Tag::LongArray(pack_indices(&indices, bits)),
        );
        return Ok(0);
    }
    let sentinel_idx = items
        .iter()
        .position(|(k, t)| k == SENTINEL && matches!(t, Tag::Int(_)));
    let Some(sentinel_idx) = sentinel_idx else {
        return Ok(0);
    };
    let count = match items[sentinel_idx].1 {
        Tag::Int(n) if n >= 0 => n as usize,
        _ => return Err("bad box count".into()),
    };

    let palette_list = items
        .iter()
        .find(|(k, _)| k == "palette")
        .map(|(_, v)| v)
        .and_then(Tag::as_list)
        .ok_or("missing palette")?;
    if palette_list.len() < 2 {
        return Err("box data on a single-entry palette".into());
    }
    let bits = packed_bits(palette_list.len());
    let n_global = global_names.len();
    let mut local_of = vec![u16::MAX; n_global];
    for (local, entry) in palette_list.iter().enumerate() {
        let key = nbt::block_state_key(entry).ok_or("bad palette entry")?;
        let gid = *palette
            .get(&key)
            .ok_or("palette entry not in archive palette")?;
        if local_of[gid as usize] == u16::MAX {
            local_of[gid as usize] = local as u16;
        }
    }

    let mut blocks = [0u16; VOL];
    let mut prev = Box3::default();
    for _ in 0..count {
        let b = decoder.next_box(&prev)?;
        prev = b;
        if b.x1 >= greedy::SEC as u16
            || b.y1 >= greedy::SEC as u16
            || b.z1 >= greedy::SEC as u16
            || b.x0 > b.x1
            || b.y0 > b.y1
            || b.z0 > b.z1
        {
            return Err("box out of range".into());
        }
        for z in b.z0..=b.z1 {
            for y in b.y0..=b.y1 {
                let base = b.x0 as usize + greedy::SEC * (z as usize + greedy::SEC * y as usize);
                for x in 0..=(b.x1 - b.x0) as usize {
                    blocks[base + x] = b.block;
                }
            }
        }
    }

    let mut indices = [0u16; VOL];
    for (i, &g) in blocks.iter().enumerate() {
        let local = *local_of.get(g as usize).unwrap_or(&u16::MAX);
        indices[i] = if local != u16::MAX {
            local
        } else {
            return Err(format!("global block {g} missing from section palette"));
        };
    }

    items[sentinel_idx] = (
        "data".to_string(),
        Tag::LongArray(pack_indices(&indices, bits)),
    );
    Ok(count)
}

// --------------------------------------------------------------- box source

enum BoxSource<'a> {
    Huffman {
        decoder: BoxDecoder<'a>,
        codebook: &'a Codebook,
    },
    Paq {
        model: PaqModel,
        decoder: RangeDecoder<'a>,
    },
    Voxel {
        model: crate::vpaq::VoxelModel,
        decoder: RangeDecoder<'a>,
    },
    VoxelPre {
        data: &'a [u8],
        pos: usize,
    },
}

impl BoxSource<'_> {
    fn next_box(&mut self, prev: &Box3) -> Result<Box3, String> {
        match self {
            BoxSource::Huffman { decoder, codebook } => Ok(decoder.next(prev, codebook)),
            BoxSource::Paq { model, decoder } => {
                let syms = model.decode_box(decoder);
                Ok(huff::box_from_symbols(&syms, prev))
            }
            BoxSource::Voxel { .. } | BoxSource::VoxelPre { .. } => {
                Err("box decode on a voxel-PAQ stream".into())
            }
        }
    }

    fn decode_voxel(&mut self, palette_len: usize) -> Result<[u16; VOL], String> {
        match self {
            BoxSource::Voxel { model, decoder } => {
                let mut out = [0u16; VOL];
                model.decode_section(palette_len, decoder, &mut out);
                Ok(out)
            }
            BoxSource::VoxelPre { data, pos } => {
                let end = pos.checked_add(VOL).ok_or("voxel buffer overflow")?;
                if end > data.len() {
                    return Err("voxel buffer is shorter than the section count".into());
                }
                let mut out = [0u16; VOL];
                for (o, &b) in out.iter_mut().zip(&data[*pos..end]) {
                    *o = b as u16;
                }
                *pos = end;
                Ok(out)
            }
            _ => Err("voxel decode on a box stream".into()),
        }
    }
}

struct BoxSymbolReader<R: BufRead> {
    inner: R,
    buf: [u8; huff::FIELDS],
}

impl<R: BufRead> BoxSymbolReader<R> {
    fn new(inner: R) -> Self {
        BoxSymbolReader {
            inner,
            buf: [0; huff::FIELDS],
        }
    }
    fn next(&mut self) -> io::Result<[u8; huff::FIELDS]> {
        self.inner.read_exact(&mut self.buf)?;
        Ok(self.buf)
    }
}

// -------------------------------------------------------------------- pack

fn temp_path(kind: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let n = N.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("voxel-codec-{}-{n}.{kind}", std::process::id()))
}

/// Compress a region directory (or one `.mca`) into one archive.
pub fn pack(input: &Path, archive: &Path, mut opts: Options) -> io::Result<Stats> {
    if opts.coder == EntropyCoder::Vpaq {
        opts.transform = Transform::Vpaq;
    }
    let t0 = Instant::now();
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

    let mut interner = Interner::new();
    let mut regions: Vec<RegionRec> = Vec::new();
    let mut chunks: Vec<ChunkRec> = Vec::new();
    let mut skeleton_blob: Vec<u8> = Vec::new();
    let mut counts = [[0u32; NSYM]; FIELDS];
    let mut section_counts: Vec<u32> = Vec::new();
    let mut chunk_boxes: Vec<u32> = Vec::new();
    let mut vpaq_streams: Vec<Vec<u8>> = Vec::new();
    let mut vpaq_indices: Vec<u8> = Vec::new();
    let mut vpaq_palettes: Vec<u16> = Vec::new();
    let mut vpaq_chunk_sections: Vec<u32> = vec![0];
    let mut stats = Stats::default();

    let temp = temp_path("boxes");
    let mut box_out = BufWriter::new(File::create(&temp)?);

    for path in &paths {
        let Some((x, z)) = region::region_coords(path) else {
            continue;
        };
        let raw = region::read_region(path)?;
        stats.region_files += raw.file_bytes;
        stats.regions += 1;
        let first_chunk = chunks.len() as u32;
        let first_section = section_counts.len();
        let mut n_chunks = 0u32;

        for chunk in raw.chunks {
            let mut boxes_this_chunk = 0u32;
            let use_gpu_vpaq =
                opts.coder == EntropyCoder::Vpaq && opts.gpu && opts.paq_scope == PaqScope::Chunk;
            let mut vpaq_model = if opts.coder == EntropyCoder::Vpaq && !use_gpu_vpaq {
                Some(crate::vpaq::VoxelModel::with_params(opts.vpaq_params))
            } else {
                None
            };
            let mut vpaq_enc = if opts.coder == EntropyCoder::Vpaq && !use_gpu_vpaq {
                Some(RangeEncoder::new())
            } else {
                None
            };
            stats.chunks += 1;
            stats.nbt_bytes += chunk.nbt.len();
            stats.on_disk_payload += chunk.on_disk;

            let mut rec = ChunkRec {
                index: chunk.index,
                compression: chunk.compression,
                raw: true,
                nbt_len: chunk.nbt.len() as u32,
                skel_len: 0,
            };

            let parsed = if opts.transform != Transform::None {
                nbt::parse(&chunk.nbt).ok().filter(|doc| {
                    // Prove the tree is byte-exact before trusting it.
                    nbt::write(doc) == chunk.nbt
                })
            } else {
                None
            };

            if let Some(mut doc) = parsed {
                if opts.transform == Transform::Boxes {
                    let mut plans: Vec<Option<SectionPlan>> = Vec::new();
                    if let Some(sections) = doc.root.get_mut("sections").and_then(Tag::as_list_mut)
                    {
                        for section in sections {
                            plans.push(plan_section(section, &mut interner));
                        }
                    }
                    if let Some(sections) = doc.root.get_mut("sections").and_then(Tag::as_list_mut)
                    {
                        for (section, plan) in sections.iter_mut().zip(plans.iter()) {
                            if let Some(plan) = plan {
                                let mut prev = Box3::default();
                                for b in &plan.boxes {
                                    let syms = huff::symbols(b, &prev);
                                    for k in 0..FIELDS {
                                        counts[k][syms[k] as usize] += 1;
                                    }
                                    box_out.write_all(&syms)?;
                                    prev = *b;
                                }
                                section_counts.push(plan.boxes.len() as u32);
                                boxes_this_chunk += plan.boxes.len() as u32;
                                if let Tag::Compound(items) =
                                    section.get_mut("block_states").unwrap()
                                {
                                    items[plan.data_idx] =
                                        (SENTINEL.to_string(), Tag::Int(plan.boxes.len() as i32));
                                }
                            }
                        }
                    }
                } else {
                    if matches!(opts.transform, Transform::IdxD | Transform::IdxDZ) {
                        let (order, key) = match opts.transform {
                            Transform::IdxD => (0, IDXD),
                            Transform::IdxDZ => (2, IDXDZ),
                            _ => (0, IDXD),
                        };
                        if let Some(sections) =
                            doc.root.get_mut("sections").and_then(Tag::as_list_mut)
                        {
                            for section in sections {
                                plan_idx_delta(section, order, key);
                            }
                        }
                    } else if matches!(
                        opts.transform,
                        Transform::Idx | Transform::IdxY | Transform::IdxZ
                    ) {
                        let (order, key) = match opts.transform {
                            Transform::Idx => (0, IDX),
                            Transform::IdxY => (1, IDXY),
                            Transform::IdxZ => (2, IDXZ),
                            _ => (0, IDX),
                        };
                        if let Some(sections) =
                            doc.root.get_mut("sections").and_then(Tag::as_list_mut)
                        {
                            for section in sections {
                                plan_idx(section, order, key);
                            }
                        }
                    } else if opts.transform == Transform::Vpaq {
                        if let Some(sections) =
                            doc.root.get_mut("sections").and_then(Tag::as_list_mut)
                        {
                            if opts.gpu {
                                for section in sections {
                                    collect_vpaq(section, &mut vpaq_indices, &mut vpaq_palettes);
                                }
                            } else if let (Some(model), Some(enc)) =
                                (vpaq_model.as_mut(), vpaq_enc.as_mut())
                            {
                                for section in sections {
                                    plan_vpaq(section, model, enc);
                                }
                            }
                        }
                    } else {
                        let (mode, order, key) = match opts.transform {
                            Transform::Rle1 => (1, 0, RLE1),
                            Transform::Rle2 => (2, 0, RLE2),
                            Transform::Rle2Y => (2, 1, RLE2Y),
                            Transform::Rle2Z => (2, 2, RLE2Z),
                            _ => (2, 0, RLE2),
                        };
                        if let Some(sections) =
                            doc.root.get_mut("sections").and_then(Tag::as_list_mut)
                        {
                            for section in sections {
                                plan_rle(section, mode, order, key);
                            }
                        }
                    }
                }
                let skel = nbt::write(&doc);
                rec.raw = false;
                rec.skel_len = skel.len() as u32;
                skeleton_blob.extend_from_slice(&skel);
            } else {
                rec.skel_len = chunk.nbt.len() as u32;
                skeleton_blob.extend_from_slice(&chunk.nbt);
            }

            if let Some(enc) = vpaq_enc.take() {
                vpaq_streams.push(enc.finish());
            }
            if opts.coder == EntropyCoder::Vpaq {
                vpaq_chunk_sections.push(vpaq_palettes.len() as u32);
            }
            stats.skeleton_bytes += rec.skel_len as usize;
            chunks.push(rec);
            chunk_boxes.push(boxes_this_chunk);
            n_chunks += 1;
        }

        regions.push(RegionRec {
            x,
            z,
            timestamps: raw.header.timestamps,
            first_chunk,
            n_chunks,
            first_section,
        });
    }

    box_out.flush()?;
    drop(box_out);

    let total_boxes: usize = section_counts.iter().map(|&n| n as usize).sum();
    let written = fs::metadata(&temp)?.len() as usize / FIELDS;
    if total_boxes != written {
        let _ = fs::remove_file(&temp);
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("internal box stream mismatch: {written} written, {total_boxes} referenced"),
        ));
    }
    stats.boxes = total_boxes;
    // A voxel-PAQ stream is one unit: a Minecraft chunk or a whole region.
    // Both configuration search and encoding use the same unit list.
    #[allow(unused_variables)]
    let vpaq_units: Vec<u32> = vpaq_chunk_sections.clone();
    #[allow(unused_mut)]
    let mut vpaq_chunk_params: Vec<VpaqParams> = Vec::new();
    if opts.coder == EntropyCoder::Vpaq && opts.gpu && opts.paq_scope == PaqScope::Chunk {
        #[cfg(not(feature = "cuda"))]
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "GPU VPAQ needs a build with --features cuda",
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let lib = std::env::var_os("VOXC_PAQ_LIB")
                .map(PathBuf::from)
                .ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, "VOXC_PAQ_LIB is not set")
                })?;
            let gpus: usize = std::env::var("VOXC_GPUS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1);
            if gpus > 1 {
                // The FFI function is device-parameterised but this build
                // currently launches one call; split by hand if needed.
            }
            let baseline_params = opts.vpaq_params;
            if opts.vpaq_search > 0 {
                let seed = env_seed("VOXC_VPAQ_SEED", 0x5EED_1234);
                let sms = crate::gpu::vpaq_device_sms(&lib, 0)?;
                let cores = sms * 128;
                // A (config, chunk) pair is one job. The world, not a chunk
                // count, determines the job space; the device determines how
                // many of those jobs run at once. 64 configs is already
                // enough diversity for this model family.
                let want = opts.vpaq_search as usize;
                let configs = crate::vpaq::search_configs(want, seed);
                let search_started = Instant::now();
                let search = crate::gpu::vpaq_search(
                    &lib,
                    &vpaq_indices,
                    &vpaq_palettes,
                    &vpaq_units,
                    &configs,
                    opts.vpaq_search_chunks as usize,
                    0,
                )?;
                let search_ms = search_started.elapsed().as_secs_f64() * 1000.0;
                opts.vpaq_params = search.global;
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
                let per_min = if search_ms > 0.0 {
                    jobs as f64 * 60_000.0 / search_ms
                } else {
                    0.0
                };
                eprintln!(
                    "vpaq search        {} configs per chunk on {} chunks ({} jobs, {} cores, grid-stride) -> {} distinct winners, global {:?}, {} B",
                    configs.len(),
                    search.units,
                    jobs,
                    cores,
                    distinct.len(),
                    search.global,
                    search.global_bytes
                );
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
            let tuned = crate::gpu::vpaq_encode_chunks(
                &lib,
                &vpaq_indices,
                &vpaq_palettes,
                &vpaq_units,
                &vpaq_chunk_params,
                0,
            )?;
            if opts.vpaq_search > 0 {
                // Never regress against the fixed model: encode the baseline
                // too and keep whichever stream is smaller for each chunk.
                let base_params = vec![baseline_params; chunks.len()];
                let base = crate::gpu::vpaq_encode_chunks(
                    &lib,
                    &vpaq_indices,
                    &vpaq_palettes,
                    &vpaq_units,
                    &base_params,
                    0,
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
    let mut vpaq_archive_params: Vec<VpaqParams> = Vec::new();
    if opts.coder == EntropyCoder::Vpaq {
        if opts.paq_scope == PaqScope::Chunk {
            if vpaq_chunk_params.is_empty() {
                vpaq_chunk_params = vec![opts.vpaq_params; chunks.len()];
            }
            vpaq_archive_params = vpaq_chunk_params.clone();
        } else {
            vpaq_archive_params = vec![opts.vpaq_params; regions.len()];
        }
        stats.vpaq_params = vpaq_archive_params.first().copied();
        let mut distinct = vpaq_archive_params.clone();
        distinct.sort_by_key(|p| format!("{p:?}"));
        distinct.dedup();
        stats.vpaq_variants = distinct.len();
    }

    // Region boundaries in the flat section list, used to reset PAQ models.
    let mut region_sections: Vec<(usize, usize)> = Vec::with_capacity(regions.len());
    for (i, r) in regions.iter().enumerate() {
        let end = if i + 1 < regions.len() {
            regions[i + 1].first_section
        } else {
            section_counts.len()
        };
        region_sections.push((r.first_section, end));
    }

    let paq_params = if opts.gpu {
        GPU_PARAMS
    } else {
        PaqParams::default()
    };
    let codebook = if opts.coder == EntropyCoder::Huffman {
        Some(Codebook::build(&counts))
    } else {
        None
    };
    let tables = codebook
        .as_ref()
        .map(|c| c.lens_bytes())
        .unwrap_or_default();
    stats.table_bytes = tables.len();

    // Second pass: entropy-code the stored field bytes.
    let mut streams: Vec<Vec<u8>> = Vec::new();
    if opts.gpu && opts.coder == EntropyCoder::Paq {
        if opts.transform != Transform::Boxes
            || opts.coder != EntropyCoder::Paq
            || opts.paq_scope != PaqScope::Chunk
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "GPU encoding requires --transform boxes --coder paq --paq-scope chunk",
            ));
        }
        #[cfg(not(feature = "cuda"))]
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "GPU encoding needs a build with --features cuda",
            ));
        }
        #[cfg(feature = "cuda")]
        {
            let lib = std::env::var_os("VOXC_PAQ_LIB")
                .map(PathBuf::from)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::NotFound,
                        "VOXC_PAQ_LIB is not set (or pass --gpu-lib)",
                    )
                })?;
            let gpus: usize = std::env::var("VOXC_GPUS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1);
            let data = fs::read(&temp)?;
            let mut offsets = Vec::with_capacity(chunk_boxes.len() + 1);
            offsets.push(0u64);
            let mut acc = 0u64;
            for &n in &chunk_boxes {
                acc += n as u64;
                offsets.push(acc);
            }
            streams = crate::gpu::encode_chunks_multi(
                &lib,
                &data,
                &offsets,
                paq_params,
                crate::gpu::GpuMode::Boxes,
                gpus,
            )?;
        }
    } else {
        let mut reader =
            BoxSymbolReader::new(BufReader::with_capacity(1 << 20, File::open(&temp)?));
        match opts.coder {
            EntropyCoder::Huffman => {
                let cb = codebook.as_ref().unwrap();
                let mut enc = BoxEncoder::new();
                for &n in &section_counts {
                    for _ in 0..n {
                        enc.put(&reader.next()?, cb);
                    }
                }
                streams = enc.finish();
            }
            EntropyCoder::Vpaq => {
                streams = vpaq_streams;
            }
            EntropyCoder::Paq => match opts.paq_scope {
                PaqScope::Chunk => {
                    for &n in &chunk_boxes {
                        let mut model = PaqModel::with_params(paq_params);
                        let mut enc = RangeEncoder::new();
                        for _ in 0..n {
                            model.encode_box(&reader.next()?, &mut enc);
                        }
                        streams.push(enc.finish());
                    }
                }
                PaqScope::Region => {
                    for &(start, end) in &region_sections {
                        let mut model = PaqModel::with_params(paq_params);
                        let mut enc = RangeEncoder::new();
                        for &n in &section_counts[start..end] {
                            for _ in 0..n {
                                model.encode_box(&reader.next()?, &mut enc);
                            }
                        }
                        streams.push(enc.finish());
                    }
                }
            },
        }
    }
    stats.box_stream_bytes = streams.iter().map(|s| s.len()).sum();
    let _ = fs::remove_file(&temp);

    // Compress the skeleton as one stream so chunks and regions share context.
    let skeleton_raw_len = skeleton_blob.len();
    let skeleton_z = match opts.skeleton {
        SkeletonCoder::Zlib => {
            let mut z = ZlibEncoder::new(Vec::new(), Compression::new(9));
            z.write_all(&skeleton_blob)?;
            z.finish()?
        }
        SkeletonCoder::Paq => crate::paq::encode_stream(&skeleton_blob),
        SkeletonCoder::Xz => {
            // xz -9e: the extreme preset is what makes the long light/palette
            // matches across chunks pay off.
            let stream =
                Stream::new_easy_encoder(9 | (1 << 31), Check::Crc64).map_err(io::Error::other)?;
            let mut enc = XzEncoder::new_stream(Vec::new(), stream);
            enc.write_all(&skeleton_blob)?;
            enc.finish()?
        }
    };
    stats.skeleton_zlib_bytes = skeleton_z.len();

    let mut w = BufWriter::new(File::create(archive)?);
    w.write_all(MAGIC)?;
    w.write_all(&[VERSION])?;
    w.write_all(&[match opts.coder {
        EntropyCoder::Huffman => 0,
        EntropyCoder::Paq => 1,
        EntropyCoder::Vpaq => 2,
    }])?;
    w.write_all(&[match opts.paq_scope {
        PaqScope::Chunk => 0,
        PaqScope::Region => 1,
    }])?;
    w.write_all(&[match opts.skeleton {
        SkeletonCoder::Zlib => 0,
        SkeletonCoder::Paq => 1,
        SkeletonCoder::Xz => 2,
    }])?;
    if opts.coder == EntropyCoder::Paq {
        write_params(&mut w, paq_params)?;
    }
    if opts.coder == EntropyCoder::Vpaq {
        write_vpaq_params(&mut w, &vpaq_archive_params)?;
    }

    put_u32(&mut w, interner.names.len() as u32)?;
    for name in &interner.names {
        let b = name.as_bytes();
        if b.len() > u16::MAX as usize {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "palette name too long",
            ));
        }
        w.write_all(&(b.len() as u16).to_le_bytes())?;
        w.write_all(b)?;
    }

    if opts.coder == EntropyCoder::Huffman {
        put_u32(&mut w, FIELDS as u32)?;
        w.write_all(&tables)?;
    }

    put_u32(&mut w, regions.len() as u32)?;
    for r in &regions {
        w.write_all(&r.x.to_le_bytes())?;
        w.write_all(&r.z.to_le_bytes())?;
        for &ts in &r.timestamps {
            w.write_all(&ts.to_le_bytes())?;
        }
        put_u32(&mut w, r.first_chunk)?;
        put_u32(&mut w, r.n_chunks)?;
    }

    put_u32(&mut w, chunks.len() as u32)?;
    for c in &chunks {
        w.write_all(&c.index.to_le_bytes())?;
        w.write_all(&[c.compression, c.raw as u8])?;
        put_u32(&mut w, c.nbt_len)?;
        put_u32(&mut w, c.skel_len)?;
    }

    put_u64(&mut w, skeleton_raw_len as u64)?;
    put_u64(&mut w, skeleton_z.len() as u64)?;
    w.write_all(&skeleton_z)?;

    put_u32(&mut w, streams.len() as u32)?;
    for s in &streams {
        put_u64(&mut w, s.len() as u64)?;
    }
    for s in &streams {
        w.write_all(s)?;
    }
    w.flush()?;

    stats.archive_bytes = fs::metadata(archive)?.len() as usize;
    stats.encode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(stats)
}

/// Encode all eligible section indices with the voxel-aware PAQ model, one
/// model/stream per region. Returns (coded bytes, sections, index bytes).
pub fn vpaq_stat(input: &Path) -> io::Result<(usize, usize, usize)> {
    let paths = if input.is_file() {
        vec![input.to_path_buf()]
    } else {
        region_paths(&region_dir(input)?)?
    };
    let mut total = 0usize;
    let mut sections = 0usize;
    let mut raw = 0usize;
    for path in &paths {
        let region = region::read_region(path)?;
        let mut model = crate::vpaq::VoxelModel::new();
        let mut enc = crate::paq::RangeEncoder::new();
        for chunk in region.chunks {
            let Ok(doc) = nbt::parse(&chunk.nbt) else {
                continue;
            };
            let Some(secs) = doc.root.get("sections").and_then(Tag::as_list) else {
                continue;
            };
            for sec in secs {
                let Some(bc) = sec.get("block_states") else {
                    continue;
                };
                let Some(palette) = bc.get("palette").and_then(Tag::as_list) else {
                    continue;
                };
                let Some(data) = bc.get("data").and_then(Tag::as_long_array) else {
                    continue;
                };
                if palette.len() < 2 || palette.len() > 256 {
                    continue;
                }
                let bits = packed_bits(palette.len());
                if data.len() != longs_for(bits) {
                    continue;
                }
                let mut indices = [0u16; VOL];
                if !unpack_indices(data, bits, &mut indices) {
                    continue;
                }
                if indices.iter().any(|&i| i as usize >= palette.len()) {
                    continue;
                }
                model.encode_section(&indices, palette.len(), &mut enc);
                sections += 1;
                raw += VOL;
            }
        }
        total += enc.finish().len();
    }
    Ok((total, sections, raw))
}

/// Write all decompressed chunk NBT back to back (the "uncompressed archive"),
/// optionally after a section transform. Also writes `<out>.chunks` and
/// `<out>.regions` (u64 LE byte offsets) for GPU encoding at Minecraft-chunk
/// or region scope. These are NBT chunk boundaries, not 16^3 sections.
pub fn dump_nbt(input: &Path, out: &Path, transform: Transform) -> io::Result<Stats> {
    let paths = if input.is_file() {
        vec![input.to_path_buf()]
    } else {
        region_paths(&region_dir(input)?)?
    };
    let mut stats = Stats::default();
    let mut interner = Interner::new();
    let mut chunk_offsets = vec![0u64];
    let mut region_offsets = vec![0u64];
    let mut pos = 0u64;
    let mut w = BufWriter::with_capacity(1 << 20, File::create(out)?);
    for path in &paths {
        let raw = region::read_region(path)?;
        stats.region_files += raw.file_bytes;
        stats.regions += 1;
        for chunk in raw.chunks {
            stats.chunks += 1;
            stats.nbt_bytes += chunk.nbt.len();
            let bytes = if transform == Transform::None {
                chunk.nbt.clone()
            } else {
                let Ok(mut doc) = nbt::parse(&chunk.nbt) else {
                    continue;
                };
                match transform {
                    Transform::Boxes => {
                        if let Some(sections) =
                            doc.root.get_mut("sections").and_then(Tag::as_list_mut)
                        {
                            for section in sections {
                                let _ = plan_section(section, &mut interner);
                            }
                        }
                    }
                    Transform::Rle1 | Transform::Rle2 | Transform::Rle2Y | Transform::Rle2Z => {
                        let (mode, order, key) = match transform {
                            Transform::Rle1 => (1, 0, RLE1),
                            Transform::Rle2 => (2, 0, RLE2),
                            Transform::Rle2Y => (2, 1, RLE2Y),
                            Transform::Rle2Z => (2, 2, RLE2Z),
                            _ => (2, 0, RLE2),
                        };
                        if let Some(sections) =
                            doc.root.get_mut("sections").and_then(Tag::as_list_mut)
                        {
                            for section in sections {
                                plan_rle(section, mode, order, key);
                            }
                        }
                    }
                    Transform::Idx | Transform::IdxY | Transform::IdxZ => {
                        let (order, key) = match transform {
                            Transform::Idx => (0, IDX),
                            Transform::IdxY => (1, IDXY),
                            Transform::IdxZ => (2, IDXZ),
                            _ => (0, IDX),
                        };
                        if let Some(sections) =
                            doc.root.get_mut("sections").and_then(Tag::as_list_mut)
                        {
                            for section in sections {
                                plan_idx(section, order, key);
                            }
                        }
                    }
                    Transform::IdxD | Transform::IdxDZ => {
                        let (order, key) = match transform {
                            Transform::IdxD => (0, IDXD),
                            Transform::IdxDZ => (2, IDXDZ),
                            _ => (0, IDXD),
                        };
                        if let Some(sections) =
                            doc.root.get_mut("sections").and_then(Tag::as_list_mut)
                        {
                            for section in sections {
                                plan_idx_delta(section, order, key);
                            }
                        }
                    }
                    Transform::Vpaq => {}
                    Transform::None => unreachable!(),
                }
                nbt::write(&doc)
            };
            w.write_all(&bytes)?;
            pos += bytes.len() as u64;
            chunk_offsets.push(pos);
        }
        region_offsets.push(pos);
    }
    w.flush()?;
    write_offsets(&with_suffix(out, "chunks"), &chunk_offsets)?;
    write_offsets(&with_suffix(out, "regions"), &region_offsets)?;
    stats.archive_bytes = fs::metadata(out)?.len() as usize;
    Ok(stats)
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".");
    s.push(suffix);
    PathBuf::from(s)
}

fn write_offsets(path: &Path, offsets: &[u64]) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for &o in offsets {
        w.write_all(&o.to_le_bytes())?;
    }
    w.flush()
}

/// Write the raw 8-bytes-per-box symbol stream, in the same order the archive
/// uses. This is the input for the CUDA PAQ search and for offline experiments.
pub fn dump_boxes(input: &Path, out: &Path) -> io::Result<Stats> {
    let paths = if input.is_file() {
        vec![input.to_path_buf()]
    } else {
        region_paths(&region_dir(input)?)?
    };
    let mut interner = Interner::new();
    let mut stats = Stats::default();
    let mut w = BufWriter::with_capacity(1 << 20, File::create(out)?);

    for path in &paths {
        let raw = region::read_region(path)?;
        stats.region_files += raw.file_bytes;
        stats.regions += 1;
        for chunk in raw.chunks {
            stats.chunks += 1;
            stats.nbt_bytes += chunk.nbt.len();
            let Ok(doc) = nbt::parse(&chunk.nbt) else {
                continue;
            };
            let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) else {
                continue;
            };
            for section in sections {
                let mut section = section.clone();
                let Some(plan) = plan_section(&mut section, &mut interner) else {
                    continue;
                };
                let mut prev = Box3::default();
                for b in &plan.boxes {
                    w.write_all(&huff::symbols(b, &prev))?;
                    prev = *b;
                }
                stats.boxes += plan.boxes.len();
            }
        }
    }
    w.flush()?;
    stats.archive_bytes = fs::metadata(out)?.len() as usize;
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

/// Decompress one archive into a directory of `.mca` files.
pub fn unpack(archive: &Path, out_dir: &Path) -> io::Result<Stats> {
    let t0 = Instant::now();
    let buf = fs::read(archive)?;
    let mut r = Rd::new(&buf);
    if r.take(4)? != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a voxel-codec archive",
        ));
    }
    if r.u8()? != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported archive version",
        ));
    }
    let coder = match r.u8()? {
        0 => EntropyCoder::Huffman,
        1 => EntropyCoder::Paq,
        2 => EntropyCoder::Vpaq,
        _ => return Err(bad()),
    };
    let scope = match r.u8()? {
        0 => PaqScope::Chunk,
        1 => PaqScope::Region,
        _ => return Err(bad()),
    };
    let skeleton_coder = match r.u8()? {
        0 => SkeletonCoder::Zlib,
        1 => SkeletonCoder::Paq,
        2 => SkeletonCoder::Xz,
        _ => return Err(bad()),
    };
    let paq_params = if coder == EntropyCoder::Paq {
        Some(read_params(&mut r)?)
    } else {
        None
    };
    let vpaq_params = if coder == EntropyCoder::Vpaq {
        Some(read_vpaq_params(&mut r)?)
    } else {
        None
    };

    let n_palette = r.u32()? as usize;
    let mut names = Vec::with_capacity(n_palette);
    let mut palette = HashMap::with_capacity(n_palette);
    for i in 0..n_palette {
        let n = r.u16()? as usize;
        let s = std::str::from_utf8(r.take(n)?)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "palette name is not UTF-8"))?
            .to_string();
        palette.insert(s.clone(), i as u16);
        names.push(s);
    }

    let mut codebook = None;
    if coder == EntropyCoder::Huffman {
        let n_fields = r.u32()? as usize;
        if n_fields != FIELDS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "field count mismatch",
            ));
        }
        let tables = r.take(FIELDS * NSYM)?;
        codebook = Some(
            Codebook::from_lens(tables)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad Huffman tables"))?,
        );
    }

    let n_regions = r.u32()? as usize;
    struct R {
        x: i32,
        z: i32,
        timestamps: [u32; region::CHUNKS_PER_REGION],
        first: usize,
        n: usize,
    }
    let mut regions = Vec::with_capacity(n_regions);
    for _ in 0..n_regions {
        let x = r.i32()?;
        let z = r.i32()?;
        let mut ts = [0u32; region::CHUNKS_PER_REGION];
        for slot in &mut ts {
            *slot = r.u32()?;
        }
        let first = r.u32()? as usize;
        let n = r.u32()? as usize;
        regions.push(R {
            x,
            z,
            timestamps: ts,
            first,
            n,
        });
    }

    let n_chunks = r.u32()? as usize;
    struct C {
        index: u16,
        compression: u8,
        raw: bool,
        nbt_len: u32,
        skel_len: u32,
    }
    let mut chunks = Vec::with_capacity(n_chunks);
    for _ in 0..n_chunks {
        let index = r.u16()?;
        let compression = r.u8()?;
        let raw = match r.u8()? {
            0 => false,
            1 => true,
            _ => return Err(bad()),
        };
        let nbt_len = r.u32()?;
        let skel_len = r.u32()?;
        chunks.push(C {
            index,
            compression,
            raw,
            nbt_len,
            skel_len,
        });
    }

    let skel_raw_len = r.u64()? as usize;
    let skel_z_len = r.u64()? as usize;
    let skel_z = r.take(skel_z_len)?;
    let skeleton = match skeleton_coder {
        SkeletonCoder::Zlib => {
            let mut v = Vec::new();
            ZlibDecoder::new(skel_z).read_to_end(&mut v)?;
            v
        }
        SkeletonCoder::Paq => crate::paq::decode_stream(skel_z, skel_raw_len),
        SkeletonCoder::Xz => {
            let mut v = Vec::new();
            XzDecoder::new(skel_z).read_to_end(&mut v)?;
            v
        }
    };

    let n_streams = r.u32()? as usize;
    if coder == EntropyCoder::Huffman && n_streams != FIELDS {
        return Err(bad());
    }
    if coder == EntropyCoder::Paq {
        let want = match scope {
            PaqScope::Region => n_regions,
            PaqScope::Chunk => n_chunks,
        };
        if n_streams != want {
            return Err(bad());
        }
    }
    if coder == EntropyCoder::Vpaq {
        let want = match scope {
            PaqScope::Region => n_regions,
            PaqScope::Chunk => n_chunks,
        };
        if n_streams != want {
            return Err(bad());
        }
        if vpaq_params
            .as_ref()
            .map_or(true, |p| p.len() != want && p.len() != 1)
        {
            return Err(bad());
        }
    }
    let mut lens = vec![0usize; n_streams];
    for l in &mut lens {
        *l = r.u64()? as usize;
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
        ..Stats::default()
    };
    let mut skel_pos = 0usize;

    // The GPU decoder needs every chunk's palette lengths before it can run.
    // This prepass only walks the sentinel sections; the real restoration below
    // still does its own parse.
    #[allow(unused_mut)]
    let mut gpu_vpaq: Option<(Vec<u8>, Vec<u32>)> = None;
    #[cfg(feature = "cuda")]
    if coder == EntropyCoder::Vpaq
        && scope == PaqScope::Chunk
        && std::env::var("VOXC_GPU_DECODE").as_deref() != Ok("0")
    {
        if let Some(lib) = std::env::var_os("VOXC_PAQ_LIB").map(PathBuf::from) {
            let mut palettes: Vec<u16> = Vec::new();
            let mut sec_off: Vec<u32> = vec![0];
            let mut scan = 0usize;
            for c in &chunks {
                let end = scan.checked_add(c.skel_len as usize).ok_or_else(bad)?;
                if end > skeleton.len() {
                    return Err(bad());
                }
                let skel = &skeleton[scan..end];
                scan = end;
                if !c.raw {
                    let doc = nbt::parse(skel)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
                    if let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) {
                        for section in sections {
                            let Some(bc) = section.get("block_states") else {
                                continue;
                            };
                            let Tag::Compound(items) = bc else { continue };
                            let sentinel = items
                                .iter()
                                .any(|(k, t)| k == VPAQ && matches!(t, Tag::Byte(_)));
                            if !sentinel {
                                continue;
                            }
                            let Some(len) = items
                                .iter()
                                .find(|(k, _)| k == "palette")
                                .map(|(_, v)| v)
                                .and_then(Tag::as_list)
                                .map(|p| p.len())
                            else {
                                return Err(bad());
                            };
                            if !(2..=256).contains(&len) {
                                return Err(bad());
                            }
                            palettes.push(len as u16);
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
                let ps = vpaq_params.as_ref().unwrap();
                let decode_params: Vec<VpaqParams> = if ps.len() == 1 {
                    vec![ps[0]; n_chunks]
                } else {
                    ps.clone()
                };
                let decoded = crate::gpu::vpaq_decode_chunks(
                    &lib,
                    &stream_slices,
                    &palettes,
                    &units,
                    &decode_params,
                    0,
                )?;
                gpu_vpaq = Some((decoded, sec_off));
            }
        }
    }

    // One persistent coder state. Huffman streams run across the whole world;
    // a world-scope PAQ model does too, while a region-scope PAQ gets a fresh
    // model and stream per region.
    let mut world_source: Option<BoxSource<'_>> = match coder {
        EntropyCoder::Huffman => Some(BoxSource::Huffman {
            decoder: BoxDecoder::new(std::array::from_fn(|k| stream_slices[k])),
            codebook: codebook.as_ref().unwrap(),
        }),
        EntropyCoder::Paq | EntropyCoder::Vpaq => None,
    };

    if regions
        .iter()
        .any(|r| r.first.checked_add(r.n).map_or(true, |e| e > chunks.len()))
    {
        return Err(bad());
    }
    fs::create_dir_all(out_dir)?;
    for (ri, reg) in regions.iter().enumerate() {
        let region_params = vpaq_params
            .as_ref()
            .map(|v| if v.len() == 1 { v[0] } else { v[ri] })
            .unwrap_or_default();
        let mut region_source =
            if coder == EntropyCoder::Vpaq && scope == PaqScope::Region && gpu_vpaq.is_none() {
                Some(BoxSource::Voxel {
                    model: crate::vpaq::VoxelModel::with_params(region_params),
                    decoder: RangeDecoder::new(stream_slices[ri]),
                })
            } else if coder == EntropyCoder::Paq && scope == PaqScope::Region {
                Some(BoxSource::Paq {
                    model: PaqModel::with_params(paq_params.unwrap()),
                    decoder: RangeDecoder::new(stream_slices[ri]),
                })
            } else {
                None
            };

        let mut out_chunks: Vec<(u16, u8, Vec<u8>)> = Vec::with_capacity(reg.n);
        for (ci, c) in chunks[reg.first..reg.first + reg.n].iter().enumerate() {
            let end = skel_pos + c.skel_len as usize;
            if end > skeleton.len() {
                return Err(bad());
            }
            let skel = &skeleton[skel_pos..end];
            skel_pos = end;
            stats.skeleton_bytes += skel.len();

            let gci = reg.first + ci;
            let gpu_chunk = gpu_vpaq.as_ref().map(|(data, offs)| {
                let a = offs[gci] as usize * 4096;
                let b = offs[gci + 1] as usize * 4096;
                &data[a..b]
            });
            let mut chunk_source = if coder == EntropyCoder::Vpaq && gpu_chunk.is_some() {
                Some(BoxSource::VoxelPre {
                    data: gpu_chunk.unwrap(),
                    pos: 0,
                })
            } else if coder == EntropyCoder::Vpaq && scope == PaqScope::Chunk {
                let chunk_params = vpaq_params
                    .as_ref()
                    .map(|v| if v.len() == 1 { v[0] } else { v[gci] })
                    .unwrap_or_default();
                Some(BoxSource::Voxel {
                    model: crate::vpaq::VoxelModel::with_params(chunk_params),
                    decoder: RangeDecoder::new(stream_slices[reg.first + ci]),
                })
            } else if coder == EntropyCoder::Paq && scope == PaqScope::Chunk {
                Some(BoxSource::Paq {
                    model: PaqModel::with_params(paq_params.unwrap()),
                    decoder: RangeDecoder::new(stream_slices[reg.first + ci]),
                })
            } else {
                None
            };
            let nbt = if c.raw {
                skel.to_vec()
            } else {
                let mut doc = nbt::parse(skel)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
                let source: &mut BoxSource<'_> = match region_source.as_mut() {
                    Some(s) => s,
                    None => match chunk_source.as_mut() {
                        Some(s) => s,
                        None => world_source.as_mut().unwrap(),
                    },
                };
                if let Some(sections) = doc.root.get_mut("sections").and_then(Tag::as_list_mut) {
                    for section in sections {
                        let n = restore_section(section, &palette, &names, source)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                        stats.boxes += n;
                    }
                }
                nbt::write(&doc)
            };
            if nbt.len() != c.nbt_len as usize {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "chunk {} decoded to {} bytes, expected {}",
                        c.index,
                        nbt.len(),
                        c.nbt_len
                    ),
                ));
            }
            stats.nbt_bytes += nbt.len();
            out_chunks.push((c.index, c.compression, nbt));
        }
        let outs: Vec<OutChunk<'_>> = out_chunks
            .iter()
            .map(|(index, compression, nbt)| OutChunk {
                index: *index,
                compression: *compression,
                nbt,
            })
            .collect();
        let path = out_dir.join(region::region_filename(reg.x, reg.z));
        region::write_region(&path, &header_for(reg.timestamps), &outs)?;
    }

    stats.decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok(stats)
}

#[cfg(feature = "cuda")]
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
        w.write_all(&[p.table_bits, p.table_shift, p.weight_shift, p.flags])?;
        w.write_all(&p.ctx_mask.to_le_bytes())?;
        w.write_all(&(p.weight_init as u16).to_le_bytes())?;
    }
    Ok(())
}

fn read_vpaq_params(r: &mut Rd<'_>) -> io::Result<Vec<VpaqParams>> {
    let n = r.u32()? as usize;
    if n > 1_000_000 {
        return Err(bad());
    }
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let p = VpaqParams {
            table_bits: r.u8()?,
            table_shift: r.u8()?,
            weight_shift: r.u8()?,
            flags: r.u8()?,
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

fn write_params(w: &mut impl Write, p: PaqParams) -> io::Result<()> {
    for v in [
        p.table_bits as u16,
        p.orders as u16,
        p.cross as u16,
        p.block_ctx as u16,
        p.apm as u16,
        p.apm_blend as u16,
        p.apm_rate_shift as u16,
        p.lr_shift as u16,
        p.rate_shift as u16,
        p.weight_init as u16,
    ] {
        put_u16(w, v)?;
    }
    Ok(())
}

fn read_params(r: &mut Rd<'_>) -> io::Result<PaqParams> {
    let v: Vec<u16> = (0..10).map(|_| r.u16()).collect::<io::Result<_>>()?;
    let p = PaqParams {
        table_bits: v[0] as u32,
        orders: v[1] as usize,
        cross: v[2] as usize,
        block_ctx: v[3] != 0,
        apm: v[4] != 0,
        apm_blend: v[5] as i32,
        apm_rate_shift: v[6] as i32,
        lr_shift: v[7] as i32,
        rate_shift: v[8] as i32,
        weight_init: v[9] as i32,
        match_model: false,
    };
    if !p.validate() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad PAQ params"));
    }
    Ok(p)
}

fn header_for(timestamps: [u32; region::CHUNKS_PER_REGION]) -> Header {
    Header {
        locations: [0; region::CHUNKS_PER_REGION],
        timestamps,
    }
}

fn put_u16(w: &mut impl Write, v: u16) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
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
    pub vpaq_variants: usize,
    pub vpaq_params: Option<VpaqParams>,
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub compare_ms: f64,
}

/// Pack the whole input, unpack it, and compare every decompressed chunk byte
/// for byte. Timestamps and the present-chunk set are compared too.
pub fn verify(input: &Path, opts: Options) -> io::Result<VerifyReport> {
    let t_cmp = Instant::now();
    let archive = temp_path("voxc");
    let out_dir = temp_path("decoded");
    let s = pack(input, &archive, opts)?;
    let d = unpack(&archive, &out_dir)?;

    let paths: Vec<PathBuf> = if input.is_file() {
        vec![input.to_path_buf()]
    } else {
        region_paths(&region_dir(input)?)?
    };
    let mut rep = VerifyReport {
        encode_ms: s.encode_ms,
        decode_ms: d.decode_ms,
        archive_bytes: s.archive_bytes,
        vpaq_params: s.vpaq_params,
        vpaq_variants: s.vpaq_variants,
        ..VerifyReport::default()
    };
    for path in paths {
        let orig = region::read_region(&path)?;
        let (x, z) = region::region_coords(&path).unwrap();
        let back = region::read_region(&out_dir.join(region::region_filename(x, z)))?;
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
    rep.compare_ms = t_cmp.elapsed().as_secs_f64() * 1000.0;
    let _ = fs::remove_file(&archive);
    let _ = fs::remove_dir_all(&out_dir);
    Ok(rep)
}
