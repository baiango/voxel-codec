//! Skeleton field-coder benchmark.
//!
//! This tool rebuilds the same byte ranges that `codec.rs` assigns to the
//! skeleton categories, keeps the stored heightmap/light fields instead of
//! omitting them, and also builds the recomputed heightmap/light residual
//! streams. Each stream is then compressed with xz -9e, zlib -9, the generic
//! PAQ model, a PackBits-style RLE, and a sparse-exception coder.
//!
//! It is deliberately a separate binary so the measurement does not change the
//! archive format or add code to the pack path. The category split, block-state
//! sentinel, heightmap model and light recomputation mirror `src/codec.rs`; the
//! raw residual sizes can be cross-checked against `voxel-codec pack` output.
//!
//! Usage:
//!   cargo run --release --bin skelbench -- \
//!     --csv results/SKELETON_CODERS.csv \
//!     --threads 10 \
//!     "worlds/New World/dimensions/minecraft/overworld/region/r.0.0.mca" ...
//!
//! Every coder is decoded again and compared with the raw stream, so every
//! measured row carries a 0-mismatch result.

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use voxel_codec::fieldpaq::{self, Kind as FieldKind};
use voxel_codec::nbt::{self, Tag};
use voxel_codec::paq;
use voxel_codec::parallel;
use voxel_codec::region;
use xz2::read::XzDecoder;
use xz2::stream::{Check, Stream};
use xz2::write::XzEncoder;

const VOL: usize = 4096;
const VPAQ: &str = "__data_vpaq";

const SKEL_CATEGORIES: usize = 8;
const SKEL_CATEGORY_NAMES: [&str; SKEL_CATEGORIES] = [
    "palette",
    "biomes",
    "heightmaps",
    "block_light",
    "sky_light",
    "block_entities",
    "entities",
    "other",
];
const CAT_PALETTE: usize = 0;
const CAT_BIOMES: usize = 1;
const CAT_HEIGHTMAP: usize = 2;
const CAT_BLOCK_LIGHT: usize = 3;
const CAT_SKY_LIGHT: usize = 4;
const CAT_BLOCK_ENTITIES: usize = 5;
const CAT_ENTITIES: usize = 6;
const CAT_OTHER: usize = 7;

const HEIGHTMAP_ORDER: [&str; 6] = [
    "OCEAN_FLOOR",
    "MOTION_BLOCKING_NO_LEAVES",
    "MOTION_BLOCKING",
    "WORLD_SURFACE",
    "OCEAN_FLOOR_WG",
    "WORLD_SURFACE_WG",
];
const HEIGHTMAP_COUNT: usize = HEIGHTMAP_ORDER.len();

const LIGHT_ARRAY_BYTES: usize = 2048;
const LIGHT_VOXELS: usize = 4096;
const LIGHT_TYPES: usize = 2;
const LIGHT_NAMES: [&str; LIGHT_TYPES] = ["BlockLight", "SkyLight"];

const RESIDUAL_SPARSE: u8 = 1;
const RESIDUAL_RLE: u8 = 2;
const RESIDUAL_DENSE: u8 = 3;

type CatRanges = [Vec<(u32, u32)>; SKEL_CATEGORIES];

fn empty_cat_ranges() -> CatRanges {
    std::array::from_fn(|_| Vec::new())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Coder {
    Xz,
    Zlib,
    Paq,
    Rle,
    Sparse,
}

const CODERS: [Coder; 5] = [
    Coder::Xz,
    Coder::Zlib,
    Coder::Paq,
    Coder::Rle,
    Coder::Sparse,
];

impl Coder {
    fn name(self) -> &'static str {
        match self {
            Coder::Xz => "xz",
            Coder::Zlib => "zlib",
            Coder::Paq => "paq",
            Coder::Rle => "rle",
            Coder::Sparse => "sparse",
        }
    }
}

// ---------------------------------------------------------------------------
// Coders

fn encode(coder: Coder, data: &[u8]) -> Vec<u8> {
    match coder {
        Coder::Xz => xz_encode(data),
        Coder::Zlib => zlib_encode(data),
        Coder::Paq => paq::encode_stream(data),
        Coder::Rle => rle_encode(data),
        Coder::Sparse => sparse_encode(data),
    }
}

fn decode(coder: Coder, coded: &[u8], raw_len: usize) -> io::Result<Vec<u8>> {
    match coder {
        Coder::Xz => {
            let mut out = Vec::with_capacity(raw_len);
            XzDecoder::new(coded).read_to_end(&mut out)?;
            Ok(out)
        }
        Coder::Zlib => {
            let mut out = Vec::with_capacity(raw_len);
            ZlibDecoder::new(coded).read_to_end(&mut out)?;
            Ok(out)
        }
        Coder::Paq => Ok(paq::decode_stream(coded, raw_len)),
        Coder::Rle => rle_decode(coded, raw_len),
        Coder::Sparse => sparse_decode(coded, raw_len),
    }
}

fn xz_encode(data: &[u8]) -> Vec<u8> {
    use std::io::Write;
    // The packer's xz -9e: preset 9 plus the extreme flag.
    let stream = Stream::new_easy_encoder(9 | (1 << 31), Check::Crc64)
        .expect("xz encoder parameters are valid");
    let mut enc = XzEncoder::new_stream(Vec::new(), stream);
    enc.write_all(data).expect("in-memory xz write cannot fail");
    enc.finish().expect("in-memory xz finish cannot fail")
}

fn zlib_encode(data: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut z = ZlibEncoder::new(Vec::new(), Compression::new(9));
    z.write_all(data).expect("in-memory zlib write cannot fail");
    z.finish().expect("in-memory zlib finish cannot fail")
}

fn put_var(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn take_var(data: &[u8], pos: &mut usize) -> io::Result<u32> {
    let mut v = 0u32;
    for shift in (0..35).step_by(7) {
        let Some(&b) = data.get(*pos) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated varint",
            ));
        };
        *pos += 1;
        v |= ((b & 0x7f) as u32) << shift;
        if b & 0x80 == 0 {
            return Ok(v);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "varint too long",
    ))
}

/// PackBits-style byte RLE. A control byte with bit 7 set is a run of
/// `(ctrl & 0x7f) + 1` copies of the next byte; otherwise it is a literal run
/// of `ctrl + 1` following bytes.
fn rle_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < data.len() {
        let mut run = 1usize;
        while i + run < data.len() && data[i + run] == data[i] && run < 128 {
            run += 1;
        }
        if run >= 2 {
            out.push(0x80 | (run as u8 - 1));
            out.push(data[i]);
            i += run;
            continue;
        }
        // Literal run: stop before a run of at least three equal bytes or at
        // the 128-byte packet limit.
        let start = i;
        i += 1;
        while i < data.len() && i - start < 128 {
            let mut next = 1usize;
            while i + next < data.len() && data[i + next] == data[i] && next < 128 {
                next += 1;
            }
            if next >= 3 {
                break;
            }
            i += 1;
        }
        let len = i - start;
        out.push((len as u8) - 1);
        out.extend_from_slice(&data[start..i]);
    }
    out
}

fn rle_decode(data: &[u8], raw_len: usize) -> io::Result<Vec<u8>> {
    let mut out = Vec::with_capacity(raw_len);
    let mut i = 0usize;
    while i < data.len() {
        let ctrl = data[i];
        i += 1;
        let len = (ctrl & 0x7f) as usize + 1;
        if ctrl & 0x80 != 0 {
            let Some(&b) = data.get(i) else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated RLE run",
                ));
            };
            i += 1;
            for _ in 0..len {
                out.push(b);
            }
        } else {
            let end = i + len;
            if end > data.len() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "truncated RLE literal",
                ));
            }
            out.extend_from_slice(&data[i..end]);
            i = end;
        }
    }
    if out.len() != raw_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "RLE decoded length mismatch",
        ));
    }
    Ok(out)
}

/// Sparse-exception coder: the most frequent byte is the base value, then the
/// exception count, then `(gap since previous exception index, byte)` pairs.
/// This is the natural representation for sparse light/heightmap residuals
/// and it is also run on the dense category streams for comparison.
fn sparse_encode(data: &[u8]) -> Vec<u8> {
    if data.is_empty() {
        return vec![0, 0];
    }
    let mut counts = [0usize; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let mut base = 0usize;
    for (b, &n) in counts.iter().enumerate() {
        if n > counts[base] {
            base = b;
        }
    }
    let mut out = Vec::with_capacity(1 + data.len() / 8);
    out.push(base as u8);
    let mut exceptions = 0u32;
    for &b in data {
        exceptions += (b as usize != base) as u32;
    }
    put_var(&mut out, exceptions);
    let mut last = 0usize;
    for (i, &b) in data.iter().enumerate() {
        if b as usize != base {
            put_var(&mut out, (i - last) as u32);
            out.push(b);
            last = i;
        }
    }
    out
}

fn sparse_decode(data: &[u8], raw_len: usize) -> io::Result<Vec<u8>> {
    if data.len() < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "truncated sparse stream",
        ));
    }
    let base = data[0];
    let mut pos = 1usize;
    let n = take_var(data, &mut pos)? as usize;
    let mut out = vec![base; raw_len];
    let mut last = 0usize;
    for _ in 0..n {
        let gap = take_var(data, &mut pos)? as usize;
        let idx = last + gap;
        let Some(&b) = data.get(pos) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "truncated sparse exception",
            ));
        };
        pos += 1;
        if idx >= raw_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "sparse exception out of range",
            ));
        }
        out[idx] = b;
        last = idx;
    }
    if pos != data.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "trailing sparse bytes",
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Skeleton category writer (mirrors `codec::write_skeleton_categorized`)

fn write_skeleton_categorized(doc: &nbt::Document) -> (Vec<u8>, CatRanges) {
    let mut out = Vec::new();
    let mut ranges = empty_cat_ranges();

    out.push(doc.root.type_id());
    nbt::write_string(&mut out, &doc.root_name);

    let Tag::Compound(items) = &doc.root else {
        nbt::write_payload(&mut out, &doc.root);
        ranges[CAT_OTHER].push((0, out.len() as u32));
        return (out, ranges);
    };

    for (key, value) in items {
        if key == "sections" {
            let start = out.len();
            out.push(value.type_id());
            nbt::write_string(&mut out, key);
            ranges[CAT_OTHER].push((start as u32, (out.len() - start) as u32));

            if let Tag::List { elem_type, items } = value {
                let start = out.len();
                out.push(*elem_type);
                out.extend_from_slice(&(items.len() as i32).to_be_bytes());
                ranges[CAT_OTHER].push((start as u32, (out.len() - start) as u32));

                for section in items {
                    if let Tag::Compound(fields) = section {
                        for (field, value) in fields {
                            let cat = match field.as_str() {
                                "block_states" => CAT_PALETTE,
                                "biomes" => CAT_BIOMES,
                                "BlockLight" => CAT_BLOCK_LIGHT,
                                "SkyLight" => CAT_SKY_LIGHT,
                                _ => CAT_OTHER,
                            };
                            let start = out.len();
                            nbt::write_named(&mut out, field, value);
                            ranges[cat].push((start as u32, (out.len() - start) as u32));
                        }
                        let start = out.len();
                        out.push(nbt::TAG_END);
                        ranges[CAT_OTHER].push((start as u32, 1));
                    } else {
                        let start = out.len();
                        nbt::write_payload(&mut out, section);
                        ranges[CAT_OTHER].push((start as u32, (out.len() - start) as u32));
                    }
                }
            } else {
                let start = out.len();
                nbt::write_payload(&mut out, value);
                ranges[CAT_OTHER].push((start as u32, (out.len() - start) as u32));
            }
        } else {
            let cat = match key.as_str() {
                "Heightmaps" => CAT_HEIGHTMAP,
                "block_entities" => CAT_BLOCK_ENTITIES,
                "entities" => CAT_ENTITIES,
                _ => CAT_OTHER,
            };
            let start = out.len();
            nbt::write_named(&mut out, key, value);
            ranges[cat].push((start as u32, (out.len() - start) as u32));
        }
    }

    if doc.root.type_id() == nbt::TAG_COMPOUND {
        let start = out.len();
        out.push(nbt::TAG_END);
        ranges[CAT_OTHER].push((start as u32, 1));
    }
    (out, ranges)
}

// ---------------------------------------------------------------------------
// Block-state helpers

fn packed_bits(n: usize) -> u32 {
    let ceil = (usize::BITS - (n - 1).leading_zeros()).max(4);
    ceil.min(32)
}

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
        *slot = (((data[li] as u64) >> off) & mask) as u16;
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

/// Replace coded section arrays with the voxel sentinel, exactly like the
/// packer, so the palette category contains palette metadata and not 4096
/// indices per section.
fn sentinel_block_states(sections: &mut [Tag]) {
    for section in sections {
        let Some(bc) = section.get_mut("block_states") else {
            continue;
        };
        let Tag::Compound(items) = bc else {
            continue;
        };
        let palette_len = match items
            .iter()
            .find(|(k, _)| k == "palette")
            .map(|(_, v)| v)
            .and_then(Tag::as_list)
        {
            Some(p) if p.len() >= 2 && p.len() <= 256 => p.len(),
            _ => continue,
        };
        let Some(data_idx) = items
            .iter()
            .position(|(k, t)| k == "data" && matches!(t, Tag::LongArray(_)))
        else {
            continue;
        };
        let bits = packed_bits(palette_len);
        let data = match &items[data_idx].1 {
            Tag::LongArray(v) => v,
            _ => unreachable!(),
        };
        if data.len() != longs_for(bits) {
            continue;
        }
        let mut indices = [0u16; VOL];
        if !unpack_indices(data, bits, &mut indices) {
            continue;
        }
        if indices.iter().any(|&i| i as usize >= palette_len) {
            continue;
        }
        if pack_indices(&indices, bits) != *data {
            continue;
        }
        items[data_idx] = (VPAQ.to_string(), Tag::Byte(0));
    }
}

// ---------------------------------------------------------------------------
// Heightmaps

#[derive(Clone, Default)]
struct HeightmapModel {
    masks: HashMap<String, u8>,
}

impl HeightmapModel {
    fn mask(&self, key: &str) -> u8 {
        self.masks.get(key).copied().unwrap_or(0)
    }
}

fn heightmap_rank(key: &str) -> Option<usize> {
    HEIGHTMAP_ORDER.iter().position(|k| *k == key)
}

fn is_air_key(key: &str) -> bool {
    matches!(
        key,
        "minecraft:air" | "minecraft:cave_air" | "minecraft:void_air"
    )
}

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

fn walk_blocks(doc: &nbt::Document, mut f: impl FnMut(usize, i32, &str)) -> bool {
    let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) else {
        return false;
    };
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
        let mut keys = Vec::with_capacity(palette.len());
        for entry in palette {
            let Some(key) = nbt::block_state_key(entry) else {
                return false;
            };
            keys.push(key);
        }

        match bc.get("data").and_then(Tag::as_long_array) {
            None => {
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

fn compute_heightmap_values(
    doc: &nbt::Document,
    model: &HeightmapModel,
) -> Option<[[i32; 256]; HEIGHTMAP_COUNT]> {
    let min_y = chunk_min_y(doc)?;
    let mut tops = [[min_y - 1; 256]; HEIGHTMAP_COUNT];
    let Some(sections) = doc.root.get("sections").and_then(Tag::as_list) else {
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

fn zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

fn encode_heightmap_residual(stored: &[u16; 256], computed: &[i32; 256]) -> Vec<u8> {
    let mut diff = [0i32; 256];
    let mut nonzero = 0usize;
    for col in 0..256 {
        diff[col] = stored[col] as i32 - computed[col];
        nonzero += (diff[col] != 0) as usize;
    }
    if nonzero == 0 {
        return Vec::new();
    }

    let mut sparse = Vec::new();
    sparse.push(RESIDUAL_SPARSE);
    put_var(&mut sparse, nonzero as u32);
    for (col, &d) in diff.iter().enumerate() {
        if d != 0 {
            sparse.push(col as u8);
            put_var(&mut sparse, zigzag(d));
        }
    }

    let mut rle = Vec::new();
    rle.push(RESIDUAL_RLE);
    let mut runs = Vec::new();
    let mut col = 0usize;
    while col < 256 {
        let d = diff[col];
        let start = col;
        col += 1;
        while col < 256 && diff[col] == d {
            col += 1;
        }
        runs.push((col - start, d));
    }
    put_var(&mut rle, runs.len() as u32);
    for (len, d) in runs {
        put_var(&mut rle, len as u32);
        put_var(&mut rle, zigzag(d));
    }

    let mut dense = Vec::with_capacity(1 + 256);
    dense.push(RESIDUAL_DENSE);
    for &d in &diff {
        put_var(&mut dense, zigzag(d));
    }

    if rle.len() < sparse.len() && rle.len() <= dense.len() {
        rle
    } else if dense.len() < sparse.len() {
        dense
    } else {
        sparse
    }
}

/// Rebuild one chunk's heightmap residual record exactly like
/// `codec::omit_heightmaps` (without mutating the document).
fn heightmap_record(
    doc: &nbt::Document,
    values: &[[i32; 256]; HEIGHTMAP_COUNT],
) -> Option<(u8, Vec<u8>, usize)> {
    let Tag::Compound(items) = doc.root.get("Heightmaps")? else {
        return None;
    };
    let mut last: Option<usize> = None;
    let mut canonical = true;
    for (key, _) in items {
        let Some(rank) = heightmap_rank(key) else {
            canonical = false;
            break;
        };
        if last.is_some_and(|prev| rank <= prev) {
            canonical = false;
            break;
        }
        last = Some(rank);
    }

    let mut occurrences = [0u8; HEIGHTMAP_COUNT];
    for (key, _) in items {
        if let Some(ty) = heightmap_rank(key) {
            occurrences[ty] += 1;
        }
    }

    let mut mask = 0u8;
    let mut positions = [0u8; HEIGHTMAP_COUNT];
    let mut stored = [None::<[u16; 256]>; HEIGHTMAP_COUNT];
    for (pos, (key, value)) in items.iter().enumerate() {
        if let Some(ty) = heightmap_rank(key) {
            if occurrences[ty] == 1 {
                if let Tag::LongArray(raw) = value {
                    if let Some(arr) = decode_heightmap_9(raw) {
                        mask |= 1 << ty;
                        positions[ty] = pos as u8;
                        stored[ty] = Some(arr);
                    }
                }
            }
        }
    }
    if mask == 0 {
        return None;
    }

    let mut record = Vec::new();
    if canonical {
        record.push(0);
    } else {
        record.push(1);
        for ty in 0..HEIGHTMAP_COUNT {
            if mask & (1 << ty) != 0 {
                record.push(positions[ty]);
            }
        }
    }

    let mut nonzero_mask = 0u8;
    let mut payloads = Vec::new();
    let mut mismatches = 0usize;
    for ty in 0..HEIGHTMAP_COUNT {
        if mask & (1 << ty) == 0 {
            continue;
        }
        let arr = stored[ty].expect("removed heightmap has stored values");
        let payload = encode_heightmap_residual(&arr, &values[ty]);
        if !payload.is_empty() {
            nonzero_mask |= 1 << ty;
            for (col, &v) in arr.iter().enumerate() {
                mismatches += (v as i32 != values[ty][col]) as usize;
            }
            payloads.push(payload);
        }
    }
    record.push(nonzero_mask);
    for payload in payloads {
        record.extend_from_slice(&payload);
    }
    Some((mask, record, mismatches))
}

fn train_heightmap_model(chunks: &[&region::RawChunk], threads: usize) -> HeightmapModel {
    let parts = parallel::map_indexed(chunks.len(), threads, |i| train_heightmap_chunk(chunks[i]));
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

// ---------------------------------------------------------------------------
// Light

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
    propagate_light(light, opacity)
}

fn compute_light_values(doc: &nbt::Document) -> Option<([Vec<u8>; LIGHT_TYPES], i32)> {
    let (min_y, ny, emission, opacity) = chunk_light_grid(doc)?;
    if ny == 0 {
        return Some(([Vec::new(), Vec::new()], min_y));
    }
    let block = compute_block_light(&opacity, &emission);
    let sky = compute_sky_light(&opacity, ny);
    Some(([block, sky], min_y))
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
    put_var(&mut sparse, nonzero as u32);
    for (i, &d) in diff.iter().enumerate() {
        if d != 0 {
            put_var(&mut sparse, i as u32);
            put_var(&mut sparse, zigzag(d));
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
    put_var(&mut rle, runs.len() as u32);
    for (len, d) in runs {
        put_var(&mut rle, len as u32);
        put_var(&mut rle, zigzag(d));
    }

    let mut dense = Vec::with_capacity(1 + LIGHT_VOXELS);
    dense.push(RESIDUAL_DENSE);
    for &d in &diff {
        put_var(&mut dense, zigzag(d));
    }

    (choose_light_payload(sparse, rle, dense), nonzero)
}

#[derive(Default, Clone)]
struct LightRecordOut {
    /// Per-type record: count, then (section index, field position) pairs, then
    /// the payloads. Empty when the type has no removable arrays.
    records: [Vec<u8>; LIGHT_TYPES],
    /// The exact combined record the packer writes (mask + both types).
    combined: Vec<u8>,
    arrays: [usize; LIGHT_TYPES],
    mismatches: [usize; LIGHT_TYPES],
    /// Mode counts per type: zero, sparse, RLE, dense.
    modes: [[usize; 4]; LIGHT_TYPES],
    mask: u8,
}

fn light_records(
    doc: &nbt::Document,
    values: &[Vec<u8>; LIGHT_TYPES],
    min_section_y: i32,
) -> Option<LightRecordOut> {
    let ys: Vec<i32> = doc
        .root
        .get("sections")
        .and_then(Tag::as_list)?
        .iter()
        .map(|section| section.get("Y").and_then(Tag::as_i64).map(|y| y as i32))
        .collect::<Option<Vec<_>>>()?;
    let sections = doc.root.get("sections").and_then(Tag::as_list)?;
    if sections.len() != ys.len() {
        return None;
    }

    let mut out = LightRecordOut::default();
    let mut fields: [Vec<(usize, usize)>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());
    let mut payloads: [Vec<u8>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());

    for (si, section) in sections.iter().enumerate() {
        let Tag::Compound(items) = section else {
            continue;
        };
        let mut counts = [0u8; LIGHT_TYPES];
        for (key, _) in items.iter() {
            if let Some(ty) = LIGHT_NAMES.iter().position(|name| *name == key) {
                counts[ty] += 1;
            }
        }
        let off = (ys[si] - min_section_y) as usize * LIGHT_VOXELS;
        if off + LIGHT_VOXELS > values[0].len() {
            return None;
        }
        for (pos, (key, value)) in items.iter().enumerate() {
            let Some(ty) = LIGHT_NAMES.iter().position(|name| *name == key) else {
                continue;
            };
            if counts[ty] != 1 {
                continue;
            }
            let Tag::ByteArray(raw) = value else {
                continue;
            };
            if raw.len() != LIGHT_ARRAY_BYTES {
                continue;
            }
            let (payload, changed) =
                encode_light_residual(raw, &values[ty][off..off + LIGHT_VOXELS]);
            fields[ty].push((si, pos));
            payloads[ty].extend_from_slice(&payload);
            out.mask |= 1 << ty;
            out.mismatches[ty] += changed;
            out.arrays[ty] += 1;
            let mode = match payload.first().copied().unwrap_or(0) {
                0 => 0,
                RESIDUAL_SPARSE => 1,
                RESIDUAL_RLE => 2,
                RESIDUAL_DENSE => 3,
                _ => 0,
            };
            out.modes[ty][mode] += 1;
        }
    }

    for ty in 0..LIGHT_TYPES {
        if fields[ty].is_empty() {
            continue;
        }
        let mut rec = Vec::new();
        put_var(&mut rec, fields[ty].len() as u32);
        for &(si, pos) in &fields[ty] {
            put_var(&mut rec, si as u32);
            put_var(&mut rec, pos as u32);
        }
        rec.extend_from_slice(&payloads[ty]);
        out.records[ty] = rec;
    }

    if out.mask != 0 {
        let mut rec = Vec::new();
        rec.push(out.mask);
        for ty in 0..LIGHT_TYPES {
            if out.mask & (1 << ty) == 0 {
                continue;
            }
            put_var(&mut rec, fields[ty].len() as u32);
            for &(si, pos) in &fields[ty] {
                put_var(&mut rec, si as u32);
                put_var(&mut rec, pos as u32);
            }
        }
        for ty in 0..LIGHT_TYPES {
            if out.mask & (1 << ty) != 0 {
                rec.extend_from_slice(&payloads[ty]);
            }
        }
        out.combined = rec;
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// Per-chunk skeleton extraction

#[derive(Default, Clone)]
struct ChunkStats {
    chunks: usize,
    nbt_bytes: usize,
    heightmap_records: usize,
    heightmap_mismatches: usize,
    light_arrays: [usize; LIGHT_TYPES],
    light_mismatches: [usize; LIGHT_TYPES],
    light_modes: [[usize; 4]; LIGHT_TYPES],
}

struct ChunkOut {
    cats: [Vec<u8>; SKEL_CATEGORIES],
    heightmap_residual: Vec<u8>,
    light_residual: [Vec<u8>; LIGHT_TYPES],
    light_combined: Vec<u8>,
    stats: ChunkStats,
}

impl Default for ChunkOut {
    fn default() -> Self {
        ChunkOut {
            cats: std::array::from_fn(|_| Vec::new()),
            heightmap_residual: Vec::new(),
            light_residual: std::array::from_fn(|_| Vec::new()),
            light_combined: Vec::new(),
            stats: ChunkStats::default(),
        }
    }
}

fn process_chunk(chunk: &region::RawChunk, model: &HeightmapModel) -> ChunkOut {
    let mut out = ChunkOut::default();
    out.stats.chunks = 1;
    out.stats.nbt_bytes = chunk.nbt.len();

    let parsed = nbt::parse(&chunk.nbt)
        .ok()
        .filter(|doc| nbt::write(doc) == chunk.nbt);
    let Some(mut doc) = parsed else {
        // The packer keeps an unparsable chunk as raw bytes in CAT_OTHER.
        out.cats[CAT_OTHER] = chunk.nbt.clone();
        return out;
    };

    // Compute from the original block data before the sentinel replaces it.
    let heightmap_values = compute_heightmap_values(&doc, model);
    let light_values = compute_light_values(&doc);

    if let Some(sections) = doc.root.get_mut("sections").and_then(Tag::as_list_mut) {
        sentinel_block_states(sections);
    }

    let (skel, ranges) = write_skeleton_categorized(&doc);
    let total: usize = ranges.iter().map(|r| r.len()).sum();
    debug_assert_eq!(
        total,
        skel.len(),
        "category ranges must cover the whole skeleton"
    );
    for (cat, ranges) in ranges.iter().enumerate() {
        let mut stream = Vec::new();
        for &(start, len) in ranges {
            stream.extend_from_slice(&skel[start as usize..start as usize + len as usize]);
        }
        out.cats[cat] = stream;
    }

    if let Some(values) = heightmap_values {
        if let Some((_mask, record, mismatches)) = heightmap_record(&doc, &values) {
            put_var(&mut out.heightmap_residual, record.len() as u32);
            out.heightmap_residual.extend_from_slice(&record);
            out.stats.heightmap_records = 1;
            out.stats.heightmap_mismatches = mismatches;
        }
    }

    if let Some((values, min_y)) = light_values {
        if let Some(light) = light_records(&doc, &values, min_y) {
            for ty in 0..LIGHT_TYPES {
                if !light.records[ty].is_empty() {
                    put_var(&mut out.light_residual[ty], light.records[ty].len() as u32);
                    out.light_residual[ty].extend_from_slice(&light.records[ty]);
                }
            }
            if !light.combined.is_empty() {
                put_var(&mut out.light_combined, light.combined.len() as u32);
                out.light_combined.extend_from_slice(&light.combined);
            }
            out.stats.light_arrays = light.arrays;
            out.stats.light_mismatches = light.mismatches;
            out.stats.light_modes = light.modes;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Measurement and reporting

#[derive(Clone)]
struct Row {
    dataset: String,
    region: String,
    stream: String,
    variant: String,
    raw: usize,
    coded: [usize; 5],
    ms: [f64; 5],
    field: Option<FieldMeas>,
    roundtrip: bool,
    note: String,
}

fn best_coder(coded: &[usize; 5]) -> (Coder, usize) {
    let mut best = 0usize;
    for i in 1..CODERS.len() {
        if coded[i] < coded[best] {
            best = i;
        }
    }
    (CODERS[best], coded[best])
}

/// Predictable skeleton fields get a field-aware model. The field coder is
/// only enabled where the stream has the matching NBT shape; everything else
/// stays on xz as the fallback.
fn field_kind(stream: &str, variant: &str) -> Option<FieldKind> {
    match stream {
        "palette" => Some(FieldKind::Palette),
        "biomes" => Some(FieldKind::Biomes),
        "heightmaps" if variant == "stored" => Some(FieldKind::Nbt),
        "block_entities" | "entities" | "other" => Some(FieldKind::Nbt),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct FieldMeas {
    bytes: usize,
    ms: f64,
    ok: bool,
}

fn best_for_row(r: &Row) -> (&'static str, usize) {
    let (coder, mut bytes) = best_coder(&r.coded);
    let mut name = coder.name();
    if let Some(f) = r.field {
        if f.ok && f.bytes < bytes {
            name = "field";
            bytes = f.bytes;
        }
    }
    (name, bytes)
}

fn measure(
    dataset: &str,
    region: &str,
    stream: &str,
    variant: &str,
    data: &[u8],
    note: String,
) -> Option<Row> {
    if data.is_empty() {
        return None;
    }
    let mut coded = [0usize; CODER_COUNT];
    let mut ms = [0f64; CODER_COUNT];
    let mut roundtrip = true;
    for (i, &coder) in CODERS.iter().enumerate() {
        let t0 = Instant::now();
        let z = encode(coder, data);
        ms[i] = t0.elapsed().as_secs_f64() * 1000.0;
        coded[i] = z.len();
        match decode(coder, &z, data.len()) {
            Ok(back) if back == data => {}
            Ok(_) => roundtrip = false,
            Err(_) => roundtrip = false,
        }
    }
    // Field-aware coder, when this stream has its structured shape. An encode
    // error means the model is not applicable and xz stays the fallback; a
    // decode failure or mismatch is a correctness failure and is reported.
    let field = field_kind(stream, variant).and_then(|kind| {
        let t0 = Instant::now();
        match fieldpaq::encode(kind, data) {
            Ok(z) => {
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                let ok = fieldpaq::decode(&z, data.len())
                    .map(|back| back == data)
                    .unwrap_or(false);
                Some(FieldMeas {
                    bytes: z.len(),
                    ms,
                    ok,
                })
            }
            Err(e) => {
                eprintln!("field model skipped for {stream}: {e}");
                None
            }
        }
    });
    Some(Row {
        dataset: dataset.into(),
        region: region.into(),
        stream: stream.into(),
        variant: variant.into(),
        raw: data.len(),
        coded,
        ms,
        field,
        roundtrip,
        note,
    })
}

const CODER_COUNT: usize = 5;

fn sum_rows(rows: &[&Row]) -> Option<([usize; CODER_COUNT], usize, bool)> {
    if rows.is_empty() {
        return None;
    }
    let mut coded = [0usize; CODER_COUNT];
    let mut raw = 0usize;
    let mut ok = true;
    for r in rows {
        raw += r.raw;
        ok &= r.roundtrip;
        for i in 0..CODER_COUNT {
            coded[i] += r.coded[i];
        }
    }
    Some((coded, raw, ok))
}

fn total_row(
    dataset: &str,
    region: &str,
    stream: &str,
    variant: &str,
    rows: &[&Row],
    note: &str,
) -> Option<Row> {
    let (coded, raw, roundtrip) = sum_rows(rows)?;
    Some(Row {
        dataset: dataset.into(),
        region: region.into(),
        stream: stream.into(),
        variant: variant.into(),
        raw,
        coded,
        ms: [0.0; CODER_COUNT],
        field: None,
        roundtrip,
        note: note.into(),
    })
}

fn category_indices() -> impl Iterator<Item = usize> {
    0..SKEL_CATEGORIES
}

fn build_dataset_rows(
    dataset: &str,
    region: &str,
    cats: &[Vec<u8>; SKEL_CATEGORIES],
    heightmap_residual: &[u8],
    light_residual: &[Vec<u8>; LIGHT_TYPES],
    light_combined: &[u8],
    stats: &ChunkStats,
) -> Vec<Row> {
    let mut rows = Vec::new();
    for cat in category_indices() {
        let note = format!("{} chunks", stats.chunks);
        if let Some(row) = measure(
            dataset,
            region,
            SKEL_CATEGORY_NAMES[cat],
            "stored",
            &cats[cat],
            note,
        ) {
            rows.push(row);
        }
    }

    let hm_note = format!(
        "{} records, {} mismatching columns",
        stats.heightmap_records, stats.heightmap_mismatches
    );
    if let Some(row) = measure(
        dataset,
        region,
        "heightmaps",
        "residual",
        heightmap_residual,
        hm_note,
    ) {
        rows.push(row);
    }

    for ty in 0..LIGHT_TYPES {
        let modes = stats.light_modes[ty];
        let note = format!(
            "{} arrays, {} mismatching nibbles, modes zero/sparse/rle/dense={}/{}/{}/{}",
            stats.light_arrays[ty],
            stats.light_mismatches[ty],
            modes[0],
            modes[1],
            modes[2],
            modes[3]
        );
        if let Some(row) = measure(
            dataset,
            region,
            ["block_light", "sky_light"][ty],
            "residual",
            &light_residual[ty],
            note,
        ) {
            rows.push(row);
        }
    }

    let combined_note = format!(
        "{} arrays total, cross-check against pack residual record",
        stats.light_arrays.iter().sum::<usize>()
    );
    if let Some(row) = measure(
        dataset,
        region,
        "light_combined",
        "residual",
        light_combined,
        combined_note,
    ) {
        rows.push(row);
    }
    rows
}

fn add_totals(dataset: &str, region: &str, rows: &mut Vec<Row>) {
    let owned: Vec<Row> = rows
        .iter()
        .filter(|r| r.dataset == dataset && r.region == region)
        .cloned()
        .collect();

    let stored: Vec<&Row> = owned.iter().filter(|r| r.variant == "stored").collect();
    if let Some(row) = total_row(
        dataset,
        region,
        "total_stored",
        "total",
        &stored,
        "sum of the eight stored categories",
    ) {
        rows.push(row);
    }

    let residual: Vec<&Row> = owned
        .iter()
        .filter(|r| r.variant == "residual" && r.stream != "light_combined")
        .collect();
    if let Some(row) = total_row(
        dataset,
        region,
        "total_residual",
        "total",
        &residual,
        "sum of heightmap + block-light + sky-light residuals",
    ) {
        rows.push(row);
    }

    // The archive representation: palette/biomes/block entities/entities/other
    // from the skeleton plus the three recomputed residual streams.
    let archive: Vec<&Row> = owned
        .iter()
        .filter(|r| {
            (r.variant == "stored"
                && !matches!(
                    r.stream.as_str(),
                    "heightmaps" | "block_light" | "sky_light"
                ))
                || (r.variant == "residual" && r.stream != "light_combined")
        })
        .collect();
    if let Some(row) = total_row(
        dataset,
        region,
        "archive_skeleton_equiv",
        "total",
        &archive,
        "stored non-omitted categories + recomputed residuals",
    ) {
        rows.push(row);
    }

    let light_stored: Vec<&Row> = owned
        .iter()
        .filter(|r| {
            r.variant == "stored" && matches!(r.stream.as_str(), "block_light" | "sky_light")
        })
        .collect();
    if let Some(row) = total_row(
        dataset,
        region,
        "light_stored_total",
        "total",
        &light_stored,
        "stored BlockLight + SkyLight categories",
    ) {
        rows.push(row);
    }

    let light_residual: Vec<&Row> = owned
        .iter()
        .filter(|r| {
            r.variant == "residual" && matches!(r.stream.as_str(), "block_light" | "sky_light")
        })
        .collect();
    if let Some(row) = total_row(
        dataset,
        region,
        "light_residual_total",
        "total",
        &light_residual,
        "BlockLight + SkyLight residual streams",
    ) {
        rows.push(row);
    }
}

fn write_csv(path: &Path, rows: &[Row]) -> io::Result<()> {
    let mut s = String::new();
    s.push_str(
        "dataset,region,stream,variant,raw_bytes,xz_bytes,zlib_bytes,paq_bytes,rle_bytes,\
         sparse_bytes,best_coder,best_bytes,xz_ms,zlib_ms,paq_ms,rle_ms,sparse_ms,\
         field_bytes,field_ms,field_ok,roundtrip,note\n",
    );
    for r in rows {
        let (best, best_bytes) = best_for_row(r);
        let field_bytes = r.field.map(|f| f.bytes.to_string()).unwrap_or_default();
        let field_ms = r.field.map(|f| format!("{:.3}", f.ms)).unwrap_or_default();
        let field_ok = match r.field {
            Some(f) if f.ok => "ok",
            Some(_) => "FAIL",
            None => "-",
        };
        s.push_str(&format!(
            "{},{},{},{},{},{},{},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3},{:.3},{},{},{},{},{}\n",
            r.dataset,
            r.region,
            r.stream,
            r.variant,
            r.raw,
            r.coded[0],
            r.coded[1],
            r.coded[2],
            r.coded[3],
            r.coded[4],
            best,
            best_bytes,
            r.ms[0],
            r.ms[1],
            r.ms[2],
            r.ms[3],
            r.ms[4],
            field_bytes,
            field_ms,
            field_ok,
            if r.roundtrip { "ok" } else { "FAIL" },
            r.note.replace(',', ";"),
        ));
    }
    fs::write(path, s)
}

fn human(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.2} MB", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.1} KB", n as f64 / 1e3)
    } else {
        format!("{n} B")
    }
}

fn print_dataset(rows: &[Row], dataset: &str, region: &str) {
    let selected: Vec<&Row> = rows
        .iter()
        .filter(|r| r.dataset == dataset && r.region == region)
        .collect();
    if selected.is_empty() {
        return;
    }
    println!("\n=== {dataset} / {region} ===");
    println!(
        "{:<20} {:>8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}  {:<7} {:>10} {}",
        "stream",
        "variant",
        "raw",
        "xz",
        "zlib",
        "paq",
        "rle",
        "sparse",
        "field",
        "best",
        "winner",
        "roundtrip"
    );
    for r in &selected {
        let (best, best_bytes) = best_for_row(r);
        println!(
            "{:<20} {:>8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}  {:<7} {:>10} {}",
            r.stream,
            r.variant,
            human(r.raw),
            human(r.coded[0]),
            human(r.coded[1]),
            human(r.coded[2]),
            human(r.coded[3]),
            human(r.coded[4]),
            match r.field {
                Some(f) if f.ok => human(f.bytes),
                Some(_) => "FAIL".to_string(),
                None => "-".to_string(),
            },
            best,
            human(best_bytes),
            if r.roundtrip { "" } else { "ROUNDTRIP FAIL" }
        );
    }
}

fn expand_inputs(args: &[String]) -> io::Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    for arg in args {
        let path = PathBuf::from(arg);
        if path.is_dir() {
            let mut files: Vec<PathBuf> = fs::read_dir(&path)?
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == "mca"))
                .collect();
            files.sort();
            out.extend(files);
        } else {
            out.push(path);
        }
    }
    if out.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "no region files selected",
        ));
    }
    Ok(out)
}

fn region_label(path: &Path) -> String {
    path.file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("region")
        .trim_end_matches(".mca")
        .to_string()
}

fn usage() -> ! {
    eprintln!(
        "skelbench -- compare skeleton category coders\n\
         \n\
         USAGE:\n\
         \x20 skelbench [--threads N] [--csv PATH] [--dump-dir DIR] <region-dir|file.mca>...\n\
         \n\
         Each category stream is compressed with xz -9e, zlib -9, generic PAQ,\n\
         PackBits RLE and sparse exceptions, plus a field-aware PAQ model for\n\
         palette, biomes and the other NBT categories. Every stream is decoded\n\
         again and compared; the CSV records the 0-mismatch result and which\n\
         coder won each field. Stored heightmap/light fields and recomputed\n\
         heightmap/light residuals are both measured.\n"
    );
    std::process::exit(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(coder: Coder, data: &[u8]) {
        let coded = encode(coder, data);
        let back = decode(coder, &coded, data.len()).expect("decode");
        assert_eq!(back, data, "{} roundtrip", coder.name());
    }

    #[test]
    fn simple_coders_roundtrip() {
        let cases: Vec<Vec<u8>> = vec![
            Vec::new(),
            vec![0; 300],
            vec![7; 1],
            (0..=255u8).collect(),
            b"aaaabbbbccccddddeeeeffff".to_vec(),
            (0..1000u32).map(|i| ((i * 37) % 251) as u8).collect(),
            vec![0, 0, 1, 0, 0, 0, 2, 2, 2, 2, 0, 0],
        ];
        for data in cases {
            roundtrip(Coder::Rle, &data);
            roundtrip(Coder::Sparse, &data);
        }
    }

    #[test]
    fn rle_does_not_touch_short_literal_boundary() {
        let data: Vec<u8> = (0..=255u8).cycle().take(128).collect();
        roundtrip(Coder::Rle, &data);
    }
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut threads = parallel::available();
    let mut csv = None::<PathBuf>;
    let mut dump_dir = None::<PathBuf>;
    let mut inputs = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => usage(),
            "--threads" => {
                i += 1;
                let v = args.get(i).unwrap_or_else(|| usage());
                threads = v.parse().unwrap_or_else(|_| usage());
            }
            "--csv" => {
                i += 1;
                csv = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
            }
            "--dump-dir" => {
                i += 1;
                dump_dir = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
            }
            s if s.starts_with('-') => {
                eprintln!("error: unknown option {s}");
                usage();
            }
            s => inputs.push(s.to_string()),
        }
        i += 1;
    }
    if inputs.is_empty() {
        usage();
    }
    let paths = expand_inputs(&inputs)?;

    let t0 = Instant::now();
    let mut raw_regions = Vec::with_capacity(paths.len());
    for path in &paths {
        eprintln!("reading {}", path.display());
        raw_regions.push((region_label(path), region::read_region(path)?));
    }

    let all_chunks: Vec<&region::RawChunk> = raw_regions
        .iter()
        .flat_map(|(_, r)| r.chunks.iter())
        .collect();
    eprintln!("training heightmap model on {} chunks", all_chunks.len());
    let model = train_heightmap_model(&all_chunks, threads);

    let mut rows: Vec<Row> = Vec::new();
    let mut all_cats: [Vec<u8>; SKEL_CATEGORIES] = std::array::from_fn(|_| Vec::new());
    let mut all_hm_res = Vec::new();
    let mut all_light_res: [Vec<u8>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());
    let mut all_light_combined = Vec::new();
    let mut all_stats = ChunkStats::default();

    for (label, raw) in &raw_regions {
        eprintln!("processing {} ({} chunks)", label, raw.chunks.len());
        let outs = parallel::map_indexed(raw.chunks.len(), threads, |i| {
            process_chunk(&raw.chunks[i], &model)
        });

        let mut cats: [Vec<u8>; SKEL_CATEGORIES] = std::array::from_fn(|_| Vec::new());
        let mut hm_res = Vec::new();
        let mut light_res: [Vec<u8>; LIGHT_TYPES] = std::array::from_fn(|_| Vec::new());
        let mut light_combined = Vec::new();
        let mut stats = ChunkStats::default();

        for out in outs {
            for cat in 0..SKEL_CATEGORIES {
                cats[cat].extend_from_slice(&out.cats[cat]);
            }
            hm_res.extend_from_slice(&out.heightmap_residual);
            for ty in 0..LIGHT_TYPES {
                light_res[ty].extend_from_slice(&out.light_residual[ty]);
            }
            light_combined.extend_from_slice(&out.light_combined);
            stats.chunks += out.stats.chunks;
            stats.nbt_bytes += out.stats.nbt_bytes;
            stats.heightmap_records += out.stats.heightmap_records;
            stats.heightmap_mismatches += out.stats.heightmap_mismatches;
            for ty in 0..LIGHT_TYPES {
                stats.light_arrays[ty] += out.stats.light_arrays[ty];
                stats.light_mismatches[ty] += out.stats.light_mismatches[ty];
                for mode in 0..4 {
                    stats.light_modes[ty][mode] += out.stats.light_modes[ty][mode];
                }
            }
        }

        for cat in 0..SKEL_CATEGORIES {
            all_cats[cat].extend_from_slice(&cats[cat]);
        }
        all_hm_res.extend_from_slice(&hm_res);
        for ty in 0..LIGHT_TYPES {
            all_light_res[ty].extend_from_slice(&light_res[ty]);
        }
        all_light_combined.extend_from_slice(&light_combined);
        all_stats.chunks += stats.chunks;
        all_stats.nbt_bytes += stats.nbt_bytes;
        all_stats.heightmap_records += stats.heightmap_records;
        all_stats.heightmap_mismatches += stats.heightmap_mismatches;
        for ty in 0..LIGHT_TYPES {
            all_stats.light_arrays[ty] += stats.light_arrays[ty];
            all_stats.light_mismatches[ty] += stats.light_mismatches[ty];
            for mode in 0..4 {
                all_stats.light_modes[ty][mode] += stats.light_modes[ty][mode];
            }
        }

        let before = rows.len();
        rows.extend(build_dataset_rows(
            label,
            label,
            &cats,
            &hm_res,
            &light_res,
            &light_combined,
            &stats,
        ));
        add_totals(label, label, &mut rows);
        eprintln!(
            "{}: {} chunks, {} stored skeleton, {} heightmap residual, {} light residual",
            label,
            stats.chunks,
            human(cats.iter().map(Vec::len).sum()),
            human(hm_res.len()),
            human(light_res.iter().map(Vec::len).sum())
        );
        for r in &rows[before..] {
            if !r.roundtrip {
                eprintln!("roundtrip FAILED for {} / {}", r.dataset, r.stream);
            }
        }
    }

    eprintln!("measuring concatenated all-region streams");
    rows.extend(build_dataset_rows(
        "all",
        "all",
        &all_cats,
        &all_hm_res,
        &all_light_res,
        &all_light_combined,
        &all_stats,
    ));
    add_totals("all", "all", &mut rows);

    if let Some(dir) = &dump_dir {
        fs::create_dir_all(dir)?;
        let dump = |name: &str, data: &[u8]| -> io::Result<()> {
            if !data.is_empty() {
                fs::write(dir.join(format!("all__{name}.bin")), data)?;
            }
            Ok(())
        };
        for cat in 0..SKEL_CATEGORIES {
            dump(
                &format!("{}__stored", SKEL_CATEGORY_NAMES[cat]),
                &all_cats[cat],
            )?;
        }
        dump("heightmaps__residual", &all_hm_res)?;
        dump("block_light__residual", &all_light_res[0])?;
        dump("sky_light__residual", &all_light_res[1])?;
        dump("light_combined__residual", &all_light_combined)?;
        eprintln!("dumped raw streams to {}", dir.display());
    }

    if let Some(path) = &csv {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        write_csv(path, &rows)?;
        eprintln!("wrote {}", path.display());
    }

    print_dataset(&rows, "all", "all");

    let field_fail = rows.iter().any(|r| matches!(r.field, Some(f) if !f.ok));
    let any_fail = rows.iter().any(|r| !r.roundtrip) || field_fail;
    eprintln!(
        "\n{} chunks, {} NBT bytes, {} rows, {} elapsed{}{}",
        all_stats.chunks,
        human(all_stats.nbt_bytes),
        rows.len(),
        t0.elapsed().as_secs_f64(),
        if any_fail {
            ", ROUNDTRIP FAILURES"
        } else {
            ", all coders round-tripped"
        },
        if csv.is_some() { "" } else { " (no --csv)" }
    );
    if any_fail {
        std::process::exit(1);
    }
    Ok(())
}
