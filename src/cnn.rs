//! Full per-voxel causal CNN codec (1x32, 3x3x3, 13 causal taps).
//!
//! Deterministic integer inference: int8 weights, int64 accumulators, and a
//! fixed-point softmax table. No floating point is used on the decode path, so
//! the same archive decodes identically on any target.
//!
//! The model artifact is `assets/cnn_1x32.bin`, produced by
//! `scripts/train_cnn.py` (default: 512 terrain-dense chunks, 5 epochs, then
//! int8 quantization); the 71-name vocabulary is `assets/cnn_vocab.txt`. The coder uses the existing binary range coder: each
//! 71-symbol token is coded as a 7-bit binary search over [0,128).

use crate::greedy::{idx, VOL};
use crate::range::{RangeDecoder, RangeEncoder};

const SEC: usize = 16;
const V: usize = 71;
const E: usize = 32;
const T: usize = 13;
const COUT: usize = 32;
const NPAD: usize = 80;

const ARTIFACT: &[u8] = include_bytes!("../assets/cnn_1x32.bin");

/// The 13 causal taps in the same raster order as the training mask:
/// earlier depth, then same-depth earlier height, then same-row earlier x.
const TAPS: [(isize, isize, isize); T] = [
    (-1, -1, -1),
    (-1, -1, 0),
    (-1, -1, 1),
    (-1, 0, -1),
    (-1, 0, 0),
    (-1, 0, 1),
    (-1, 1, -1),
    (-1, 1, 0),
    (-1, 1, 1),
    (0, -1, -1),
    (0, -1, 0),
    (0, -1, 1),
    (0, 0, -1),
];

#[derive(Clone)]
pub struct Model {
    sm: i64,
    /// Extra right shift applied to the softmax scale. Lets `sm` stay a
    /// positive integer for models whose quantisation scales multiply to
    /// less than 2^-24; v1 artifacts store 0 here, preserving their decode.
    sm_shift: u32,
    inv_ln2: i64,
    exp2: Vec<u32>,
    emb: Vec<i8>,
    conv: Vec<i8>,
    cb: Vec<i32>,
    out: Vec<i8>,
    ob: Vec<i64>,
}

impl Model {
    fn parse_from(b: &[u8]) -> Option<Model> {
        if b.len() != ARTIFACT.len() || &b[0..4] != b"CNNC" || b[4] != 1 {
            return None;
        }
        let mut p = 5usize;
        let u32_at = |p: &mut usize| -> Option<u32> {
            let v = u32::from_le_bytes(b.get(*p..*p + 4)?.try_into().ok()?);
            *p += 4;
            Some(v)
        };
        let v = u32_at(&mut p)? as usize;
        let e = u32_at(&mut p)? as usize;
        let t = u32_at(&mut p)? as usize;
        let cout = u32_at(&mut p)? as usize;
        let npad = u32_at(&mut p)? as usize;
        let reserved = u32_at(&mut p)?;
        let sm_shift = reserved & 0xff;
        if (v, e, t, cout, npad) != (V, E, T, COUT, NPAD) || sm_shift > 63 {
            return None;
        }
        let sm = i64::from_le_bytes(b.get(p..p + 8)?.try_into().ok()?);
        p += 8;
        let inv_ln2 = i64::from_le_bytes(b.get(p..p + 8)?.try_into().ok()?);
        p += 8;
        if sm <= 0 || inv_ln2 <= 0 {
            return None;
        }
        let mut exp2 = Vec::with_capacity(257);
        for _ in 0..257 {
            exp2.push(u32::from_le_bytes(b.get(p..p + 4)?.try_into().ok()?));
            p += 4;
        }
        let emb = b.get(p..p + V * E)?
            .iter()
            .map(|&b| b as i8)
            .collect();
        p += V * E;
        let conv = b.get(p..p + T * E * COUT)?
            .iter()
            .map(|&b| b as i8)
            .collect();
        p += T * E * COUT;
        let mut cb = Vec::with_capacity(COUT);
        for _ in 0..COUT {
            cb.push(i32::from_le_bytes(b.get(p..p + 4)?.try_into().ok()?));
            p += 4;
        }
        let out = b.get(p..p + COUT * NPAD)?
            .iter()
            .map(|&b| b as i8)
            .collect();
        p += COUT * NPAD;
        let mut ob = Vec::with_capacity(NPAD);
        for _ in 0..NPAD {
            ob.push(i64::from_le_bytes(b.get(p..p + 8)?.try_into().ok()?));
            p += 8;
        }
        Some(Model { sm, sm_shift, inv_ln2, exp2, emb, conv, cb, out, ob })
    }
    fn parse() -> Model {
        Self::parse_from(ARTIFACT).expect("embedded CNN model")
    }

    /// Logits for the voxel at (x,y,z), from the tokens already decoded in the
    /// 13 causal taps. Out-of-range taps contribute a zero embedding, matching
    /// the training conv's zero padding.
    fn logits(&self, tokens: &[u8; VOL], x: usize, y: usize, z: usize) -> [i64; V] {
        let mut acc = [0i64; COUT];
        for (t, &(dd, dh, dw)) in TAPS.iter().enumerate() {
            let ny = y as isize + dd;
            let nz = z as isize + dh;
            let nx = x as isize + dw;
            let pad = nz < 0 || ny < 0 || nx < 0 || nz >= SEC as isize || ny >= SEC as isize || nx >= SEC as isize;
            let tok = if pad { 0 } else { tokens[idx(nx as usize, ny as usize, nz as usize)] as usize };
            for ci in 0..E {
                let xv = if pad { 0i64 } else { self.emb[tok * E + ci] as i64 };
                let base = (t * E + ci) * COUT;
                for co in 0..COUT {
                    acc[co] += xv * self.conv[base + co] as i64;
                }
            }
        }
        for co in 0..COUT {
            acc[co] += self.cb[co] as i64;
            if acc[co] < 0 {
                acc[co] = 0;
            }
        }
        let mut logits = [0i64; V];
        for n in 0..V {
            let mut s = self.ob[n];
            for co in 0..COUT {
                s += acc[co] * self.out[co * NPAD + n] as i64;
            }
            logits[n] = s;
        }
        logits
    }

    /// Prefix sums of the 71 fixed-point probabilities over [0,128).
    fn prefix(&self, logits: &[i64; V]) -> [u64; 129] {
        let max = *logits.iter().max().unwrap();
        let mut prefix = [0u64; 129];
        for n in 0..V {
            let d = (max - logits[n]) as i128;
            let y = (d * self.sm as i128 * self.inv_ln2 as i128) >> (24 + self.sm_shift);
            let k = (y.min(1i128 << 56) >> 16) as i64;
            let frac = (y & 0xffff) as u32;
            let f = (frac >> 8) as usize;
            let lo = (frac & 0xff) as u64;
            let mut p = 0u64;
            if k <= 30 {
                let base = (1u64 << 30) >> k;
                let a = self.exp2[f] as u64;
                let b = self.exp2[f + 1] as u64;
                let tv = (a * (256 - lo) + b * lo) >> 8;
                p = (base * tv) >> 16;
            }
            if p == 0 {
                p = 1;
            }
            prefix[n + 1] = prefix[n] + p;
        }
        for n in V..128 {
            prefix[n + 1] = prefix[n];
        }
        prefix
    }

    #[inline]
    fn prob0(prefix: &[u64; 129], lo: usize, hi: usize) -> i32 {
        let mid = (lo + hi) >> 1;
        let s0 = prefix[mid] - prefix[lo];
        let s1 = prefix[hi] - prefix[mid];
        if s0 == 0 {
            return 1;
        }
        if s1 == 0 {
            return 4095;
        }
        ((s0 * 4096 / (s0 + s1)).clamp(1, 4095)) as i32
    }
}

use std::sync::OnceLock;
static MODEL: OnceLock<Model> = OnceLock::new();
fn model() -> &'static Model {
    MODEL.get_or_init(Model::parse)
}

/// Local-palette prefix: p_local[i] = p_global[map[i]] split over the local
/// entries by `freq[i]`, where `group[g]` is the sum of the frequencies of all
/// local entries mapping to global token `g`.
fn local_prefix(gpre: &[u64; 129], palette_len: usize, map: &[u8; 256],
                freq: &[u16; 256], group: &[u32; 256]) -> [u64; 257] {
    let mut lp = [0u64; 257];
    for i in 0..palette_len {
        let g = map[i] as usize;
        let p = gpre[g + 1] - gpre[g];
        let w = freq[i] as u64;
        let gw = group[g] as u64;
        let share = if w == 0 || gw == 0 {
            0
        } else {
            (p * w / gw).max(1)
        };
        lp[i + 1] = lp[i] + share;
    }
    for i in palette_len..256 {
        lp[i + 1] = lp[i];
    }
    lp
}

#[inline]
fn enc_bit(enc: &mut RangeEncoder, bit: u8) {
    enc.encode(bit, 2048);
}

#[inline]
fn dec_bit(dec: &mut RangeDecoder) -> u8 {
    dec.decode(2048)
}

fn enc_bits12(enc: &mut RangeEncoder, v: u32) {
    for b in (0..12).rev() {
        enc_bit(enc, ((v >> b) & 1) as u8);
    }
}

fn dec_bits12(dec: &mut RangeDecoder) -> u32 {
    let mut v = 0u32;
    for _ in 0..12 {
        v = (v << 1) | dec_bit(dec) as u32;
    }
    v
}

/// Entries whose global token is shared by more than one local palette entry.
fn duplicate_entries(palette_len: usize, map: &[u8; 256]) -> (Vec<usize>, [u16; 256]) {
    let mut gsize = [0u16; 256];
    for i in 0..palette_len {
        let g = map[i] as usize;
        gsize[g] = gsize[g].saturating_add(1);
    }
    let dups = (0..palette_len)
        .filter(|&i| gsize[map[i] as usize] > 1)
        .collect();
    (dups, gsize)
}

fn build_groups(palette_len: usize, map: &[u8; 256], freq: &[u16; 256]) -> [u32; 256] {
    let mut group = [0u32; 256];
    for i in 0..palette_len {
        group[map[i] as usize] += freq[i] as u32;
    }
    group
}

#[inline]
fn tree_prob(prefix: &[u64], lo: usize, hi: usize) -> i32 {
    let mid = (lo + hi) >> 1;
    let s0 = prefix[mid] - prefix[lo];
    let s1 = prefix[hi] - prefix[mid];
    if s0 == 0 { 1 }
    else if s1 == 0 { 4095 }
    else { (s0 * 4096 / (s0 + s1)).clamp(1, 4095) as i32 }
}

fn encode_tree(prefix: &[u64], sym: usize, enc: &mut RangeEncoder) {
    let (mut lo, mut hi) = (0usize, 256usize);
    for _ in 0..8 {
        let mid = (lo + hi) >> 1;
        let bit = if sym >= mid { 1u8 } else { 0u8 };
        enc.encode(bit, tree_prob(prefix, lo, hi));
        if bit == 0 { hi = mid; } else { lo = mid; }
    }
}

fn decode_tree(prefix: &[u64], dec: &mut RangeDecoder) -> usize {
    let (mut lo, mut hi) = (0usize, 256usize);
    for _ in 0..8 {
        let mid = (lo + hi) >> 1;
        let bit = dec.decode(tree_prob(prefix, lo, hi));
        if bit == 0 { hi = mid; } else { lo = mid; }
    }
    lo
}

/// Encode a section's local palette indices. `map[i]` is the global-name token
/// used by the model for local index `i`. Duplicate global tokens get a
/// per-section frequency table when that is smaller than the uniform split.
pub fn encode_section_with(m: &Model, indices: &[u8; VOL], palette_len: usize,
                          map: &[u8; 256], enc: &mut RangeEncoder) {
    assert!(palette_len <= 256);
    let mut counts = [0u16; 256];
    for &s in indices.iter() {
        counts[s as usize] = counts[s as usize].saturating_add(1);
    }
    let (dups, gsize) = duplicate_entries(palette_len, map);
    let mut freq = [0u16; 256];
    if dups.is_empty() {
        for i in 0..palette_len { freq[i] = 1; }
    } else {
        let mut gtotal = [0u32; 256];
        for i in 0..palette_len {
            gtotal[map[i] as usize] += counts[i] as u32;
        }
        let mut uniform = 0.0f64;
        let mut adaptive = 0.0f64;
        for i in 0..palette_len {
            let g = map[i] as usize;
            if gsize[g] <= 1 { continue; }
            let c = counts[i] as u32;
            if c == 0 { continue; }
            let total = gtotal[g];
            uniform += c as f64 * (gsize[g] as f64).log2();
            adaptive -= c as f64 * (c as f64 / total as f64).log2();
        }
        let used = dups.iter().filter(|&&i| counts[i] > 0).count();
        let table = 1.0 + dups.len() as f64 + 12.0 * used as f64;
        let use_adaptive = adaptive + table < uniform + 1.0;
        enc_bit(enc, use_adaptive as u8);
        if use_adaptive {
            for &i in &dups {
                enc_bit(enc, (counts[i] > 0) as u8);
            }
            for &i in &dups {
                if counts[i] > 0 {
                    enc_bits12(enc, (counts[i] - 1) as u32);
                }
            }
            for i in 0..palette_len {
                freq[i] = if gsize[map[i] as usize] > 1 { counts[i] } else { 1 };
            }
        } else {
            for i in 0..palette_len { freq[i] = 1; }
        }
    }
    let group = build_groups(palette_len, map, &freq);
    let mut glob = [0u8; VOL];
    for i in 0..VOL { glob[i] = map[indices[i] as usize]; }
    for y in 0..SEC {
        for z in 0..SEC {
            for x in 0..SEC {
                let logits = m.logits(&glob, x, y, z);
                let gpre = m.prefix(&logits);
                let lp = local_prefix(&gpre, palette_len, map, &freq, &group);
                let sym = indices[idx(x, y, z)] as usize;
                encode_tree(&lp, sym, enc);
            }
        }
    }
}

pub fn encode_section_local(indices: &[u8; VOL], palette_len: usize, map: &[u8; 256],
                            enc: &mut RangeEncoder) {
    encode_section_with(&model(), indices, palette_len, map, enc);
}

/// Decode a section's local palette indices. The model input is the global-name
/// token for the already-decoded local index.
pub fn decode_section_with(m: &Model, dec: &mut RangeDecoder, palette_len: usize,
                          map: &[u8; 256]) -> Option<[u8; VOL]> {
    if palette_len > 256 { return None; }
    let (dups, gsize) = duplicate_entries(palette_len, map);
    let mut freq = [0u16; 256];
    if !dups.is_empty() {
        let mode = dec_bit(dec);
        if mode != 0 {
            let mut used = [false; 256];
            for &i in &dups {
                used[i] = dec_bit(dec) != 0;
            }
            for &i in &dups {
                if used[i] {
                    let c = dec_bits12(dec) + 1;
                    if c > VOL as u32 {
                        return None;
                    }
                    freq[i] = c as u16;
                }
            }
            for i in 0..palette_len {
                if gsize[map[i] as usize] <= 1 {
                    freq[i] = 1;
                }
            }
        } else {
            for i in 0..palette_len { freq[i] = 1; }
        }
    } else {
        for i in 0..palette_len { freq[i] = 1; }
    }
    let group = build_groups(palette_len, map, &freq);
    let mut glob = [0u8; VOL];
    let mut out = [0u8; VOL];
    for y in 0..SEC {
        for z in 0..SEC {
            for x in 0..SEC {
                let logits = m.logits(&glob, x, y, z);
                let gpre = m.prefix(&logits);
                let lp = local_prefix(&gpre, palette_len, map, &freq, &group);
                let sym = decode_tree(&lp, dec);
                if sym >= palette_len { return None; }
                out[idx(x, y, z)] = sym as u8;
                glob[idx(x, y, z)] = map[sym];
            }
        }
    }
    Some(out)
}

pub fn decode_section_local(dec: &mut RangeDecoder, palette_len: usize,
                            map: &[u8; 256]) -> Option<[u8; VOL]> {
    decode_section_with(&model(), dec, palette_len, map)
}

/// Global-token helpers (tests and the 71-class model path).
pub fn encode_section(tokens: &[u8; VOL], enc: &mut RangeEncoder) {
    let mut map = [0u8; 256];
    for i in 0..V { map[i] = i as u8; }
    encode_section_local(tokens, V, &map, enc);
}

pub fn decode_section(dec: &mut RangeDecoder) -> Option<[u8; VOL]> {
    let mut map = [0u8; 256];
    for i in 0..V { map[i] = i as u8; }
    decode_section_local(dec, V, &map)
}

/// Global-name token for a block name, from the shipped 71-name vocabulary.
pub fn global_id(name: &str) -> Option<u8> {
    if name.is_empty() {
        return Some(0);
    }
    static MAP: OnceLock<std::collections::HashMap<&'static str, u8>> = OnceLock::new();
    let m = MAP.get_or_init(|| {
        include_str!("../assets/cnn_vocab.txt")
            .lines()
            .enumerate()
            .map(|(i, n)| (n, i as u8))
            .collect()
    });
    m.get(name).copied()
}

pub fn air_id() -> u8 {
    global_id("minecraft:air").unwrap_or(1)
}

/// Sum of the 71 fixed-point probabilities over a section. Used to check that
/// the GPU int8 kernel reproduces the CPU path exactly.
pub fn prob_sum(tokens: &[u8; VOL]) -> u64 {
    let m = model();
    let mut total = 0u64;
    for y in 0..SEC {
        for z in 0..SEC {
            for x in 0..SEC {
                let logits = m.logits(tokens, x, y, z);
                let pre = m.prefix(&logits);
                total = total.wrapping_add(pre[V]);
            }
        }
    }
    total
}

/// Ideal code length of the fixed-point probabilities, before the 12-bit tree
/// and range coder. Used to separate model loss from coder loss.
pub fn ideal_bits(tokens: &[u8; VOL]) -> f64 {
    let m = model();
    let mut bits = 0.0;
    for y in 0..SEC {
        for z in 0..SEC {
            for x in 0..SEC {
                let logits = m.logits(tokens, x, y, z);
                let pre = m.prefix(&logits);
                let total = pre[V] as f64;
                let sym = tokens[idx(x, y, z)] as usize;
                let p = (pre[sym + 1] - pre[sym]) as f64;
                bits += -(p / total).log2();
            }
        }
    }
    bits
}

/// A self-contained set of int8 models. Pack format: `CNNP`, a little-endian
/// u32 count, then `count` copies of the fixed-size `CNNC` artifact.
pub struct ModelPack {
    pub models: Vec<Model>,
    pub hash: u64,
}

impl ModelPack {
    pub fn from_bytes(b: &[u8]) -> Option<ModelPack> {
        if b.len() < 8 || &b[..4] != b"CNNP" { return None; }
        let n = u32::from_le_bytes(b[4..8].try_into().ok()?) as usize;
        let rec = ARTIFACT.len();
        if n == 0 || n > 256 || b.len() != 8 + n.checked_mul(rec)? { return None; }
        let mut models = Vec::with_capacity(n);
        for i in 0..n {
            let off = 8 + i * rec;
            models.push(Model::parse_from(&b[off..off + rec])?);
        }
        Some(ModelPack { models, hash: pack_hash(b) })
    }

    pub fn load(path: &std::path::Path) -> std::io::Result<ModelPack> {
        let b = std::fs::read(path)?;
        ModelPack::from_bytes(&b).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid CNN model pack")
        })
    }
}

pub fn pack_hash(b: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// The embedded single model as an owned pack (the default when no external
/// pack is supplied).
/// The embedded single model serialized in `CNNP` pack form.
pub fn single_pack_bytes() -> Vec<u8> {
    let mut b = Vec::with_capacity(8 + ARTIFACT.len());
    b.extend_from_slice(b"CNNP");
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(ARTIFACT);
    b
}

pub fn single_pack_owned() -> ModelPack {
    ModelPack { models: vec![model().clone()], hash: pack_hash(ARTIFACT) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range::{RangeDecoder, RangeEncoder};

    #[test]
    fn malformed_model_pack_is_rejected() {
        let good = single_pack_bytes();
        assert!(ModelPack::from_bytes(&good).is_some());

        let mut bad_magic = good.clone();
        bad_magic[8] = b'X';
        assert!(ModelPack::from_bytes(&bad_magic).is_none());

        let mut bad_shift = good.clone();
        bad_shift[8 + 25] = 0xff; // reserved low byte is sm_shift
        assert!(ModelPack::from_bytes(&bad_shift).is_none());

        let mut empty = b"CNNP".to_vec();
        empty.extend_from_slice(&0u32.to_le_bytes());
        assert!(ModelPack::from_bytes(&empty).is_none());
    }

    #[test]
    #[ignore]
    fn real_section_size() {
        let Ok(data) = std::fs::read("/tmp/val_tokens.u8") else { return };
        let n = data.len() / VOL;
        let mut total = 0usize;
        for s in 0..n {
            let mut t = [0u8; VOL];
            t.copy_from_slice(&data[s * VOL..(s + 1) * VOL]);
            let mut enc = RangeEncoder::new();
            encode_section(&t, &mut enc);
            total += enc.finish().len();
        }
        eprintln!("{} sections: {} bytes, {:.5} b/vox", n, total, total as f64 * 8.0 / (n * VOL) as f64);
    }


    #[test]
    #[ignore]
    fn debug_voxel0() {
        let Ok(data) = std::fs::read("/tmp/val_tokens.u8") else { return };
        let mut t = [0u8; VOL];
        t.copy_from_slice(&data[..VOL]);
        let m = model();
        let lg = m.logits(&t, 0, 0, 0);
        println!("cpu 000 lg {:?}", &lg[..4]);
        for &(x,y,z) in &[(1,0,0),(0,1,0),(0,0,1)] {
            let lg = m.logits(&t, x, y, z);
            println!("cpu {} {} {} lg {:?}", x, y, z, &lg[..4]);
        }
        let pre = m.prefix(&lg);
        println!("cpu sum {}", pre[V]);
    }

    #[test]
    #[ignore]
    fn chunk_size() {
        let Ok(data) = std::fs::read("/tmp/val_tokens.u8") else { return };
        let nsec = data.len() / VOL;
        let nchunk = nsec / 24;
        let mut total = 0usize;
        for c in 0..nchunk {
            let mut enc = RangeEncoder::new();
            for s in 0..24 {
                let mut t = [0u8; VOL];
                let off = (c * 24 + s) * VOL;
                t.copy_from_slice(&data[off..off + VOL]);
                encode_section(&t, &mut enc);
            }
            total += enc.finish().len();
        }
        println!("{} chunks: {} bytes, {:.5} b/vox", nchunk, total,
                 total as f64 * 8.0 / (nchunk * 24 * VOL) as f64);
    }

    #[test]
    #[ignore]
    fn fixed_point_ideal() {
        let Ok(data) = std::fs::read("/tmp/val_tokens.u8") else { return };
        let n = data.len() / VOL;
        let mut bits = 0.0;
        for s in 0..n {
            let mut t = [0u8; VOL];
            t.copy_from_slice(&data[s * VOL..(s + 1) * VOL]);
            bits += ideal_bits(&t);
        }
        println!("fixed-point ideal: {:.5} b/vox", bits / (n * VOL) as f64);
    }

    #[test]
    #[ignore]
    fn checksum_matches_gpu() {
        let Ok(data) = std::fs::read("/tmp/val_tokens.u8") else { return };
        let mut t = [0u8; VOL];
        t.copy_from_slice(&data[..VOL]);
        println!("checksum {}", prob_sum(&t));
    }

    #[test]
    fn roundtrip_section() {
        let mut t = [0u8; VOL];
        let mut s = 0x1234_5678u32;
        for v in t.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = ((s >> 24) % V as u32) as u8;
        }
        let orig = t;
        let mut enc = RangeEncoder::new();
        encode_section(&t, &mut enc);
        let data = enc.finish();
        let mut dec = RangeDecoder::new(&data);
        let out = decode_section(&mut dec).expect("decode");
        assert_eq!(orig, out);
        eprintln!("cnn section: {} bytes", data.len());
    }
}
