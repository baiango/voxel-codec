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
const T: usize = 13;
const NPAD: usize = 80;

// Embedded width. Defaults to the shipped 32x32 model; build.rs can override
// it from VOXC_CNN_E/VOXC_CNN_COUT so the size sweep can rebuild the codec for
// a different trained width without editing source.
include!(concat!(env!("OUT_DIR"), "/cnn_dims.rs"));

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

/// `SDOT Vd.4S, Vn.16B, Vm.16B`: four int32 lanes, each adding the dot product
/// of four int8 pairs. `vdotq_s32` is still unstable on this toolchain, so the
/// instruction is emitted directly. The function is only called after the
/// `dotprod` feature has been detected at runtime.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn sdot(
    acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    let mut out = acc;
    std::arch::asm!(
        "sdot {out:v}.4s, {a:v}.16b, {b:v}.16b",
        out = inout(vreg) out,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack),
    );
    out
}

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
    /// `conv` transposed to `[co][k]` so the AArch64 dot-product path can read
    /// a contiguous 32-byte weight row per tap.
    conv_t: Vec<i8>,
    cb: Vec<i32>,
    out: Vec<i8>,
    /// `out` transposed to `[name][co]` for the vectorised output head.
    out_t: Vec<i8>,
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
        let conv: Vec<i8> = b.get(p..p + T * E * COUT)?
            .iter()
            .map(|&b| b as i8)
            .collect();
        p += T * E * COUT;
        let mut cb = Vec::with_capacity(COUT);
        for _ in 0..COUT {
            cb.push(i32::from_le_bytes(b.get(p..p + 4)?.try_into().ok()?));
            p += 4;
        }
        let out: Vec<i8> = b.get(p..p + COUT * NPAD)?
            .iter()
            .map(|&b| b as i8)
            .collect();
        p += COUT * NPAD;
        let mut ob = Vec::with_capacity(NPAD);
        for _ in 0..NPAD {
            ob.push(i64::from_le_bytes(b.get(p..p + 8)?.try_into().ok()?));
            p += 8;
        }
        let kdim = T * E;
        let mut conv_t = vec![0i8; kdim * COUT];
        for co in 0..COUT {
            for k in 0..kdim {
                conv_t[co * kdim + k] = conv[k * COUT + co];
            }
        }
        let mut out_t = vec![0i8; V * COUT];
        for n in 0..V {
            for co in 0..COUT {
                out_t[n * COUT + co] = out[co * NPAD + n];
            }
        }
        Some(Model { sm, sm_shift, inv_ln2, exp2, emb, conv, conv_t, cb, out, out_t, ob })
    }
    fn parse() -> Model {
        Self::parse_from(ARTIFACT).expect("embedded CNN model")
    }

    /// Logits for the voxel at (x,y,z), from the tokens already decoded in the
    /// 13 causal taps. Out-of-range taps contribute a zero embedding, matching
    /// the training conv's zero padding.
    fn logits_scalar(&self, tokens: &[u8; VOL], x: usize, y: usize, z: usize) -> [i64; V] {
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
        self.head(&acc)
    }

    /// 32 -> 71 output head in int64. Kept separate so the dot-product path and
    /// the scalar path share the exact same final arithmetic.
    #[inline]
    fn head(&self, act: &[i64; COUT]) -> [i64; V] {
        let mut logits = [0i64; V];
        for n in 0..V {
            let mut s = self.ob[n];
            for co in 0..COUT {
                s += act[co] * self.out[co * NPAD + n] as i64;
            }
            logits[n] = s;
        }
        logits
    }

    /// Logits for the voxel at (x,y,z). On AArch64 with the dot-product
    /// extension this uses `vdotq_s32`; the integer result is identical to
    /// `logits_scalar`.
    #[inline]
    fn logits(&self, tokens: &[u8; VOL], x: usize, y: usize, z: usize) -> [i64; V] {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                return unsafe { self.logits_dotprod(tokens, x, y, z) };
            }
        }
        self.logits_scalar(tokens, x, y, z)
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "dotprod")]
    unsafe fn logits_dotprod(&self, tokens: &[u8; VOL], x: usize, y: usize, z: usize) -> [i64; V] {
        self.head_fast(&self.conv_dotprod(tokens, x, y, z))
    }

    #[cfg(target_arch = "aarch64")]
    #[target_feature(enable = "dotprod")]
    unsafe fn conv_dotprod(&self, tokens: &[u8; VOL], x: usize, y: usize, z: usize) -> [i32; COUT] {
        use std::arch::aarch64::*;
        const K: usize = T * E;
        let mut taps = [std::ptr::null::<i8>(); T];
        for (t, &(dy, dz, dx)) in TAPS.iter().enumerate() {
            let ny = y as isize + dy;
            let nz = z as isize + dz;
            let nx = x as isize + dx;
            let pad = nz < 0
                || ny < 0
                || nx < 0
                || nz >= SEC as isize
                || ny >= SEC as isize
                || nx >= SEC as isize;
            if !pad {
                let tok = tokens[idx(nx as usize, ny as usize, nz as usize)] as usize;
                taps[t] = self.emb.as_ptr().add(tok * E);
            }
        }
        // int8 x int8 -> int32. The largest |sum| for K=13*96 is 20M, so this
        // cannot overflow and is bit-identical to the scalar int64 accumulator.
        // Process four output channels at a time so each tap's embedding is
        // loaded once and reused across four weight rows.
        debug_assert_eq!(COUT % 4, 0);
        debug_assert_eq!(E % 16, 0);
        let mut act = [0i32; COUT];
        for co in (0..COUT).step_by(4) {
            let mut acc = [vdupq_n_s32(0); 4];
            for t in 0..T {
                let e = taps[t];
                if e.is_null() {
                    continue;
                }
                for off in (0..E).step_by(16) {
                    let ev = vld1q_s8(e.add(off));
                    for j in 0..4 {
                        let w = self.conv_t.as_ptr().add((co + j) * K + t * E + off);
                        acc[j] = sdot(acc[j], ev, vld1q_s8(w));
                    }
                }
            }
            for j in 0..4 {
                let z = vaddvq_s32(acc[j]) as i64 + self.cb[co + j] as i64;
                act[co + j] = if z < 0 { 0 } else { z as i32 };
            }
        }
        act
    }

    /// 32 -> 71 output head for the dot-product convolution. `act` is
    /// non-negative; i64 accumulation is required because the dot product can
    /// exceed i32 even though each individual conv sum fits it.
    #[cfg(target_arch = "aarch64")]
    #[inline]
    fn head_fast(&self, act: &[i32; COUT]) -> [i64; V] {
        let mut logits = [0i64; V];
        for n in 0..V {
            let mut s = self.ob[n];
            let row = &self.out_t[n * COUT..n * COUT + COUT];
            for co in 0..COUT {
                s += act[co] as i64 * row[co] as i64;
            }
            logits[n] = s;
        }
        logits
    }

    /// Compute every voxel's logits for one section in a single batched pass.
    ///
    /// The convolution is the expensive part (13 x 32 x 32 MACs per voxel).
    /// On macOS it runs on the Metal GPU as an exact int8 -> int32 GEMM; the
    /// bias/ReLU and the 32 -> 71 output head stay in int64 on the CPU. On
    /// other targets, or when Metal is unavailable, the same pass falls back
    /// to `logits` per voxel. The returned array is indexed by `idx(x, y, z)`.
    pub fn precompute_logits(&self, indices: &[u8; VOL], map: &[u8; 256]) -> Vec<[i64; V]> {
        let mut glob = [0u8; VOL];
        for i in 0..VOL {
            glob[i] = map[indices[i] as usize];
        }
        // The Metal kernel is compiled for the shipped 32x32 shape. A benchmark
        // build with a different width uses the per-voxel path.
        if crate::cnn_metal::enabled() && (E, COUT) == (32, 32) {
            let k = T * E;
            let mut a = vec![0i8; VOL * k];
            for y in 0..SEC {
                for z in 0..SEC {
                    for x in 0..SEC {
                        let row = idx(x, y, z);
                        for (t, &(dy, dz, dx)) in TAPS.iter().enumerate() {
                            let ny = y as isize + dy;
                            let nz = z as isize + dz;
                            let nx = x as isize + dx;
                            let pad = nz < 0
                                || ny < 0
                                || nx < 0
                                || nz >= SEC as isize
                                || ny >= SEC as isize
                                || nx >= SEC as isize;
                            if pad {
                                continue;
                            }
                            let tok = glob[idx(nx as usize, ny as usize, nz as usize)] as usize;
                            let src = tok * E;
                            let dst = row * k + t * E;
                            a[dst..dst + E].copy_from_slice(&self.emb[src..src + E]);
                        }
                    }
                }
            }
            let mut c = vec![0i32; VOL * COUT];
            match crate::cnn_metal::conv(&a, &self.conv, &mut c, VOL) {
                Ok(()) => {
                    let mut out = vec![[0i64; V]; VOL];
                    for v in 0..VOL {
                        let mut acc = [0i64; COUT];
                        for co in 0..COUT {
                            let z = c[v * COUT + co] as i64 + self.cb[co] as i64;
                            acc[co] = if z < 0 { 0 } else { z };
                        }
                        for n in 0..V {
                            let mut s = self.ob[n];
                            for co in 0..COUT {
                                s += acc[co] * self.out[co * NPAD + n] as i64;
                            }
                            out[v][n] = s;
                        }
                    }
                    return out;
                }
                Err(e) => {
                    if crate::cnn_metal::required() {
                        panic!("VOXC_METAL=1: {e}");
                    }
                    crate::cnn_metal::warn_fallback(&e);
                }
            }
        }
        let mut out = vec![[0i64; V]; VOL];
        for y in 0..SEC {
            for z in 0..SEC {
                for x in 0..SEC {
                    out[idx(x, y, z)] = self.logits(&glob, x, y, z);
                }
            }
        }
        out
    }

    /// Fixed-point probability of one token relative to the section maximum.
    #[inline]
    fn token_prob(&self, max: i64, logit: i64) -> u64 {
        let d = (max - logit) as i128;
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
        p
    }

    /// Prefix sums of the 71 fixed-point probabilities over [0,128).
    fn prefix(&self, logits: &[i64; V]) -> [u64; 129] {
        let max = *logits.iter().max().unwrap();
        let mut prefix = [0u64; 129];
        for n in 0..V {
            prefix[n + 1] = prefix[n] + self.token_prob(max, logits[n]);
        }
        for n in V..128 {
            prefix[n + 1] = prefix[n];
        }
        prefix
    }

    /// Local-palette prefix built directly from the 71 logits. Only the global
    /// tokens the palette actually maps to need their probability computed;
    /// the full 71-token prefix array is not needed by the coder.
    fn local_prefix(
        &self,
        logits: &[i64; V],
        palette_len: usize,
        map: &[u8; 256],
        freq: &[u16; 256],
        group: &[u32; 256],
    ) -> [u64; 257] {
        let max = *logits.iter().max().unwrap();
        let mut lp = [0u64; 257];
        for i in 0..palette_len {
            let g = map[i] as usize;
            let p = self.token_prob(max, logits[g]);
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
                let lp = m.local_prefix(&logits, palette_len, map, &freq, &group);
                let sym = indices[idx(x, y, z)] as usize;
                encode_tree(&lp, sym, enc);
            }
        }
    }
}

/// Offline fusion helper: the CNN local-tree `P(bit=0)` for every bit of every
/// voxel, indexed by the same 8-bit local symbol path PAQ codes.
pub fn trace_section(
    m: &Model,
    indices: &[u8; VOL],
    palette_len: usize,
    map: &[u8; 256],
) -> Vec<(u32, u8, i32)> {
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
        if adaptive + table < uniform + 1.0 {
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
    let mut out = Vec::with_capacity(VOL * 8);
    for y in 0..SEC {
        for z in 0..SEC {
            for x in 0..SEC {
                let logits = m.logits(&glob, x, y, z);
                let lp = m.local_prefix(&logits, palette_len, map, &freq, &group);
                let sym = indices[idx(x, y, z)] as usize;
                let (mut lo, mut hi) = (0usize, 256usize);
                for b in 0..8u8 {
                    let mid = (lo + hi) >> 1;
                    let p0 = tree_prob(&lp, lo, hi);
                    out.push((idx(x, y, z) as u32, b, p0));
                    if sym >= mid { lo = mid; } else { hi = mid; }
                }
            }
        }
    }
    out
}

/// Write the model-independent local frequency table for a section and return
/// the `freq`/`group` arrays the predictor needs.
pub fn write_section_table(
    indices: &[u8; VOL],
    palette_len: usize,
    map: &[u8; 256],
    enc: &mut RangeEncoder,
) -> ([u16; 256], [u32; 256]) {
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
    (freq, group)
}

pub fn read_section_table(
    dec: &mut RangeDecoder,
    palette_len: usize,
    map: &[u8; 256],
) -> Option<([u16; 256], [u32; 256])> {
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
                    if c > VOL as u32 { return None; }
                    freq[i] = c as u16;
                }
            }
            for i in 0..palette_len {
                if gsize[map[i] as usize] <= 1 { freq[i] = 1; }
            }
        } else {
            for i in 0..palette_len { freq[i] = 1; }
        }
    } else {
        for i in 0..palette_len { freq[i] = 1; }
    }
    Some((freq, build_groups(palette_len, map, &freq)))
}

/// Causal CNN predictor that supplies the per-bit `P(bit=0)` to the PAQ mixer.
pub struct SectionPredictor<'a> {
    m: &'a Model,
    palette_len: usize,
    map: [u8; 256],
    freq: [u16; 256],
    group: [u32; 256],
    glob: [u8; VOL],
    /// Encode-only: logits computed for the whole section before the range
    /// coder runs. Decoding leaves this empty and computes each voxel lazily.
    pre: Option<Vec<[i64; V]>>,
    cur: Option<([u64; 257], usize, usize, usize)>,
    bits: u8,
    sym: u8,
}

impl<'a> SectionPredictor<'a> {
    pub fn new(
        m: &'a Model,
        palette_len: usize,
        map: &[u8; 256],
        freq: [u16; 256],
        group: [u32; 256],
    ) -> Self {
        SectionPredictor {
            m,
            palette_len,
            map: *map,
            freq,
            group,
            glob: [0u8; VOL],
            pre: None,
            cur: None,
            bits: 0,
            sym: 0,
        }
    }

    /// Encode-only constructor: the caller already computed every voxel's
    /// logits from the true section. The causal taps used by the CNN are all
    /// earlier in the y,z,x traversal, so these logits are identical to the
    /// ones the lazy path would produce.
    pub fn with_logits(
        m: &'a Model,
        palette_len: usize,
        map: &[u8; 256],
        freq: [u16; 256],
        group: [u32; 256],
        logits: Vec<[i64; V]>,
    ) -> Self {
        debug_assert_eq!(logits.len(), VOL);
        let mut p = Self::new(m, palette_len, map, freq, group);
        p.pre = Some(logits);
        p
    }

    pub fn p0(&mut self, x: usize, y: usize, z: usize, bitpos: usize, prefix: u32) -> i32 {
        let need = match &self.cur {
            Some((_, cx, cy, cz)) => *cx != x || *cy != y || *cz != z,
            None => true,
        };
        if need {
            let logits = match &self.pre {
                Some(pre) => pre[idx(x, y, z)],
                None => self.m.logits(&self.glob, x, y, z),
            };
            let lp = self.m.local_prefix(&logits, self.palette_len, &self.map, &self.freq, &self.group);
            self.cur = Some((lp, x, y, z));
            self.bits = 0;
            self.sym = 0;
        }
        let lp = &self.cur.as_ref().unwrap().0;
        let bits = prefix & ((1u32 << bitpos) - 1);
        let lo = (bits as usize) << (8 - bitpos);
        let hi = lo + (1usize << (8 - bitpos));
        tree_prob(lp, lo, hi)
    }

    pub fn after(&mut self, x: usize, y: usize, z: usize, bit: u8) {
        self.sym = (self.sym << 1) | bit;
        self.bits += 1;
        if self.bits == 8 {
            self.glob[idx(x, y, z)] = self.map[self.sym as usize];
            self.cur = None;
            self.bits = 0;
            self.sym = 0;
        }
    }
}

/// Per-bit-position weights trained on the all-460-chunk NW3 oracle (base PAQ,
/// table_bits 13, embedded single CNN).
pub const DEFAULT_MIX_W0: [f64; 8] = [
    1.419381658150176, 1.4193827239616814, 0.5730468232977239, 0.7355659768981451,
    0.3482032631250225, 0.3308235239626321, 0.24907828183319608, 0.5329801479426517,
];
pub const DEFAULT_MIX_W1: [f64; 8] = [
    0.8895365690786385, 0.8895368301829513, 1.3119598171518119, 0.8816338079149064,
    0.880437253277195, 0.810986804615611, 0.8790231830565439, 0.6939216885793876,
];
pub const DEFAULT_MIX_B: [f64; 8] = [
    0.10694730587736757, 0.10694733726946803, -2.3940509706129873, -0.8520260662478546,
    -0.31373338378154825, -0.294297305892471, -0.18938912138447223, -0.012392916508255088,
];

pub struct CnnMixer<'a> {
    pub pred: SectionPredictor<'a>,
}

impl<'a> CnnMixer<'a> {
    pub fn new(
        m: &'a Model,
        palette_len: usize,
        map: &[u8; 256],
        freq: [u16; 256],
        group: [u32; 256],
    ) -> Self {
        CnnMixer { pred: SectionPredictor::new(m, palette_len, map, freq, group) }
    }

    /// Encode-only: use logits computed for the whole section up front.
    pub fn new_precomputed(
        m: &'a Model,
        palette_len: usize,
        map: &[u8; 256],
        freq: [u16; 256],
        group: [u32; 256],
        logits: Vec<[i64; V]>,
    ) -> Self {
        CnnMixer {
            pred: SectionPredictor::with_logits(m, palette_len, map, freq, group, logits),
        }
    }
}

fn logit_table() -> &'static [f64; 4096] {
    use std::sync::OnceLock;
    static T: OnceLock<[f64; 4096]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0.0f64; 4096];
        for (i, slot) in t.iter_mut().enumerate().skip(1) {
            let p = i as f64 / 4096.0;
            *slot = (p / (1.0 - p)).ln();
        }
        t
    })
}

impl crate::vpaq::Fuse for CnnMixer<'_> {
    fn p0(&mut self, x: usize, y: usize, z: usize, bitpos: usize, prefix: u32, paq_p0: i32) -> i32 {
        let c = self.pred.p0(x, y, z, bitpos, prefix);
        let logits = logit_table();
        let x0 = logits[paq_p0.clamp(1, 4095) as usize];
        let x1 = logits[c.clamp(1, 4095) as usize];
        let z = DEFAULT_MIX_W0[bitpos] * x0 + DEFAULT_MIX_W1[bitpos] * x1 + DEFAULT_MIX_B[bitpos];
        let p0 = 1.0 / (1.0 + (-z).exp());
        (p0 * 4096.0).round().clamp(1.0, 4095.0) as i32
    }

    fn after(&mut self, x: usize, y: usize, z: usize, bit: u8) {
        self.pred.after(x, y, z, bit);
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
                let lp = m.local_prefix(&logits, palette_len, map, &freq, &group);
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

    fn random_section(seed: u32) -> ([u8; VOL], [u8; 256]) {
        let mut indices = [0u8; VOL];
        let mut s = seed | 1;
        for v in indices.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = ((s >> 24) % V as u32) as u8;
        }
        let mut map = [0u8; 256];
        for i in 0..V {
            map[i] = i as u8;
        }
        (indices, map)
    }

    /// The Metal kernel must reproduce the scalar `logits` exactly. This is the
    /// gate that lets the encoder use the GPU without changing archive bytes.
    #[test]
    fn metal_logits_match_scalar() {
        if crate::cnn_metal::probe().is_err() {
            eprintln!("Metal unavailable; skipping");
            return;
        }
        let m = model();
        let (indices, map) = random_section(0x9e37_79b9);
        let pre = m.precompute_logits(&indices, &map);
        let mut glob = [0u8; VOL];
        for i in 0..VOL {
            glob[i] = map[indices[i] as usize];
        }
        let check = |x: usize, y: usize, z: usize| {
            assert_eq!(
                pre[idx(x, y, z)],
                m.logits(&glob, x, y, z),
                "logits differ at {x},{y},{z}"
            );
        };
        for &(x, y, z) in &[
            (0, 0, 0),
            (15, 0, 0),
            (0, 15, 0),
            (0, 0, 15),
            (15, 15, 15),
            (7, 8, 9),
            (1, 1, 1),
            (14, 14, 14),
        ] {
            check(x, y, z);
        }
        for i in 0..64u32 {
            let v = (i * 63) as usize % VOL;
            let x = v % SEC;
            let z = (v / SEC) % SEC;
            let y = v / (SEC * SEC);
            check(x, y, z);
        }
    }

    /// Full-section exactness check; slower, run explicitly with
    /// `cargo test --release metal_logits_match_scalar_all -- --ignored`.
    #[test]
    #[ignore]
    fn metal_logits_match_scalar_all() {
        if crate::cnn_metal::probe().is_err() {
            eprintln!("Metal unavailable; skipping");
            return;
        }
        let m = model();
        let (indices, map) = random_section(0x51ed_270b);
        let pre = m.precompute_logits(&indices, &map);
        let mut glob = [0u8; VOL];
        for i in 0..VOL {
            glob[i] = map[indices[i] as usize];
        }
        for y in 0..SEC {
            for z in 0..SEC {
                for x in 0..SEC {
                    assert_eq!(
                        pre[idx(x, y, z)],
                        m.logits(&glob, x, y, z),
                        "logits differ at {x},{y},{z}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn dotprod_logits_match_scalar() {
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            eprintln!("dotprod unavailable; skipping");
            return;
        }
        let m = model();
        let (indices, _) = random_section(0x2545_f491);
        for y in 0..SEC {
            for z in 0..SEC {
                for x in 0..SEC {
                    let fast = unsafe { m.logits_dotprod(&indices, x, y, z) };
                    let slow = m.logits_scalar(&indices, x, y, z);
                    assert_eq!(fast, slow, "logits differ at {x},{y},{z}");
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_logits() {
        let m = model();
        let (indices, _) = random_section(0x1234_5678);
        let rounds = 20;
        let run = |f: &dyn Fn(usize, usize, usize) -> [i64; V]| {
            let t0 = std::time::Instant::now();
            for _ in 0..rounds {
                for y in 0..SEC {
                    for z in 0..SEC {
                        for x in 0..SEC {
                            std::hint::black_box(f(x, y, z));
                        }
                    }
                }
            }
            t0.elapsed().as_secs_f64() / rounds as f64 * 1000.0
        };
        let scalar = run(&|x, y, z| m.logits_scalar(&indices, x, y, z));
        let fast = run(&|x, y, z| m.logits(&indices, x, y, z));
        let act = [12345i64; COUT];
        let t0 = std::time::Instant::now();
        for _ in 0..(VOL * rounds) {
            std::hint::black_box(m.head(std::hint::black_box(&act)));
        }
        let head = t0.elapsed().as_secs_f64() / rounds as f64 * 1000.0;
        eprintln!(
            "logits: scalar {scalar:.3} ms/section, fast {fast:.3} ms/section, head {head:.3} ms/section"
        );
    }
}
