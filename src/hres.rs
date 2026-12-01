//! Dedicated heightmap-residual coder.
//!
//! Earlier archives stored the difference between the stored and the recomputed
//! 9-bit heightmap arrays as a per-chunk byte record (a sparse exception list, an
//! equal-delta RLE, or a dense delta list) and then fed the whole record stream
//! to the generic byte PAQ model. That model never sees the heightmap field it is
//! predicting. This module codes the residual *columns* directly with
//! heightmap-aware contexts: the heightmap type, the x/z column, the left and
//! back recomputed heights, the left and back stored heights (already decoded),
//! the zero/nonzero run structure, the chosen sparse/RLE/dense record type and
//! the previous delta.
//!
//! Chunks whose residual is entirely zero and whose `Heightmaps` compound is in
//! canonical order (the overwhelmingly common case) collapse into one
//! consecutive-zero run per archive, so an exact region costs a few bits rather
//! than one record per chunk. Every nonconforming chunk is coded as an explicit
//! record: the order mode, the insertion positions, a type mask, and one run
//! list per nonzero type.
//!
//! The residual representation is the same sparse/equal-delta/dense *view* as
//! before: the old mode selector picks the record type, and that type is coded
//! and used as context, but the payload is a canonical list of maximal
//! equal-delta runs. Reconstructed stored arrays are therefore byte-identical to
//! the original heightmaps.

use crate::range::{squash, stretch, RangeDecoder, RangeEncoder};

pub const COLS: usize = 256;
pub const TYPES: usize = 6;

/// Record types, matching the old sparse/RLE/dense selector.
pub const MODE_SPARSE: u8 = 1;
pub const MODE_RLE: u8 = 2;
pub const MODE_DENSE: u8 = 3;

const NCTX: usize = 14;
const TABLES_BITS: u8 = 16;
const PROB_INIT: u32 = 32768;
const COUNT_MAX: u8 = 15;
const TAG_MASK: u32 = 0x0fff;
const TAG_SHIFT: u32 = 20;
const GOLD: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_GOLD: u64 = 0xC2B2_AE3D_27D4_EB4F;
const NBITS_BITS: usize = 5;
const MAX_NBITS: usize = 31;

// Weight-table fields. Each universal integer uses a length field and a range
// of mantissa fields (one per possible bit length).
const F_ZRUN_NBITS: usize = 0;
const F_ZRUN_MANT: usize = 1; // + 0..=30
const F_ORDER: usize = 32;
const F_POS: usize = 33;
const F_NONZERO: usize = 34;
const F_MODE: usize = 35;
const F_NRUNS_NBITS: usize = 36;
const F_NRUNS_MANT: usize = 37;
const F_GAP_NBITS: usize = 69;
const F_GAP_MANT: usize = 70;
const F_RUN_NBITS: usize = 102;
const F_RUN_MANT: usize = 103;
const F_DELTA_NBITS: usize = 135;
const F_DELTA_MANT: usize = 136;
const NFIELDS: usize = 168;
const MAX_FIELD_BITS: usize = 32;

/// One chunk's stored heightmap values. `None` means the type was not removed
/// (or is identity and should be recomputed by the caller).
pub type StoredArrays = [Option<[u16; COLS]>; TYPES];

#[derive(Clone)]
pub struct ChunkRecord {
    pub canonical: bool,
    pub positions: [u8; TYPES],
    pub stored: StoredArrays,
    pub mode: [u8; TYPES],
}

impl Default for ChunkRecord {
    fn default() -> Self {
        ChunkRecord {
            canonical: true,
            positions: [0; TYPES],
            stored: [None; TYPES],
            mode: [0; TYPES],
        }
    }
}

/// Encoder input for one chunk. `computed` holds the recomputed heights for all
/// six types; only the bits in `mask` are coded.
pub struct ChunkInput<'a> {
    pub mask: u8,
    pub computed: &'a [[i32; COLS]; TYPES],
    pub record: &'a ChunkRecord,
}

#[inline]
fn entry_prob(e: u32) -> i32 {
    (e & 0xFFFF) as i32
}

#[inline]
fn entry_count(e: u32) -> u8 {
    ((e >> 16) & COUNT_MAX as u32) as u8
}

#[inline]
fn entry_tag(e: u32) -> u32 {
    e >> TAG_SHIFT
}

#[inline]
fn make_entry(prob: i32, count: u8, tag: u32) -> u32 {
    (prob as u32 & 0xFFFF)
        | ((count as u32 & COUNT_MAX as u32) << 16)
        | ((tag & TAG_MASK) << TAG_SHIFT)
}

#[inline]
fn adapt_shift(base: u8, count: u8) -> u8 {
    let delta: i32 = match count {
        0..=5 => -2,
        6..=9 => 1,
        _ => 2,
    };
    (base as i32 + delta).clamp(1, 12) as u8
}

#[inline]
fn bucket_run(v: u32) -> u64 {
    match v {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4..=7 => 4,
        8..=15 => 5,
        16..=31 => 6,
        32..=63 => 7,
        64..=127 => 8,
        _ => 9,
    }
}

#[inline]
fn bucket_signed(v: i32) -> u64 {
    (v.clamp(-64, 64) + 64) as u64
}

#[inline]
fn bucket_height(v: i32) -> u64 {
    v.clamp(0, 511) as u64
}

#[inline]
fn zigzag(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
fn unzigzag(v: u32) -> i32 {
    ((v >> 1) as i32) ^ -((v & 1) as i32)
}

fn varint_len(mut v: u32) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

/// The record type the old sparse/RLE/dense size heuristic would have chosen,
/// and the size of that old byte payload. Zero residuals report mode 0 and size
/// 0. It is coded and used as a context, but the event stream itself is a list
/// of maximal equal-delta runs for every type.
pub fn analyze(stored: &[u16; COLS], computed: &[i32; COLS]) -> (u8, usize) {
    let mut diff = [0i32; COLS];
    let mut nonzero = 0usize;
    for col in 0..COLS {
        diff[col] = stored[col] as i32 - computed[col];
        nonzero += (diff[col] != 0) as usize;
    }
    if nonzero == 0 {
        return (0, 0);
    }
    let mut sparse = 1 + varint_len(nonzero as u32);
    let mut rle = 1usize;
    let mut dense = 1usize;
    let mut runs = 0usize;
    let mut col = 0usize;
    while col < COLS {
        let d = diff[col];
        let start = col;
        col += 1;
        while col < COLS && diff[col] == d {
            col += 1;
        }
        runs += 1;
        rle += varint_len((col - start) as u32) + varint_len(zigzag(d));
        if d != 0 {
            sparse += (col - start) * (1 + varint_len(zigzag(d)));
        }
    }
    rle += varint_len(runs as u32);
    for &d in &diff {
        dense += varint_len(zigzag(d));
    }
    if rle < sparse && rle <= dense {
        (MODE_RLE, rle)
    } else if dense < sparse {
        (MODE_DENSE, dense)
    } else {
        (MODE_SPARSE, sparse)
    }
}

fn residual_mode(stored: &[u16; COLS], computed: &[i32; COLS]) -> u8 {
    analyze(stored, computed).0
}

fn build_runs(
    stored: &[u16; COLS],
    computed: &[i32; COLS],
) -> Result<Vec<(u32, u32, i32)>, String> {
    let mut runs = Vec::new();
    let mut col = 0usize;
    let mut last_end = 0usize;
    while col < COLS {
        while col < COLS && stored[col] as i32 == computed[col] {
            col += 1;
        }
        if col >= COLS {
            break;
        }
        let gap = (col - last_end) as u32;
        let d = stored[col] as i32 - computed[col];
        if !(-511..=511).contains(&d) {
            return Err("heightmap residual delta is out of range".into());
        }
        let start = col;
        col += 1;
        while col < COLS && stored[col] as i32 - computed[col] == d {
            col += 1;
        }
        runs.push((gap, (col - start) as u32, d));
        last_end = col;
    }
    Ok(runs)
}

/// Context keys for one column event. `stored` is valid for every column before
/// the event, and may hold recomputed values for zero-residual columns, exactly
/// as the decoder reconstructs it.
fn array_keys(
    ty: usize,
    mode: u8,
    col: usize,
    computed: &[i32; COLS],
    stored: &[i32; COLS],
    gap: u32,
    prev_run: u32,
    prev_delta: i32,
) -> [u64; NCTX] {
    let x = col % 16;
    let z = col / 16;
    let v = computed[col];
    let left_c = if x > 0 { computed[col - 1] } else { v };
    let back_c = if z > 0 { computed[col - 16] } else { v };
    let left_s = if x > 0 { stored[col - 1] } else { left_c };
    let back_s = if z > 0 { stored[col - 16] } else { back_c };
    let slope_l = v - left_c;
    let slope_b = v - back_c;
    let left_d = left_s - left_c;
    let back_d = back_s - back_c;
    let mut k = [0u64; NCTX];
    k[0] = ty as u64 | (mode as u64) << 3;
    k[1] = col as u64;
    k[2] = bucket_height(v);
    k[3] = bucket_height(left_c) | bucket_height(back_c) << 9;
    k[4] = bucket_height(left_s) | bucket_height(back_s) << 9;
    k[5] = bucket_signed(slope_l) | bucket_signed(slope_b) << 7;
    k[6] = bucket_signed(left_d) | bucket_signed(back_d) << 7;
    k[7] = bucket_run(gap) | bucket_run(prev_run) << 4;
    k[8] = bucket_signed(prev_delta);
    k[9] = (x as u64) | (z as u64) << 4;
    k[10] = bucket_height(v) ^ bucket_height(left_s).wrapping_mul(3);
    k[11] = bucket_signed(v - left_s) | bucket_signed(v - back_s) << 7;
    k[12] = bucket_height(left_c) ^ bucket_height(back_s).wrapping_mul(7);
    k[13] = bucket_run(prev_run) | bucket_signed(prev_delta) << 4;
    k
}

fn chunk_keys(mask: u8, ty: usize, seen: u32, computed: &[[i32; COLS]; TYPES]) -> [u64; NCTX] {
    let mut k = [0u64; NCTX];
    k[0] = mask as u64;
    k[1] = ty as u64;
    k[2] = bucket_run(seen);
    k[3] = bucket_height(computed[ty][0]);
    k[4] = bucket_height(computed[ty][255]);
    k[5] = bucket_height(computed[ty][128]);
    k[6] = mask as u64 | (ty as u64) << 8 | bucket_run(seen) << 16;
    k[7] = bucket_height(computed[ty][0]) ^ bucket_height(computed[ty][255]).wrapping_mul(5);
    for slot in 8..NCTX {
        k[slot] = k[slot - 8].wrapping_mul(GOLD);
    }
    k
}

struct Prediction {
    p_mix: i32,
    st: [i32; NCTX + 1],
}

struct ResidualModel {
    tmask: u64,
    tables: Vec<Vec<u32>>,
    weights: Vec<[i32; NCTX + 1]>,
}

impl ResidualModel {
    fn new() -> Self {
        let size = 1usize << TABLES_BITS;
        let mut m = ResidualModel {
            tmask: (size - 1) as u64,
            tables: (0..NCTX).map(|_| vec![PROB_INIT; size]).collect(),
            weights: vec![[0; NCTX + 1]; NFIELDS * MAX_FIELD_BITS],
        };
        let init = 8192;
        for w in &mut m.weights {
            for x in &mut w[..NCTX] {
                *x = init;
            }
        }
        m
    }

    #[inline]
    fn tkey(&self, slot: usize, ctx: u64, field: usize, prefix: u32) -> (usize, u32) {
        let mut key = ctx ^ ((slot as u64 + 1).wrapping_mul(GOLD));
        key ^= ((field as u64 + 1) << 1).wrapping_mul(MIX_GOLD);
        key ^= (prefix as u64).wrapping_mul(0xA24B_AED4_963E_E407);
        key = key.wrapping_mul(GOLD);
        let index = ((key >> 24) & self.tmask) as usize;
        let tag = ((key >> 44) & TAG_MASK as u64) as u32;
        (index, tag)
    }

    #[inline]
    fn predict(&self, keys: &[u64; NCTX], field: usize, bitpos: usize, prefix: u32) -> Prediction {
        let widx = field * MAX_FIELD_BITS + bitpos;
        let w = &self.weights[widx];
        let mut st = [0i32; NCTX + 1];
        let mut dot: i64 = 0;
        for slot in 0..NCTX {
            let (i, tag) = self.tkey(slot, keys[slot], field, prefix);
            let e = self.tables[slot][i];
            let prob = if entry_tag(e) != tag {
                PROB_INIT as i32
            } else {
                entry_prob(e)
            };
            let s = stretch(((prob) >> 4).clamp(1, 4095));
            st[slot] = s;
            dot += w[slot] as i64 * s as i64;
        }
        st[NCTX] = 256;
        dot += w[NCTX] as i64 * 256;
        let p_mix = squash((dot >> 16) as i32);
        Prediction { p_mix, st }
    }

    #[inline]
    fn train_entry(&mut self, slot: usize, i: usize, tag: u32, bit: u8) {
        let e = self.tables[slot][i];
        let collides = entry_tag(e) != tag;
        let cur = if collides {
            PROB_INIT as i32
        } else {
            entry_prob(e)
        };
        let mut count = if collides { 0 } else { entry_count(e) };
        let shift = adapt_shift(1, count);
        let target = if bit == 1 { 65535 } else { 0 };
        let prob = cur + ((target - cur) >> shift);
        count = count.saturating_add(1).min(COUNT_MAX);
        self.tables[slot][i] = make_entry(prob, count, tag);
    }

    #[inline]
    fn update(
        &mut self,
        keys: &[u64; NCTX],
        field: usize,
        bitpos: usize,
        prefix: u32,
        bit: u8,
        pred: &Prediction,
    ) {
        let widx = field * MAX_FIELD_BITS + bitpos;
        let err = ((bit as i32) << 12) - pred.p_mix;
        {
            let w = &mut self.weights[widx];
            for i in 0..=NCTX {
                w[i] = (w[i] + ((err * pred.st[i]) >> 13)).clamp(-(1 << 22), 1 << 22);
            }
        }
        for slot in 0..NCTX {
            let (i, tag) = self.tkey(slot, keys[slot], field, prefix);
            self.train_entry(slot, i, tag, bit);
        }
    }

    fn code_bit(
        &mut self,
        keys: &[u64; NCTX],
        field: usize,
        bitpos: usize,
        prefix: u32,
        bit: u8,
        enc: &mut RangeEncoder,
    ) {
        let pred = self.predict(keys, field, bitpos, prefix);
        enc.encode(bit, 4096 - pred.p_mix);
        self.update(keys, field, bitpos, prefix, bit, &pred);
    }

    fn decode_bit(
        &mut self,
        keys: &[u64; NCTX],
        field: usize,
        bitpos: usize,
        prefix: u32,
        dec: &mut RangeDecoder<'_>,
    ) -> u8 {
        let pred = self.predict(keys, field, bitpos, prefix);
        let bit = dec.decode(4096 - pred.p_mix);
        self.update(keys, field, bitpos, prefix, bit, &pred);
        bit
    }

    fn encode_uint(
        &mut self,
        nbits_field: usize,
        mant_field: usize,
        value: u32,
        keys: &[u64; NCTX],
        enc: &mut RangeEncoder,
    ) -> Result<(), String> {
        let nbits = if value == 0 {
            0
        } else {
            32 - value.leading_zeros() as usize
        };
        if nbits > MAX_NBITS {
            return Err("heightmap residual token is too large".into());
        }
        let mut prefix = 1u32;
        for bitpos in 0..NBITS_BITS {
            let bit = ((nbits >> (NBITS_BITS - 1 - bitpos)) & 1) as u8;
            self.code_bit(keys, nbits_field, bitpos, prefix, bit, enc);
            prefix = (prefix << 1) | bit as u32;
        }
        if nbits > 0 {
            let field = mant_field + nbits - 1;
            let mut prefix = 1u32;
            for i in 0..nbits {
                let bit = ((value >> (nbits - 1 - i)) & 1) as u8;
                self.code_bit(keys, field, i, prefix, bit, enc);
                prefix = (prefix << 1) | bit as u32;
            }
        }
        Ok(())
    }

    fn decode_uint(
        &mut self,
        nbits_field: usize,
        mant_field: usize,
        keys: &[u64; NCTX],
        dec: &mut RangeDecoder<'_>,
    ) -> Result<u32, String> {
        let mut nbits = 0usize;
        let mut prefix = 1u32;
        for bitpos in 0..NBITS_BITS {
            let bit = self.decode_bit(keys, nbits_field, bitpos, prefix, dec);
            nbits = (nbits << 1) | bit as usize;
            prefix = (prefix << 1) | bit as u32;
        }
        if nbits > MAX_NBITS {
            return Err("bad heightmap residual token length".into());
        }
        if nbits == 0 {
            return Ok(0);
        }
        let field = mant_field + nbits - 1;
        let mut value = 1u32;
        let mut prefix = 1u32;
        for i in 0..nbits {
            let bit = self.decode_bit(keys, field, i, prefix, dec);
            value = (value << 1) | bit as u32;
            prefix = (prefix << 1) | bit as u32;
        }
        Ok(value & ((1 << nbits) - 1))
    }

    fn encode_bits(
        &mut self,
        field: usize,
        value: u32,
        nbits: usize,
        keys: &[u64; NCTX],
        enc: &mut RangeEncoder,
    ) {
        let mut prefix = 1u32;
        for bitpos in 0..nbits {
            let bit = ((value >> (nbits - 1 - bitpos)) & 1) as u8;
            self.code_bit(keys, field, bitpos, prefix, bit, enc);
            prefix = (prefix << 1) | bit as u32;
        }
    }

    fn decode_bits(
        &mut self,
        field: usize,
        nbits: usize,
        keys: &[u64; NCTX],
        dec: &mut RangeDecoder<'_>,
    ) -> u32 {
        let mut value = 0u32;
        let mut prefix = 1u32;
        for bitpos in 0..nbits {
            let bit = self.decode_bit(keys, field, bitpos, prefix, dec);
            value = (value << 1) | bit as u32;
            prefix = (prefix << 1) | bit as u32;
        }
        value
    }
}

pub struct HeightmapEncoder {
    model: ResidualModel,
    enc: RangeEncoder,
    pending_zero: u32,
    pending_keys: Option<[u64; NCTX]>,
    seen: u32,
}

impl HeightmapEncoder {
    pub fn new() -> Self {
        HeightmapEncoder {
            model: ResidualModel::new(),
            enc: RangeEncoder::new(),
            pending_zero: 0,
            pending_keys: None,
            seen: 0,
        }
    }

    fn flush_zero(&mut self, keys: &[u64; NCTX]) -> Result<(), String> {
        self.model.encode_uint(
            F_ZRUN_NBITS,
            F_ZRUN_MANT,
            self.pending_zero,
            keys,
            &mut self.enc,
        )?;
        self.pending_zero = 0;
        self.pending_keys = None;
        Ok(())
    }

    pub fn encode_chunk(&mut self, input: &ChunkInput<'_>) -> Result<(), String> {
        let mask = input.mask;
        let rec = input.record;
        let mut simple = rec.canonical;
        if simple {
            for ty in 0..TYPES {
                if mask & (1 << ty) == 0 {
                    continue;
                }
                let Some(stored) = &rec.stored[ty] else {
                    simple = false;
                    break;
                };
                if (0..COLS).any(|c| stored[c] as i32 != input.computed[ty][c]) {
                    simple = false;
                    break;
                }
            }
        }
        if simple {
            if self.pending_zero == 0 {
                self.pending_keys = Some(chunk_keys(0, 0, self.seen, input.computed));
            }
            self.pending_zero += 1;
            self.seen += 1;
            return Ok(());
        }
        let zero_keys = if self.pending_zero > 0 {
            self.pending_keys
                .take()
                .ok_or("heightmap zero run lost its context")?
        } else {
            chunk_keys(0, 0, self.seen, input.computed)
        };
        self.flush_zero(&zero_keys)?;
        self.seen += 1;
        let keys = chunk_keys(mask, 0, self.seen, input.computed);
        self.model
            .encode_bits(F_ORDER, (!rec.canonical) as u32, 1, &keys, &mut self.enc);
        if !rec.canonical {
            for ty in 0..TYPES {
                if mask & (1 << ty) != 0 {
                    let k = chunk_keys(mask, ty, self.seen, input.computed);
                    self.model
                        .encode_bits(F_POS, rec.positions[ty] as u32, 8, &k, &mut self.enc);
                }
            }
        }
        let mut nonzero = 0u8;
        for ty in 0..TYPES {
            if mask & (1 << ty) == 0 {
                continue;
            }
            let Some(stored) = &rec.stored[ty] else {
                return Err("missing stored heightmap for a removed type".into());
            };
            let nz = (0..COLS).any(|c| stored[c] as i32 != input.computed[ty][c]);
            if nz {
                nonzero |= 1 << ty;
            }
            let k = chunk_keys(mask, ty, self.seen, input.computed);
            self.model
                .encode_bits(F_NONZERO, nz as u32, 1, &k, &mut self.enc);
        }
        for ty in 0..TYPES {
            if nonzero & (1 << ty) == 0 {
                continue;
            }
            let stored = rec.stored[ty].ok_or("missing stored heightmap")?;
            let computed = &input.computed[ty];
            let mode = if rec.mode[ty] != 0 {
                rec.mode[ty]
            } else {
                residual_mode(&stored, computed)
            };
            let k = chunk_keys(mask, ty, self.seen, input.computed);
            self.model
                .encode_bits(F_MODE, (mode - 1) as u32, 2, &k, &mut self.enc);
            let runs = build_runs(&stored, computed)?;
            let stored_ctx: [i32; COLS] = std::array::from_fn(|c| stored[c] as i32);
            let start_keys = array_keys(ty, mode, 0, computed, &stored_ctx, 0, 0, 0);
            self.model.encode_uint(
                F_NRUNS_NBITS,
                F_NRUNS_MANT,
                runs.len() as u32,
                &start_keys,
                &mut self.enc,
            )?;
            let mut pos = 0usize;
            let mut prev_gap = 0u32;
            let mut prev_run = 0u32;
            let mut prev_delta = 0i32;
            for &(gap, run, d) in &runs {
                let gap_keys = array_keys(
                    ty,
                    mode,
                    pos,
                    computed,
                    &stored_ctx,
                    prev_gap,
                    prev_run,
                    prev_delta,
                );
                self.model
                    .encode_uint(F_GAP_NBITS, F_GAP_MANT, gap, &gap_keys, &mut self.enc)?;
                let event = pos + gap as usize;
                let keys = array_keys(
                    ty,
                    mode,
                    event,
                    computed,
                    &stored_ctx,
                    gap,
                    prev_run,
                    prev_delta,
                );
                self.model
                    .encode_uint(F_RUN_NBITS, F_RUN_MANT, run - 1, &keys, &mut self.enc)?;
                self.model.encode_uint(
                    F_DELTA_NBITS,
                    F_DELTA_MANT,
                    zigzag(d),
                    &keys,
                    &mut self.enc,
                )?;
                pos = event + run as usize;
                prev_gap = gap;
                prev_run = run;
                prev_delta = d;
            }
        }
        Ok(())
    }

    pub fn finish(mut self) -> Vec<u8> {
        if self.pending_zero > 0 {
            if let Some(keys) = self.pending_keys.take() {
                let _ = self.flush_zero(&keys);
            }
        }
        self.enc.finish()
    }
}

pub struct HeightmapDecoder {
    model: ResidualModel,
    run_left: u32,
    /// True when the next record starts a new run group: either the first
    /// chunk or the chunk right after a complex record.
    need_zrun: bool,
    seen: u32,
}

impl HeightmapDecoder {
    pub fn new() -> Self {
        HeightmapDecoder {
            model: ResidualModel::new(),
            run_left: 0,
            need_zrun: true,
            seen: 0,
        }
    }

    /// Decode one chunk's record. `remaining` counts this chunk and all later
    /// mask-bearing chunks, so an overlong zero run is rejected. `mask` comes
    /// from the chunk table.
    pub fn decode_chunk(
        &mut self,
        mask: u8,
        computed: &[[i32; COLS]; TYPES],
        remaining: usize,
        dec: &mut RangeDecoder<'_>,
    ) -> Result<ChunkRecord, String> {
        let mut record = ChunkRecord::default();
        if self.need_zrun {
            let keys = chunk_keys(0, 0, self.seen, computed);
            let run = self
                .model
                .decode_uint(F_ZRUN_NBITS, F_ZRUN_MANT, &keys, dec)? as usize;
            if run > remaining {
                return Err("heightmap zero run is longer than the archive".into());
            }
            self.run_left = run as u32;
            self.need_zrun = false;
        }
        self.seen += 1;
        if self.run_left > 0 {
            self.run_left -= 1;
            if self.run_left == 0 {
                // The next record after a run group is complex; it does not
                // carry another zero-run token.
                self.need_zrun = false;
            }
            return Ok(record);
        }
        self.need_zrun = true;
        let keys = chunk_keys(mask, 0, self.seen, computed);
        record.canonical = self.model.decode_bits(F_ORDER, 1, &keys, dec) == 0;
        if !record.canonical {
            for ty in 0..TYPES {
                if mask & (1 << ty) != 0 {
                    let k = chunk_keys(mask, ty, self.seen, computed);
                    record.positions[ty] = self.model.decode_bits(F_POS, 8, &k, dec) as u8;
                }
            }
        }
        let mut nonzero = 0u8;
        for ty in 0..TYPES {
            if mask & (1 << ty) == 0 {
                continue;
            }
            let k = chunk_keys(mask, ty, self.seen, computed);
            if self.model.decode_bits(F_NONZERO, 1, &k, dec) != 0 {
                nonzero |= 1 << ty;
            }
        }
        for ty in 0..TYPES {
            if mask & (1 << ty) == 0 {
                continue;
            }
            let computed_ty = &computed[ty];
            let mut stored: [u16; COLS] =
                std::array::from_fn(|c| computed_ty[c].clamp(0, 511) as u16);
            if nonzero & (1 << ty) != 0 {
                let k = chunk_keys(mask, ty, self.seen, computed);
                let mode = self.model.decode_bits(F_MODE, 2, &k, dec) as u8 + 1;
                if !(MODE_SPARSE..=MODE_DENSE).contains(&mode) {
                    return Err("bad heightmap residual record type".into());
                }
                let mut ctx: [i32; COLS] = *computed_ty;
                let start_keys = array_keys(ty, mode, 0, computed_ty, &ctx, 0, 0, 0);
                let nruns = self
                    .model
                    .decode_uint(F_NRUNS_NBITS, F_NRUNS_MANT, &start_keys, dec)?
                    as usize;
                if nruns > COLS {
                    return Err("bad heightmap residual run count".into());
                }
                let mut pos = 0usize;
                let mut prev_gap = 0u32;
                let mut prev_run = 0u32;
                let mut prev_delta = 0i32;
                for _ in 0..nruns {
                    let remaining_cols = COLS - pos;
                    if remaining_cols == 0 {
                        return Err("heightmap residual event after the end".into());
                    }
                    let gap_keys = array_keys(
                        ty,
                        mode,
                        pos,
                        computed_ty,
                        &ctx,
                        prev_gap,
                        prev_run,
                        prev_delta,
                    );
                    let gap = self
                        .model
                        .decode_uint(F_GAP_NBITS, F_GAP_MANT, &gap_keys, dec)?
                        as usize;
                    if gap >= remaining_cols {
                        return Err("heightmap residual zero gap out of range".into());
                    }
                    let event = pos + gap;
                    let keys = array_keys(
                        ty,
                        mode,
                        event,
                        computed_ty,
                        &ctx,
                        gap as u32,
                        prev_run,
                        prev_delta,
                    );
                    let run = self
                        .model
                        .decode_uint(F_RUN_NBITS, F_RUN_MANT, &keys, dec)?
                        as usize
                        + 1;
                    if event + run > COLS {
                        return Err("heightmap residual run out of range".into());
                    }
                    let code = self
                        .model
                        .decode_uint(F_DELTA_NBITS, F_DELTA_MANT, &keys, dec)?;
                    if code > 1022 {
                        return Err("bad heightmap residual delta".into());
                    }
                    let d = unzigzag(code);
                    if !(-511..=511).contains(&d) {
                        return Err("heightmap residual delta out of range".into());
                    }
                    for col in event..event + run {
                        let v = computed_ty[col] + d;
                        if !(0..=0x1ff).contains(&v) {
                            return Err("heightmap residual value out of range".into());
                        }
                        stored[col] = v as u16;
                        ctx[col] = v;
                    }
                    pos = event + run;
                    prev_gap = gap as u32;
                    prev_run = run as u32;
                    prev_delta = d;
                }
                record.mode[ty] = mode;
            }
            record.stored[ty] = Some(stored);
        }
        Ok(record)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seed(mut x: usize) -> usize {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }

    fn base_computed(ty: usize) -> [i32; COLS] {
        std::array::from_fn(|c| 64 + ty as i32 * 16 + (c % 13) as i32)
    }

    fn make_chunk(seed_v: usize) -> (u8, ChunkRecord, Vec<[i32; COLS]>) {
        let computed: Vec<[i32; COLS]> = (0..TYPES).map(base_computed).collect();
        let mut record = ChunkRecord::default();
        let mut mask = 0u8;
        for ty in 0..TYPES {
            match (seed_v + ty) % 5 {
                0 => {
                    // exact
                    mask |= 1 << ty;
                    record.stored[ty] = Some(std::array::from_fn(|c| computed[ty][c] as u16));
                }
                1 => {
                    // sparse exceptions
                    mask |= 1 << ty;
                    let mut arr: [u16; COLS] = std::array::from_fn(|c| computed[ty][c] as u16);
                    let mut i = (seed_v * 7 + ty) % 17;
                    while i < COLS {
                        arr[i] = (arr[i] as i32 + 3).min(511) as u16;
                        i += 31 + ty;
                    }
                    record.stored[ty] = Some(arr);
                }
                2 => {
                    // equal-delta run
                    mask |= 1 << ty;
                    let mut arr: [u16; COLS] = std::array::from_fn(|c| computed[ty][c] as u16);
                    for v in &mut arr[20..200] {
                        *v = (*v as i32 + 5).min(511) as u16;
                    }
                    record.stored[ty] = Some(arr);
                }
                3 => {
                    // heavy mixed residual
                    mask |= 1 << ty;
                    let arr: [u16; COLS] = std::array::from_fn(|c| {
                        let d = (seed(c + seed_v) % 61) as i32 - 30;
                        (computed[ty][c] + d).clamp(0, 511) as u16
                    });
                    record.stored[ty] = Some(arr);
                }
                _ => {}
            }
        }
        record.canonical = seed_v != 4;
        if !record.canonical {
            for ty in 0..TYPES {
                record.positions[ty] = (seed_v + ty) as u8;
            }
        }
        for ty in 0..TYPES {
            if let Some(s) = &record.stored[ty] {
                record.mode[ty] = residual_mode(s, &computed[ty]);
            }
        }
        (mask, record, computed)
    }

    #[test]
    fn synthetic_heightmap_residual_round_trips() {
        let chunks: Vec<_> = (0..24).map(make_chunk).collect();
        let mut enc = HeightmapEncoder::new();
        for (mask, record, computed) in &chunks {
            let computed_ref: &[[i32; COLS]; TYPES] = computed.as_slice().try_into().unwrap();
            let input = ChunkInput {
                mask: *mask,
                computed: computed_ref,
                record,
            };
            enc.encode_chunk(&input).unwrap();
        }
        let bytes = enc.finish();
        let mut dec = RangeDecoder::new(&bytes);
        let mut model = HeightmapDecoder::new();
        for (i, (mask, want, computed)) in chunks.iter().enumerate() {
            let computed_ref: &[[i32; COLS]; TYPES] = computed.as_slice().try_into().unwrap();
            let got = model
                .decode_chunk(*mask, computed_ref, chunks.len() - i, &mut dec)
                .unwrap();
            assert_eq!(got.canonical, want.canonical);
            for ty in 0..TYPES {
                if *mask & (1 << ty) != 0 {
                    assert_eq!(got.positions[ty], want.positions[ty], "chunk {i} type {ty}");
                }
                match (&got.stored[ty], &want.stored[ty]) {
                    (Some(a), Some(b)) => assert_eq!(a, b, "chunk {i} type {ty}"),
                    (None, Some(b)) => {
                        // Simple chunks carry no arrays; they must be exact.
                        for c in 0..COLS {
                            assert_eq!(b[c] as i32, computed_ref[ty][c], "chunk {i} type {ty}");
                        }
                    }
                    (None, None) => {}
                    _ => panic!("chunk {i} type {ty} presence differs"),
                }
            }
        }
    }

    #[test]
    fn all_exact_chunks_collapse_to_a_tiny_stream() {
        let computed: Vec<[i32; COLS]> = (0..TYPES).map(base_computed).collect();
        let computed_ref: &[[i32; COLS]; TYPES] = computed.as_slice().try_into().unwrap();
        let mut record = ChunkRecord::default();
        let mask = 0b111111;
        for ty in 0..TYPES {
            record.stored[ty] = Some(std::array::from_fn(|c| computed[ty][c] as u16));
        }
        let input = ChunkInput {
            mask,
            computed: computed_ref,
            record: &record,
        };
        let mut enc = HeightmapEncoder::new();
        for _ in 0..1000 {
            enc.encode_chunk(&input).unwrap();
        }
        let bytes = enc.finish();
        assert!(
            bytes.len() <= 12,
            "1000 exact chunks should be near-free, got {} bytes",
            bytes.len()
        );
        let mut dec = RangeDecoder::new(&bytes);
        let mut model = HeightmapDecoder::new();
        for i in 0..1000 {
            let got = model
                .decode_chunk(mask, computed_ref, 1000 - i, &mut dec)
                .unwrap();
            assert!(got.canonical);
            for ty in 0..TYPES {
                assert!(
                    got.stored[ty].is_none(),
                    "an exact chunk needs no stored array (type {ty})"
                );
            }
        }
    }
}
