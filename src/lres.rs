//! Dedicated light-residual coder.
//!
//! The v17 archive stores a sparse/RLE byte record per light array and then
//! compresses the whole record stream with the generic byte PAQ model. That
//! model never sees the light field it is predicting. This module codes the
//! residual *nibbles* directly with light-aware contexts, keeping block light
//! and sky light in separate models.
//!
//! A light array is represented as runs of equal nonzero residuals separated by
//! zero runs: `(zero gap, run length, delta)`. Sparse arrays have run length 1;
//! equal-delta RLE arrays become a single event. Zero runs and run lengths are
//! coded with the universal integer code below, and the delta uses a context
//! mixer whose inputs include the recomputed light value at the event, the
//! left/below/back recomputed values, the section's y, the x/z position and
//! (for sky light) the direct-sky surface / exposure, or (for block light) the
//! local emitter strength. The output is still the v17 sparse payload format,
//! so the existing residual application path stays unchanged.

use crate::range::{squash, stretch, RangeDecoder, RangeEncoder};

pub const VOXELS: usize = 4096;
const NCTX: usize = 12;
const NFIELDS: usize = 48;
const MAX_FIELD_BITS: usize = 13;
const PROB_INIT: u32 = 32768;
const COUNT_MAX: u8 = 15;
const TAG_MASK: u32 = 0x0fff;
const TAG_SHIFT: u32 = 20;
const TABLE_BITS: u8 = 16;
const GOLD: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_GOLD: u64 = 0xC2B2_AE3D_27D4_EB4F;

const F_NRUNS_NBITS: usize = 0;
const F_NRUNS_MANT: usize = 1; // + (nbits - 1), nbits 1..=13
const F_GAP_NBITS: usize = 14;
const F_GAP_MANT: usize = 15; // + (nbits - 1)
const F_RUN_NBITS: usize = 28;
const F_RUN_MANT: usize = 29; // + (nbits - 1)
const F_DELTA: usize = 42;
const DELTA_BITS: usize = 5;

/// A light-residual array and the recomputed light field that gives it context.
pub struct ArrayCtx<'a> {
    /// 0 = block light, 1 = sky light.
    pub ty: u8,
    /// Recompute light for the whole chunk, indexed by
    /// `(world_y - min_y) * 256 + z * 16 + x`.
    pub values: &'a [u8],
    /// Block emission for the whole chunk, same indexing as `values`.
    pub emission: &'a [u8],
    /// Highest world y with direct sky per column, or a sentinel below the
    /// chunk. Indexed by `z * 16 + x`.
    pub top: &'a [i32],
    pub min_y: i32,
    pub section_y: i32,
    /// Start of this array inside `values`/`emission`.
    pub off: usize,
}

impl<'a> ArrayCtx<'a> {
    fn valid(&self) -> bool {
        self.off % VOXELS == 0
            && self.off + VOXELS <= self.values.len()
            && self.emission.len() == self.values.len()
            && self.values.len() % VOXELS == 0
            && self.top.len() == 256
    }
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
fn bucket(v: i32) -> u64 {
    let v = v.max(0) as u32;
    match v {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        16..=31 => 5,
        32..=63 => 6,
        64..=127 => 7,
        128..=255 => 8,
        _ => 9,
    }
}

#[inline]
fn signed_bucket(v: i32) -> u64 {
    // Distance from the direct-sky surface: negative below, positive above.
    (v.clamp(-64, 64) + 64) as u64
}

#[inline]
fn zigzag(d: i8) -> u32 {
    let v = d as i32;
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
fn unzigzag(v: u32) -> Option<i8> {
    let d = ((v >> 1) as i32) ^ -((v & 1) as i32);
    i8::try_from(d).ok()
}

/// Build the context keys used by every bit of an event. `local` is the voxel
/// position inside the 4096-nibble array. `zero_run` is the number of zero
/// residual nibbles immediately before this event (or the previous gap when
/// the gap field itself is being coded). `last_delta` is the previous nonzero
/// residual in the same array.
fn context_keys(a: &ArrayCtx<'_>, local: usize, zero_run: u32, last_delta: i32) -> [u64; NCTX] {
    let g = a.off + local;
    let x = local % 16;
    let z = (local / 16) % 16;
    let y_local = local / 256;
    let world_y = a.min_y * 16 + (g / 256) as i32;
    let col = g % 256;

    let v = a.values[g] as u64;
    let left = if x > 0 { a.values[g - 1] as u64 } else { 0 };
    let below = if g >= 256 {
        a.values[g - 256] as u64
    } else {
        0
    };
    let back = if z > 0 { a.values[g - 16] as u64 } else { 0 };

    let (edge_a, edge_b) = if a.ty == 1 {
        let top = a.top[col];
        let surf = world_y - top;
        let top_bucket = ((top - a.min_y * 16).clamp(0, 511) / 16) as u64;
        (signed_bucket(surf), top_bucket)
    } else {
        let emission = if g < a.emission.len() {
            a.emission[g] as u64
        } else {
            0
        };
        // Emitter proximity: strongest emitter in the surrounding 3x3x3 cells.
        let cy = g / 256;
        let cx = g % 16;
        let cz = (g / 16) % 16;
        let mut best = 0u64;
        for dy in -1i32..=1 {
            let yy = cy as i32 + dy;
            if yy < 0 || yy * 256 >= a.emission.len() as i32 {
                continue;
            }
            for dz in -1i32..=1 {
                let zz = cz as i32 + dz;
                if !(0..16).contains(&zz) {
                    continue;
                }
                for dx in -1i32..=1 {
                    let xx = cx as i32 + dx;
                    if !(0..16).contains(&xx) {
                        continue;
                    }
                    let idx = (yy * 256 + zz * 16 + xx) as usize;
                    if let Some(&e) = a.emission.get(idx) {
                        best = best.max(e as u64);
                    }
                }
            }
        }
        (emission, best)
    };

    let y_bucket = ((a.section_y.clamp(-1024, 1024) as i64 + 1024) / 16) as u64;
    let mut k = [0u64; NCTX];
    k[0] = v;
    k[1] = left;
    k[2] = below;
    k[3] = back;
    k[4] = left | below << 4 | back << 8;
    k[5] = y_local as u64 | y_bucket << 4;
    k[6] = x as u64 | (z as u64) << 4 | (local as u64 / 16) << 8;
    k[7] = bucket(zero_run as i32) | bucket(last_delta.unsigned_abs() as i32) << 4;
    k[8] = edge_a;
    k[9] = edge_b;
    k[10] = (last_delta + 15) as u64;
    k[11] = v | left << 4 | below << 8 | back << 12;
    k
}

struct LightModel {
    tmask: u64,
    tables: Vec<Vec<u32>>,
    weights: Vec<[i32; NCTX + 1]>,
}

struct Prediction {
    p_mix: i32,
    p: i32,
    st: [i32; NCTX + 1],
}

impl LightModel {
    fn new(_ty: u8) -> Self {
        let size = 1usize << TABLE_BITS;
        let mut m = LightModel {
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
        let p = p_mix;
        Prediction { p_mix, p, st }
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
        enc.encode(bit, 4096 - pred.p);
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
        let bit = dec.decode(4096 - pred.p);
        self.update(keys, field, bitpos, prefix, bit, &pred);
        bit
    }

    /// Universal code: a 4-bit bit-length and the lower bits. Values up to
    /// 8191 are supported, which covers every gap, run length and run count in
    /// a 4096-nibble array.
    fn encode_uint(
        &mut self,
        nbits_field: usize,
        mant_field: usize,
        value: u32,
        keys: &[u64; NCTX],
        enc: &mut RangeEncoder,
    ) -> Result<(), String> {
        if value >= (1 << 13) {
            return Err("light residual token is too large".into());
        }
        let nbits = if value == 0 {
            0
        } else {
            (32 - value.leading_zeros()) as usize
        };
        let mut prefix = 1u32;
        for bitpos in 0..4 {
            let bit = ((nbits >> (3 - bitpos)) & 1) as u8;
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
        for bitpos in 0..4 {
            let bit = self.decode_bit(keys, nbits_field, bitpos, prefix, dec);
            nbits = (nbits << 1) | bit as usize;
            prefix = (prefix << 1) | bit as u32;
        }
        if nbits > 13 {
            return Err("bad light residual token length".into());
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
        // `value` currently has nbits+1 bits; drop the implicit leading one.
        Ok(value & ((1 << nbits) - 1))
    }

    fn encode_delta(
        &mut self,
        d: i8,
        keys: &[u64; NCTX],
        enc: &mut RangeEncoder,
    ) -> Result<(), String> {
        if d == 0 {
            return Err("zero delta in light residual run".into());
        }
        let code = zigzag(d);
        let mut prefix = 1u32;
        for bitpos in 0..DELTA_BITS {
            let bit = ((code >> (DELTA_BITS - 1 - bitpos)) & 1) as u8;
            self.code_bit(keys, F_DELTA, bitpos, prefix, bit, enc);
            prefix = (prefix << 1) | bit as u32;
        }
        Ok(())
    }

    fn decode_delta(
        &mut self,
        keys: &[u64; NCTX],
        dec: &mut RangeDecoder<'_>,
    ) -> Result<i8, String> {
        let mut code = 0u32;
        let mut prefix = 1u32;
        for bitpos in 0..DELTA_BITS {
            let bit = self.decode_bit(keys, F_DELTA, bitpos, prefix, dec);
            code = (code << 1) | bit as u32;
            prefix = (prefix << 1) | bit as u32;
        }
        if code == 0 || code > 30 {
            return Err("bad light residual delta".into());
        }
        unzigzag(code).ok_or_else(|| "bad light residual delta value".into())
    }
}

fn build_runs(diff: &[i8]) -> Result<Vec<(u32, u32, i8)>, String> {
    if diff.len() != VOXELS {
        return Err("light residual array has the wrong length".into());
    }
    let mut runs = Vec::new();
    let mut i = 0usize;
    let mut last_end = 0usize;
    while i < VOXELS {
        while i < VOXELS && diff[i] == 0 {
            i += 1;
        }
        if i >= VOXELS {
            break;
        }
        let gap = (i - last_end) as u32;
        let d = diff[i];
        if d == 0 || !(-15..=15).contains(&(d as i32)) {
            return Err("light residual delta is out of range".into());
        }
        let start = i;
        i += 1;
        while i < VOXELS && diff[i] == d {
            i += 1;
        }
        runs.push((gap, (i - start) as u32, d));
        last_end = i;
    }
    Ok(runs)
}

pub struct LightEncoder {
    ty: u8,
    model: LightModel,
    enc: RangeEncoder,
}

impl LightEncoder {
    pub fn new(ty: u8) -> Self {
        LightEncoder {
            ty,
            model: LightModel::new(ty),
            enc: RangeEncoder::new(),
        }
    }

    pub fn encode_array(&mut self, a: &ArrayCtx<'_>, diff: &[i8]) -> Result<(), String> {
        if a.ty != self.ty || !a.valid() {
            return Err("bad light residual array context".into());
        }
        let runs = build_runs(diff)?;
        let start_keys = context_keys(a, 0, 0, 0);
        self.model.encode_uint(
            F_NRUNS_NBITS,
            F_NRUNS_MANT,
            runs.len() as u32,
            &start_keys,
            &mut self.enc,
        )?;
        let mut pos = 0usize;
        let mut prev_gap = 0u32;
        let mut last_delta = 0i32;
        for (gap, run, d) in runs {
            let gap_keys = context_keys(a, pos, prev_gap, last_delta);
            self.model
                .encode_uint(F_GAP_NBITS, F_GAP_MANT, gap, &gap_keys, &mut self.enc)?;
            let event = pos + gap as usize;
            let keys = context_keys(a, event, gap, last_delta);
            self.model
                .encode_uint(F_RUN_NBITS, F_RUN_MANT, run - 1, &keys, &mut self.enc)?;
            self.model.encode_delta(d, &keys, &mut self.enc)?;
            pos = event + run as usize;
            prev_gap = gap;
            last_delta = d as i32;
        }
        Ok(())
    }

    pub fn finish(self) -> Vec<u8> {
        self.enc.finish()
    }
}

pub struct LightDecoder {
    ty: u8,
    model: LightModel,
}

impl LightDecoder {
    pub fn new(ty: u8) -> Self {
        LightDecoder {
            ty,
            model: LightModel::new(ty),
        }
    }

    /// Decode one array and return the v17 sparse payload:
    /// `[1, nonzero_count, index, zigzag(delta), ...]`.
    pub fn decode_array(
        &mut self,
        a: &ArrayCtx<'_>,
        dec: &mut RangeDecoder<'_>,
    ) -> Result<Vec<u8>, String> {
        if a.ty != self.ty || !a.valid() {
            return Err("bad light residual array context".into());
        }
        let start_keys = context_keys(a, 0, 0, 0);
        let nruns =
            self.model
                .decode_uint(F_NRUNS_NBITS, F_NRUNS_MANT, &start_keys, dec)? as usize;
        if nruns > VOXELS {
            return Err("bad light residual run count".into());
        }
        let mut changes: Vec<(usize, i8)> = Vec::new();
        let mut pos = 0usize;
        let mut prev_gap = 0u32;
        let mut last_delta = 0i32;
        for _ in 0..nruns {
            let remaining = VOXELS - pos;
            if remaining == 0 {
                return Err("light residual event after the array end".into());
            }
            let gap_keys = context_keys(a, pos, prev_gap, last_delta);
            let gap =
                self.model
                    .decode_uint(F_GAP_NBITS, F_GAP_MANT, &gap_keys, dec)? as usize;
            if gap >= remaining {
                return Err("light residual zero gap out of range".into());
            }
            let event = pos + gap;
            let keys = context_keys(a, event, gap as u32, last_delta);
            let run = self
                .model
                .decode_uint(F_RUN_NBITS, F_RUN_MANT, &keys, dec)? as usize
                + 1;
            if event + run > VOXELS {
                return Err("light residual run out of range".into());
            }
            let d = self.model.decode_delta(&keys, dec)?;
            for i in event..event + run {
                changes.push((i, d));
            }
            pos = event + run;
            prev_gap = gap as u32;
            last_delta = d as i32;
        }
        // The rest of the array is zero by construction.
        let mut out = Vec::with_capacity(1 + 8 + changes.len() * 3);
        out.push(1); // RESIDUAL_SPARSE
        out.extend_from_slice(&encode_var_u32(changes.len() as u32));
        for (i, d) in changes {
            out.extend_from_slice(&encode_var_u32(i as u32));
            out.extend_from_slice(&encode_var_u32(zigzag(d)));
        }
        Ok(out)
    }
}

fn encode_var_u32(mut v: u32) -> Vec<u8> {
    let mut out = Vec::new();
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx<'a>(values: &'a [u8], emission: &'a [u8], top: &'a [i32], ty: u8) -> ArrayCtx<'a> {
        ArrayCtx {
            ty,
            values,
            emission,
            top,
            min_y: -4,
            section_y: 0,
            off: 0,
        }
    }

    #[test]
    fn synthetic_runs_round_trip() {
        let ny = 8; // sections -4..3
        let mut values = vec![0u8; ny * VOXELS];
        let mut emission = vec![0u8; ny * VOXELS];
        let mut top = vec![-65i32; 256];
        for g in 0..values.len() {
            let y = g / 256;
            values[g] = ((g * 7 + y * 3) % 16) as u8;
            emission[g] = ((g / 17) % 16) as u8;
        }
        for col in 0..256 {
            top[col] = 2 * 16 + (col % 7) as i32;
        }
        for ty in 0..2u8 {
            let mut diffs = Vec::new();
            for a in 0..12 {
                let mut diff = vec![0i8; VOXELS];
                match a % 4 {
                    0 => {}
                    1 => {
                        // sparse exceptions
                        let mut i = (a * 37) % 401;
                        while i < VOXELS {
                            diff[i] = ((result_seed(i + a as usize) % 31) as i8) - 15;
                            i += 61 + a;
                        }
                    }
                    2 => {
                        // equal-delta run
                        for d in &mut diff[100..3000] {
                            *d = ((a % 7) as i8) - 3;
                        }
                    }
                    _ => {
                        // mixed runs
                        let mut i = 0;
                        let mut d = -4i8;
                        while i < VOXELS {
                            let len = 1 + (result_seed(i + a as usize) % 80) as usize;
                            for x in &mut diff[i..(i + len).min(VOXELS)] {
                                *x = d;
                            }
                            i += len + (result_seed(i + 99) % 50) as usize;
                            d = if d == 7 { -5 } else { d + 1 };
                        }
                    }
                }
                diffs.push(diff);
            }
            let mut enc = LightEncoder::new(ty);
            for (a, diff) in diffs.iter().enumerate() {
                let c = ctx(&values, &emission, &top, ty);
                let mut c = c;
                c.section_y = -4 + a as i32 * 2;
                enc.encode_array(&c, diff).unwrap();
            }
            let bytes = enc.finish();
            let mut dec = RangeDecoder::new(&bytes);
            let mut dec_model = LightDecoder::new(ty);
            for (a, diff) in diffs.iter().enumerate() {
                let mut c = ctx(&values, &emission, &top, ty);
                c.section_y = -4 + a as i32 * 2;
                let payload = dec_model.decode_array(&c, &mut dec).unwrap();
                let back = decode_sparse_for_test(&payload);
                assert_eq!(&back, diff);
            }
        }
    }

    fn result_seed(mut x: usize) -> usize {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    }

    fn decode_sparse_for_test(payload: &[u8]) -> Vec<i8> {
        assert_eq!(payload[0], 1);
        let mut r = 1usize;
        let mut read = || {
            let mut v = 0u32;
            let mut s = 0;
            loop {
                let b = payload[r];
                r += 1;
                v |= ((b & 0x7f) as u32) << s;
                if b & 0x80 == 0 {
                    break;
                }
                s += 7;
            }
            v
        };
        let n = read() as usize;
        let mut out = vec![0i8; VOXELS];
        for _ in 0..n {
            let i = read() as usize;
            out[i] = unzigzag(read()).unwrap();
        }
        out
    }
}
