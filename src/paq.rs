//! A small PAQ-style context-mixing coder for the box-symbol stream.
//!
//! It is deliberately not a full PAQ8: no dictionary preprocessing, no neural
//! mixer, no dozens of models. What it keeps is the part that matters for this
//! data:
//!
//! * bitwise binary arithmetic coding (LZMA-style range coder),
//! * context models per field (orders of that field's own history),
//! * logistic mixing with per-field/per-bit weights,
//! * optional APM/SSE refinement,
//! * online adaptation: the decoder learns exactly the same model, so nothing
//!   is shipped.
//!
//! The stream is the same 8-bytes-per-box intermediate the Huffman path uses.
//! Byte position modulo 8 identifies the field, and field id is mixed into every
//! context hash, so the eight box fields do not pollute one another's statistics.
//!
//! `PaqParams` is shared with the CUDA encoder. The GPU build uses the same
//! model without the APM stage (and with smaller tables); an archive records
//! the parameters so the decoder builds exactly the model the encoder used.

pub const FIELDS: usize = 8;
pub const MAX_ORDERS: usize = 6;
pub const MAX_CROSS: usize = 4;
pub const MAX_TABLES: usize = MAX_ORDERS + MAX_CROSS + 1;
pub const MAX_NIN: usize = MAX_TABLES + 2;
const MAX_TABLE_BITS: u32 = 19;

/// Model parameters. `Default` is the CPU model used for normal PAQ archives.
#[derive(Clone, Copy, Debug)]
pub struct PaqParams {
    pub table_bits: u32,
    pub orders: usize,
    pub cross: usize,
    pub block_ctx: bool,
    pub lr_shift: i32,
    pub rate_shift: i32,
    pub weight_init: i32,
    pub apm: bool,
    /// Weight of the APM output out of 8 (0 = ignore, 6 = the CPU default).
    pub apm_blend: i32,
    pub apm_rate_shift: i32,
    /// Enable a match model (LZP-style prediction from the last occurrence of
    /// the previous 4 symbols). Useful for byte streams; off for boxes.
    pub match_model: bool,
}

impl Default for PaqParams {
    fn default() -> Self {
        PaqParams {
            table_bits: MAX_TABLE_BITS,
            orders: 5,
            cross: 4,
            block_ctx: true,
            lr_shift: 13,
            rate_shift: 2,
            weight_init: 8192,
            apm: true,
            apm_blend: 6,
            apm_rate_shift: 6,
            match_model: false,
        }
    }
}

impl PaqParams {
    pub fn nin(&self) -> usize {
        self.orders + self.cross + self.block_ctx as usize + 1
    }
    pub fn tables(&self) -> usize {
        self.orders + self.cross + self.block_ctx as usize
    }
    pub fn validate(&self) -> bool {
        self.table_bits >= 8
            && self.table_bits <= MAX_TABLE_BITS
            && self.orders >= 1
            && self.orders <= MAX_ORDERS
            && self.cross <= MAX_CROSS
            && self.nin() <= MAX_NIN
            && (0..8).contains(&self.apm_blend)
            && (1..=15).contains(&self.lr_shift)
            && (1..=8).contains(&self.rate_shift)
            && (1..=8).contains(&self.apm_rate_shift)
            && self.orders + self.cross + self.block_ctx as usize + 1 <= MAX_NIN - 1
    }
}

pub struct PaqModel {
    p: PaqParams,
    tables: Vec<Vec<u16>>,
    hist: [u64; FIELDS],
    weights: Vec<[i32; MAX_NIN]>,
    /// Last bytes in processing order, shared by all fields.
    last_stream: u64,
    /// Block id of the previous box.
    prev_block: u16,
    /// Secondary symbol estimation: per field/bit/previous-symbol curve.
    apm: Vec<u16>,
    history: Vec<u8>,
    match_table: Vec<u32>,
    match_pos: usize,
    match_len: u32,
    match_active: bool,
    match_mismatch: bool,
}

impl PaqModel {
    pub fn new() -> Self {
        Self::with_params(PaqParams::default())
    }

    pub fn with_params(p: PaqParams) -> Self {
        assert!(p.validate(), "invalid PAQ params: {p:?}");
        let tsize = 1usize << p.table_bits;
        let mut m = PaqModel {
            p,
            tables: (0..MAX_TABLES).map(|_| vec![32768u16; tsize]).collect(),
            hist: [0; FIELDS],
            weights: vec![[0; MAX_NIN]; FIELDS * 8],
            last_stream: 0,
            prev_block: 0,
            apm: Vec::new(),
            history: Vec::new(),
            match_table: Vec::new(),
            match_pos: 0,
            match_len: 0,
            match_active: false,
            match_mismatch: false,
        };
        m.reset();
        m
    }

    pub fn params(&self) -> PaqParams {
        self.p
    }

    pub fn reset(&mut self) {
        for t in &mut self.tables {
            t.fill(32768);
        }
        self.hist = [0; FIELDS];
        self.last_stream = 0;
        self.prev_block = 0;
        if self.p.apm {
            self.apm = vec![0u16; FIELDS * 8 * 256 * 33];
            for field in 0..FIELDS {
                for bitpos in 0..8 {
                    for ctx in 0..256 {
                        let base = ((field * 8 + bitpos) * 256 + ctx) * 33;
                        for b in 0..33 {
                            let p = squash(((b as i32) - 16) * 128).clamp(1, 4095);
                            self.apm[base + b] = ((p as u32) << 4) as u16;
                        }
                    }
                }
            }
        } else {
            self.apm.clear();
        }
        if self.p.match_model {
            self.history.clear();
            self.match_table = vec![0u32; 1 << 20];
            self.match_pos = 0;
            self.match_len = 0;
            self.match_active = false;
        } else {
            self.history.clear();
            self.match_table.clear();
        }
        self.match_mismatch = false;
        let nin = self.p.nin();
        for w in &mut self.weights {
            for (i, x) in w.iter_mut().enumerate() {
                *x = if i < nin - 1 { self.p.weight_init } else { 0 };
            }
        }
    }

    #[inline]
    fn table_mask(&self) -> u64 {
        (1u64 << self.p.table_bits) - 1
    }

    #[inline]
    fn table_index(&self, slot: usize, field: usize, ctx: u64, prefix: u32) -> usize {
        let mut key = ctx
            ^ ((field as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ ((slot as u64 + 1) << 5);
        key ^= (prefix as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        key = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((key >> 24) & self.table_mask()) as usize
    }

    #[inline]
    fn inputs(&self, field: usize, prefix: u32, block_ctx: u16) -> [i32; MAX_NIN] {
        let mut st = [0i32; MAX_NIN];
        let h = self.hist[field];
        for k in 0..self.p.orders {
            let mask = if k == 0 { 0 } else { (1u64 << (8 * k)) - 1 };
            let idx = self.table_index(k, field, h & mask, prefix);
            let p = (self.tables[k][idx] as i32 >> 4).clamp(1, 4095);
            st[k] = stretch(p);
        }
        for j in 0..self.p.cross {
            let ctx = self.last_stream >> (8 * j);
            let k = self.p.orders + j;
            let idx = self.table_index(k, field, ctx, prefix);
            let p = (self.tables[k][idx] as i32 >> 4).clamp(1, 4095);
            st[k] = stretch(p);
        }
        if self.p.block_ctx {
            let k = self.p.orders + self.p.cross;
            let idx = self.table_index(k, field, block_ctx as u64, prefix);
            let p = (self.tables[k][idx] as i32 >> 4).clamp(1, 4095);
            st[k] = stretch(p);
        }
        st[self.p.nin() - 1] = 256; // bias
        st
    }

    #[inline]
    fn predict(
        &self,
        field: usize,
        bitpos: usize,
        prefix: u32,
        block_ctx: u16,
    ) -> (i32, i32, [i32; MAX_NIN], usize, i32) {
        let mut st = self.inputs(field, prefix, block_ctx);
        st[MAX_NIN - 1] = self.match_input(bitpos);
        let nin = self.p.nin();
        let w = &self.weights[field * 8 + bitpos];
        let mut dot: i64 = 0;
        for i in 0..nin {
            dot += (w[i] as i64) * (st[i] as i64);
        }
        let p_mix = squash((dot >> 16) as i32);
        if !self.p.apm {
            return (p_mix, p_mix, st, 0, 0);
        }

        // APM: refine the mixer output with the last symbol of this field.
        let ctx = (self.hist[field] & 0xff) as usize;
        let base = ((field * 8 + bitpos) * 256 + ctx) * 33;
        let v = p_mix * 32;
        let b = (v >> 12) as usize;
        let wgt = v & 0xFFF;
        let t0 = self.apm[base + b] as i32;
        let t1 = self.apm[base + b + 1] as i32;
        let p_apm = (((t0 * (4096 - wgt) + t1 * wgt) >> 12) >> 4).clamp(1, 4095);
        let blend = self.p.apm_blend;
        let p = (p_mix * (8 - blend) + p_apm * blend) >> 3;
        (p, p_mix, st, base + b, wgt)
    }

    #[inline]
    fn update(
        &mut self,
        field: usize,
        bitpos: usize,
        prefix: u32,
        block_ctx: u16,
        bit: u8,
        p_mix: i32,
        st: [i32; MAX_NIN],
        apm_idx: usize,
        apm_w: i32,
    ) {
        if let Some(pred) = self.match_pred(bitpos) {
            if pred != bit {
                self.match_mismatch = true;
            }
        }
        let err = ((bit as i32) << 12) - p_mix;
        let w = &mut self.weights[field * 8 + bitpos];
        for i in 0..MAX_NIN {
            let delta = (err * st[i]) >> self.p.lr_shift;
            w[i] = (w[i] + delta).clamp(-(1 << 22), 1 << 22);
        }
        if self.p.apm {
            let target = if bit == 1 { 65535 } else { 0 };
            for (slot, weight) in [(apm_idx, 4096 - apm_w), (apm_idx + 1, apm_w)] {
                let cur = self.apm[slot] as i32;
                let delta = (((target - cur) >> self.p.apm_rate_shift) * weight) >> 12;
                self.apm[slot] = (cur + delta) as u16;
            }
        }
        let h = self.hist[field];
        for k in 0..self.p.orders {
            let mask = if k == 0 { 0 } else { (1u64 << (8 * k)) - 1 };
            let idx = self.table_index(k, field, h & mask, prefix);
            self.train(k, idx, bit);
        }
        for j in 0..self.p.cross {
            let idx = self.table_index(
                self.p.orders + j,
                field,
                self.last_stream >> (8 * j),
                prefix,
            );
            self.train(self.p.orders + j, idx, bit);
        }
        if self.p.block_ctx {
            let k = self.p.orders + self.p.cross;
            let idx = self.table_index(k, field, block_ctx as u64, prefix);
            self.train(k, idx, bit);
        }
    }

    #[inline]
    fn train(&mut self, slot: usize, idx: usize, bit: u8) {
        let cur = self.tables[slot][idx] as i32;
        let target = if bit == 1 { 65535 } else { 0 };
        self.tables[slot][idx] = (cur + ((target - cur) >> self.p.rate_shift)) as u16;
    }

    #[inline]
    fn push_history(&mut self, field: usize, sym: u8) {
        self.hist[field] = (self.hist[field] << 8) | sym as u64;
        self.last_stream = (self.last_stream << 8) | sym as u64;
        if !self.p.match_model {
            return;
        }
        let mut h = 0u64;
        let n = self.history.len();
        for i in n.saturating_sub(4)..n {
            h = (h << 8) | self.history[i] as u64;
        }
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let slot = ((h >> 32) as usize) & ((1 << 20) - 1);
        let prev = self.match_table[slot];
        if self.match_active && !self.match_mismatch {
            self.match_len = self.match_len.saturating_add(1);
            if self.match_pos < self.history.len() {
                self.match_pos += 1;
            } else {
                self.match_active = false;
            }
        } else if prev != 0 {
            self.match_pos = (prev - 1) as usize;
            self.match_len = 1;
            self.match_active = true;
        } else {
            self.match_active = false;
        }
        self.match_table[slot] = (self.history.len() + 1) as u32;
        self.match_mismatch = false;
        self.history.push(sym);
    }

    #[inline]
    fn match_pred(&self, bitpos: usize) -> Option<u8> {
        if !self.p.match_model
            || !self.match_active
            || self.match_mismatch
            || self.match_pos >= self.history.len()
        {
            return None;
        }
        Some((self.history[self.match_pos] >> (7 - bitpos)) & 1)
    }

    #[inline]
    fn match_input(&self, bitpos: usize) -> i32 {
        let Some(bit) = self.match_pred(bitpos) else {
            return 0;
        };
        let conf = match self.match_len {
            0..=1 => 0,
            2..=3 => 256,
            4..=7 => 640,
            8..=15 => 1024,
            _ => 1600,
        };
        if bit == 1 {
            conf
        } else {
            -conf
        }
    }

    pub fn encode_bytes(&mut self, bytes: &[u8], enc: &mut RangeEncoder) {
        for (i, &sym) in bytes.iter().enumerate() {
            let field = i % FIELDS;
            self.encode_symbol(field, sym, self.prev_block, enc);
        }
    }

    /// Encode one box. Block id goes first so the geometry fields can use it
    /// as context; the output array stays in canonical field order.
    pub fn encode_box(&mut self, syms: &[u8; FIELDS], enc: &mut RangeEncoder) {
        const ORDER: [usize; FIELDS] = [6, 7, 0, 1, 2, 3, 4, 5];
        let mut cur_block = 0u16;
        for &k in ORDER.iter() {
            let block_ctx = if k == 6 || k == 7 {
                self.prev_block
            } else {
                cur_block
            };
            self.encode_symbol(k, syms[k], block_ctx, enc);
            if k == 6 {
                cur_block = syms[6] as u16;
            } else if k == 7 {
                cur_block |= (syms[7] as u16) << 8;
            }
        }
        self.prev_block = cur_block;
    }

    /// Decode one box, mirroring `encode_box`.
    pub fn decode_box(&mut self, dec: &mut RangeDecoder<'_>) -> [u8; FIELDS] {
        const ORDER: [usize; FIELDS] = [6, 7, 0, 1, 2, 3, 4, 5];
        let mut out = [0u8; FIELDS];
        let mut cur_block = 0u16;
        for &k in ORDER.iter() {
            let block_ctx = if k == 6 || k == 7 {
                self.prev_block
            } else {
                cur_block
            };
            out[k] = self.decode_symbol(k, block_ctx, dec);
            if k == 6 {
                cur_block = out[6] as u16;
            } else if k == 7 {
                cur_block |= (out[7] as u16) << 8;
            }
        }
        self.prev_block = cur_block;
        out
    }

    fn encode_symbol(&mut self, field: usize, sym: u8, block_ctx: u16, enc: &mut RangeEncoder) {
        self.match_mismatch = false;
        let mut prefix = 1u32;
        for bitpos in 0..8 {
            let bit = (sym >> (7 - bitpos)) & 1;
            let (p, p_mix, st, apm_idx, apm_w) = self.predict(field, bitpos, prefix, block_ctx);
            enc.encode(bit, 4096 - p);
            self.update(
                field, bitpos, prefix, block_ctx, bit, p_mix, st, apm_idx, apm_w,
            );
            prefix = (prefix << 1) | bit as u32;
        }
        self.push_history(field, sym);
    }

    fn decode_symbol(&mut self, field: usize, block_ctx: u16, dec: &mut RangeDecoder<'_>) -> u8 {
        self.match_mismatch = false;
        let mut prefix = 1u32;
        let mut sym = 0u8;
        for bitpos in 0..8 {
            let (p, p_mix, st, apm_idx, apm_w) = self.predict(field, bitpos, prefix, block_ctx);
            let bit = dec.decode(4096 - p);
            self.update(
                field, bitpos, prefix, block_ctx, bit, p_mix, st, apm_idx, apm_w,
            );
            sym = (sym << 1) | bit;
            prefix = (prefix << 1) | bit as u32;
        }
        self.push_history(field, sym);
        sym
    }

    /// Decode a flat byte stream written by `encode_bytes`.
    pub fn decode_stream(&mut self, enc: &[u8], n: usize) -> Vec<u8> {
        let mut dec = RangeDecoder::new(enc);
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.decode_symbol(0, 0, &mut dec));
        }
        out
    }
}

/// LZMA-style binary range encoder. `prob` is P(bit == 0) in 1..4095.
pub struct RangeEncoder {
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    out: Vec<u8>,
}

impl RangeEncoder {
    pub fn new() -> Self {
        RangeEncoder {
            low: 0,
            range: 0xFFFF_FFFF,
            cache: 0,
            cache_size: 1,
            out: Vec::new(),
        }
    }

    #[inline]
    pub fn encode(&mut self, bit: u8, prob0: i32) {
        let p = prob0.clamp(1, 4095) as u32;
        let bound = (self.range >> 12) * p;
        if bit == 0 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        while self.range < (1 << 24) {
            self.range <<= 8;
            self.shift_low();
        }
    }

    #[inline]
    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = (self.low >> 24) as u8;
        }
        self.cache_size += 1;
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }

    pub fn finish(mut self) -> Vec<u8> {
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

/// Matching decoder. `buf` must be the encoder output.
pub struct RangeDecoder<'a> {
    buf: &'a [u8],
    pos: usize,
    code: u32,
    range: u32,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        let mut d = RangeDecoder {
            buf,
            pos: 0,
            code: 0,
            range: 0xFFFF_FFFF,
        };
        // The encoder emits a leading zero byte.
        for _ in 0..5 {
            d.code = (d.code << 8) | d.next() as u32;
        }
        d
    }

    #[inline]
    fn next(&mut self) -> u8 {
        let b = self.buf.get(self.pos).copied().unwrap_or(0);
        self.pos += 1;
        b
    }

    #[inline]
    pub fn decode(&mut self, prob0: i32) -> u8 {
        let p = prob0.clamp(1, 4095) as u32;
        let bound = (self.range >> 12) * p;
        let bit;
        if self.code < bound {
            self.range = bound;
            bit = 0;
        } else {
            self.code -= bound;
            self.range -= bound;
            bit = 1;
        }
        while self.range < (1 << 24) {
            self.range <<= 8;
            self.code = (self.code << 8) | self.next() as u32;
        }
        bit
    }
}

/// Compress a flat byte stream (the NBT skeleton) with the default model.
pub fn encode_stream(data: &[u8]) -> Vec<u8> {
    let p = PaqParams {
        orders: 6,
        match_model: true,
        ..PaqParams::default()
    };
    let mut model = PaqModel::with_params(p);
    let mut enc = RangeEncoder::new();
    for &b in data {
        model.encode_symbol(0, b, 0, &mut enc);
    }
    enc.finish()
}

/// Decode `n` bytes written by [`encode_stream`].
pub fn decode_stream(enc: &[u8], n: usize) -> Vec<u8> {
    let p = PaqParams {
        orders: 6,
        match_model: true,
        ..PaqParams::default()
    };
    PaqModel::with_params(p).decode_stream(enc, n)
}

fn stretch_table() -> &'static [i32; 4096] {
    use std::sync::OnceLock;
    static T: OnceLock<[i32; 4096]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0i32; 4096];
        for i in 1..4096 {
            let p = i as f64 / 4096.0;
            t[i] = ((p / (1.0 - p)).ln() * 256.0)
                .round()
                .clamp(-2047.0, 2047.0) as i32;
        }
        t
    })
}

#[inline]
pub(crate) fn stretch(p: i32) -> i32 {
    stretch_table()[p.clamp(0, 4095) as usize]
}

#[inline]
pub(crate) fn squash(x: i32) -> i32 {
    let x = x.clamp(-2047, 2047) as f64 / 256.0;
    let v = 4096.0 / (1.0 + (-x).exp());
    (v.round() as i32).clamp(1, 4095)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_stream_round_trips() {
        let mut seed = 0x1234_5678u32;
        let mut rng = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut boxes = Vec::new();
        for _ in 0..5000 {
            let block = (rng() % 7) as u16;
            let x0 = (rng() % 16) as u8;
            let y0 = (rng() % 16) as u8;
            let z0 = (rng() % 16) as u8;
            boxes.push([
                x0,
                0,
                y0,
                0,
                z0,
                0,
                (block & 0xff) as u8,
                (block >> 8) as u8,
            ]);
        }
        for params in [
            PaqParams::default(),
            PaqParams {
                apm: false,
                table_bits: 15,
                ..PaqParams::default()
            },
        ] {
            let mut model = PaqModel::with_params(params);
            let mut enc = RangeEncoder::new();
            for b in &boxes {
                model.encode_box(b, &mut enc);
            }
            let bytes = enc.finish();
            let mut model = PaqModel::with_params(params);
            let mut dec = RangeDecoder::new(&bytes);
            for want in &boxes {
                assert_eq!(&model.decode_box(&mut dec), want);
            }
        }
    }

    #[test]
    fn byte_stream_round_trips() {
        let data: Vec<u8> = (0..200_000)
            .map(|i| ((i * 37 + i / 11) % 251) as u8)
            .collect();
        let enc = encode_stream(&data);
        let back = decode_stream(&enc, data.len());
        assert_eq!(back, data);
    }
}
