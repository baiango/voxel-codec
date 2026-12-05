//! Binary range coder and logistic probability helpers.
//!
//! The voxel-PAQ models (`vpaq.rs`, `hres.rs`, `lres.rs`) share this
//! LZMA-style range coder and the `stretch`/`squash` pair used by their
//! logistic mixers.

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

impl Default for RangeEncoder {
    fn default() -> Self {
        Self::new()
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

fn squash_table() -> &'static [i32; 4096] {
    use std::sync::OnceLock;
    static T: OnceLock<[i32; 4096]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0i32; 4096];
        for (i, slot) in t.iter_mut().enumerate() {
            let x = (i as i32 - 2048) as f64 / 256.0;
            let v = 4096.0 / (1.0 + (-x).exp());
            *slot = (v.round() as i32).clamp(1, 4095);
        }
        t
    })
}

#[inline]
pub(crate) fn squash(x: i32) -> i32 {
    squash_table()[(x.clamp(-2047, 2047) + 2048) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_coder_round_trips() {
        let mut seed = 0x1234_5678u32;
        let mut rng = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let bits: Vec<(u8, i32)> = (0..200_000)
            .map(|_| ((rng() & 1) as u8, (rng() % 4095 + 1) as i32))
            .collect();
        let mut enc = RangeEncoder::new();
        for &(bit, p) in &bits {
            enc.encode(bit, p);
        }
        let bytes = enc.finish();
        let mut dec = RangeDecoder::new(&bytes);
        for &(want, p) in &bits {
            assert_eq!(dec.decode(p), want);
        }
    }
}
