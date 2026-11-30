//! A voxel-aware PAQ model: the symbol is a section's local palette index, and
//! the contexts are actual 3-D neighbours (left, below, back), not the bytes of
//! an NBT stream.
//!
//! This is the piece a generic byte PAQ lacks: when the left/below/back voxels
//! are all stone, the model gets a direct signal that the current voxel is
//! stone, without having to learn it from a byte history that is interrupted
//! by NBT headers and palettes.

use crate::greedy::{idx, SEC, VOL};
use crate::paq::{squash, stretch, RangeEncoder};

const NIN: usize = 7; // six contexts + bias
const TBITS: usize = 18;
const TSIZE: usize = 1 << TBITS;
const TMASK: u64 = (TSIZE - 1) as u64;

pub struct VoxelModel {
    tables: Vec<Vec<u16>>,
    weights: Vec<[i32; NIN]>,
}

impl VoxelModel {
    pub fn new() -> Self {
        VoxelModel {
            tables: (0..NIN - 1).map(|_| vec![32768u16; TSIZE]).collect(),
            weights: vec![[0; NIN]; 8],
        }
    }

    fn reset_weights(&mut self) {
        for w in &mut self.weights {
            for x in w.iter_mut() {
                *x = 8192;
            }
            w[NIN - 1] = 0;
        }
    }

    #[inline]
    fn tindex(slot: usize, ctx: u64, prefix: u32) -> usize {
        let mut key = ctx ^ ((slot as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        key ^= (prefix as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        key = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((key >> 24) & TMASK) as usize
    }

    fn contexts(nb: &Neighbours, palette_bucket: u64) -> [u64; NIN - 1] {
        [
            palette_bucket,
            nb.left as u64,
            nb.below as u64,
            nb.back as u64,
            nb.left as u64 | (nb.below as u64) << 8 | (nb.back as u64) << 16,
            nb.left as u64 | (nb.below as u64) << 8 | nb.run as u64,
        ]
    }

    fn predict(&self, ctx: &[u64; NIN - 1], bitpos: usize, prefix: u32) -> (i32, [i32; NIN]) {
        let mut st = [0i32; NIN];
        for k in 0..NIN - 1 {
            let i = Self::tindex(k, ctx[k], prefix);
            let p = (self.tables[k][i] as i32 >> 4).clamp(1, 4095);
            st[k] = stretch(p);
        }
        st[NIN - 1] = 256;
        let w = &self.weights[bitpos];
        let mut dot: i64 = 0;
        for i in 0..NIN {
            dot += w[i] as i64 * st[i] as i64;
        }
        (squash((dot >> 16) as i32), st)
    }

    fn update(&mut self, ctx: &[u64; NIN - 1], bitpos: usize, prefix: u32, bit: u8, p: i32, st: [i32; NIN]) {
        let err = ((bit as i32) << 12) - p;
        let w = &mut self.weights[bitpos];
        for i in 0..NIN {
            w[i] = (w[i] + ((err * st[i]) >> 13)).clamp(-(1 << 22), 1 << 22);
        }
        for k in 0..NIN - 1 {
            let i = Self::tindex(k, ctx[k], prefix);
            let cur = self.tables[k][i] as i32;
            let target = if bit == 1 { 65535 } else { 0 };
            self.tables[k][i] = (cur + ((target - cur) >> 3)) as u16;
        }
    }

    /// Encode one section's local indices. The model persists across sections
    /// in the region; neighbour contexts reset at section boundaries.
    pub fn encode_section(&mut self, indices: &[u16; VOL], palette_len: usize, enc: &mut RangeEncoder) {
        if self.weights[NIN - 1][0] == 0 && self.weights[0][0] == 0 {
            self.reset_weights();
        }
        let palette_bucket = (palette_len as u64).min(255);
        for z in 0..SEC {
            for y in 0..SEC {
                let mut run = 0u8;
                for x in 0..SEC {
                    let v = indices[idx(x, y, z)];
                    let left = if x > 0 { indices[idx(x - 1, y, z)] } else { 0 };
                    let below = if y > 0 { indices[idx(x, y - 1, z)] } else { 0 };
                    let back = if z > 0 { indices[idx(x, y, z - 1)] } else { 0 };
                    let nb = Neighbours {
                        left: left as u8,
                        below: below as u8,
                        back: back as u8,
                        run,
                    };
                    let ctx = Self::contexts(&nb, palette_bucket);
                    let sym = v as u8;
                    let mut prefix = 1u32;
                    for bitpos in 0..8 {
                        let bit = (sym >> (7 - bitpos)) & 1;
                        let (p, st) = self.predict(&ctx, bitpos, prefix);
                        // RangeEncoder takes P(bit=0).
                        enc.encode(bit, 4096 - p);
                        self.update(&ctx, bitpos, prefix, bit, p, st);
                        prefix = (prefix << 1) | bit as u32;
                    }
                    if v == left {
                        run = run.saturating_add(1);
                    } else {
                        run = 0;
                    }
                }
            }
        }
    }

    pub fn decode_section(&mut self, palette_len: usize, dec: &mut crate::paq::RangeDecoder<'_>, out: &mut [u16; VOL]) {
        if self.weights[0][0] == 0 {
            self.reset_weights();
        }
        let palette_bucket = (palette_len as u64).min(255);
        for z in 0..SEC {
            for y in 0..SEC {
                let mut run = 0u8;
                for x in 0..SEC {
                    let left = if x > 0 { out[idx(x - 1, y, z)] } else { 0 };
                    let below = if y > 0 { out[idx(x, y - 1, z)] } else { 0 };
                    let back = if z > 0 { out[idx(x, y, z - 1)] } else { 0 };
                    let nb = Neighbours {
                        left: left as u8,
                        below: below as u8,
                        back: back as u8,
                        run,
                    };
                    let ctx = Self::contexts(&nb, palette_bucket);
                    let mut prefix = 1u32;
                    let mut sym = 0u8;
                    for bitpos in 0..8 {
                        let (p, st) = self.predict(&ctx, bitpos, prefix);
                        let bit = dec.decode(4096 - p);
                        self.update(&ctx, bitpos, prefix, bit, p, st);
                        sym = (sym << 1) | bit;
                        prefix = (prefix << 1) | bit as u32;
                    }
                    let v = sym as u16;
                    if v as usize >= palette_len {
                        // Corrupt input; clamp so the caller can still finish.
                        out[idx(x, y, z)] = 0;
                        run = 0;
                    } else {
                        out[idx(x, y, z)] = v;
                        if v == left {
                            run = run.saturating_add(1);
                        } else {
                            run = 0;
                        }
                    }
                }
            }
        }
    }
}

struct Neighbours {
    left: u8,
    below: u8,
    back: u8,
    run: u8,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paq::{RangeDecoder, RangeEncoder};

    #[test]
    fn section_round_trips() {
        let mut indices = [0u16; VOL];
        for z in 0..SEC {
            for y in 0..SEC {
                for x in 0..SEC {
                    indices[idx(x, y, z)] = ((x / 3 + y / 4 + z / 5) % 5) as u16;
                }
            }
        }
        let mut m = VoxelModel::new();
        let mut enc = RangeEncoder::new();
        for _ in 0..4 {
            m.encode_section(&indices, 5, &mut enc);
        }
        let bytes = enc.finish();
        let mut m = VoxelModel::new();
        let mut dec = RangeDecoder::new(&bytes);
        for _ in 0..4 {
            let mut out = [0u16; VOL];
            m.decode_section(5, &mut dec, &mut out);
            assert_eq!(out, indices);
        }
    }
}
