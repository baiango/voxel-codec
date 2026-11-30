//! A voxel-aware PAQ model: the symbol is a section's local palette index, and
//! the contexts are actual 3-D neighbours (left, below, back), not the bytes of
//! an NBT stream.
//!
//! This is the piece a generic byte PAQ lacks: when the left/below/back voxels
//! are all stone, the model gets a direct signal that the current voxel is
//! stone, without having to learn it from a byte history that is interrupted
//! by NBT headers and palettes.
//!
//! The model is parameterised because the CUDA search tries many mixes of
//! table size, learning rates and context sets, then stores the winner in the
//! archive. The decoder only needs that parameter block.

use crate::greedy::{idx, SEC, VOL};
use crate::paq::{squash, stretch, RangeEncoder};

pub const NIN: usize = 17; // sixteen contexts + bias
pub const MAX_TBITS: u8 = 18;
pub const LAYER: usize = SEC * SEC;
pub type Section = [u8; VOL];
pub type Layer = [u8; LAYER];
const CTX_BITS: u16 = 0xFFFF;
const MIX_SETS: usize = 8;
const APM_CTX: usize = 8;
const APM_NODES: usize = 33;

/// Everything the decoder needs to reproduce the voxel model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VpaqParams {
    /// log2 of each context table. 15--18 are useful in practice.
    pub table_bits: u8,
    /// Bitmask selecting contexts 0..15: palette, left, below, back,
    /// left+below+back, left+below+run, left+below, below+back, left+run,
    /// y, y+palette, x-2, y-2, z-2, below-left, left+back.
    pub ctx_mask: u16,
    /// `p += (target - p) >> table_shift`.
    pub table_shift: u8,
    /// `w += (err * st) >> weight_shift`.
    pub weight_shift: u8,
    /// Initial mixer weight for every context (the bias weight is zero).
    pub weight_init: i32,
    /// Bit 0: SSE/APM stage after the mixer. Bit 1: mixer weights selected by
    /// the left/below/run class instead of one shared set per bit position.
    pub flags: u8,
}

impl Default for VpaqParams {
    fn default() -> Self {
        VpaqParams {
            table_bits: 17,
            ctx_mask: CTX_BITS,
            table_shift: 3,
            weight_shift: 13,
            weight_init: 8192,
            flags: 0,
        }
    }
}

impl VpaqParams {
    pub fn validate(&self) -> bool {
        (8..=MAX_TBITS).contains(&self.table_bits)
            && self.ctx_mask & CTX_BITS != 0
            && self.ctx_mask & !CTX_BITS == 0
            && (1..=12).contains(&self.table_shift)
            && (1..=20).contains(&self.weight_shift)
            && (1..=(1 << 22)).contains(&self.weight_init)
            && self.flags <= 3
    }
}

pub struct VoxelModel {
    params: VpaqParams,
    tmask: u64,
    tables: Vec<Vec<u16>>,
    weights: Vec<[i32; NIN]>,
    apm: Vec<u16>,
}

impl VoxelModel {
    pub fn new() -> Self {
        Self::with_params(VpaqParams::default())
    }

    pub fn with_params(params: VpaqParams) -> Self {
        let size = 1usize << params.table_bits;
        let mut m = VoxelModel {
            params,
            tmask: (size - 1) as u64,
            tables: (0..NIN - 1).map(|_| vec![32768u16; size]).collect(),
            weights: vec![[0; NIN]; 8 * MIX_SETS],
            apm: Vec::new(),
        };
        if params.flags & 1 != 0 {
            m.apm = vec![0u16; 8 * APM_CTX * APM_NODES];
            for bitpos in 0..8 {
                for cls in 0..APM_CTX {
                    for j in 0..APM_NODES {
                        let x = -2048 + (j as i32) * 128;
                        let p = squash(x) as u16;
                        m.apm[(bitpos * APM_CTX + cls) * APM_NODES + j] = p << 4;
                    }
                }
            }
        }
        m
    }

    pub fn params(&self) -> VpaqParams {
        self.params
    }

    fn reset_weights(&mut self) {
        let init = self.params.weight_init;
        for w in &mut self.weights {
            for x in w.iter_mut() {
                *x = init;
            }
            w[NIN - 1] = 0;
        }
    }

    #[inline]
    fn tindex(&self, slot: usize, ctx: u64, prefix: u32) -> usize {
        let mut key = ctx ^ ((slot as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        key ^= (prefix as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        key = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        ((key >> 24) & self.tmask) as usize
    }

    fn contexts(nb: &Neighbours, palette_bucket: u64) -> [u64; NIN - 1] {
        let left = nb.left as u64;
        let below = nb.below as u64;
        let back = nb.back as u64;
        [
            palette_bucket,
            left,
            below,
            back,
            left | below << 8 | back << 16,
            left | below << 8 | nb.run as u64,
            left | below << 8,
            below | back << 8,
            left | (nb.run as u64) << 8,
            nb.y as u64,
            nb.y as u64 | palette_bucket << 8,
            nb.left2 as u64,
            nb.below2 as u64,
            nb.back2 as u64,
            nb.diag as u64,
            left | back << 8,
        ]
    }

    fn predict(
        &self,
        ctx: &[u64; NIN - 1],
        bitpos: usize,
        prefix: u32,
        mix_set: usize,
        apm_cls: usize,
    ) -> (i32, [i32; NIN], i32, usize, i32) {
        let mut st = [0i32; NIN];
        for k in 0..NIN - 1 {
            if self.params.ctx_mask & (1 << k) == 0 {
                continue;
            }
            let i = self.tindex(k, ctx[k], prefix);
            let p = (self.tables[k][i] as i32 >> 4).clamp(1, 4095);
            st[k] = stretch(p);
        }
        st[NIN - 1] = 256;
        let w = &self.weights[bitpos * MIX_SETS + mix_set];
        let mut dot: i64 = 0;
        for i in 0..NIN {
            dot += w[i] as i64 * st[i] as i64;
        }
        let p_mix = squash((dot >> 16) as i32);
        if self.params.flags & 1 == 0 {
            return (p_mix, st, p_mix, 0, 0);
        }
        let base = (bitpos * APM_CTX + apm_cls) * APM_NODES;
        let s = stretch(p_mix);
        let t = ((s + 2048) * 32) as usize;
        let i = t >> 12;
        let wt = (t & 4095) as i32;
        let p0 = (self.apm[base + i] as i32) >> 4;
        let p1 = (self.apm[base + i + 1] as i32) >> 4;
        let p_final = ((p0 * (4096 - wt) + p1 * wt) >> 12).clamp(1, 4095);
        (p_mix, st, p_final, i, wt)
    }

    fn update(
        &mut self,
        ctx: &[u64; NIN - 1],
        bitpos: usize,
        prefix: u32,
        bit: u8,
        p_mix: i32,
        st: [i32; NIN],
        mix_set: usize,
        apm_cls: usize,
        apm_i: usize,
    ) {
        let err = ((bit as i32) << 12) - p_mix;
        let w = &mut self.weights[bitpos * MIX_SETS + mix_set];
        for i in 0..NIN {
            w[i] = (w[i] + ((err * st[i]) >> self.params.weight_shift)).clamp(-(1 << 22), 1 << 22);
        }
        for k in 0..NIN - 1 {
            if self.params.ctx_mask & (1 << k) == 0 {
                continue;
            }
            let i = self.tindex(k, ctx[k], prefix);
            let cur = self.tables[k][i] as i32;
            let target = if bit == 1 { 65535 } else { 0 };
            self.tables[k][i] = (cur + ((target - cur) >> self.params.table_shift)) as u16;
        }
        if self.params.flags & 1 != 0 {
            let base = (bitpos * APM_CTX + apm_cls) * APM_NODES + apm_i;
            let target = if bit == 1 { 65535 } else { 0 };
            for j in 0..2 {
                let idx = base + j;
                let cur = self.apm[idx] as i32;
                let shift = (self.params.table_shift + 4).min(10);
                self.apm[idx] = (cur + ((target - cur) >> shift)) as u16;
            }
        }
    }

    /// Encode one section's local indices. The model persists across sections
    /// in the chunk/region. `below_layer` is the top y=15 layer of the section
    /// directly underneath, or `None` when the section has no such neighbour.
    pub fn encode_section(
        &mut self,
        indices: &Section,
        palette_len: usize,
        below_layer: Option<&Layer>,
        enc: &mut RangeEncoder,
    ) {
        if self.weights[0][0] == 0 {
            self.reset_weights();
        }
        let palette_bucket = (palette_len as u64).min(255);
        for z in 0..SEC {
            for y in 0..SEC {
                let mut run = 0u8;
                for x in 0..SEC {
                    let v = indices[idx(x, y, z)];
                    let left = if x > 0 { indices[idx(x - 1, y, z)] } else { 0 };
                    let below = if y > 0 {
                        indices[idx(x, y - 1, z)]
                    } else {
                        below_layer.map_or(0, |l| l[x + SEC * z])
                    };
                    let back = if z > 0 { indices[idx(x, y, z - 1)] } else { 0 };
                    let nb = Neighbours {
                        left,
                        below,
                        back,
                        left2: if x > 1 { indices[idx(x - 2, y, z)] } else { 0 },
                        below2: if y > 1 { indices[idx(x, y - 2, z)] } else { 0 },
                        back2: if z > 1 { indices[idx(x, y, z - 2)] } else { 0 },
                        diag: if x > 0 && y > 0 {
                            indices[idx(x - 1, y - 1, z)]
                        } else {
                            0
                        },
                        run,
                        y: y as u8,
                    };
                    let ctx = Self::contexts(&nb, palette_bucket);
                    let apm_cls = (left == 0) as usize
                        | ((below == 0) as usize) << 1
                        | ((run > 0) as usize) << 2;
                    let mix_set = if self.params.flags & 2 != 0 {
                        apm_cls
                    } else {
                        0
                    };
                    let sym = v;
                    let sym_bits = (usize::BITS - (palette_len - 1).leading_zeros()) as usize;
                    let mut prefix = 1u32;
                    for bitpos in 0..sym_bits {
                        let bit = (sym >> (sym_bits - 1 - bitpos)) & 1;
                        let (p_mix, st, p, apm_i, _) =
                            self.predict(&ctx, bitpos, prefix, mix_set, apm_cls);
                        // RangeEncoder takes P(bit=0).
                        enc.encode(bit, 4096 - p);
                        self.update(
                            &ctx, bitpos, prefix, bit, p_mix, st, mix_set, apm_cls, apm_i,
                        );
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

    pub fn decode_section(
        &mut self,
        palette_len: usize,
        below_layer: Option<&Layer>,
        dec: &mut crate::paq::RangeDecoder<'_>,
        out: &mut Section,
    ) {
        if self.weights[0][0] == 0 {
            self.reset_weights();
        }
        let palette_bucket = (palette_len as u64).min(255);
        for z in 0..SEC {
            for y in 0..SEC {
                let mut run = 0u8;
                for x in 0..SEC {
                    let left = if x > 0 { out[idx(x - 1, y, z)] } else { 0 };
                    let below = if y > 0 {
                        out[idx(x, y - 1, z)]
                    } else {
                        below_layer.map_or(0, |l| l[x + SEC * z])
                    };
                    let back = if z > 0 { out[idx(x, y, z - 1)] } else { 0 };
                    let nb = Neighbours {
                        left,
                        below,
                        back,
                        left2: if x > 1 { out[idx(x - 2, y, z)] } else { 0 },
                        below2: if y > 1 { out[idx(x, y - 2, z)] } else { 0 },
                        back2: if z > 1 { out[idx(x, y, z - 2)] } else { 0 },
                        diag: if x > 0 && y > 0 {
                            out[idx(x - 1, y - 1, z)]
                        } else {
                            0
                        },
                        run,
                        y: y as u8,
                    };
                    let ctx = Self::contexts(&nb, palette_bucket);
                    let apm_cls = (left == 0) as usize
                        | ((below == 0) as usize) << 1
                        | ((run > 0) as usize) << 2;
                    let mix_set = if self.params.flags & 2 != 0 {
                        apm_cls
                    } else {
                        0
                    };
                    let mut prefix = 1u32;
                    let mut sym = 0u8;
                    let sym_bits = (usize::BITS - (palette_len - 1).leading_zeros()) as usize;
                    for bitpos in 0..sym_bits {
                        let (p_mix, st, p, apm_i, _) =
                            self.predict(&ctx, bitpos, prefix, mix_set, apm_cls);
                        let bit = dec.decode(4096 - p);
                        self.update(
                            &ctx, bitpos, prefix, bit, p_mix, st, mix_set, apm_cls, apm_i,
                        );
                        sym = (sym << 1) | bit;
                        prefix = (prefix << 1) | bit as u32;
                    }
                    let v = sym;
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

/// Deterministic configuration candidates for the CUDA search. The first
/// entry is always the current default, so a search can never make things
/// worse by picking an untried random mix.
pub fn search_configs(n: usize, seed: u64) -> Vec<VpaqParams> {
    let mut out = vec![VpaqParams {
        table_bits: 14,
        ..VpaqParams::default()
    }];
    let mut state = seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    while out.len() < n {
        // Each config independently picks a random number of context models
        // from 1 to 16 (or 17 with the bias input).
        let want_ctx = 1 + (next() % 16) as usize;
        let mut bits: [usize; 16] = std::array::from_fn(|i| i);
        for i in (1..16).rev() {
            let j = (next() as usize) % (i + 1);
            bits.swap(i, j);
        }
        let mut ctx_mask = 0u16;
        for &b in &bits[..want_ctx] {
            ctx_mask |= 1 << b;
        }
        let p = VpaqParams {
            // Search caps tables at 15 bits so one SM can run several
            // independent configurations; larger tables are still valid in
            // archives produced by hand.
            table_bits: [13, 14, 15, 15][(next() % 4) as usize],
            ctx_mask,
            table_shift: (2 + next() % 6) as u8,
            weight_shift: (9 + next() % 8) as u8,
            weight_init: [
                512, 1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152,
            ][(next() % 10) as usize],
            flags: (next() % 4) as u8,
        };
        if p.validate() && !out.contains(&p) {
            out.push(p);
        }
    }
    out
}

/// The top y=15 layer of a section, indexed `x + SEC * z`. This is the
/// neighbour layer handed to the section directly above.
pub fn top_layer(indices: &Section) -> Layer {
    let mut out = [0u8; LAYER];
    for z in 0..SEC {
        for x in 0..SEC {
            out[x + SEC * z] = indices[idx(x, SEC - 1, z)];
        }
    }
    out
}

struct Neighbours {
    left: u8,
    below: u8,
    back: u8,
    left2: u8,
    below2: u8,
    back2: u8,
    diag: u8,
    run: u8,
    y: u8,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paq::{RangeDecoder, RangeEncoder};

    fn sample() -> Section {
        let mut indices = [0u8; VOL];
        for z in 0..SEC {
            for y in 0..SEC {
                for x in 0..SEC {
                    indices[idx(x, y, z)] = ((x / 3 + y / 4 + z / 5) % 5) as u8;
                }
            }
        }
        indices
    }

    #[test]
    fn search_models_vary_context_count() {
        let cfgs = search_configs(64, 0x1234_5678);
        assert_eq!(cfgs.len(), 64);
        let counts: Vec<u32> = cfgs.iter().map(|p| p.ctx_mask.count_ones()).collect();
        assert!(counts.iter().all(|&n| (1..=16).contains(&n)));
        assert!(counts.iter().any(|&n| n != 16));
        assert!(counts.iter().any(|&n| n <= 8));
        assert_eq!(cfgs[0].ctx_mask, 0xFFFF);
    }

    #[test]
    fn section_round_trips() {
        let indices = sample();
        for params in [
            VpaqParams::default(),
            VpaqParams {
                table_bits: 15,
                ctx_mask: 0b0011_0111 as u16,
                table_shift: 5,
                weight_shift: 11,
                weight_init: 4096,
                flags: 0,
            },
            VpaqParams {
                table_bits: 18,
                ctx_mask: 0b0010_1001 as u16,
                table_shift: 2,
                weight_shift: 15,
                weight_init: 16384,
                flags: 3,
            },
        ] {
            let mut m = VoxelModel::with_params(params);
            let mut enc = RangeEncoder::new();
            for _ in 0..4 {
                m.encode_section(&indices, 5, None, &mut enc);
            }
            let bytes = enc.finish();
            let mut m = VoxelModel::with_params(params);
            let mut dec = RangeDecoder::new(&bytes);
            for _ in 0..4 {
                let mut out = [0u8; VOL];
                m.decode_section(5, None, &mut dec, &mut out);
                assert_eq!(out, indices, "params {params:?}");
            }
        }
    }

    #[test]
    fn cross_section_below_round_trips() {
        let lower = sample();
        let mut upper = sample();
        for z in 0..SEC {
            for x in 0..SEC {
                upper[idx(x, 0, z)] = lower[idx(x, SEC - 1, z)];
            }
        }
        let below = top_layer(&lower);
        assert_eq!(below[3 + SEC * 7], lower[idx(3, SEC - 1, 7)]);

        let params = VpaqParams::default();
        let mut m = VoxelModel::with_params(params);
        let mut enc = RangeEncoder::new();
        m.encode_section(&lower, 5, None, &mut enc);
        m.encode_section(&upper, 5, Some(&below), &mut enc);
        let bytes = enc.finish();

        let mut m = VoxelModel::with_params(params);
        let mut dec = RangeDecoder::new(&bytes);
        let mut got_lower = [0u8; VOL];
        m.decode_section(5, None, &mut dec, &mut got_lower);
        assert_eq!(got_lower, lower);
        let mut got_upper = [0u8; VOL];
        m.decode_section(5, Some(&below), &mut dec, &mut got_upper);
        assert_eq!(got_upper, upper);

        // The carried layer must actually change the coded stream.
        let mut plain = VoxelModel::with_params(params);
        let mut plain_enc = RangeEncoder::new();
        plain.encode_section(&lower, 5, None, &mut plain_enc);
        plain.encode_section(&upper, 5, None, &mut plain_enc);
        assert_ne!(plain_enc.finish(), bytes);
    }
}
