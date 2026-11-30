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

/// Inputs of the mixer: sixteen voxel contexts, the 2x2x2 occupancy model, the
/// indirect bit-history model, and the bias.
pub const NIN: usize = 19;
/// Number of ordinary voxel contexts; `ctx_mask` only selects these.
pub const NCTX: usize = 16;
/// Input and table index of the 2x2x2 occupancy model (flag bit 5).
const OCC_IN: usize = NCTX;
/// Input and table index of the indirect bit-history model (flag bit 4).
const IND_IN: usize = NCTX + 1;
pub const MAX_TBITS: u8 = 18;
pub const LAYER: usize = SEC * SEC;
pub type Section = [u8; VOL];
pub type Layer = [u8; LAYER];
const CTX_BITS: u16 = 0xFFFF;
const MIX_SETS: usize = 8;
const APM_CTX: usize = 8;
const APM_NODES: usize = 33;

/// `flags` bits. Bit 0 and 1 are the older APM/class-mixer switches; bits 2..5
/// are the adaptive-rate, hash-tag, indirect and occupancy models.
pub const FLAG_APM: u8 = 1;
pub const FLAG_CLASS_MIX: u8 = 2;
pub const FLAG_COUNT: u8 = 4;
pub const FLAG_TAG: u8 = 8;
pub const FLAG_INDIRECT: u8 = 16;
pub const FLAG_OCC: u8 = 32;
/// All model switches packed together.
pub const ALL_FLAGS: u8 =
    FLAG_APM | FLAG_CLASS_MIX | FLAG_COUNT | FLAG_TAG | FLAG_INDIRECT | FLAG_OCC;
/// Model switches used by the default archive and as the search baseline. The
/// APM stage and the class-mixer weights were measured to lose on this data, so
/// they stay available to the search but are not on by default.
pub const DEFAULT_FLAGS: u8 = FLAG_COUNT | FLAG_TAG | FLAG_INDIRECT | FLAG_OCC;

/// A context-table entry is one `u32`: probability in the low 16 bits, a
/// 4-bit observation count in bits 16..20, and a 12-bit hash tag in the top
/// bits. The count lets a rarely seen context adapt faster and a well-observed
/// one move more slowly; the tag detects two different contexts that hash to
/// the same table index, so they reset the slot instead of sharing statistics.
const PROB_INIT: u32 = 32768;
const COUNT_MAX: u8 = 15;
const TAG_MASK: u32 = 0x0FFF;
const TAG_SHIFT: u32 = 20;
/// Indirect model: the per-context table stores a (level, count) bit-history
/// state in the low byte; the state indexes a shared, per-bit learned
/// probability map. One level is 128 units of the 12-bit probability scale.
const FRESH_STATE: u8 = 16 << 3; // level 16, count 0
const IND_LEVELS: usize = 32;
/// Rate of the shared state -> probability map.
const IND_SHIFT: i32 = 4;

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

/// Count-dependent update rate. A new slot jumps towards the observed bit, an
/// established one moves by a smaller fraction. This is the same integer
/// mapping in `gpu/paq_cuda.cu`.
#[inline]
fn adapt_shift(base: u8, count: u8) -> u8 {
    let delta: i32 = match count {
        0..=5 => -2,
        6..=9 => 1,
        _ => 2,
    };
    (base as i32 + delta).clamp(1, 12) as u8
}

/// One step of the indirect model's 8-bit state machine. The state packs a
/// 5-bit probability level and a 3-bit observation count. Early observations
/// move the level a long way (shift 2 -- 4 levels at once); established states
/// move one level or less. The arithmetic is identical in the CUDA port.
#[inline]
fn ind_next(state: u8, bit: u8) -> u8 {
    let level = (state >> 3) as i32;
    let count = (state & 7) as i32;
    let p = (level << 7) + 64; // mid-point of the level's band, 1..4095
    let target = if bit == 1 { 4095 } else { 0 };
    let np = p + ((target - p) >> (2 + count));
    let nlevel = ((np + 64) >> 7).clamp(0, IND_LEVELS as i32 - 1) as u8;
    let ncount = if count < 7 { count + 1 } else { 7 } as u8;
    (nlevel << 3) | ncount
}

#[inline]
fn state_entry(state: u8, tag: u32) -> u32 {
    (state as u32) | ((tag & TAG_MASK) << TAG_SHIFT)
}

/// Occupancy of the 2x2x2 block `{x-1,x} x {y-1,y} x {z-1,z}`: one bit per
/// already-decoded cell, set when the cell is not air (local index 0). The cell
/// being coded is not decoded yet, so its slot (bit 0) stays 0. Cells outside
/// the section are air. At `y == 0` the cells one layer down come from the
/// carried cross-section below layer when there is one; `z == 0` and `x == 0`
/// have no such neighbour, so they stay 0.
fn occ_mask(section: &[u8], x: usize, y: usize, z: usize, below: Option<&Layer>) -> u64 {
    let mut mask = 0u64;
    for dz in 0..2usize {
        for dy in 0..2usize {
            for dx in 0..2usize {
                let bit = (dz * 4 + dy * 2 + dx) as u32;
                if dx == 0 && dy == 0 && dz == 0 {
                    continue; // the current voxel: not decoded yet
                }
                let nx = x.checked_sub(dx);
                let nz = z.checked_sub(dz);
                let v = match (nx, nz, dy) {
                    (Some(nx), Some(nz), 0) => section[idx(nx, y, nz)],
                    (Some(nx), Some(nz), _) if y > 0 => section[idx(nx, y - 1, nz)],
                    (Some(nx), Some(nz), _) => below.map_or(0, |l| l[nx + SEC * nz]),
                    _ => 0,
                };
                if v != 0 {
                    mask |= 1 << bit;
                }
            }
        }
    }
    mask
}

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
    /// Bit 2: count-dependent learning rate. Bit 3: hash-tag collision checks
    /// (a mismatching slot is reset before it is trained). Bit 4: indirect
    /// bit-history mixer input. Bit 5: 2x2x2 occupancy mixer input.
    pub flags: u8,
}

impl Default for VpaqParams {
    fn default() -> Self {
        VpaqParams {
            table_bits: 17,
            ctx_mask: CTX_BITS,
            // The count-dependent rate makes a faster base shift profitable:
            // fresh slots start at 1 and confident ones settle at 3.
            table_shift: 1,
            weight_shift: 13,
            weight_init: 8192,
            flags: DEFAULT_FLAGS,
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
            && self.flags & !ALL_FLAGS == 0
    }
}

pub struct VoxelModel {
    params: VpaqParams,
    tmask: u64,
    /// Tables 0..16 are ordinary probability entries, table `IND_IN` holds the
    /// indirect model's bit-history states. All share the same hash/tag layout.
    tables: Vec<Vec<u32>>,
    /// Shared indirect map: `(bit position, state) -> probability`, 16-bit.
    iprob: Vec<u16>,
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
            tables: (0..NIN - 1).map(|_| vec![PROB_INIT; size]).collect(),
            iprob: vec![PROB_INIT as u16; 8 * 256],
            weights: vec![[0; NIN]; 8 * MIX_SETS],
            apm: Vec::new(),
        };
        m.tables[IND_IN].fill(FRESH_STATE as u32);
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
    fn tkey(&self, slot: usize, ctx: u64, prefix: u32) -> (usize, u32) {
        let mut key = ctx ^ ((slot as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        key ^= (prefix as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        key = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let index = ((key >> 24) & self.tmask) as usize;
        // Bits 24..42 are the table index for our largest tables; take the tag
        // from disjoint high bits so it checks the rest of the hash.
        let tag = ((key >> 44) & TAG_MASK as u64) as u32;
        (index, tag)
    }

    fn contexts(nb: &Neighbours, palette_bucket: u64, occ: u64, indirect: u64) -> [u64; NIN - 1] {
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
            occ,
            indirect,
        ]
    }

    #[inline]
    fn prob_input(&self, k: usize, ctx: &[u64; NIN - 1], prefix: u32) -> i32 {
        let (i, tag) = self.tkey(k, ctx[k], prefix);
        let e = self.tables[k][i];
        let prob = if self.params.flags & FLAG_TAG != 0 && entry_tag(e) != tag {
            PROB_INIT
        } else {
            e & 0xFFFF
        };
        stretch(((prob as i32) >> 4).clamp(1, 4095))
    }

    #[inline]
    fn indirect_input(&self, ctx: &[u64; NIN - 1], bitpos: usize, prefix: u32) -> i32 {
        let (i, tag) = self.tkey(IND_IN, ctx[IND_IN], prefix);
        let e = self.tables[IND_IN][i];
        let state = if self.params.flags & FLAG_TAG != 0 && entry_tag(e) != tag {
            FRESH_STATE
        } else {
            (e & 0xFF) as u8
        };
        let p = ((self.iprob[(bitpos << 8) | state as usize] as i32) >> 4).clamp(1, 4095);
        stretch(p)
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
        for k in 0..NCTX {
            if self.params.ctx_mask & (1 << k) == 0 {
                continue;
            }
            st[k] = self.prob_input(k, ctx, prefix);
        }
        if self.params.flags & FLAG_OCC != 0 {
            st[OCC_IN] = self.prob_input(OCC_IN, ctx, prefix);
        }
        if self.params.flags & FLAG_INDIRECT != 0 {
            st[IND_IN] = self.indirect_input(ctx, bitpos, prefix);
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

    /// Train one ordinary probability table entry: adapt with the count-rate
    /// schedule when enabled, and replace the slot on a tag mismatch.
    #[inline]
    fn train_prob(&mut self, k: usize, ctx: &[u64; NIN - 1], prefix: u32, bit: u8) {
        let (i, tag) = self.tkey(k, ctx[k], prefix);
        let e = self.tables[k][i];
        let tag_on = self.params.flags & FLAG_TAG != 0;
        let collides = tag_on && entry_tag(e) != tag;
        let cur = if collides {
            PROB_INIT as i32
        } else {
            entry_prob(e)
        };
        let mut count = if collides {
            0
        } else if self.params.flags & FLAG_COUNT != 0 {
            entry_count(e)
        } else {
            0
        };
        let shift = if self.params.flags & FLAG_COUNT != 0 {
            adapt_shift(self.params.table_shift, count)
        } else {
            self.params.table_shift
        };
        let target = if bit == 1 { 65535 } else { 0 };
        let prob = cur + ((target - cur) >> shift);
        if self.params.flags & FLAG_COUNT != 0 {
            count = count.saturating_add(1).min(COUNT_MAX);
        }
        self.tables[k][i] = make_entry(prob, count, if tag_on { tag } else { entry_tag(e) });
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
        for k in 0..NCTX {
            if self.params.ctx_mask & (1 << k) == 0 {
                continue;
            }
            self.train_prob(k, ctx, prefix, bit);
        }
        if self.params.flags & FLAG_OCC != 0 {
            self.train_prob(OCC_IN, ctx, prefix, bit);
        }
        if self.params.flags & FLAG_INDIRECT != 0 {
            let (i, tag) = self.tkey(IND_IN, ctx[IND_IN], prefix);
            let e = self.tables[IND_IN][i];
            let tag_on = self.params.flags & FLAG_TAG != 0;
            let collides = tag_on && entry_tag(e) != tag;
            let old_state = if collides {
                FRESH_STATE
            } else {
                (e & 0xFF) as u8
            };
            let new_state = ind_next(old_state, bit);
            // The map learns from the state that made the prediction, and every
            // context that reaches that state shares the observation.
            let slot = (bitpos << 8) | old_state as usize;
            let cur = self.iprob[slot] as i32;
            let target = if bit == 1 { 65535 } else { 0 };
            self.iprob[slot] = (cur + ((target - cur) >> IND_SHIFT)) as u16;
            self.tables[IND_IN][i] =
                state_entry(new_state, if tag_on { tag } else { entry_tag(e) });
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
                    let occ = occ_mask(indices, x, y, z, below_layer);
                    let indirect = palette_bucket
                        | (left as u64) << 8
                        | (below as u64) << 16
                        | (back as u64) << 24
                        | (run as u64) << 32
                        | (y as u64) << 40;
                    let ctx = Self::contexts(&nb, palette_bucket, occ, indirect);
                    let apm_cls = (left == 0) as usize
                        | ((below == 0) as usize) << 1
                        | ((run > 0) as usize) << 2;
                    let mix_set = if self.params.flags & 2 != 0 {
                        apm_cls
                    } else {
                        0
                    };
                    let sym = v;
                    let sym_bits = 8usize;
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
                    let occ = occ_mask(out, x, y, z, below_layer);
                    let indirect = palette_bucket
                        | (left as u64) << 8
                        | (below as u64) << 16
                        | (back as u64) << 24
                        | (run as u64) << 32
                        | (y as u64) << 40;
                    let ctx = Self::contexts(&nb, palette_bucket, occ, indirect);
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
                    let sym_bits = 8usize;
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
        // Each config independently picks a random number of voxel contexts
        // from 1 to 16. The occupancy and indirect models are separate switches
        // in `flags`, so the search can mix them in or leave them out.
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
            table_shift: (1 + next() % 7) as u8,
            weight_shift: (9 + next() % 8) as u8,
            weight_init: [
                512, 1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152,
            ][(next() % 10) as usize],
            flags: (next() % (ALL_FLAGS as u64 + 1)) as u8,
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
    fn tag_mismatch_reads_as_unseen() {
        let params = VpaqParams {
            table_bits: 8,
            ctx_mask: 1,
            table_shift: 4,
            weight_shift: 13,
            weight_init: 8192,
            flags: 8,
        };
        let mut m = VoxelModel::with_params(params);
        let mut ctx = [0u64; NIN - 1];
        ctx[0] = 5;
        let (i, tag) = m.tkey(0, 5, 1);
        let other = if tag == 0 { 1 } else { 0 };

        // A slot owned by another context must not leak its probability.
        m.tables[0][i] = make_entry(60000, 5, other);
        let (_, st, _, _, _) = m.predict(&ctx, 0, 1, 0, 0);
        assert_eq!(st[0], 0);

        // The matching tag is used normally.
        m.tables[0][i] = make_entry(60000, 5, tag);
        let (_, st, _, _, _) = m.predict(&ctx, 0, 1, 0, 0);
        assert!(st[0] > 400);
    }

    #[test]
    fn confidence_slows_the_update() {
        let base = 5;
        let shifts: Vec<u8> = (0..=COUNT_MAX).map(|c| adapt_shift(base, c)).collect();
        assert!(shifts.windows(2).all(|w| w[0] <= w[1]));
        assert!(shifts[0] < base);
        assert!(*shifts.last().unwrap() > base);
    }

    #[test]
    fn search_models_vary_context_count() {
        let cfgs = search_configs(64, 0x1234_5678);
        assert_eq!(cfgs.len(), 64);
        let counts: Vec<u32> = cfgs.iter().map(|p| p.ctx_mask.count_ones()).collect();
        assert!(counts.iter().all(|&n| (1..=16).contains(&n)));
        assert!(counts.iter().any(|&n| n != 16));
        assert!(counts.iter().any(|&n| n <= 8));
        assert!(cfgs.iter().any(|p| p.flags & FLAG_INDIRECT != 0));
        assert!(cfgs.iter().any(|p| p.flags & FLAG_OCC != 0));
        assert!(cfgs.iter().any(|p| p.flags & FLAG_INDIRECT == 0));
        assert!(cfgs.iter().any(|p| p.flags & FLAG_OCC == 0));
        assert_eq!(cfgs[0].ctx_mask, 0xFFFF);
    }

    #[test]
    fn indirect_states_stay_in_range() {
        let mut state = FRESH_STATE;
        for bit in [1u8, 1, 0, 1, 0, 0, 1, 0] {
            state = ind_next(state, bit);
            assert!((state >> 3) < IND_LEVELS as u8);
        }
        for s in 0..=255u8 {
            for bit in 0..2u8 {
                let n = ind_next(s, bit);
                assert!((n >> 3) < IND_LEVELS as u8);
            }
        }
    }

    #[test]
    fn occupancy_reads_only_decoded_cells() {
        let mut sec = [0u8; VOL];
        sec[idx(0, 0, 0)] = 1; // left of (1, 0, 0)
        sec[idx(1, 0, 0)] = 1; // the voxel being coded must be ignored
        let m = occ_mask(&sec, 1, 0, 0, None);
        assert_eq!(m & 1, 0, "current cell is not decoded yet");
        assert_ne!(m & (1 << 1), 0, "left cell is solid");
        assert_eq!(m & (1 << 2), 0, "no below layer, below cells are air");

        // At y = 0 the cells one layer down come from the carried layer.
        let mut layer = [0u8; LAYER];
        layer[1 + SEC * 0] = 1;
        layer[1 + SEC * 1] = 1;
        let m = occ_mask(&sec, 1, 0, 1, Some(&layer));
        assert_ne!(m & (1 << 2), 0, "below cell from the carried layer");
        assert_ne!(m & (1 << 6), 0, "below-back cell from the carried layer");

        // z = 0 has no back cells.
        let m = occ_mask(&sec, 1, 0, 0, None);
        assert_eq!(m & (1 << 4), 0);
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
            VpaqParams {
                table_bits: 14,
                ctx_mask: 0xFFFF,
                table_shift: 4,
                weight_shift: 13,
                weight_init: 8192,
                flags: 4,
            },
            VpaqParams {
                table_bits: 14,
                ctx_mask: 0xFFFF,
                table_shift: 4,
                weight_shift: 13,
                weight_init: 8192,
                flags: 8,
            },
            VpaqParams {
                table_bits: 14,
                ctx_mask: 0xFFFF,
                table_shift: 4,
                weight_shift: 13,
                weight_init: 8192,
                flags: 12,
            },
            VpaqParams {
                table_bits: 15,
                ctx_mask: 0xFFFF,
                table_shift: 3,
                weight_shift: 13,
                weight_init: 8192,
                flags: 15,
            },
            VpaqParams {
                table_bits: 14,
                ctx_mask: 0xFFFF,
                table_shift: 1,
                weight_shift: 13,
                weight_init: 8192,
                flags: FLAG_COUNT | FLAG_TAG | FLAG_INDIRECT,
            },
            VpaqParams {
                table_bits: 14,
                ctx_mask: 0xFFFF,
                table_shift: 1,
                weight_shift: 13,
                weight_init: 8192,
                flags: FLAG_COUNT | FLAG_TAG | FLAG_OCC,
            },
            VpaqParams {
                table_bits: 14,
                ctx_mask: 0xFFFF,
                table_shift: 1,
                weight_shift: 13,
                weight_init: 8192,
                flags: ALL_FLAGS,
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
