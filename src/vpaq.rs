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
use crate::range::{squash, stretch, RangeEncoder};

/// Inputs of the mixer: sixteen voxel contexts, the 2x2x2 occupancy model, the
/// indirect bit-history model, four 3-D gradient/edge contexts, the match
/// model's prediction, four block-class contexts, two section-histogram
/// contexts, and the bias.
pub use crate::layout::{
    APM_CTX, APM_NODES, APM_TOTAL, BC_IN, BC_N, CLASS_AIR, CLASS_FOLIAGE, CLASS_LIQUID,
    CLASS_ORE, CLASS_OTHER, CLASS_SOLID, CLASS_TRANSPARENT, COUNT_MAX, EXT_N, FLAG_APM,
    FLAG_BLOCK_CLASS, FLAG_CLASS_MIX, FLAG_COUNT, FLAG_GRAD, FLAG_HIST, FLAG_INDIRECT,
    FLAG_MATCH, FLAG_OCC, FLAG_SSE2, FLAG_TAG, FRESH_STATE, GRAD_IN, GRAD_N, HIST_CLS_IN,
    HIST_IN, HIST_META_N, HIST_TOP, IND_IN, IND_SHIFT, IPROB_N, MATCH_BUCKETS, MATCH_COUNT_MAX,
    MATCH_IN, MATCH_PROB_N, MIX_SETS, NCTX, NIN, OCC_IN, PROB_INIT, SECTION_CLASSES, SSE1_CTX,
    SSE1_OFF, SSE2_CTX, SSE2_OFF, TAG_MASK, TAG_SHIFT,
};
pub const MAX_TBITS: u8 = 18;
pub const LAYER: usize = SEC * SEC;
pub type Section = [u8; VOL];
pub type Layer = [u8; LAYER];
/// Every context slot the model understands, used for validation of archived
/// masks and as the plain-PAQ default. Old 16-context archives decode with
/// this full mask.
const CTX_BITS: u16 = 0xFFFF;

/// Default context mask for new hybrid archives: the first eight contexts
/// (palette, left, below, back, left+below+back, left+below+run, left+below,
/// below+back). On the dense `r.0.-1` region this costs +0.52% archive size
/// and saves about 20% of decode time versus all sixteen contexts. Plain PAQ
/// keeps `CTX_BITS`; the mask is stored in the archive, so both remain
/// decodable.
pub const HYBRID_CTX_MASK: u16 = 0x00FF;

/// `flags` bits. Bits 0..5 are the original APM, class-mixer, adaptive-rate,
/// hash-tag, indirect and occupancy switches. Bits 6..8 add the match model,
/// the two-stage SSE and the 3-D gradient contexts. The flags field is 16-bit so
/// the original values keep their meaning.
/// Match model: remember the symbol after the last identical
/// (left, below, back, run) neighbour pattern.
/// Two-stage SSE/APM refinement of the mixer probability.
/// 3-D gradient and edge contexts as extra mixer inputs.
/// Block-class contexts: the classes of the left, below and back voxels and
/// their combination, derived from the section palette's block-state names.
/// Section-histogram contexts: local palette ids are ranked top-1/top-2/
/// top-4/top-8/other by their frequency in the whole section, and the decoded
/// neighbours' rank buckets become mixer inputs. The rank map is transmitted
/// with the section because the decoder cannot see the frequencies first.
/// CPU-only prototype: replace the left|back context with a hash of the 13
/// causal taps (the CNN's receptive field).
pub const FLAG_TEMPLATE: u16 = 1 << 11;

/// Every model switch the CPU implementation understands.
pub const ALL_FLAGS: u16 = FLAG_APM
    | FLAG_CLASS_MIX
    | FLAG_COUNT
    | FLAG_TAG
    | FLAG_INDIRECT
    | FLAG_OCC
    | FLAG_MATCH
    | FLAG_SSE2
    | FLAG_GRAD
    | FLAG_BLOCK_CLASS
    | FLAG_HIST
    | FLAG_TEMPLATE;
/// Every model switch is implemented by both the CPU and CUDA paths. The
/// constant remains for report compatibility; no flag is CPU-only.
pub const CPU_ONLY_FLAGS: u16 = 0;

/// Number of section-histogram rank buckets: top-1, top-2, top-4, top-8, other.
const HIST_BUCKETS: u8 = 5;

/// Model switches used by the default archive and as the search baseline. The
/// APM stage, class-mixer weights, gradient contexts, block-class contexts and
/// section-histogram contexts measured worse or never won a search chunk, so
/// they are decode-only for older archives and are not offered for new encodes.
pub const DEFAULT_FLAGS: u16 = FLAG_COUNT | FLAG_TAG | FLAG_INDIRECT | FLAG_OCC;

/// Flags accepted for new archives. Everything else is decode-only: the model
/// implementation remains so archives written with hand-tuned flags still
/// decode, while `ALL_FLAGS` keeps validating those streams.
pub const ENCODE_FLAGS: u16 = DEFAULT_FLAGS;

/// A context-table entry is one `u32`: probability in the low 16 bits, a
/// 4-bit observation count in bits 16..20, and a 12-bit hash tag in the top
/// bits. The count lets a rarely seen context adapt faster and a well-observed
/// one move more slowly; the tag detects two different contexts that hash to
/// the same table index, so they reset the slot instead of sharing statistics.

/// Indirect model state levels: one level is 128 units of the 12-bit scale.
const IND_LEVELS: usize = 32;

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

/// Packed `(index, tag, entry)` for one probability-table slot. The largest
/// table has 2^18 entries, the tag is 12 bits, and the entry is 32 bits, so
/// the whole slot fits in a `u64`. `predict` fills this and `update` reuses it
/// instead of hashing and loading the same slot a second time.
const SLOT_INDEX_BITS: u32 = 18;
const SLOT_TAG_SHIFT: u32 = SLOT_INDEX_BITS;
const SLOT_ENTRY_SHIFT: u32 = SLOT_INDEX_BITS + 12;
const SLOT_INDEX_MASK: u64 = (1 << SLOT_INDEX_BITS) - 1;

#[inline]
fn pack_slot(index: usize, tag: u32, entry: u32) -> u64 {
    (index as u64 & SLOT_INDEX_MASK)
        | (((tag & TAG_MASK) as u64) << SLOT_TAG_SHIFT)
        | ((entry as u64) << SLOT_ENTRY_SHIFT)
}

#[inline]
fn slot_index(slot: u64) -> usize {
    (slot & SLOT_INDEX_MASK) as usize
}

#[inline]
fn slot_tag(slot: u64) -> u32 {
    ((slot >> SLOT_TAG_SHIFT) & TAG_MASK as u64) as u32
}

#[inline]
fn slot_entry(slot: u64) -> u32 {
    (slot >> SLOT_ENTRY_SHIFT) as u32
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

/// Match-table entry: predicted symbol in the low byte, a 4-bit hit count, and
/// the same 12-bit hash tag used by the probability tables.

#[inline]
fn match_entry_sym(e: u32) -> u8 {
    e as u8
}

#[inline]
fn match_entry_count(e: u32) -> u8 {
    ((e >> 8) & MATCH_COUNT_MAX as u32) as u8
}

#[inline]
fn make_match_entry(sym: u8, count: u8, tag: u32) -> u32 {
    (sym as u32) | ((count as u32 & MATCH_COUNT_MAX as u32) << 8) | ((tag & TAG_MASK) << TAG_SHIFT)
}

#[inline]
fn match_bucket(count: u8) -> usize {
    match count {
        0 => 0,
        1..=2 => 1,
        3..=7 => 2,
        _ => 3,
    }
}

/// Value of the already-decoded high bits of the predicted symbol, and the next
/// bit, or `None` when the coded prefix has diverged from the prediction.
#[inline]
fn match_bit(sym: u8, bitpos: usize, prefix: u32) -> Option<u8> {
    let decoded = prefix & ((1u32 << bitpos) - 1);
    let high = (sym as u32) >> (8 - bitpos);
    if decoded != high {
        return None;
    }
    Some((sym >> (7 - bitpos)) & 1)
}

/// Quantise a palette length for the first SSE stage.
#[inline]
fn palette_bucket4(palette_len: usize) -> usize {
    match palette_len {
        0..=3 => 0,
        4..=8 => 1,
        9..=16 => 2,
        _ => 3,
    }
}

#[inline]
fn run_bucket(run: u8) -> usize {
    match run {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        _ => 3,
    }
}

/// Neighbour class used by the second SSE stage and available to the gradient
/// models: empty left/below/back, a positive run, and edge/no-edge (the three
/// neighbours are not all equal).
#[inline]
fn neighbour_class(left: u8, below: u8, back: u8, run: u8) -> usize {
    let edge = (left != below || below != back) as usize;
    (left == 0) as usize
        | ((below == 0) as usize) << 1
        | ((back == 0) as usize) << 2
        | ((run > 0) as usize) << 3
        | edge << 4
}

/// Classify a block-state key into one of seven coarse classes. The class only
/// needs to be deterministic and shared by the encoder and decoder; the exact
/// local palette ids remain available in every pre-existing context, so this is
/// a second, semantic view of the same voxel.
///
/// `key` is the string produced by `nbt::block_state_key`, for example
/// `minecraft:stone` or `minecraft:oak_log[axis=y]`.
pub fn block_class(key: &str) -> u8 {
    let base = key.split('[').next().unwrap_or(key);
    let name = base.strip_prefix("minecraft:").unwrap_or(base);
    // Exact air names: `contains("air")` would also match stairs.
    if name == "air" || name == "cave_air" || name == "void_air" || name.ends_with("_air") {
        return CLASS_AIR;
    }
    if name.contains("water") || name.contains("lava") || name == "bubble_column" {
        return CLASS_LIQUID;
    }
    if name.contains("glass") || name == "ice" || name.ends_with("_ice") {
        return CLASS_TRANSPARENT;
    }
    if has_any(
        name,
        &[
            "leaves",
            "_log",
            "_wood",
            "_planks",
            "sapling",
            "bamboo",
            "vine",
            "grass",
            "fern",
            "flower",
            "mushroom",
            "cactus",
            "coral",
            "kelp",
            "seagrass",
            "lily_pad",
            "moss",
            "roots",
            "wart",
            "azalea",
            "bush",
            "sugar_cane",
            "wheat",
            "carrot",
            "potato",
            "beetroot",
            "pumpkin",
            "melon",
            "cocoa",
            "chorus",
            "sea_pickle",
            "sponge",
            "dripleaf",
            "glow_lichen",
            "sculk_vein",
            "hay_block",
        ],
    ) {
        return CLASS_FOLIAGE;
    }
    if has_any(
        name,
        &[
            "ore",
            "raw_",
            "iron",
            "gold",
            "copper",
            "diamond",
            "emerald",
            "lapis",
            "redstone",
            "coal",
            "netherite",
            "quartz",
            "amethyst",
            "anvil",
            "rail",
            "chain",
            "bell",
            "cauldron",
            "hopper",
            "lantern",
        ],
    ) {
        return CLASS_ORE;
    }
    if has_any(
        name,
        &[
            "stone",
            "cobble",
            "dirt",
            "sand",
            "gravel",
            "deepslate",
            "granite",
            "diorite",
            "andesite",
            "tuff",
            "calcite",
            "basalt",
            "blackstone",
            "netherrack",
            "obsidian",
            "prismarine",
            "brick",
            "concrete",
            "terracotta",
            "clay",
            "mud",
            "snow",
            "bedrock",
            "magma",
            "soul_soil",
            "soul_sand",
            "sculk",
            "bone_block",
            "dripstone",
            "spawner",
            "barrier",
            "glowstone",
            "shroomlight",
            "froglight",
            "packed_ice",
            "nylium",
            "podzol",
            "mycelium",
            "farmland",
        ],
    ) {
        return CLASS_SOLID;
    }
    CLASS_OTHER
}

fn has_any(name: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| name.contains(n))
}

#[inline]
fn class_at(classes: &[u8], v: u8) -> u64 {
    classes
        .get(v as usize)
        .copied()
        .unwrap_or(if v == 0 { CLASS_AIR } else { CLASS_OTHER }) as u64
}

/// Frequency ranking of a section's local palette indices, capped at the eight
/// entries the histogram context can distinguish. Ties are broken by the local
/// index so the encoder and decoder always see the same order.
fn section_top(indices: &Section, palette_len: usize) -> ([u8; HIST_TOP], usize) {
    let mut counts = [0u32; 256];
    for &v in indices.iter() {
        counts[v as usize] += 1;
    }
    let top_len = palette_len.min(HIST_TOP);
    let mut top = [0u8; HIST_TOP];
    let mut used = [false; 256];
    for slot in top.iter_mut().take(top_len) {
        let mut best = 0usize;
        let mut best_count = 0u32;
        let mut have = false;
        for v in 0..palette_len {
            if used[v] {
                continue;
            }
            let count = counts[v];
            if !have || count > best_count {
                best = v;
                best_count = count;
                have = true;
            }
        }
        used[best] = true;
        *slot = best as u8;
    }
    (top, top_len)
}

/// Turn the ranked top list into a per-local-index bucket: rank 0 is bucket 0,
/// rank 1 is 1, ranks 2--3 are 2, ranks 4--7 are 3 and everything else is 4.
fn rank_buckets(top: &[u8], out: &mut [u8; 256]) {
    out.fill(HIST_BUCKETS - 1);
    for (pos, &v) in top.iter().enumerate() {
        let bucket = match pos {
            0 => 0,
            1 => 1,
            2 | 3 => 2,
            _ => 3,
        };
        out[v as usize] = bucket;
    }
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

// (dy, dz, dx) in the model's z,y,x iteration order: the previous z plane
// (3x3 in y/x), the previous y row in this z (x-1..x+1), and the current row's
// left voxel. All taps are already decoded when the current voxel is coded.
const TEMPLATE_TAPS: [(isize, isize, isize); 13] = [
    (-1, -1, -1),
    (-1, -1, 0),
    (-1, -1, 1),
    (0, -1, -1),
    (0, -1, 0),
    (0, -1, 1),
    (1, -1, -1),
    (1, -1, 0),
    (1, -1, 1),
    (-1, 0, -1),
    (-1, 0, 0),
    (-1, 0, 1),
    (0, 0, -1),
];

/// Hash the same 13 causal taps the CNN sees: the y-1 plane (3x3 in z/x), the
/// z-1 row (x-1..x+1), and the current row's left voxel. All values are already
/// decoded; out-of-section taps are zero.
fn template_hash(section: &[u8], below: Option<&Layer>, x: usize, y: usize, z: usize) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &(dy, dz, dx) in &TEMPLATE_TAPS {
        let xx = x as isize + dx;
        let yy = y as isize + dy;
        let zz = z as isize + dz;
        let v = if xx < 0 || xx >= SEC as isize || zz < 0 || zz >= SEC as isize {
            0
        } else if yy < 0 {
            if yy == -1 {
                below.map_or(0, |l| l[xx as usize + SEC * zz as usize])
            } else {
                0
            }
        } else if yy >= SEC as isize {
            0
        } else {
            section[idx(xx as usize, yy as usize, zz as usize)]
        };
        h = (h ^ v as u64).wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// Everything the decoder needs to reproduce the voxel model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VpaqParams {
    /// log2 of each context table. 15--18 are useful in practice.
    pub table_bits: u8,
    /// Bitmask selecting contexts 0..15: palette, left, below, back,
    /// left+below+back, left+below+run, left+below, below+back, left+run,
    /// y, y+palette, x-2, y-2, z-2, below-left, left+back. New hybrid
    /// archives default to the first eight (`HYBRID_CTX_MASK`); plain PAQ
    /// defaults to all sixteen. The mask is stored in the archive, so any
    /// subset remains decodable.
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
    /// bit-history mixer input. Bit 5: 2x2x2 occupancy mixer input. Bit 6:
    /// match model over the (left, below, back, run) pattern. Bit 7: two-stage
    /// SSE/APM refinement. Bit 8: 3-D gradient and edge contexts. Bit 9:
    /// block-class contexts. Bit 10: section-histogram contexts.
    pub flags: u16,
}

impl Default for VpaqParams {
    fn default() -> Self {
        VpaqParams {
            // 2^13 is the measured sweet spot: smallest archives and the
            // fastest CPU/CUDA runs. Smaller tables cost size quickly; larger
            // ones only add reset traffic and latency.
            table_bits: 13,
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

    /// True when every enabled model is implemented by the CUDA kernels.
    pub fn gpu_compatible(&self) -> bool {
        self.flags & CPU_ONLY_FLAGS == 0
    }
}

/// Per-bit mixed-probability source. `p0` returns P(bit=0) for the current
/// prefix; `after` observes the real bit so a neural predictor can update its
/// causal input section.
pub trait Fuse {
    fn p0(&mut self, x: usize, y: usize, z: usize, bitpos: usize, prefix: u32, paq_p0: i32) -> i32;
    fn after(&mut self, x: usize, y: usize, z: usize, bit: u8);
}

pub struct VoxelModel {
    params: VpaqParams,
    tmask: u64,
    /// Tables 0..NIN-1 are ordinary probability entries; table `IND_IN` holds
    /// the indirect model's bit-history states. `MATCH_IN`'s slot is unused
    /// because the match model has its own symbol table.
    tables: Vec<Vec<u32>>,
    /// Shared indirect map: `(bit position, state) -> probability`, 16-bit.
    iprob: Vec<u16>,
    weights: Vec<[i32; NIN]>,
    apm: Vec<u16>,
    /// Two independent SSE stages; each has its own (context, curve) table.
    sse1: Vec<u16>,
    sse2: Vec<u16>,
    /// (left, below, back, run) pattern -> last following symbol and hit count.
    match_table: Vec<u32>,
    /// `(bit position, predicted bit, hit bucket) -> probability`.
    match_prob: Vec<u16>,
    /// Section-histogram metadata coder: `(top-list position, bit position)`.
    /// The histogram is a whole-section statistic, so the encoder transmits the
    /// short ranked prefix before the section's voxel bits.
    hist_meta: Vec<u16>,
}

#[derive(Clone, Copy, Default)]
struct ApmPick {
    base: usize,
    i: usize,
    wt: i32,
    used: bool,
}

struct Prediction {
    p_mix: i32,
    st: [i32; NIN],
    /// Cached `(index, tag, entry)` for each context table, filled by
    /// `predict` and reused by `update`.
    slots: [u64; NIN],
    p: i32,
    apm: [ApmPick; 3],
}

#[inline]
fn init_apm_into(v: &mut [u16]) {
    for chunk in v.chunks_mut(APM_NODES) {
        for (j, slot) in chunk.iter_mut().enumerate() {
            let x = -2048 + (j as i32) * 128;
            *slot = (squash(x) as u16) << 4;
        }
    }
}

#[inline]
fn init_apm(len: usize) -> Vec<u16> {
    let mut v = vec![0u16; len];
    init_apm_into(&mut v);
    v
}

#[inline]
fn apm_refine(table: &[u16], base: usize, p: i32) -> (i32, usize, i32) {
    let s = stretch(p);
    let t = ((s + 2048) * 32) as usize;
    let i = t >> 12;
    let wt = (t & 4095) as i32;
    let p0 = (table[base + i] as i32) >> 4;
    let p1 = (table[base + i + 1] as i32) >> 4;
    let out = ((p0 * (4096 - wt) + p1 * wt) >> 12).clamp(1, 4095);
    (out, i, wt)
}

/// Which input tables a configuration actually uses. Disabled models allocate
/// nothing, so adding opt-in inputs does not change the default model's memory
/// footprint or warm-up cost.
#[inline]
fn table_needed(k: usize, flags: u16) -> bool {
    if k < NCTX {
        return true;
    }
    match k {
        OCC_IN => flags & FLAG_OCC != 0,
        IND_IN => flags & FLAG_INDIRECT != 0,
        k if (GRAD_IN..GRAD_IN + GRAD_N).contains(&k) => flags & FLAG_GRAD != 0,
        k if (BC_IN..BC_IN + BC_N).contains(&k) => flags & FLAG_BLOCK_CLASS != 0,
        HIST_IN | HIST_CLS_IN => flags & FLAG_HIST != 0,
        _ => false,
    }
}

impl VoxelModel {
    pub fn new() -> Self {
        Self::with_params(VpaqParams::default())
    }

    pub fn with_params(params: VpaqParams) -> Self {
        let size = 1usize << params.table_bits;
        let flags = params.flags;
        let mut m = VoxelModel {
            params,
            tmask: (size - 1) as u64,
            tables: (0..NIN - 1)
                .map(|k| {
                    if table_needed(k, flags) {
                        vec![PROB_INIT; size]
                    } else {
                        Vec::new()
                    }
                })
                .collect(),
            iprob: vec![PROB_INIT as u16; 8 * 256],
            weights: vec![[0; NIN]; 8 * MIX_SETS],
            apm: Vec::new(),
            sse1: Vec::new(),
            sse2: Vec::new(),
            match_table: Vec::new(),
            match_prob: Vec::new(),
            hist_meta: Vec::new(),
        };
        if flags & FLAG_INDIRECT != 0 {
            m.tables[IND_IN].fill(FRESH_STATE as u32);
        }
        if flags & FLAG_APM != 0 {
            m.apm = init_apm(8 * APM_CTX * APM_NODES);
        }
        if flags & FLAG_SSE2 != 0 {
            m.sse1 = init_apm(8 * SSE1_CTX * APM_NODES);
            m.sse2 = init_apm(8 * SSE2_CTX * APM_NODES);
        }
        if flags & FLAG_MATCH != 0 {
            m.match_table = vec![0u32; size];
            m.match_prob = vec![PROB_INIT as u16; 8 * 2 * MATCH_BUCKETS];
        }
        if flags & FLAG_HIST != 0 {
            m.hist_meta = vec![PROB_INIT as u16; HIST_TOP * 8];
        }
        m
    }

    pub fn params(&self) -> VpaqParams {
        self.params
    }

    /// Rewind every model table to the state of a freshly allocated
    /// `with_params` model, without reallocating. The chunk-scope archive path
    /// builds a new model per chunk; this is the same state with the allocation
    /// hoisted out, so a benchmark can time per-chunk model use separately from
    /// setup. The CUDA `vpaq_reset` does the same per chunk.
    pub fn reset(&mut self) {
        for (k, table) in self.tables.iter_mut().enumerate() {
            if table.is_empty() {
                continue;
            }
            table.fill(if k == IND_IN {
                FRESH_STATE as u32
            } else {
                PROB_INIT
            });
        }
        self.iprob.fill(PROB_INIT as u16);
        let init = self.params.weight_init;
        for w in &mut self.weights {
            for x in w.iter_mut() {
                *x = init;
            }
            w[NIN - 1] = 0;
        }
        if !self.apm.is_empty() {
            init_apm_into(&mut self.apm);
        }
        if !self.sse1.is_empty() {
            init_apm_into(&mut self.sse1);
        }
        if !self.sse2.is_empty() {
            init_apm_into(&mut self.sse2);
        }
        if !self.match_table.is_empty() {
            self.match_table.fill(0);
        }
        if !self.match_prob.is_empty() {
            self.match_prob.fill(PROB_INIT as u16);
        }
        if !self.hist_meta.is_empty() {
            self.hist_meta.fill(PROB_INIT as u16);
        }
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

    fn contexts(
        nb: &Neighbours,
        palette_bucket: u64,
        occ: u64,
        indirect: u64,
        classes: &[u8],
        hist: Option<&[u8; 256]>,
        nclass: usize,
        template_on: bool,
    ) -> [u64; NIN - 1] {
        let left = nb.left as u64;
        let below = nb.below as u64;
        let back = nb.back as u64;
        let mut c = [0u64; NIN - 1];
        c[0] = palette_bucket;
        c[1] = left;
        c[2] = below;
        c[3] = back;
        c[4] = left | below << 8 | back << 16;
        c[5] = left | below << 8 | nb.run as u64;
        c[6] = left | below << 8;
        c[7] = below | back << 8;
        c[8] = left | (nb.run as u64) << 8;
        c[9] = nb.y as u64;
        c[10] = nb.y as u64 | palette_bucket << 8;
        c[11] = nb.left2 as u64;
        c[12] = nb.below2 as u64;
        c[13] = nb.back2 as u64;
        c[14] = nb.diag as u64;
        c[15] = if template_on {
            nb.template
        } else {
            left | back << 8
        };
        c[OCC_IN] = occ;
        c[IND_IN] = indirect;
        // Signed 3-D gradients. Wrapping is deliberate: the context hash only
        // needs the difference pattern, not an arithmetic value.
        c[GRAD_IN] = (nb.left.wrapping_sub(nb.below)) as u64;
        c[GRAD_IN + 1] = (nb.below.wrapping_sub(nb.back)) as u64;
        c[GRAD_IN + 2] = (nb.left as i64 + nb.below as i64 - 2 * nb.back as i64) as u64;
        c[GRAD_IN + 3] = neighbour_class(nb.left, nb.below, nb.back, nb.run) as u64;
        // Class of each decoded neighbour, and their combination.
        let bc_left = class_at(classes, nb.left);
        let bc_below = class_at(classes, nb.below);
        let bc_back = class_at(classes, nb.back);
        c[BC_IN] = bc_left;
        c[BC_IN + 1] = bc_below;
        c[BC_IN + 2] = bc_back;
        c[BC_IN + 3] = bc_left | bc_below << 3 | bc_back << 6;
        // Section-histogram rank of the left neighbour, alone and conditioned
        // on the neighbour class. The rank comes from the whole section's
        // frequency distribution, which is transmitted before the voxel bits.
        let hleft = hist.map_or(0, |h| h[nb.left as usize] as u64);
        c[HIST_IN] = hleft;
        c[HIST_CLS_IN] = hleft | (nclass as u64) << 3;
        // Exact pattern for the match model.
        c[MATCH_IN] = left | below << 8 | back << 16 | (nb.run as u64) << 24;
        c
    }

    #[inline]
    fn match_probe(&self, pattern: u64) -> Option<(u8, usize)> {
        if self.params.flags & FLAG_MATCH == 0 {
            return None;
        }
        let (i, tag) = self.tkey(MATCH_IN, pattern, 0);
        let e = self.match_table[i];
        let count = match_entry_count(e);
        if count == 0 || entry_tag(e) != tag {
            return None;
        }
        Some((match_entry_sym(e), match_bucket(count)))
    }

    #[inline]
    fn match_input(&self, pred: Option<(u8, usize)>, bitpos: usize, prefix: u32) -> i32 {
        let Some((sym, bucket)) = pred else {
            return 0;
        };
        let Some(bit) = match_bit(sym, bitpos, prefix) else {
            return 0;
        };
        let slot = (bitpos * 2 + bit as usize) * MATCH_BUCKETS + bucket;
        let p = ((self.match_prob[slot] as i32) >> 4).clamp(1, 4095);
        stretch(p)
    }

    /// Encode the short ranked prefix that defines the section histogram's rank
    /// buckets. The decoder cannot see the section before decoding it, so this
    /// side information is part of the voxel stream. It is capped at eight
    /// palette indices, not one byte per palette entry.
    fn encode_hist_meta(&mut self, top: &[u8], enc: &mut RangeEncoder) {
        for (pos, &v) in top.iter().enumerate() {
            for bitpos in 0..8 {
                let bit = (v >> (7 - bitpos)) & 1;
                let slot = pos * 8 + bitpos;
                let p = ((self.hist_meta[slot] as i32) >> 4).clamp(1, 4095);
                enc.encode(bit, 4096 - p);
                let cur = self.hist_meta[slot] as i32;
                let target = if bit == 1 { 65535 } else { 0 };
                self.hist_meta[slot] = (cur + ((target - cur) >> 4)) as u16;
            }
        }
    }

    fn decode_hist_meta(
        &mut self,
        dec: &mut crate::range::RangeDecoder<'_>,
        top_len: usize,
        top: &mut [u8; HIST_TOP],
    ) {
        for pos in 0..top_len {
            let mut v = 0u8;
            for bitpos in 0..8 {
                let slot = pos * 8 + bitpos;
                let p = ((self.hist_meta[slot] as i32) >> 4).clamp(1, 4095);
                let bit = dec.decode(4096 - p);
                let cur = self.hist_meta[slot] as i32;
                let target = if bit == 1 { 65535 } else { 0 };
                self.hist_meta[slot] = (cur + ((target - cur) >> 4)) as u16;
                v = (v << 1) | bit;
            }
            top[pos] = v;
        }
    }

    fn finish_symbol(&mut self, ctx: &[u64; NIN - 1], sym: u8) {
        if self.params.flags & FLAG_MATCH == 0 {
            return;
        }
        let (i, tag) = self.tkey(MATCH_IN, ctx[MATCH_IN], 0);
        let e = self.match_table[i];
        let same = match_entry_count(e) != 0 && entry_tag(e) == tag && match_entry_sym(e) == sym;
        let count = if same {
            match_entry_count(e).saturating_add(1).min(MATCH_COUNT_MAX)
        } else {
            1
        };
        self.match_table[i] = make_match_entry(sym, count, tag);
    }

    #[inline]
    fn prob_input(
        &self,
        k: usize,
        ctx: &[u64; NIN - 1],
        prefix: u32,
        slots: &mut [u64; NIN],
    ) -> i32 {
        let (i, tag) = self.tkey(k, ctx[k], prefix);
        let e = self.tables[k][i];
        slots[k] = pack_slot(i, tag, e);
        let prob = if self.params.flags & FLAG_TAG != 0 && entry_tag(e) != tag {
            PROB_INIT
        } else {
            e & 0xFFFF
        };
        stretch(((prob as i32) >> 4).clamp(1, 4095))
    }

    #[inline]
    fn indirect_input(
        &self,
        ctx: &[u64; NIN - 1],
        bitpos: usize,
        prefix: u32,
        slots: &mut [u64; NIN],
    ) -> i32 {
        let (i, tag) = self.tkey(IND_IN, ctx[IND_IN], prefix);
        let e = self.tables[IND_IN][i];
        slots[IND_IN] = pack_slot(i, tag, e);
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
        sse1_cls: usize,
        sse2_cls: usize,
    ) -> Prediction {
        let mut st = [0i32; NIN];
        let mut slots = [0u64; NIN];
        for k in 0..NCTX {
            if self.params.ctx_mask & (1 << k) == 0 {
                continue;
            }
            st[k] = self.prob_input(k, ctx, prefix, &mut slots);
        }
        if self.params.flags & FLAG_OCC != 0 {
            st[OCC_IN] = self.prob_input(OCC_IN, ctx, prefix, &mut slots);
        }
        if self.params.flags & FLAG_INDIRECT != 0 {
            st[IND_IN] = self.indirect_input(ctx, bitpos, prefix, &mut slots);
        }
        if self.params.flags & FLAG_GRAD != 0 {
            for k in 0..GRAD_N {
                st[GRAD_IN + k] = self.prob_input(GRAD_IN + k, ctx, prefix, &mut slots);
            }
        }
        if self.params.flags & FLAG_BLOCK_CLASS != 0 {
            for k in 0..BC_N {
                st[BC_IN + k] = self.prob_input(BC_IN + k, ctx, prefix, &mut slots);
            }
        }
        if self.params.flags & FLAG_HIST != 0 {
            st[HIST_IN] = self.prob_input(HIST_IN, ctx, prefix, &mut slots);
            st[HIST_CLS_IN] = self.prob_input(HIST_CLS_IN, ctx, prefix, &mut slots);
        }
        if self.params.flags & FLAG_MATCH != 0 {
            st[MATCH_IN] = self.match_input(self.match_probe(ctx[MATCH_IN]), bitpos, prefix);
        }
        st[NIN - 1] = 256;
        let w = &self.weights[bitpos * MIX_SETS + mix_set];
        let mut dot: i64 = 0;
        for i in 0..NIN {
            dot += w[i] as i64 * st[i] as i64;
        }
        let p_mix = squash((dot >> 16) as i32);
        let mut apm = [ApmPick::default(); 3];
        let mut p = p_mix;
        if self.params.flags & FLAG_APM != 0 {
            let base = (bitpos * APM_CTX + apm_cls) * APM_NODES;
            let (out, i, wt) = apm_refine(&self.apm, base, p);
            p = out;
            apm[0] = ApmPick {
                base,
                i,
                wt,
                used: true,
            };
        }
        if self.params.flags & FLAG_SSE2 != 0 {
            let base1 = (bitpos * SSE1_CTX + sse1_cls) * APM_NODES;
            let (out1, i1, wt1) = apm_refine(&self.sse1, base1, p);
            p = out1;
            apm[1] = ApmPick {
                base: base1,
                i: i1,
                wt: wt1,
                used: true,
            };
            let base2 = (bitpos * SSE2_CTX + sse2_cls) * APM_NODES;
            let (out2, i2, wt2) = apm_refine(&self.sse2, base2, p);
            p = out2;
            apm[2] = ApmPick {
                base: base2,
                i: i2,
                wt: wt2,
                used: true,
            };
        }
        Prediction { p_mix, st, slots, p, apm }
    }

    /// Train one ordinary probability table entry: adapt with the count-rate
    /// schedule when enabled, and replace the slot on a tag mismatch.
    #[inline]
    fn train_prob(&mut self, k: usize, slot: u64, bit: u8) {
        let i = slot_index(slot);
        let tag = slot_tag(slot);
        let e = slot_entry(slot);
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
        pred: Prediction,
        mix_set: usize,
    ) {
        let err = ((bit as i32) << 12) - pred.p_mix;
        let w = &mut self.weights[bitpos * MIX_SETS + mix_set];
        for i in 0..NIN {
            w[i] = (w[i] + ((err * pred.st[i]) >> self.params.weight_shift))
                .clamp(-(1 << 22), 1 << 22);
        }
        for k in 0..NCTX {
            if self.params.ctx_mask & (1 << k) == 0 {
                continue;
            }
            self.train_prob(k, pred.slots[k], bit);
        }
        if self.params.flags & FLAG_OCC != 0 {
            self.train_prob(OCC_IN, pred.slots[OCC_IN], bit);
        }
        if self.params.flags & FLAG_GRAD != 0 {
            for k in 0..GRAD_N {
                self.train_prob(GRAD_IN + k, pred.slots[GRAD_IN + k], bit);
            }
        }
        if self.params.flags & FLAG_BLOCK_CLASS != 0 {
            for k in 0..BC_N {
                self.train_prob(BC_IN + k, pred.slots[BC_IN + k], bit);
            }
        }
        if self.params.flags & FLAG_HIST != 0 {
            self.train_prob(HIST_IN, pred.slots[HIST_IN], bit);
            self.train_prob(HIST_CLS_IN, pred.slots[HIST_CLS_IN], bit);
        }
        if self.params.flags & FLAG_INDIRECT != 0 {
            let slot = pred.slots[IND_IN];
            let i = slot_index(slot);
            let tag = slot_tag(slot);
            let e = slot_entry(slot);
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
        if self.params.flags & FLAG_MATCH != 0 {
            if let Some((sym, bucket)) = self.match_probe(ctx[MATCH_IN]) {
                if let Some(pred_bit) = match_bit(sym, bitpos, prefix) {
                    let slot = (bitpos * 2 + pred_bit as usize) * MATCH_BUCKETS + bucket;
                    let cur = self.match_prob[slot] as i32;
                    let target = if bit == 1 { 65535 } else { 0 };
                    self.match_prob[slot] = (cur + ((target - cur) >> 4)) as u16;
                }
            }
        }
        let target = if bit == 1 { 65535 } else { 0 };
        let shift = (self.params.table_shift + 4).min(10);
        for (stage, pick) in pred.apm.iter().enumerate() {
            if !pick.used {
                continue;
            }
            let table = match stage {
                0 => &mut self.apm,
                1 => &mut self.sse1,
                _ => &mut self.sse2,
            };
            for j in 0..2 {
                let idx = pick.base + pick.i + j;
                let cur = table[idx] as i32;
                let weight = if j == 0 { 4096 - pick.wt } else { pick.wt };
                let delta = (((target - cur) >> shift) * weight) >> 12;
                table[idx] = (cur + delta) as u16;
            }
        }
    }

    /// Encode one section's local indices. The model persists across sections
    /// in the chunk/region. `palette_classes` maps local palette ids to their
    /// block class (empty when `FLAG_BLOCK_CLASS` is off). `below_layer` is the
    /// top y=15 layer of the section directly underneath, or `None` when the
    /// section has no such neighbour.
    pub fn encode_section(
        &mut self,
        indices: &Section,
        palette_len: usize,
        palette_classes: &[u8],
        below_layer: Option<&Layer>,
        enc: &mut RangeEncoder,
    ) {
        self.encode_section_trace(indices, palette_len, palette_classes, below_layer, enc, None, None, false);
    }

    /// Same as `encode_section`, optionally recording `(voxel, bitpos, P(bit=0))`
    /// for every coded bit. Used by the offline CNN/PAQ fusion experiment.
    pub fn encode_section_trace(
        &mut self,
        indices: &Section,
        palette_len: usize,
        palette_classes: &[u8],
        below_layer: Option<&Layer>,
        enc: &mut RangeEncoder,
        mut trace: Option<&mut Vec<(u32, u8, i32)>>,
        mut fuse: Option<&mut dyn Fuse>,
        row_major: bool,
    ) {
        if self.weights[0][0] == 0 {
            self.reset_weights();
        }
        let palette_bucket = (palette_len as u64).min(255);
        let hist_on = self.params.flags & FLAG_HIST != 0;
        let mut hist_rank = [HIST_BUCKETS - 1; 256];
        let hist = if hist_on {
            let (top, top_len) = section_top(indices, palette_len);
            rank_buckets(&top[..top_len], &mut hist_rank);
            self.encode_hist_meta(&top[..top_len], enc);
            Some(&hist_rank)
        } else {
            None
        };
        let template_on = self.params.flags & FLAG_TEMPLATE != 0 && !row_major;
        let mut run = 0u8;
        let mut last_row = (usize::MAX, usize::MAX);
        for order_idx in 0..VOL {
            let (x, y, z) = if row_major {
                (order_idx % SEC, order_idx / (SEC * SEC), (order_idx / SEC) % SEC)
            } else {
                (order_idx % SEC, (order_idx / SEC) % SEC, order_idx / (SEC * SEC))
            };
            let row = if row_major { (y, z) } else { (z, y) };
            if row != last_row {
                run = 0;
                last_row = row;
            }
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
                        template: if template_on {
                            template_hash(indices, below_layer, x, y, z)
                        } else {
                            0
                        },
                    };
                    let occ = occ_mask(indices, x, y, z, below_layer);
                    let indirect = palette_bucket
                        | (left as u64) << 8
                        | (below as u64) << 16
                        | (back as u64) << 24
                        | (run as u64) << 32
                        | (y as u64) << 40;
                    let nclass = neighbour_class(left, below, back, run);
                    let ctx = Self::contexts(
                        &nb,
                        palette_bucket,
                        occ,
                        indirect,
                        palette_classes,
                        hist,
                        nclass,
                        template_on,
                    );
                    let apm_cls = (left == 0) as usize
                        | ((below == 0) as usize) << 1
                        | ((run > 0) as usize) << 2;
                    let sse1_cls = palette_bucket4(palette_len) * 4 + run_bucket(run);
                    let sse2_cls = (y / 4) * 32 + nclass;
                    let mix_set = if self.params.flags & FLAG_CLASS_MIX != 0 {
                        apm_cls
                    } else {
                        0
                    };
                    let sym = v;
                    let sym_bits = 8usize;
                    let mut prefix = 1u32;
                    for bitpos in 0..sym_bits {
                        let bit = (sym >> (sym_bits - 1 - bitpos)) & 1;
                        let pred = self
                            .predict(&ctx, bitpos, prefix, mix_set, apm_cls, sse1_cls, sse2_cls);
                        if let Some(t) = trace.as_deref_mut() {
                            t.push((idx(x, y, z) as u32, bitpos as u8, 4096 - pred.p));
                        }
                        let p0 = match fuse.as_mut() {
                            Some(f) => f.p0(x, y, z, bitpos, prefix, 4096 - pred.p),
                            None => 4096 - pred.p,
                        };
                        // RangeEncoder takes P(bit=0).
                        enc.encode(bit, p0.clamp(1, 4095));
                        if let Some(f) = fuse.as_mut() {
                            f.after(x, y, z, bit);
                        }
                        self.update(&ctx, bitpos, prefix, bit, pred, mix_set);
                        prefix = (prefix << 1) | bit as u32;
                    }
                    self.finish_symbol(&ctx, sym);
                    if v == left {
                        run = run.saturating_add(1);
                    } else {
                        run = 0;
                    }
        }
    }

    pub fn encode_section_fused(
        &mut self,
        indices: &Section,
        palette_len: usize,
        palette_classes: &[u8],
        below_layer: Option<&Layer>,
        enc: &mut RangeEncoder,
        fuse: &mut dyn Fuse,
    ) {
        self.encode_section_trace(
            indices,
            palette_len,
            palette_classes,
            below_layer,
            enc,
            None,
            Some(fuse),
            true,
        );
    }

    pub fn decode_section(
        &mut self,
        palette_len: usize,
        palette_classes: &[u8],
        below_layer: Option<&Layer>,
        dec: &mut crate::range::RangeDecoder<'_>,
        out: &mut Section,
    ) {
        self.decode_section_impl(palette_len, palette_classes, below_layer, dec, out, None, false);
    }

    pub fn decode_section_fused(
        &mut self,
        palette_len: usize,
        palette_classes: &[u8],
        below_layer: Option<&Layer>,
        dec: &mut crate::range::RangeDecoder<'_>,
        out: &mut Section,
        fuse: &mut dyn Fuse,
    ) {
        self.decode_section_impl(
            palette_len,
            palette_classes,
            below_layer,
            dec,
            out,
            Some(fuse),
            true,
        );
    }

    fn decode_section_impl(
        &mut self,
        palette_len: usize,
        palette_classes: &[u8],
        below_layer: Option<&Layer>,
        dec: &mut crate::range::RangeDecoder<'_>,
        out: &mut Section,
        mut fuse: Option<&mut dyn Fuse>,
        row_major: bool,
    ) {
        if self.weights[0][0] == 0 {
            self.reset_weights();
        }
        let palette_bucket = (palette_len as u64).min(255);
        let hist_on = self.params.flags & FLAG_HIST != 0;
        let mut hist_rank = [HIST_BUCKETS - 1; 256];
        let hist = if hist_on {
            let top_len = palette_len.min(HIST_TOP);
            let mut top = [0u8; HIST_TOP];
            self.decode_hist_meta(dec, top_len, &mut top);
            rank_buckets(&top[..top_len], &mut hist_rank);
            Some(&hist_rank)
        } else {
            None
        };
        let template_on = self.params.flags & FLAG_TEMPLATE != 0 && !row_major;
        let mut run = 0u8;
        let mut last_row = (usize::MAX, usize::MAX);
        for order_idx in 0..VOL {
            let (x, y, z) = if row_major {
                (order_idx % SEC, order_idx / (SEC * SEC), (order_idx / SEC) % SEC)
            } else {
                (order_idx % SEC, (order_idx / SEC) % SEC, order_idx / (SEC * SEC))
            };
            let row = if row_major { (y, z) } else { (z, y) };
            if row != last_row {
                run = 0;
                last_row = row;
            }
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
                        template: if template_on {
                            template_hash(out, below_layer, x, y, z)
                        } else {
                            0
                        },
                    };
                    let occ = occ_mask(out, x, y, z, below_layer);
                    let indirect = palette_bucket
                        | (left as u64) << 8
                        | (below as u64) << 16
                        | (back as u64) << 24
                        | (run as u64) << 32
                        | (y as u64) << 40;
                    let nclass = neighbour_class(left, below, back, run);
                    let ctx = Self::contexts(
                        &nb,
                        palette_bucket,
                        occ,
                        indirect,
                        palette_classes,
                        hist,
                        nclass,
                        template_on,
                    );
                    let apm_cls = (left == 0) as usize
                        | ((below == 0) as usize) << 1
                        | ((run > 0) as usize) << 2;
                    let sse1_cls = palette_bucket4(palette_len) * 4 + run_bucket(run);
                    let sse2_cls = (y / 4) * 32 + nclass;
                    let mix_set = if self.params.flags & FLAG_CLASS_MIX != 0 {
                        apm_cls
                    } else {
                        0
                    };
                    let mut prefix = 1u32;
                    let mut sym = 0u8;
                    let sym_bits = 8usize;
                    for bitpos in 0..sym_bits {
                        let pred = self
                            .predict(&ctx, bitpos, prefix, mix_set, apm_cls, sse1_cls, sse2_cls);
                        let p0 = match fuse.as_mut() {
                            Some(f) => f.p0(x, y, z, bitpos, prefix, 4096 - pred.p),
                            None => 4096 - pred.p,
                        };
                        let bit = dec.decode(p0.clamp(1, 4095));
                        if let Some(f) = fuse.as_mut() {
                            f.after(x, y, z, bit);
                        }
                        self.update(&ctx, bitpos, prefix, bit, pred, mix_set);
                        sym = (sym << 1) | bit;
                        prefix = (prefix << 1) | bit as u32;
                    }
                    self.finish_symbol(&ctx, sym);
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

/// Deterministic configuration candidates for the CUDA search. The first
/// entry is always the current default, so a search can never make things
/// worse by picking an untried random mix.
pub fn search_configs(n: usize, seed: u64) -> Vec<VpaqParams> {
    let mut out = vec![VpaqParams::default()];
    let mut state = seed | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    while out.len() < n {
        // Each config independently picks a random number of voxel contexts
        // from 1 to 16. Flags stay on the encode set: the legacy model bits are
        // decode-only and never won a search chunk. The CUDA warp search relies
        // on every candidate sharing DEFAULT_FLAGS; a mixed-flag set falls back
        // to the original per-(config, chunk) kernel.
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
            // independent configurations; 2^13 is the default.
            table_bits: [11, 12, 13, 13, 13][(next() % 5) as usize],
            ctx_mask,
            table_shift: (1 + next() % 7) as u8,
            weight_shift: (9 + next() % 8) as u8,
            weight_init: [
                512, 1024, 2048, 4096, 8192, 12288, 16384, 24576, 32768, 49152,
            ][(next() % 10) as usize],
            flags: DEFAULT_FLAGS,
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
    template: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range::{RangeDecoder, RangeEncoder};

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
        let pred = m.predict(&ctx, 0, 1, 0, 0, 0, 0);
        assert_eq!(pred.st[0], 0);

        // The matching tag is used normally.
        m.tables[0][i] = make_entry(60000, 5, tag);
        let pred = m.predict(&ctx, 0, 1, 0, 0, 0, 0);
        assert!(pred.st[0] > 400);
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
        assert!(cfgs.iter().all(|p| p.flags == ENCODE_FLAGS));
        assert!(cfgs.iter().all(|p| p.gpu_compatible()));
        assert_eq!(cfgs[0].ctx_mask, 0xFFFF);
    }

    #[test]
    fn every_model_flag_is_gpu_compatible() {
        let gpu = VpaqParams {
            flags: DEFAULT_FLAGS,
            ..VpaqParams::default()
        };
        assert!(gpu.gpu_compatible());
        for f in [
            FLAG_MATCH,
            FLAG_SSE2,
            FLAG_GRAD,
            FLAG_BLOCK_CLASS,
            FLAG_HIST,
            ALL_FLAGS,
        ] {
            let p = VpaqParams {
                flags: DEFAULT_FLAGS | f,
                ..VpaqParams::default()
            };
            assert!(p.validate());
            assert!(p.gpu_compatible(), "flag {f} must be GPU-compatible");
        }
    }

    #[test]
    fn block_classes_cover_representative_names() {
        assert_eq!(block_class("minecraft:air"), CLASS_AIR);
        assert_eq!(block_class("minecraft:cave_air"), CLASS_AIR);
        assert_eq!(block_class("minecraft:stone"), CLASS_SOLID);
        assert_eq!(block_class("minecraft:deepslate[axis=y]"), CLASS_SOLID);
        assert_eq!(block_class("minecraft:water"), CLASS_LIQUID);
        assert_eq!(block_class("minecraft:lava"), CLASS_LIQUID);
        assert_eq!(block_class("minecraft:glass"), CLASS_TRANSPARENT);
        assert_eq!(block_class("minecraft:tinted_glass"), CLASS_TRANSPARENT);
        assert_eq!(block_class("minecraft:blue_ice"), CLASS_TRANSPARENT);
        assert_eq!(block_class("minecraft:oak_log[axis=x]"), CLASS_FOLIAGE);
        assert_eq!(block_class("minecraft:grass_block"), CLASS_FOLIAGE);
        assert_eq!(block_class("minecraft:iron_ore"), CLASS_ORE);
        assert_eq!(block_class("minecraft:stone_bricks"), CLASS_SOLID);
        assert_eq!(block_class("minecraft:wool"), CLASS_OTHER);
        // `stairs` contains `air` but is not air.
        assert_ne!(block_class("minecraft:stone_stairs"), CLASS_AIR);
    }

    #[test]
    fn histogram_buckets_follow_the_frequency_ranking() {
        let mut sec = [0u8; VOL];
        // Six indices with distinct counts summing to one section.
        let plan = [
            (3usize, 1300usize),
            (2, 900),
            (5, 700),
            (1, 500),
            (4, 400),
            (0, 296),
        ];
        let mut at = 0usize;
        for (v, n) in plan {
            for _ in 0..n {
                sec[at] = v as u8;
                at += 1;
            }
        }
        let (top, top_len) = section_top(&sec, 6);
        assert_eq!(top_len, 6);
        assert_eq!(&top[..top_len], &[3, 2, 5, 1, 4, 0]);
        let mut rank = [HIST_BUCKETS - 1; 256];
        rank_buckets(&top[..top_len], &mut rank);
        assert_eq!(rank[3], 0);
        assert_eq!(rank[2], 1);
        assert_eq!(rank[5], 2);
        assert_eq!(rank[1], 2);
        assert_eq!(rank[4], 3);
        assert_eq!(rank[0], 3);
        assert_eq!(rank[6], HIST_BUCKETS - 1, "unused palette ids are other");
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
                flags: DEFAULT_FLAGS | FLAG_MATCH,
            },
            VpaqParams {
                table_bits: 14,
                ctx_mask: 0xFFFF,
                table_shift: 1,
                weight_shift: 13,
                weight_init: 8192,
                flags: DEFAULT_FLAGS | FLAG_SSE2,
            },
            VpaqParams {
                table_bits: 14,
                ctx_mask: 0xFFFF,
                table_shift: 1,
                weight_shift: 13,
                weight_init: 8192,
                flags: DEFAULT_FLAGS | FLAG_GRAD,
            },
            VpaqParams {
                table_bits: 14,
                ctx_mask: 0xFFFF,
                table_shift: 1,
                weight_shift: 13,
                weight_init: 8192,
                flags: DEFAULT_FLAGS | FLAG_BLOCK_CLASS,
            },
            VpaqParams {
                table_bits: 14,
                ctx_mask: 0xFFFF,
                table_shift: 1,
                weight_shift: 13,
                weight_init: 8192,
                flags: DEFAULT_FLAGS | FLAG_HIST,
            },
            VpaqParams {
                table_bits: 14,
                ctx_mask: 0xFFFF,
                table_shift: 1,
                weight_shift: 13,
                weight_init: 8192,
                flags: DEFAULT_FLAGS | FLAG_BLOCK_CLASS | FLAG_HIST,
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
            let classes = [
                CLASS_AIR,
                CLASS_SOLID,
                CLASS_SOLID,
                CLASS_FOLIAGE,
                CLASS_LIQUID,
            ];
            for _ in 0..4 {
                m.encode_section(&indices, 5, &classes, None, &mut enc);
            }
            let bytes = enc.finish();
            let mut m = VoxelModel::with_params(params);
            let mut dec = RangeDecoder::new(&bytes);
            for _ in 0..4 {
                let mut out = [0u8; VOL];
                m.decode_section(5, &classes, None, &mut dec, &mut out);
                assert_eq!(out, indices, "params {params:?}");
            }
        }
    }

    #[test]
    fn new_flags_change_the_stream() {
        let indices = sample();
        let classes = [
            CLASS_AIR,
            CLASS_SOLID,
            CLASS_SOLID,
            CLASS_FOLIAGE,
            CLASS_LIQUID,
        ];
        let encode = |flags: u16| {
            let mut m = VoxelModel::with_params(VpaqParams {
                table_bits: 14,
                flags,
                ..VpaqParams::default()
            });
            let mut enc = RangeEncoder::new();
            m.encode_section(&indices, 5, &classes, None, &mut enc);
            enc.finish()
        };
        let base = encode(DEFAULT_FLAGS);
        let bc = encode(DEFAULT_FLAGS | FLAG_BLOCK_CLASS);
        let hist = encode(DEFAULT_FLAGS | FLAG_HIST);
        let both = encode(DEFAULT_FLAGS | FLAG_BLOCK_CLASS | FLAG_HIST);
        assert_ne!(base, bc, "block-class contexts must affect the model");
        assert_ne!(base, hist, "histogram contexts must affect the model");
        assert_ne!(bc, both, "histogram must affect a block-class model");
        assert_ne!(hist, both, "block class must affect a histogram model");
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
        let classes = [
            CLASS_AIR,
            CLASS_SOLID,
            CLASS_SOLID,
            CLASS_FOLIAGE,
            CLASS_LIQUID,
        ];
        let mut m = VoxelModel::with_params(params);
        let mut enc = RangeEncoder::new();
        m.encode_section(&lower, 5, &classes, None, &mut enc);
        m.encode_section(&upper, 5, &classes, Some(&below), &mut enc);
        let bytes = enc.finish();

        let mut m = VoxelModel::with_params(params);
        let mut dec = RangeDecoder::new(&bytes);
        let mut got_lower = [0u8; VOL];
        m.decode_section(5, &classes, None, &mut dec, &mut got_lower);
        assert_eq!(got_lower, lower);
        let mut got_upper = [0u8; VOL];
        m.decode_section(5, &classes, Some(&below), &mut dec, &mut got_upper);
        assert_eq!(got_upper, upper);

        // The carried layer must actually change the coded stream.
        let mut plain = VoxelModel::with_params(params);
        let mut plain_enc = RangeEncoder::new();
        plain.encode_section(&lower, 5, &classes, None, &mut plain_enc);
        plain.encode_section(&upper, 5, &classes, None, &mut plain_enc);
        assert_ne!(plain_enc.finish(), bytes);
    }

    #[test]
    fn reset_matches_a_fresh_model() {
        let params = VpaqParams {
            table_bits: 10,
            ..VpaqParams::default()
        };
        let indices = sample();
        let classes = [
            CLASS_AIR,
            CLASS_SOLID,
            CLASS_FOLIAGE,
            CLASS_LIQUID,
            CLASS_ORE,
        ];
        let encode = |m: &mut VoxelModel| {
            let mut enc = RangeEncoder::new();
            m.encode_section(&indices, 5, &classes, None, &mut enc);
            enc.finish()
        };

        let mut reused = VoxelModel::with_params(params);
        let first = encode(&mut reused);
        // Train the model well past a fresh state, then rewind it.
        let second = encode(&mut reused);
        assert_ne!(first, second, "the second encode must see trained tables");
        reused.reset();
        let after_reset = encode(&mut reused);
        let mut fresh = VoxelModel::with_params(params);
        let fresh_bytes = encode(&mut fresh);
        assert_eq!(after_reset, first);
        assert_eq!(fresh_bytes, first);
    }

    #[test]
    #[ignore]
    fn bench_paq_hash() {
        use std::hint::black_box;
        let mut ctx = [0u64; NIN - 1];
        for (i, c) in ctx.iter_mut().enumerate() {
            *c = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678;
        }
        let n = 20_000_000u64;
        let base = VoxelModel::with_params(VpaqParams::default());

        let t0 = std::time::Instant::now();
        let mut acc = 0usize;
        for i in 0..n {
            let slot = (i & 15) as usize;
            let prefix = (i as u32 & 0xff) | 1;
            let (idx, tag) = base.tkey(slot, ctx[slot] ^ i, prefix);
            acc = acc.wrapping_add(idx ^ tag as usize);
        }
        let tkey_ns = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
        black_box(acc);

        let mut slots = [0u64; NIN];
        let t0 = std::time::Instant::now();
        let mut acc = 0i64;
        for i in 0..n {
            let prefix = (i as u32 & 0xff) | 1;
            acc += base.prob_input(0, &ctx, prefix, &mut slots) as i64;
        }
        let prob_ns = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
        black_box(acc);

        let measure = |mask: u16, flags: u16| {
            let m = VoxelModel::with_params(VpaqParams {
                ctx_mask: mask,
                flags,
                ..VpaqParams::default()
            });
            let t0 = std::time::Instant::now();
            let mut acc = 0i64;
            for i in 0..n {
                let prefix = (i as u32 & 0xff) | 1;
                let pred = m.predict(&ctx, (i & 7) as usize, prefix, 0, 0, 0, 0);
                acc += pred.p as i64;
            }
            let ns = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
            black_box(acc);
            ns
        };
        let p1 = measure(1, 0);
        let p8 = measure(0x00ff, 0);
        let p16 = measure(0xffff, 0);
        let p8_real = measure(0x00ff, DEFAULT_FLAGS);
        let per8 = (p8 - p1) / 7.0;
        let per16 = (p16 - p8) / 8.0;

        let measure_pair = |mask: u16, flags: u16| {
            let mut m = VoxelModel::with_params(VpaqParams {
                ctx_mask: mask,
                flags,
                ..VpaqParams::default()
            });
            let t0 = std::time::Instant::now();
            let mut acc = 0i64;
            for i in 0..n {
                let bitpos = (i & 7) as usize;
                let prefix = (i as u32 & 0xff) | 1;
                let bit = (i & 1) as u8;
                let pred = m.predict(&ctx, bitpos, prefix, 0, 0, 0, 0);
                let p = pred.p;
                m.update(&ctx, bitpos, prefix, bit, pred, 0);
                acc += p as i64;
            }
            let ns = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
            black_box(acc);
            ns
        };
        let pair1 = measure_pair(1, 0);
        let pair8 = measure_pair(0x00ff, 0);
        let pair8_real = measure_pair(0x00ff, DEFAULT_FLAGS);
        let u1 = (pair1 - p1).max(0.0);
        let u8 = (pair8 - p8).max(0.0);
        let u8_real = (pair8_real - p8_real).max(0.0);

        eprintln!(
            "tkey {tkey_ns:.2} ns, prob_input {prob_ns:.2} ns, predict(1) {p1:.2} ns, predict(8) {p8:.2} ns, predict(16) {p16:.2} ns, predict(8,default) {p8_real:.2} ns, per-context(8) {per8:.2} ns, per-context(16) {per16:.2} ns, update(1) {u1:.2} ns, update(8) {u8:.2} ns, update(8,default) {u8_real:.2} ns, per-context-update {:.2} ns",
            (u8 - u1) / 7.0
        );

        // xxHash64, short-input path for a single 8-byte lane.
        #[inline]
        fn xxh64_u64(data: u64, seed: u64) -> u64 {
            const P1: u64 = 0x9E37_79B1_85EB_CA87;
            const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;
            const P3: u64 = 0x1656_67B1_9E37_79F9;
            const P4: u64 = 0x85EB_CA77_C2B2_AE63;
            const P5: u64 = 0x27D4_EB2F_1656_67C5;
            let mut h = seed.wrapping_add(P5).wrapping_add(8);
            let lane = data.to_le();
            let k1 = lane.wrapping_mul(P2).rotate_left(31).wrapping_mul(P1);
            h ^= k1;
            h = h.rotate_left(27).wrapping_mul(P1).wrapping_add(P4);
            h ^= h >> 33;
            h = h.wrapping_mul(P2);
            h ^= h >> 29;
            h = h.wrapping_mul(P3);
            h ^= h >> 32;
            h
        }
        let t0 = std::time::Instant::now();
        let mut acc = 0usize;
        for i in 0..n {
            let slot = (i & 15) as usize;
            let prefix = (i as u32 & 0xff) | 1;
            let data = ctx[slot] ^ ((prefix as u64) << 40) ^ ((slot as u64) << 48);
            let h = xxh64_u64(data, 0);
            let idx = ((h >> 19) & 0x1FFF) as usize;
            let tag = ((h >> 7) & 0xFFF) as u32;
            acc = acc.wrapping_add(idx ^ tag as usize);
        }
        let xx_ns = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
        black_box(acc);
        eprintln!("xxh64 {xx_ns:.2} ns (tkey/xx {:.2}x)", tkey_ns / xx_ns);

        #[cfg(target_arch = "aarch64")]
        {
            #[target_feature(enable = "crc")]
            unsafe fn crc_hash(ctx: u64, slot: usize, prefix: u32) -> (usize, u32) {
                let data = ctx ^ ((prefix as u64) << 40) ^ ((slot as u64) << 48);
                let crc = std::arch::aarch64::__crc32cd(0xFFFF_FFFF, data);
                let index = ((crc >> 19) & 0x1FFF) as usize;
                let tag = ((crc >> 7) & 0xFFF) as u32;
                (index, tag)
            }
            let t0 = std::time::Instant::now();
            let mut acc = 0usize;
            for i in 0..n {
                let slot = (i & 15) as usize;
                let prefix = (i as u32 & 0xff) | 1;
                let (idx, tag) = unsafe { crc_hash(ctx[slot] ^ i, slot, prefix) };
                acc = acc.wrapping_add(idx ^ tag as usize);
            }
            let crc_ns = t0.elapsed().as_secs_f64() * 1e9 / n as f64;
            black_box(acc);
            eprintln!("crc32c {crc_ns:.2} ns (tkey/crc {:.2}x)", tkey_ns / crc_ns);
        }
    }
}
