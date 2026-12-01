// Shared voxel-PAQ layout constants.
//
// This file is the single source of truth for everything the Rust model and
// the CUDA kernels must agree on: context slot numbering, table entry packing,
// APM/SSE table sizes, block classes and flag bits.
//
// `build.rs` includes this file together with `src/layout.rs` and writes the
// generated header to `$OUT_DIR`, then checks that the checked-in copy matches.
// `gpu/paq_cuda.cu` compiles against exactly these values instead of keeping a
// parallel `#define` block. `src/vpaq.rs` re-exports them, so both sides share
// one definition.
//
// Only literal constants and const expressions are allowed here: the file is
// `include!`d by `build.rs`, which has no imports.

pub const NIN: usize = 30;
pub const NCTX: usize = 16;
pub const OCC_IN: usize = NCTX;
pub const IND_IN: usize = NCTX + 1;
pub const GRAD_IN: usize = NCTX + 2;
pub const GRAD_N: usize = 4;
pub const MATCH_IN: usize = GRAD_IN + GRAD_N;
pub const BC_IN: usize = MATCH_IN + 1;
pub const BC_N: usize = 4;
pub const HIST_IN: usize = BC_IN + BC_N;
pub const HIST_CLS_IN: usize = HIST_IN + 1;

pub const FLAG_APM: u16 = 1;
pub const FLAG_CLASS_MIX: u16 = 2;
pub const FLAG_COUNT: u16 = 4;
pub const FLAG_TAG: u16 = 8;
pub const FLAG_INDIRECT: u16 = 16;
pub const FLAG_OCC: u16 = 32;
pub const FLAG_MATCH: u16 = 64;
pub const FLAG_SSE2: u16 = 128;
pub const FLAG_GRAD: u16 = 256;
pub const FLAG_BLOCK_CLASS: u16 = 512;
pub const FLAG_HIST: u16 = 1024;

pub const IPROB_N: usize = 8 * 256;
pub const FRESH_STATE: u8 = 16 << 3;
/// Rate of the shared state -> probability map.
pub const IND_SHIFT: i32 = 4;

/// Flattened block-class stride of one section, matching the 256-entry local
/// palette limit.
pub const SECTION_CLASSES: usize = 256;

pub const MIX_SETS: usize = 8;
pub const APM_CTX: usize = 8;
/// Palette bucket (4) x run bucket (4) for the first SSE stage.
pub const SSE1_CTX: usize = 16;
/// Height bucket (4) x neighbour class (32) for the second SSE stage.
pub const SSE2_CTX: usize = 128;
pub const APM_NODES: usize = 33;
pub const MATCH_BUCKETS: usize = 4;
pub const MATCH_PROB_N: usize = 8 * 2 * MATCH_BUCKETS;
/// Longest prefix of the section frequency ranking the histogram context needs:
/// the rank buckets only distinguish 0, 1, 2-3, 4-7 and the rest.
pub const HIST_TOP: usize = 8;
pub const HIST_META_N: usize = HIST_TOP * 8;
pub const EXT_N: usize = MATCH_PROB_N + HIST_META_N;

pub const COUNT_MAX: u8 = 15;
pub const TAG_MASK: u32 = 0x0FFF;
pub const TAG_SHIFT: u32 = 20;
pub const PROB_INIT: u32 = 32768;

pub const CLASS_AIR: u8 = 0;
pub const CLASS_SOLID: u8 = 1;
pub const CLASS_LIQUID: u8 = 2;
pub const CLASS_TRANSPARENT: u8 = 3;
pub const CLASS_FOLIAGE: u8 = 4;
pub const CLASS_ORE: u8 = 5;
pub const CLASS_OTHER: u8 = 6;

pub const MATCH_COUNT_MAX: u8 = 15;

// Composite values the kernels also need.
pub const APM_TOTAL: usize = 8 * (APM_CTX + SSE1_CTX + SSE2_CTX) * APM_NODES;
pub const SSE1_OFF: usize = 8 * APM_CTX * APM_NODES;
pub const SSE2_OFF: usize = SSE1_OFF + 8 * SSE1_CTX * APM_NODES;
