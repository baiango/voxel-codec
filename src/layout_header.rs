// Renderer for `gpu/vpaq_layout.h`.
//
// This file is included by `build.rs` (which has `layout` included from
// `src/layout.rs`) and by the `layout_header` integration test. Keeping the
// renderer in one place means the build script and the test agree exactly on
// what the generated header must contain.

use std::fmt::Write as _;

/// Header text derived from the constants in `src/layout.rs`.
pub fn header() -> String {
    use crate::layout;

    let mut out = String::new();
    out.push_str("// Generated from src/layout.rs by build.rs. Do not edit.\n");
    out.push_str("// Every value here must match the Rust voxel-PAQ model.\n\n");

    macro_rules! emit {
        ($($name:ident),* $(,)?) => {
            $(
                writeln!(out, "#define VPAQ_{} {}", stringify!($name), layout::$name).unwrap();
            )*
        };
    }

    emit!(
        NIN, NCTX, OCC_IN, IND_IN, GRAD_IN, GRAD_N, MATCH_IN, BC_IN, BC_N, HIST_IN,
        HIST_CLS_IN, IPROB_N, FRESH_STATE, IND_SHIFT, SECTION_CLASSES, MIX_SETS,
        APM_CTX, SSE1_CTX, SSE2_CTX, APM_NODES, APM_TOTAL, SSE1_OFF, SSE2_OFF,
        MATCH_PROB_N, MATCH_BUCKETS, HIST_TOP, HIST_META_N, EXT_N, COUNT_MAX,
        TAG_MASK, TAG_SHIFT, PROB_INIT, CLASS_AIR, CLASS_SOLID, CLASS_LIQUID,
        CLASS_TRANSPARENT, CLASS_FOLIAGE, CLASS_ORE, CLASS_OTHER, MATCH_COUNT_MAX,
        FLAG_APM, FLAG_CLASS_MIX, FLAG_COUNT, FLAG_TAG, FLAG_INDIRECT, FLAG_OCC,
        FLAG_MATCH, FLAG_SSE2, FLAG_GRAD, FLAG_BLOCK_CLASS, FLAG_HIST,
    );

    out
}

/// FNV-1a of the header text, excluding the hash line itself. The CUDA library
/// exports this value and Rust checks it at load time, so a library built from
/// a different layout can never be used silently.
pub fn layout_hash() -> u64 {
    let text = header();
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Header text plus the layout hash line.
pub fn full_header() -> String {
    let mut out = header();
    let _ = writeln!(out, "#define VPAQ_LAYOUT_HASH 0x{:016x}ULL", layout_hash());
    out
}
