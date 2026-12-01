//! Generates `gpu/vpaq_layout.h` from `src/layout.rs`.
//!
//! The Rust model and the CUDA kernels must agree on every context slot index,
//! table packing constant and flag bit. Rather than maintaining a parallel
//! `#define` block in `gpu/paq_cuda.cu`, the CUDA source includes a header
//! generated from the Rust constants, so drift is impossible.
//!
//! The file is written into the source tree because the CUDA library is also
//! compiled by hand with `nvcc gpu/paq_cuda.cu`, where an `#include` next to
//! the source is the only reliable path.

use std::fmt::Write as _;
use std::path::Path;

mod layout {
    include!("src/layout.rs");
}

fn main() {
    println!("cargo:rerun-if-changed=src/layout.rs");
    println!("cargo:rerun-if-changed=build.rs");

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

    let path = Path::new("gpu/vpaq_layout.h");
    let changed = std::fs::read_to_string(path).map(|old| old != out).unwrap_or(true);
    if changed {
        std::fs::write(path, &out).expect("write gpu/vpaq_layout.h");
    }
}
