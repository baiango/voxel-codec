//! Generates the CUDA layout header from `src/layout.rs`.
//!
//! The Rust model and the CUDA kernels must agree on every context slot index,
//! table packing constant and flag bit. Rather than maintaining a parallel
//! `#define` block in `gpu/paq_cuda.cu`, the CUDA source includes a header
//! generated from the Rust constants, so drift is impossible.
//!
//! The canonical generated file is written to `$OUT_DIR/vpaq_layout.h`. The
//! checked-in `gpu/vpaq_layout.h` is a copy for hand builds (`nvcc -I gpu
//! gpu/paq_cuda.cu`) and for reviewers. It is *not* rewritten silently: if it
//! differs from the generated text the build fails with the expected path and
//! the stale/actual difference. Set `VOXC_UPDATE_LAYOUT=1` to refresh the
//! checked-in copy explicitly.

use std::path::{Path, PathBuf};

mod layout {
    include!("src/layout.rs");
}

mod layout_header {
    include!("src/layout_header.rs");
}

fn main() {
    println!("cargo:rerun-if-changed=src/layout.rs");
    println!("cargo:rerun-if-changed=src/layout_header.rs");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=gpu/vpaq_layout.h");

    let out = layout_header::header();
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let generated = out_dir.join("vpaq_layout.h");
    std::fs::write(&generated, &out).unwrap_or_else(|e| {
        panic!("cannot write generated layout header {}: {e}", generated.display())
    });

    let committed = Path::new("gpu/vpaq_layout.h");
    match std::fs::read_to_string(committed) {
        Ok(old) if old == out => {}
        Ok(old) => {
            if std::env::var_os("VOXC_UPDATE_LAYOUT").is_some() {
                std::fs::write(committed, &out).unwrap_or_else(|e| {
                    panic!("cannot update {}: {e}", committed.display())
                });
            } else {
                panic!(
                    "{} is stale ({} bytes, expected {} bytes at {}). \
                     Copy the generated header or re-run with VOXC_UPDATE_LAYOUT=1.",
                    committed.display(),
                    old.len(),
                    out.len(),
                    generated.display()
                );
            }
        }
        Err(e) => panic!(
            "cannot read {}: {e}. The generated header is at {}; set \
             VOXC_UPDATE_LAYOUT=1 to create the checked-in copy.",
            committed.display(),
            generated.display()
        ),
    }
}
