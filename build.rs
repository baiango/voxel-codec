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

    let out = layout_header::full_header();
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let generated = out_dir.join("vpaq_layout.h");
    std::fs::write(&generated, &out).unwrap_or_else(|e| {
        panic!("cannot write generated layout header {}: {e}", generated.display())
    });

    println!(
        "cargo:rustc-env=VOXC_LAYOUT_HASH={}",
        layout_header::layout_hash()
    );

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

    if std::env::var_os("CARGO_FEATURE_CUDA").is_some() {
        build_cuda(&out_dir);
    }

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        build_metal(&out_dir);
    }
}

/// Compile the optional Metal int8 convolution helper.  Metal is only linked
/// on macOS; other targets compile the Rust fallback and never see this file.
fn build_metal(out_dir: &Path) {
    println!("cargo:rerun-if-changed=native/cnn_metal.m");
    let obj = out_dir.join("cnn_metal.o");
    let lib = out_dir.join("libcnn_metal.a");
    let clang = std::env::var("CC").unwrap_or_else(|_| "clang".to_string());
    let out = std::process::Command::new(&clang)
        .args(["-O3", "-fno-objc-arc", "-c", "-o"])
        .arg(&obj)
        .arg("native/cnn_metal.m")
        .output()
        .unwrap_or_else(|e| panic!("cannot run {clang}: {e}"));
    if !out.status.success() {
        panic!(
            "clang failed for native/cnn_metal.m ({}). stderr:\n{}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let ar = std::env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let out = std::process::Command::new(&ar)
        .arg("rcs")
        .arg(&lib)
        .arg(&obj)
        .output()
        .unwrap_or_else(|e| panic!("cannot run {ar}: {e}"));
    if !out.status.success() {
        panic!(
            "ar failed for {} ({}). stderr:\n{}",
            lib.display(),
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=cnn_metal");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}

/// Compile `gpu/paq_cuda.cu` with `nvcc` so the shared library can never be
/// stale relative to the source. A failed compile fails the build; a missing
/// toolkit only warns, because the library is loaded at runtime and machines
/// without CUDA still need to build the codec.
fn find_nvcc() -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(v) = std::env::var_os("NVCC") {
        candidates.push(v.into());
    }
    candidates.push("nvcc".into());
    candidates.push("/usr/local/cuda/bin/nvcc".into());
    candidates.push("/usr/local/bin/nvcc".into());
    candidates.into_iter().find(|c| {
        std::process::Command::new(c)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

fn build_cuda(out_dir: &Path) {
    let Some(nvcc) = find_nvcc() else {
        println!(
            "cargo:warning=nvcc not found (tried $NVCC, nvcc, /usr/local/cuda/bin/nvcc, \
             /usr/local/bin/nvcc); pass --gpu-lib with a library you build yourself"
        );
        return;
    };
    let arch = std::env::var("VOXC_CUDA_ARCH").unwrap_or_else(|_| "native".to_string());
    let lib = out_dir.join("libpaq_cuda.so");
    println!("cargo:rerun-if-changed=gpu/paq_cuda.cu");
    println!("cargo:rerun-if-changed=gpu/cnn_cuda.cu");
    println!("cargo:rerun-if-changed=gpu/vpaq_layout.h");
    let output = std::process::Command::new(&nvcc)
        .args(["-O3", "-shared", "-Xcompiler", "-fPIC", "-arch"])
        .arg(&arch)
        .arg("-I")
        .arg(out_dir)
        .arg("-o")
        .arg(&lib)
        .arg("gpu/paq_cuda.cu")
        .arg("gpu/cnn_cuda.cu")
        .output()
        .unwrap_or_else(|e| panic!("cannot run nvcc: {e}"));
    if !output.status.success() {
        panic!(
            "nvcc failed ({}). stderr:\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }
    println!("cargo:rustc-env=VOXC_CUDA_LIB={}", lib.display());
}
