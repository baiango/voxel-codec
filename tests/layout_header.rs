//! The checked-in CUDA layout header must match `src/layout.rs`.
//!
//! `build.rs` writes the canonical copy to `$OUT_DIR` and fails when the
//! checked-in copy drifts. This test gives the same failure in `cargo test`, so
//! a stale header is caught even by a build that reused a cached `OUT_DIR`.

#[path = "../src/layout.rs"]
mod layout;

#[path = "../src/layout_header.rs"]
mod layout_header;

#[test]
fn checked_in_layout_header_matches_generator() {
    let expected = layout_header::full_header();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/gpu/vpaq_layout.h");
    let actual = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
    assert_eq!(
        actual, expected,
        "{path} is stale; regenerate it with VOXC_UPDATE_LAYOUT=1 cargo build"
    );
}
