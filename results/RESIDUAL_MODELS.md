# Residual-aware heightmap and light-manifest models (archive v21)

Run date: 2026-12-01. Host: Apple M4 (CPU). Input:
`worlds/New World (2)/dimensions/minecraft/overworld/region/r.0.0.mca`
(1,024 chunks, 73.52 MB decompressed NBT, 9.86 MB region file). No large-world
run. All numbers are from the default voxel-PAQ model, xz -9e skeleton and
`--threads 0` (one serial CPU worker).

## Changes

* `src/hres.rs` replaces the generic byte-PAQ coding of heightmap residual
  records with a dedicated context-mixing model. Contexts include the heightmap
  type, the x/z column, left/back recomputed heights, left/back already-decoded
  stored heights, zero/nonzero gap and run lengths, the previous delta and the
  old sparse/equal-delta-RLE/dense record type. Canonical chunks whose residual
  is entirely zero collapse into one consecutive-zero run; noncanonical chunks
  keep explicit insertion positions. Decoding happens once in archive order
  after the voxel streams are restored, then the stored arrays are written back
  byte-exactly.
* The light residual manifest (BlockLight/SkyLight mask + removed
  section/field positions) no longer uses generic byte PAQ. It is a compact
  deterministic varint layout: contiguous sky sections share a base; block light
  is a 32-bit bitmap over the sky sections with position exceptions, with an
  explicit-pair fallback. Pack picks the smallest of raw, zlib -9 and xz -9e and
  stores the coder plus both lengths.
* The dedicated block/sky light nibble PAQ streams are untouched, so the CUDA
  light path and its test are unchanged.
* Archive version bumped from 20 to 21.

## r.0.0.mca result

| metric | v20 | v21 |
|---|---:|---:|
| archive | 2,482,202 B | **2,481,234 B** |
| delta | — | **-968 B (-0.039%)** |
| heightmap residual | 3,072 B raw -> 10 B coded (PAQ) | 6 B coded (dedicated model) |
| light manifest | 37,385 B raw -> 3,353 B coded (PAQ) | 11,065 B raw -> 2,396 B coded (xz) |
| block light residual | 96,754 B | 96,754 B |
| sky light residual | 88,241 B | 88,241 B |
| encode | 49,759 ms | **48,803 ms** |
| decode | not re-measured | **39,364 ms** |

A threaded pack (default worker count) produced the same 2,481,234 B archive
(sha256 `adbc2fcc…b90cde`, identical to the serial archive); the final threaded
`verify` took 19.7 s encode and 10.1 s decode and also compared byte-exactly.
The heightmap model is encoded and decoded in archive order after the per-chunk
work, so worker count cannot change the bytes. Region-scope voxel-PAQ
(`--paq-scope region`, 2.79 MB archive) also unpacked with 0 mismatches;
the heightmap and manifest streams and sizes are identical.

`verify` (pack + unpack + chunk-by-chunk compare):

```
files             1
chunks            1024
NBT bytes         73.52 MB
archive           2.48 MB
heightmap residual 0 exceptions, 2.0 KB raw -> 6 B coded
light residual    449556 exceptions (block 212039, sky 237517), 1.09 MB raw -> 187.4 KB coded
light manifest    11.1 KB raw -> 2.4 KB coded
mismatches        0  (byte-exact)
```

This region has **zero heightmap exceptions**: all 1,024 chunks are canonical
and exactly recomputable. The heightmap model therefore only needs a
consecutive-zero run and saves 4 B; the non-zero residual path is covered by the
zero/sparse/heavy/noncanonical tests below. The manifest is the larger gain
(-957 B); the remaining header change (the old heightmap raw-length field is
gone) accounts for the rest.

## Tests

`cargo test --release` passes (47 lib tests, 17 round-trip tests, 2 CUDA-gated
tests, 11 CSV tests, 1 search test). New/covered residual cases:

* `hres::tests::synthetic_heightmap_residual_round_trips` — exact, sparse,
  equal-delta runs, heavy mixed residuals and noncanonical insertion positions.
* `hres::tests::all_exact_chunks_collapse_to_a_tiny_stream` — 1,000 exact
  chunks code to at most 12 B and decode to the recomputed arrays.
* `roundtrip::zero_residual_heightmaps_round_trip`
* `roundtrip::sparse_heightmap_residual_round_trips`
* `roundtrip::heavy_heightmap_residual_round_trips_all_types` — all six types,
  256/256 mismatching columns each.
* `roundtrip::noncanonical_and_nonstandard_heightmaps_keep_exact_order`
* `roundtrip::light_manifest_round_trips_sparse_sections` — non-contiguous
  BlockLight sections, contiguous SkyLight, different field positions, exact
  manifest and 0 mismatches.
* `roundtrip::exact_light_recompute_round_trips`,
  `roundtrip::stale_light_round_trips_through_residual`,
  `roundtrip::nonstandard_light_arrays_are_preserved_byte_exactly`.

`cargo check --release --features cuda` succeeds. No GPU device is available on
this host, so no CUDA run was made. The CUDA path only replaces the light nibble
stream; the heightmap residual and light manifest are always decoded on the CPU
host before a prepared chunk is finished, the same way for CPU and GPU archives.

## Reproduce

```sh
cargo build --release
cargo test --release
./target/release/voxel-codec verify \
  "worlds/New World (2)/dimensions/minecraft/overworld/region/r.0.0.mca" \
  --threads 0
```
