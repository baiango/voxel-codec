# Data-aware xz preprocessing (archive v23)

Measured 2026-12-01 on an Apple M4 (10 logical cores, macOS 26.6.2) with the
CPU coders only. The question: before handing a dedicated stream to `xz -9e`,
rewrite it into a field-aware token stream, and does the token stream compress
smaller than the raw bytes? Four candidates were measured on the same bytes:

| name | pipeline |
|---|---|
| `raw xz` | `xz -9e` over the raw field stream (the baseline) |
| `raw ppmd` | generic PPMd7 order 32 over the raw stream |
| `tok xz` | field transform, then `xz -9e` |
| `tok ppmd` | field transform, then PPMd7 order 32 |

All four paths are decoded again and compared with the raw stream in every
row; every size below is byte-exact. The tool is `src/bin/fieldxz.rs`
(measurement only). The transforms are the committed `src/palette.rs`,
`src/biomes.rs` and the new `src/ntok.rs`.

## Dataset

The three-region set used by `SKELETON_CODERS.md`:

| region | chunks | NBT |
|---|---:|---:|
| `r.0.0.mca` | 794 | 25.96 MB |
| `r.-1.0.mca` | 433 | 5.53 MB |
| `r.-1.-1.mca` | 666 | 15.33 MB |
| **total** | **1,893** | **46.83 MB** |

Field streams were taken from `skelbench --dump-dir` (`all__<field>__stored.bin`)
for palette, biomes, block entities, entities and `other`. The whole skeleton
stream (palette/biome placeholders in place, heightmap and light already
omitted) was dumped from a pack with a temporary `VOXC_DUMP_SKEL` hook; that
hook is not committed. Both inputs were also packed end to end.

## Three-region field streams

| field | raw | raw xz | raw ppmd | token | **tok xz** | tok ppmd | best | margin vs raw xz |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| palette | 5,874,716 | 134,960 | 74,041 | 1,093,227 | 104,472 | **72,485** | tok ppmd | **62,475 B (46.3%)** |
| biomes | 2,288,990 | **16,776** | 17,505 | 279,106 | 17,276 | 14,606 | tok ppmd | **2,170 B (12.9%)** |
| block_entities | 115,086 | 5,196 | **4,513** | 27,063 | 4,876 | 4,628 | raw ppmd | 683 B (13.1%) |
| entities | 20,128 | 472 | **352** | 5,384 | 472 | 375 | raw ppmd | 120 B (25.4%) |
| other | 5,638,199 | 170,660 | 211,817 | 2,262,570 | **151,752** | 216,648 | tok xz | **18,908 B (11.1%)** |
| whole skeleton | 6,986,826 | 180,384 | 218,988 | 2,458,011 | **159,220** | 223,717 | tok xz | **21,164 B (11.7%)** |

`whole skeleton` is the exact stream v22 hands to the skeleton coder: palette
and biomes moved out to their own streams, their empty placeholders left in
place, heightmaps/light omitted. `other` is the largest category of that stream.

## Single-region (`r.0.0.mca`) field streams

| field | raw | raw xz | raw ppmd | token | **tok xz** | tok ppmd | best | margin vs raw xz |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| palette | 3,237,643 | 81,936 | 44,099 | 588,328 | 62,772 | **43,977** | tok ppmd | **37,959 B (46.3%)** |
| biomes | 974,541 | 10,508 | 10,043 | 120,191 | 10,984 | **9,258** | tok ppmd | **1,250 B (11.9%)** |
| block_entities | 77,388 | 4,256 | **3,779** | 19,502 | 4,084 | 3,882 | raw ppmd | 477 B (11.2%) |
| entities | 6,592 | 116 | 25 | 1,659 | 96 | **21** | tok ppmd | 95 B (81.9%) |
| other | 3,369,720 | 98,152 | 125,801 | 1,360,353 | **86,492** | 127,388 | tok xz | **11,660 B (11.9%)** |
| whole skeleton | 3,962,654 | 104,880 | 130,468 | 1,451,274 | **91,620** | 132,265 | tok xz | **13,260 B (12.6%)** |

## What each transform says

**Palette.** The block-aware token stream is 5.4x smaller than the raw palette
stream, and `tok xz` alone already beats `raw xz` by 30,488 B (22.6%) on the
three-region set (19,164 B on `r.0.0`). But tokenised PPMd7 is much smaller
still: 72,485 B versus 104,472 B. The v20 choice (PPMd over the token stream, with xz as the
fallback) is therefore correct; `tok xz` was not added as a separate candidate
because it can never beat the PPMd choice on this data. Generic raw PPMd is
now decode-only: it never beat the token stream.

**Biomes.** This is the counter-example that motivated measuring xz explicitly.
The biome token stream is 8.2x smaller than the raw stream, yet `tok xz`
(17,276 B) is **500 B larger** than `raw xz` (16,776 B) on the three regions and
476 B larger on `r.0.0`. The unpacked id stream, run/prediction bytes and
pattern ids are already close to entropy; xz cannot recover the repetition it
was handling in the raw packed arrays. PPMd over the same tokens does win
(14,606 B / 9,258 B), so the v22 design (PPMd over the token stream, xz as the
fallback) is the right one. Adding `tok xz` for biomes would be a regression.

**NBT skeleton.** `tok xz` is the winner. On the whole skeleton it saves
21,164 B (11.7%) on the three-region set and 13,260 B (12.6%) on `r.0.0`.
PPMd fails on NBT after tokenisation (`tok ppmd` 223,717 B vs `raw xz`
180,384 B): the token stream has dictionary ids, varint lengths and fixed-width
integer payloads, which PPMd's byte contexts model poorly. The standalone
`other` category shows the same split (151,752 B tok xz vs 170,660 B raw xz vs
216,648 B tok ppmd).

Splitting `other` out of the skeleton was not necessary. Tokenising the
existing skeleton stream in place captures essentially the whole win: on
`r.0.0`, `tok xz` on `other` plus the non-`other` structure costs
86,492 + 5,052 B, versus 91,620 B for tokenising the whole skeleton (a 76 B
difference), and the whole-skeleton form adds no new archive structure.

**Zigzag-varint integers lose on NBT.** `tok+vi` coded the whole skeleton to
167,760 B on the three-region set and 95,228 B on `r.0.0`, versus 159,220 B and
91,620 B with fixed-width integers. High bytes of coordinates and seeds are
incompressible, and the extra per-value length entropy costs more than the
saved zero bytes. Varint integers are implemented (`ntok::Options::varint_ints`)
but are off by default.

**Reordering is negligible.** Reversing chunk order in the skeleton stream
changed raw `xz -9e` by 400 B on the three-region set and 392 B on `r.0.0`;
re-sorting chunks x-major instead of z-major changed it by 96 B and 1,148 B.
That is at most 1.1% of the raw-xz skeleton (about 0.05% of the archive), far
below the 11.7% token win, and it needs an explicit permutation or a global sort
that breaks region grouping. It was not integrated.

## Integration (archive v23)

The only new integration is the NBT token transform for the skeleton. Pack
tries raw `xz -9e` and `ntok` + `xz -9e` and stores whichever is smaller. The archive's skeleton coder byte is `2` for raw xz and
`3` for xz + ntok, so raw xz is a decode-time fallback and older archives still
decode. No extra length field is needed: xz decompresses to EOF, then code 3
runs `ntok::decode`.

CPU `pack --vpaq-search 0 --threads 10`:

| input | v22 archive | v23 archive | margin | v22 skeleton | v23 skeleton |
|---|---:|---:|---:|---:|---:|
| `r.0.0.mca` | 1,134,011 | **1,120,751** | **13,260 B (1.17%)** | 104.9 KB | 91.6 KB |
| three regions | 2,073,445 | **2,052,281** | **21,164 B (1.02%)** | 180.4 KB | 159.2 KB |

The archive margin equals the skeleton margin exactly because the stored coder
byte and format do not change size and no token length is written. Pack selects
coder 3 in both runs.

`unpack` + `compare` reported **0 mismatches** on both inputs (794 and 1,893
chunks, byte-exact NBT). A repeated `r.0.0` pack was byte-identical
(`sha256 55d6b04c0c83b84f4d275585c507a192be9e2424bb255461f53d1129ca94a348`).

Tests:

* `src/ntok.rs`: every NBT type, bare top-level `TAG_End` items, empty
  compounds, duplicate/empty keys, empty strings, deep lists, both integer
  modes, empty input, non-NBT rejection.
* `src/codec.rs`: `encode_skeleton_stream` picks code 3 on a repetitive
  skeleton and round-trips, code 2 on non-NBT input, and both decode exactly.
* `tests/roundtrip.rs`: a 256-chunk archive whose skeleton really uses coder 3
  packs and unpacks to identical NBT.

## Reproduce

```sh
# Field streams from the existing skelbench dumps:
cargo run --release --bin fieldxz -- palette DUMP/all__palette__stored.bin
cargo run --release --bin fieldxz -- biomes  DUMP/all__biomes__stored.bin
cargo run --release --bin fieldxz -- nbt     DUMP/all__other__stored.bin

# Whole skeleton (temporary VOXC_DUMP_SKEL hook in a measurement build):
FIELDXZ_EXACT=1 cargo run --release --bin fieldxz -- nbt skeleton_all.bin

# End-to-end:
cargo run --release -- pack "worlds/New World/dimensions/minecraft/overworld/region/r.0.0.mca" \
  r23.voxc --vpaq-search 0 --threads 10
cargo run --release -- unpack r23.voxc decoded --threads 10
cargo run --release -- compare "worlds/New World/dimensions/minecraft/overworld/region/r.0.0.mca" decoded
```

`results/NBT_XZ.csv` has the per-stream table in machine-readable form.
