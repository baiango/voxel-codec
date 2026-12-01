# Field-aware skeleton coders

Measured 2026-12-01 on an Apple M4 (10 logical cores, macOS 26.6.2,
rustc 1.97.1) with `--threads 10`. This is a **small-region skeleton-only**
measurement, not a full-world result. No CUDA path is used. Codec under test:
the field-coder change on top of `d71bba6` (dedicated sky-aware light residual
model).

Dataset: the same three overworld region files as the earlier skeleton
benchmark, 1,893 chunks, 46.83 MB of decompressed chunk NBT:

| region | chunks | NBT |
|---|---:|---:|
| `r.0.0.mca` | 794 | 25.96 MB |
| `r.-1.0.mca` | 433 | 5.53 MB |
| `r.-1.-1.mca` | 666 | 15.33 MB |
| **total** | **1,893** | **46.83 MB** |

Reproduce with:

```sh
cargo run --release --bin skelbench -- --threads 10 \
  --csv results/FIELD_CODERS.csv \
  "worlds/New World/dimensions/minecraft/overworld/region/r.0.0.mca" \
  "worlds/New World/dimensions/minecraft/overworld/region/r.-1.0.mca" \
  "worlds/New World/dimensions/minecraft/overworld/region/r.-1.-1.mca"
```

The full per-region data is in [`FIELD_CODERS.csv`](FIELD_CODERS.csv); the run
log is [`FIELD_CODERS.log`](FIELD_CODERS.log).

## Models

All three coders share one global string dictionary and one exact-payload
match model. A repeat is a dictionary/match id; a first occurrence is a
literal byte string (or numeric payload) compressed by the byte PAQ with its
match model. Tag types, key ids, list/array lengths and dictionary decisions
are range-coded through adaptive bit contexts. Both sides rebuild the parsed
NBT tree and serialize it with `nbt::write`, preserving compound key order,
list element types and every on-disk shape.

* **palette** (`src/fieldpaq.rs`, `Kind::Palette`): a `block_states` compound
  per section. Block-state entries are classified as bare name, `{"" : name}`,
  `id`/`properties`, or `Name`/`Properties`; base names use the global
  block-state dictionary and property strings use the same string dictionary.
  Whole repeated `block_states` payloads hit the exact-payload match model.
* **biomes** (`Kind::Biomes`): the biome palette strings use the string
  dictionary. The 4x4x4 biome index array uses `max(1, ceil(log2(palette)))`
  bits, run-length coding, a prediction from the previous array at the same
  cell, and left-neighbour contexts for run residuals. The original packing is
  checked before the special path is used.
* **other NBT / block entities / entities** (`Kind::Nbt`): a generic NBT token
  model. It auto-detects a complete document, a named-tag sequence, or the
  `other` category's named-tag stream with top-level `TAG_End` separators.
  Repeated named-tag payloads are match-model ids; repeated keys and strings
  are dictionary ids.

If a stream cannot be parsed as one of those shapes, `encode` returns an error
and the benchmark leaves xz as the fallback. The module never changes input
bytes.

## 0-mismatch result

Every coder is decoded again and compared with the raw stream. All **68**
measured rows report `roundtrip=ok`; every field-model row reports
`field_ok=ok`. There are **0 mismatches** in the CSV.

## Aggregate stored categories

All three regions concatenated into one stream per category. `field` is the
field-aware coder; it is only defined for the six NBT-shaped categories
(block light and sky light stay on the existing coders).

| stream | raw | xz -9e | field | margin vs xz | winner |
|---|---:|---:|---:|---:|---|
| palette | 5.87 MB | 135.0 KB | 161.3 KB | **-19.5%** | xz |
| biomes | 2.29 MB | 16.8 KB | 25.9 KB | **-54.7%** | xz |
| heightmaps | 1.36 MB | 186.7 KB | 226.9 KB | **-21.5%** | xz |
| block_entities | 115.1 KB | 5.2 KB | 9.8 KB | **-88.7%** | xz |
| entities | 20.1 KB | 472 B | 404 B | **+14.4%** | **field** |
| other | 5.64 MB | 170.7 KB | 517.5 KB | **-203.2%** | xz |

Only `entities` beats xz. It beats it in every region, not just in aggregate.
The other fields stay on xz; enabling a losing field coder would grow the
archive.

## Per-region field results

| stream | r.0.0 | r.-1.0 | r.-1.-1 | all |
|---|---:|---:|---:|---:|
| palette, xz / field | 81,936 / 99,752 | 16,288 / **13,466** | 47,792 / 52,171 | 134,960 / 161,320 |
| biomes, xz / field | 10,508 / 14,798 | 1,328 / 1,644 | 5,928 / 8,700 | 16,776 / 25,950 |
| heightmaps, xz / field | 109,220 / 136,530 | 11,104 / 12,707 | 69,788 / 84,292 | 186,712 / 226,878 |
| block_entities, xz / field | 4,256 / 8,108 | 552 / 589 | 1,352 / 1,998 | 5,196 / 9,807 |
| entities, xz / field | 116 / 46 | 356 / 255 | 400 / 333 | 472 / **404** |
| other, xz / field | 98,152 / 321,282 | 21,384 / 58,202 | 54,012 / 153,443 | 170,660 / 517,490 |

The palette model is the closest loss: it wins `r.-1.0` by 17.3% but loses the
aggregate by 19.5%, so the winner is not stable and the field coder is not
enabled for palette. The biome and generic-NBT models lose more clearly; the
remaining advantage of xz is its cross-section/cross-chunk LZ matching of whole
NBT templates, which the token models only partially replace with the
exact-payload match model.

On `entities`, the per-region winner flips between generic PAQ and the field
coder (`r.0.0` PAQ 25 B, `r.-1.0` field 255 B, `r.-1.-1` field 333 B), but the
field coder is the smallest aggregate (404 B) and beats xz in all three
regions. That is the only field enabled by the per-field selector.

With that selector, the aggregate stored bytes are **813,356 B** instead of
**813,424 B** xz-only, a **68 B (0.008%)** saving, all from `entities`. The
remaining categories use xz, exactly as before. Residual heightmap and light
streams are unchanged (they keep their existing PAQ/zlib winners).

## What was not enabled

* `palette`: loses in aggregate and in two of three regions.
* `biomes`, `heightmaps`, `block_entities`, `other`: lose in every region.
* `block_light`, `sky_light`: no field-aware model was added; xz remains the
  stored-field winner and the dedicated light-residual models are unchanged.

The archive still compresses its skeleton as one xz stream. Splitting the
skeleton into per-category streams would let the archive use the `entities`
field coder, but that is an archive-format change and is deferred with the
full/large-world work. This commit only adds the correct field coders,
round-trip tests, and the per-field benchmark/selector.
