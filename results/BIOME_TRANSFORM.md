# Biome-aware PPMd stream (archive v22)

Measured 2026-12-01 on an Apple M4 (10 logical cores, macOS 26.6.2) with the
CPU coders only. The benchmark input is the `biomes` category of the three
overworld region files used by the earlier skeleton and field-coder runs:

| region | chunks | biomes raw |
|---|---:|---:|
| `r.0.0.mca` | 794 | 974,541 B |
| `r.-1.0.mca` | 433 | 491,759 B |
| `r.-1.-1.mca` | 666 | 822,690 B |
| **all three** | **1,893** | **2,288,990 B** |

The category stream is the concatenation of every section's named `biomes` tag,
unchanged; `codec::biome_stream` reproduces it exactly.

## Transform

`src/biomes.rs` rewrites the stream into tokens before PPMd7 order 32 with
7-Zip's reduced memory:

* biome names become global dictionary ids, complete palettes become palette
  ids;
* packed 4x4x4 `data` long arrays are unpacked to one id per cell when the
  packing is canonical and every id is in the palette;
* the ids are run-length coded with left/up neighbour prediction and a
  prediction from the previous array at the same cell;
* complete arrays are ids in a pattern dictionary after their first occurrence.

Every tag is re-serialised and compared with the input before encoding; any
shape that cannot be rebuilt exactly stays literal. Decode rebuilds the tag
tree in field order. All rows below decoded byte-exactly.

## Standalone stream sizes

PPMd7 order 32, 7-Zip reduced memory (16 MiB for `r.0.0`, 8 MiB for `r.-1.0`,
64 MiB for the aggregate). `field PAQ` is the existing field-aware coder
(`fieldpaq::Kind::Biomes`).

| stream | raw | xz -9e | generic PPMd7 | **biome PPMd7** | token raw | field PAQ | margin vs xz |
|---|---:|---:|---:|---:|---:|---:|---:|
| `r.0.0` | 974,541 | 10,508 | 10,043 | **9,258** | 120,191 | 14,736 | **1,250 B (11.90%)** |
| `r.-1.0` | 491,759 | 1,328 | 1,363 | **1,029** | 46,417 | 1,662 | **299 B (22.52%)** |
| `r.-1.-1` | 822,690 | 5,928 | 6,134 | **5,085** | 87,732 | 8,712 | **843 B (14.22%)** |
| **all three** | **2,288,990** | **16,776** | **17,491** | **14,668** | **279,610** | 25,864 (earlier run) | **2,108 B (12.57%)** |

The per-region numbers sum to 15,372 B; the aggregate is 704 B smaller because
the three regions share one PPMd model and one dictionary. The field-PAQ
aggregate shown is the earlier `FIELD_CODERS` measurement; re-running
`biomebench --field` on this aggregate in sorted-region order measures
25,202 B, still far above the new stream. A delta-from-previous-array token was
also tried and lost: it shrank the token stream but coded to 10,312 B on
`r.0.0` versus 9,258 B for the run/prediction stream, so it is not used.

## End-to-end archives

CPU `pack --vpaq-search 0 --threads 10`, v22 against a clean v21 build of the
same commit (`d650151`). Both packs use xz skeleton + palette PPMd + heightmap
and light residual models; the only difference is the biome split.

| input | v21 archive | v22 archive | margin | v21 skeleton | v22 skeleton | biome stream |
|---|---:|---:|---:|---:|---:|---:|
| `r.0.0.mca` | 1,137,740 | **1,134,011** | **3,729 B (0.33%)** | 117.9 KB | 104.9 KB | 974,541 -> 9,258 B |
| three regions | 2,082,200 | **2,073,445** | **8,755 B (0.42%)** | 203.8 KB | 180.4 KB | 2,288,990 -> 14,668 B |

The archive win exceeds the standalone margin because the biome bytes also
leave the cross-field xz skeleton: on `r.0.0` the skeleton loses 13.0 KB while
the dedicated stream costs 9.3 KB. Pack selects `ppmd7+biome` in both runs.

Repeated packs produced byte-identical archives
(`sha256 b7227242…ff938b3` for `r.0.0`). `unpack` + `compare` reported
**0 mismatches** on both inputs, including all 1,893 chunks of the three-region
set.

## Reproduce

```sh
cargo run --release --bin biomebench -- --field \
  "worlds/New World/dimensions/minecraft/overworld/region/r.0.0.mca" \
  "worlds/New World/dimensions/minecraft/overworld/region/r.-1.0.mca" \
  "worlds/New World/dimensions/minecraft/overworld/region/r.-1.-1.mca"

cargo run --release -- pack "worlds/New World/dimensions/minecraft/overworld/region/r.0.0.mca" \
  r22.voxc --vpaq-search 0 --threads 10
```

`results/BIOME_TRANSFORM.csv` has the per-stream table in machine-readable
form. Tests in `src/biomes.rs` and `tests/roundtrip.rs` cover long runs,
checkerboards, repeated palettes, repeated whole patterns, 17-name modded
palettes, noncanonical packing, and exact section/compound key order.
