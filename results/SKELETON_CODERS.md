# Skeleton field coder comparison

Measured 2026-12-01 on an Apple M4 (10 logical cores, macOS 26.6.2,
rustc 1.97.1) with `--threads 10`. This is a **small-region skeleton-only**
measurement, not a full-world result. No CUDA path is used. Codec under test:
`cc1a4c0` (heightmap and block/sky light residual recomputation).

The zlib, generic-PAQ, RLE and sparse columns are historical measurements:
the archive only encodes the skeleton with xz / NBT-tokenised xz. zlib and the
generic PAQ skeleton coders remain decode-only for older archives.

Dataset: three overworld region files, 1,893 chunks, 46.83 MB of decompressed
chunk NBT:

| region | chunks | NBT |
|---|---:|---:|
| `r.0.0.mca` | 794 | 25.96 MB |
| `r.-1.0.mca` | 433 | 5.53 MB |
| `r.-1.-1.mca` | 666 | 15.33 MB |
| **total** | **1,893** | **46.83 MB** |

The measurement is reproducible with:

```sh
cargo run --release --bin skelbench -- --threads 10 \
  --csv results/SKELETON_CODERS.csv \
  "worlds/New World/dimensions/minecraft/overworld/region/r.0.0.mca" \
  "worlds/New World/dimensions/minecraft/overworld/region/r.-1.0.mca" \
  "worlds/New World/dimensions/minecraft/overworld/region/r.-1.-1.mca"
```

`--dump-dir DIR` also writes the raw category/residual streams. The full
per-region and per-algorithm data, including encode times, is in
[`SKELETON_CODERS.csv`](SKELETON_CODERS.csv).

## What is compressed

`skelbench` rebuilds the same byte ranges that `codec.rs` assigns to the eight
skeleton categories. Section `block_states.data` arrays are replaced by the
voxel sentinel first, so the `palette` stream is palette metadata, not the
4,096 indices per section.

* **stored** rows are the skeleton with heightmaps and light left in place.
  This is the "put everything in the skeleton" baseline. The eight stored
  streams sum to the whole stored skeleton.
* **residual** rows are the recomputed heightmap and light residual streams
  that the current packer writes when omission succeeds. The raw bytes include
  the same per-chunk length prefixes and sparse/RLE/dense records. `light
  combined` is the packer's single combined BlockLight+SkyLight record and is
  only a cross-check; it is not added to the totals.
* All per-region rows use the heightmap model trained over the three selected
  regions, matching an archive of this three-region set. A standalone pack of
  one region can learn a slightly larger model and produce different residual
  sizes.

Coders:

| name | implementation |
|---|---|
| `xz -9e` | `xz2` easy encoder, preset 9 plus the extreme flag, CRC64 |
| `zlib -9` | `flate2` zlib wrapper, compression level 9 |
| PAQ | generic `voxel_codec::paq::encode_stream` (default model, match model on) |
| RLE | PackBits byte RLE: `(ctrl&0x7f)+1` run or literal packet |
| sparse | most frequent byte as base, exception count, then `(gap, byte)` pairs |

Every coder is decoded again and compared with the raw stream. All **68**
measured rows (three regions, the aggregate, all categories and totals) report
`roundtrip=ok`; there are **0 decoder mismatches** in the CSV.

## 0-mismatch relevance

The byte counts only matter because the representations are byte-exact:

* Single-region cross-check against `voxel-codec pack` on `r.0.0.mca`:
  heightmap residual is **2,944 B raw -> 806 B** coded (pack reports
  **2.9 KB -> 806 B**), and combined light residual is
  **505,434 B raw -> 142,330 B** coded (pack reports **505.4 KB -> 142.3 KB**).
  The copied recomputation and residual writer therefore match the packer
  exactly on that region.
* `voxel-codec verify` on the three-region set: **1,893 chunks, 0 mismatches**
  (byte-exact). It reports heightmap residual 8.8 KB -> 3.1 KB and light
  residual 1.06 MB -> 265.7 KB. `skelbench` measures 3,134 B for the heightmap
  residual and 266,164 B for the combined light residual, within 0.2%.
* Standalone `verify` on each of the three regions also reports
  **0 mismatches** (794, 433 and 666 chunks).

So none of the savings below come from dropping or approximating fields.

## Stored categories

All three regions are concatenated into one stream per category. The numbers
below are that concatenated stream, not a sum of independent per-region
streams; the per-region rows are in the CSV.

| stream | variant | raw | xz -9e | zlib -9 | PAQ | RLE | sparse | winner | margin |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| palette | stored | 5.87 MB | 135.0 KB | 239.8 KB | 185.2 KB | 5.89 MB | 10.27 MB | xz | next paq +37.2% |
| biomes | stored | 2.29 MB | 16.8 KB | 28.8 KB | 37.9 KB | 2.28 MB | 3.83 MB | xz | next zlib +71.9% |
| heightmaps | stored | 1.36 MB | 186.7 KB | 266.8 KB | 230.5 KB | 1.31 MB | 2.53 MB | xz | next paq +23.4% |
| block_light | stored | 6.36 MB | 146.6 KB | 223.6 KB | 231.7 KB | 687.8 KB | 604.0 KB | xz | next zlib +52.5% |
| sky_light | stored | 5.49 MB | 152.0 KB | 234.5 KB | 181.1 KB | 848.5 KB | 4.20 MB | xz | next paq +19.1% |
| block_entities | stored | 115.1 KB | 5.2 KB | 6.5 KB | 5.5 KB | 109.5 KB | 183.2 KB | xz | next paq +5.3% |
| entities | stored | 20.1 KB | 472 B | 471 B | 474 B | 17.6 KB | 25.4 KB | zlib | 0.21% vs xz |
| other | stored | 5.64 MB | 170.7 KB | 334.2 KB | 199.5 KB | 5.30 MB | 7.71 MB | xz | next paq +16.9% |

`xz -9e` wins **7 of 8** stored categories, by 5.3% to 71.9% over the next
best coder. The only exception is `entities`: zlib is **1 byte** smaller than
xz (471 B vs 472 B, 0.21%). That is a tie, not a stable win; the per-region
winners flip between PAQ and zlib.

RLE and sparse-exception never win on the dense NBT categories. RLE is roughly
raw size on palette/biomes/other and only shrinks the mostly-zero light
streams; generic sparse expands palette, biomes, heightmaps and other by
1.37x--1.86x raw. Even where these coders do shrink raw bytes, they remain at
least 2.8x larger than xz. They are useful as *inner* residual formats where
the packer already chooses sparse/RLE/dense per array, not as top-level
skeleton coders.

## Residual streams

| stream | variant | raw | xz -9e | zlib -9 | PAQ | RLE | sparse | winner | margin |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| heightmaps | residual | 8.8 KB | 3.1 KB | 3.3 KB | 3.1 KB | 8.8 KB | 12.9 KB | paq | 0.19% vs xz |
| block_light | residual | 462.3 KB | 127.2 KB | 168.8 KB | 129.1 KB | 464.7 KB | 638.6 KB | xz | next paq +1.5% |
| sky_light | residual | 600.8 KB | 136.5 KB | 180.4 KB | 134.8 KB | 580.5 KB | 868.5 KB | paq | 1.20% vs xz |
| light combined (cross-check) | residual | 1.06 MB | 264.0 KB | 358.8 KB | 266.2 KB | 1.04 MB | 1.51 MB | xz | next paq +0.8% |

Residual streams are the only place where PAQ is competitive:

* heightmap residual: PAQ **3,134 B**, xz **3,140 B** (PAQ 6 B / 0.19% smaller;
  zlib was 3,312 B).
* sky light residual: PAQ **134,827 B**, xz **136,468 B** (PAQ 1.20% smaller).
* block light residual: xz **127,196 B**, PAQ **129,098 B** (xz 1.50% smaller).
* combined light residual: xz **263,960 B**, PAQ **266,164 B** (xz 0.83% smaller).

The winner is not stable across regions (`heightmaps residual` picks zlib,
PAQ and PAQ; `block_light residual` picks xz, PAQ and PAQ; `sky_light residual`
picks PAQ, xz and xz). The aggregate residual total is essentially a tie:
xz 266,804 B vs PAQ 267,059 B, a **255 B / 0.10%** xz win. Switching the
residual coder per category would add complexity for less than 0.1% overall.

The residual writer's own sparse/RLE choice is used heavily. Across the three
regions, BlockLight arrays chose sparse 1,644, RLE 911 and zero 524 (no dense);
SkyLight chose sparse 674, RLE 568, dense 20 and zero 1,401. That is where
sparse/RLE belong: inside the residual record, before the outer xz/PAQ pass.
The CSV notes record the mode counts for every region.

## Totals

| stream | variant | raw | xz -9e | zlib -9 | PAQ | RLE | sparse | winner | margin |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| total_stored | total | 27.15 MB | 813.4 KB | 1.33 MB | 1.07 MB | 16.45 MB | 29.36 MB | xz | next paq +31.8% |
| total_residual | total | 1.07 MB | 266.8 KB | 352.5 KB | 267.1 KB | 1.05 MB | 1.52 MB | xz | next paq +0.1% |
| light_stored_total | total | 11.85 MB | 298.6 KB | 458.1 KB | 412.8 KB | 1.54 MB | 4.80 MB | xz | next paq +38.2% |
| light_residual_total | total | 1.06 MB | 263.7 KB | 349.2 KB | 263.9 KB | 1.05 MB | 1.51 MB | xz | next paq +0.1% |
| archive_skeleton_equiv | total | 15.01 MB | 594.9 KB | 962.4 KB | 695.6 KB | 14.66 MB | 23.54 MB | xz | next paq +16.9% |

* `total_stored`: 27.15 MB raw -> **813.4 KB** xz, **1.07 MB** PAQ.
* `total_residual`: 1.07 MB raw -> **266.8 KB** xz, **267.1 KB** PAQ.
* `archive_skeleton_equiv` (stored non-omitted categories plus the three
  recomputed residuals): 15.01 MB raw -> **594.9 KB** xz.
* Stored skeleton to archive-equivalent skeleton: **218,556 B (26.9%)** coded
  smaller, **12,137,450 B (44.7%)** raw smaller. This is the structural win,
  not a coder win.

## Stored vs recomputed

| representation | raw | xz -9e | xz change vs stored |
|---|---:|---:|---:|
| heightmaps stored | 1.36 MB | 186.7 KB | - |
| heightmaps residual | 8.8 KB | 3.1 KB | **-98.3%** |
| block light stored | 6.36 MB | 146.6 KB | - |
| block light residual | 462.3 KB | 127.2 KB | -13.2% |
| sky light stored | 5.49 MB | 152.0 KB | - |
| sky light residual | 600.8 KB | 136.5 KB | -10.2% |
| light total stored | 11.85 MB | 298.6 KB | - |
| light total residual | 1.06 MB | 263.7 KB | **-11.7%** |

Heightmap recomputation is the large win: 186.7 KB -> 3.1 KB coded (98.3%
smaller). Light recomputation is worthwhile but modest: 298.6 KB -> 263.7 KB
coded (11.7% smaller). The light residual is not sparse in aggregate; the run
contains 914,216 mismatching nibbles across 5,742 arrays, and the residual
bytes are 1.06 MB raw. Most of the stored-light saving is therefore raw bytes
that xz already compressed well, not a large coded saving.

## Per-region winners

| stream | variant | r.0.0 | r.-1.0 | r.-1.-1 | all |
|---|---|---:|---:|---:|---:|
| palette | stored | xz 81,936 B | xz 16,288 B | xz 47,792 B | xz 134,960 B |
| biomes | stored | xz 10,508 B | xz 1,328 B | xz 5,928 B | xz 16,776 B |
| heightmaps | stored | xz 109,220 B | xz 11,104 B | xz 69,788 B | xz 186,712 B |
| block_light | stored | xz 86,204 B | xz 16,096 B | xz 50,884 B | xz 146,620 B |
| sky_light | stored | xz 92,696 B | xz 7,364 B | xz 55,544 B | xz 152,028 B |
| block_entities | stored | xz 4,256 B | xz 552 B | xz 1,352 B | xz 5,196 B |
| entities | stored | paq 25 B | paq 258 B | zlib 372 B | zlib 471 B |
| other | stored | xz 98,152 B | xz 21,384 B | xz 54,012 B | xz 170,660 B |
| heightmaps | residual | zlib 755 B | paq 718 B | paq 1,719 B | paq 3,134 B |
| block_light | residual | xz 76,816 B | paq 14,005 B | paq 43,336 B | xz 127,196 B |
| sky_light | residual | paq 63,994 B | xz 15,140 B | xz 55,176 B | paq 134,827 B |
| light_combined | residual | paq 142,330 B | xz 29,644 B | xz 98,324 B | xz 263,960 B |

## Conclusion

* **Keep `xz -9e` as the skeleton coder.** It wins every stored category by a
  wide margin except the 20 KB `entities` stream, where zlib wins by one byte.
  Nothing in this sample justifies a per-category coder selector.
* **PAQ is a near-tie only on residuals.** It wins heightmap and sky-light
  residuals by 0.19% and 1.20%, loses block-light and the combined light stream
  to xz, and loses the residual total by 0.10%. The per-region winner flips,
  so a hard-coded PAQ choice for one category is not supported.
* **RLE and generic sparse-exception are not top-level skeleton coders.** They
  never win and usually expand dense NBT. The packer's existing per-array
  sparse/RLE/dense residual modes are the right place for those transforms.
* **Structure beats coder.** Heightmap omission removes 98.3% of that
  category's coded bytes. Light omission removes 11.7% of the light coded
  bytes. Together the archive-equivalent skeleton is 26.9% smaller coded than
  storing all fields (44.7% smaller raw), with byte-exact verification.
* Full-world and GPU measurements are deliberately not included here; they
  remain deferred until all CPU-only voxel-PAQ models have CUDA ports.

## Reproduction notes

* Region scope: three `.mca` files, no full world, no CUDA.
* The raw-stream dump directory used during the run is not committed; only
  the CSV and this report are.
* Encode-time totals for the concatenated streams (excluding the duplicate
  `light_combined` row) were xz 9.44 s, zlib 0.42 s, PAQ 16.40 s, RLE 0.03 s,
  sparse 0.06 s. These are summed per-stream times, not wall time; compression
  ran across categories in parallel.
