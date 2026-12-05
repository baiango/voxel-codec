# voxel-codec

A lossless packer for Minecraft Java Anvil worlds. It reads a `region/`
directory, packs the **whole world** into one archive, and rebuilds every
region file byte-for-byte at the uncompressed-NBT level.

**Default: voxel-aware PAQ.** Each section's palette indices are coded directly
with contexts taken from the actual 3-D neighbours (left, below, back), so
stone next to stone is predicted as stone instead of being rediscovered from a
byte history. The default scope is one model per Minecraft chunk; the remaining
NBT skeleton is xz -9e (over an NBT token stream when that is smaller), while
the block-state palettes and section biomes move to dedicated PPMd7 streams
(order 32, 7-Zip reduced memory) over block-aware and biome-aware token transforms.
On `New World` the default archive is **10.83 MB** against 32.49 MB of
Minecraft zlib payloads and 52.59 MB of `.mca` files, verified byte-exact. Standard
heightmaps and section light arrays are recomputed from decoded blocks; only a
coded residual is kept.

The default archive path is voxel-PAQ. The opt-in full causal CNN codec
(`--voxel-codec cnn --cnn-model-pack pack.bin`) is selected per archive; CUDA
accelerates model selection, the voxel range encode, and decode. The opt-in
per-voxel hybrid (`--voxel-codec hybrid`) mixes PAQ and a CNN at every bit
with eight per-bit-position mixers. Its PAQ/mixer stays on the CPU; on macOS
the 13-tap CNN convolution runs on the Metal GPU as an exact int8 -> int32
GEMM (scalar fallback everywhere else). New hybrid archives default to the
first eight PAQ contexts (`ctx_mask=0x00ff`); plain PAQ keeps all sixteen,
and the mask is stored, so both remain decodable. With the 256-pack model 0
it is **10.01 MB** on `New World` (1.2% below the 256-model CNN, 7.5% below
PAQ), in **166 s** encode with Metal versus 395 s for the scalar path. With the
external 256-model pack and stride-4 scoring, `New World` is **10.13 MB** in
153 s encode and 11 s GPU decode; one model is 10.67 MB in 21 s. Both are
byte-exact and smaller than the 10.83 MB PAQ archive. On the 70,225-chunk
`New World (2)`, the 256-model archive is **150.06 MB** vs 160.27 MB for
PAQ. Archive version 29 is the only version accepted.

A **chunk** below means one Minecraft chunk (a 16 x height x 16 NBT column),
not a 16^3 section. The voxel model operates per section; PAQ scopes and GPU
offsets operate per Minecraft chunk or per region.

## Usage

```sh
# Whole world -> one archive (default: voxel-aware PAQ)
cargo run --release -- pack \
  "worlds/New World/dimensions/minecraft/overworld/region" \
  "New World.voxc"

# Rebuild region files
cargo run --release -- unpack "New World.voxc" /tmp/region-out

# Pack + unpack + compare every decompressed chunk
cargo run --release -- verify \
  "worlds/New World/dimensions/minecraft/overworld/region"

# Compare an already-unpacked directory with the original region (no repack)
cargo run --release -- compare <region-dir> <decoded-region-dir>

# GPU voxel-PAQ: encode/decode, plus a configuration search
cargo run --release --features cuda -- pack <region-dir> out.voxc \
  --gpu-lib /path/to/libpaq_cuda.so

# Test 32 random models per chunk instead of the default 16
cargo run --release --features cuda -- pack <region-dir> out.voxc \
  --gpu-lib /path/to/libpaq_cuda.so \
  --vpaq-search 32

# CPU-only search measurement (no CUDA): one CSV row per used model
voxel-codec search <region-dir|file.mca> \
  --vpaq-search 32 --search-csv results/search.csv
```

Options:

| option | values | meaning |
|---|---|---|
| `--paq-scope` | `chunk` (default), `region` | reset the PAQ model per chunk or per region |
| `--gpu-lib` | path to `libpaq_cuda.so` | CUDA voxel-PAQ encode/decode and config search; needs `--features cuda` |
| `--gpus` | `1` (default), `2`, ... | devices used by `--gpu-lib` |
| `--vpaq-search` | `0` disables; default 16 | configurations tested per chunk |
| `--vpaq-search-units` | `0` (whole world) | optional chunk limit for the search |
| `--vpaq-search-sched` | `queue` (default), `static` | global atomic job queue or old fixed chunk ranges |
| `--vpaq-params` | `k=v,...` | set `table_bits`, `ctx_mask`, `table_shift`, `weight_shift`, `weight_init`, `flags` |
| `--threads` | available cores (default), `0` = serial | CPU workers for **pack** and **unpack** |
| `--csv` | path | append one CSV row per **pack**/**unpack**/**verify** run (also `VOXC_CSV`) |
| `--search-csv` | path | append one row per used PAQ model for each search (also `VOXC_SEARCH_CSV`) |
| `--search-all-csv` | path | optional full-candidate file: every tested candidate plus each winner (also `VOXC_SEARCH_ALL_CSV`) |

`pack` also accepts a single `.mca`; it just produces a one-region archive.
`stat <dir>` prints the uncompressed/on-disk baseline without packing.

CPU work is threaded by default. With `--paq-scope chunk`, independent chunks
are coded in parallel (one model and stream per chunk). With
`--paq-scope region`, independent regions run in parallel while each region's
chunks stay sequential inside its shared model. Work is claimed from a single
atomic index and every result is stored in its archive-order slot, so
`--threads 0` and `--threads N` write byte-identical archives. Reading and
decompressing `.mca` files, rebuilding `.mca` files on unpack, and the CPU part
of the GPU path use the same worker pool. `--threads` does not change the CUDA
launch or search scheduling.

`--csv <path>` (or `VOXC_CSV`) appends one instrumentation row per successful
**pack**, **unpack**, or **verify** run. A header is written when the file is
new, and existing rows are never truncated, so many runs can share one file.
Rows record the command, input/archive, scope, threads, GPU devices, search
scheduling, model flags and table parameters, sizes, timings, search work, and
the verify mismatch count. The normal terminal output is unchanged.

`--search-csv <path>` (or `VOXC_SEARCH_CSV`) appends **one row per PAQ model
the search actually used**. A model is used when it won at least one searched
chunk or appears in the final per-chunk winner distribution; candidates with
zero wins are omitted. Each row carries the `candidate_id` (empty for a fixed
baseline), `flags`, `table_bits`, `ctx_mask`, `table_shift`, `weight_shift`,
`weight_init`, `chunks_won`, `chunks_used`, the searched-chunk count, the
search config count `N`, `archive_bytes`, `encode_ms`, `search_ms`, `decode_ms`,
`mismatches`, and `cpu_only`. The header is written once and each run appends
its rows with a single write.

The optional `--search-all-csv <path>` (or `VOXC_SEARCH_ALL_CSV`) keeps the
complete diagnostic file: one `row_type=candidate` row per tested candidate
(including zero-win configs) with its summed coded bytes, plus one
`row_type=winner` row per distinct final winner. `search` runs the same
candidate set on the CPU and never writes an archive; `pack`/`verify` with
`--gpu-lib` write both files from the actual CUDA search.

### Per-candidate search statistics

`voxel-codec search <region-dir|file.mca> --vpaq-search N --search-csv path`
runs the same deterministic candidate set as the CUDA search on the CPU and
reports, for every candidate, its id, flags, table/context/learning parameters,
coded bytes over the searched chunks, chunks won, and whether it is CPU-only.
The CSV keeps only the models that were actually selected; add
`--search-all-csv path` to retain every tested candidate. The command never
writes an archive; the fixed default model and the archive version are
unchanged. `pack`/`verify` with `--gpu-lib` write the same rows from the actual
CUDA search. A 32-candidate measurement on `r.0.0.mca`, including the exact flag
values that never won, is in
[`results/SEARCH_RESULTS.md`](results/SEARCH_RESULTS.md).

## Measured on `New World`

Minecraft 26.3 (`DataVersion` 5023), 12 region files, 7,314 chunks,
241.50 MB of decompressed chunk NBT. The baselines and the Apple M4 row were
measured on an Apple M4. The Xeon and RTX 3070 rows are from the current build
on the benchmark box (12 available threads).

The rows below labelled `v25` are historical measurements from those builds.
The current build writes and accepts **v29 only**; legacy archives are rejected.

| | bytes | device | encode | decode | vs region files | vs zlib payload |
|---|---:|---|---:|---:|---:|---:|
| original `.mca` files | 52.59 MB | — | — | — | 1.00x | 0.62x |
| Minecraft zlib payloads | 32.49 MB | — | — | — | 1.62x | 1.00x |
| Linear V1, zstd 6 (default) | 28.03 MB | Apple M4 | 1.31 s | 1.62 s | 1.88x | 1.16x |
| Linear V1, zstd 19 | 22.48 MB | Apple M4 | 15.94 s | 1.79 s | 2.34x | 1.45x |
| **default (v25, 2^13 tables), Apple M4 CPU** | **10.83 MB** | **Apple M4 (10 threads)** | **41.3 s** | **34.9 s** | **4.86x** | **3.00x** |
| default (v25, 2^13 tables), Xeon CPU only | 10.83 MB | Xeon, 11 threads | 77.6 s | 68.5 s | 4.86x | 3.00x |
| **default (v25, 2^13 tables), RTX 3070** | **10.83 MB** | **RTX 3070 + 24 threads** | **32.9 s** | **34.0 s** | **4.86x** | **3.00x** |
| default (v25, 2^13 tables), RTX 3060 Ti | 10.83 MB | RTX 3060 Ti + 10 threads (9.6 quota) | 37.6 s | 38.3 s | 4.86x | 3.00x |
| **default (v25, 2^13 tables), RTX 3090** | **10.83 MB** | **RTX 3090 + 12.3 CPU quota** | **24.2 s** | **29.5 s** | **4.86x** | **3.00x** |
| default (v25, 2^13 tables), 2x RTX 3060 Ti | 10.83 MB | 2x RTX 3060 Ti + 16 threads | 22.3 s | 25.9 s | 4.86x | 3.00x |
| **default (v25, 2^13 tables), 2x RTX 3070** | **10.83 MB** | **2x RTX 3070 + 24 threads** | **20.1 s** | **24.6 s** | **4.86x** | **3.00x** |
| default (v25, 2^13 tables), RTX 5070 Ti | 10.83 MB | RTX 5070 Ti + 12 threads | 26.3 s | 32.2 s | 4.86x | 3.00x |
| **default (v25, 2^13 tables), 4x RTX 5070 Ti** | **10.83 MB** | **4x RTX 5070 Ti + 12 threads** | **23.8 s** | **27.3 s** | **4.86x** | **3.00x** |
| CNN, 256 models (`--cnn-try 256`, stride 4, v29 table) | 10.13 MB | RTX 3080 Ti + 14 threads | 153 s | 11 s | 5.19x | 3.21x |
| CNN, 1 model (`--cnn-try 1`, v29 table) | 10.67 MB | RTX 3080 Ti + 14 threads | 21 s | 11 s | 4.93x | 3.05x |
| CNN, 256 models (`--cnn-try 256`, stride 4, CUDA encode) | 10.13 MB | RTX 3090, 5.3 vCPU | 189 s | 12 s | 5.19x | 3.21x |
| CNN, 1 model (`--cnn-try 1`, CUDA encode) | 10.67 MB | RTX 3090, 5.3 vCPU | 28 s | 11 s | 4.93x | 3.05x |
| **CNN-PAQ hybrid (default 8 contexts, 256-pack model 0, Metal conv + dotprod decode)** | **10.01 MB** | **Apple M4, 8 threads** | **166 s** | **~100 s** | **5.25x** | **3.24x** |
| CNN-PAQ hybrid (16 contexts, 256-pack model 0, Metal conv + dotprod decode) | 9.99 MB | Apple M4, 8 threads | 158 s | 107 s | 5.26x | 3.25x |
| CNN-PAQ hybrid (16 contexts, 256-pack model 0, scalar) | 9.99 MB | CPU, 8 threads | 395 s | 338 s | 5.26x | 3.25x |

The default rows are historical v25 measurements and produce the same archive
(`e998565b…`). The current build writes and accepts v29 only; the CNN rows are
v29 archives. For voxel-PAQ, GPU encode overlaps skeleton/palette/biome/light
coding with the voxel kernel; the CNN path runs the CUDA range encoder on the
voxel stream and uses the CPU threads for the side streams. The Xeon row was measured with `--threads 11`
on the 12-thread box; the RTX 3070 row uses 24 threads. The RTX 3060 Ti row requested 10
threads under a 9.6-CPU quota; the CLI prints 9 because
`available_parallelism()` floors the quota, but the worker pools received the
requested 10. It is within noise of the 9-thread result. The RTX 3090 row used
`--threads 32`, but the instance quota is 12.288 CPUs
(`cpu.cfs_quota_us=1,228,800`, `period=100,000`), so the effective host
parallelism was ~12.3. On the 3090 this world is only 2.8 warps/SM, so it is not
a saturation test; the 70,225-chunk results are in the next section.

Multi-GPU rows split the chunks across the devices and produce the same
archive (`e998565b…`). Relative to one card on the same box, the 2x3060 Ti row
scales 1.65x encode / 1.43x decode, and the 2x3070 row scales 1.64x / 1.38x.
Decode scales less because each GPU gets half the warps while the host stages
stay fixed. On the 16 GB 5070 Ti one card already fits the 7,314-chunk world in
one wave, so four cards only improve 1.10x encode / 1.18x decode.

New hybrid archives default to `ctx_mask=0x00ff` (8 contexts); plain PAQ stays
at `0xffff` (16). The mask is stored in the archive, so both kinds of archive
decode unchanged. On `New World` the 8-context hybrid is 10,010,548 B versus
9,994,247 B (+0.16%) and decodes about 25% faster. The 8-context PAQ option is
still available with `--vpaq-params ctx_mask=255`: 11,225,903 B versus
10,827,036 B (+3.7%), but encode drops 63.5 s -> 48.7 s and decode
48.5 s -> 38.1 s (8 threads).

The CNN rows use the tracked external pack `assets/cnn_pack_256.bin` (5.1 MB, not embedded in the archive) and `--voxel-codec cnn --cnn-model-pack`. The CUDA encoder runs one warp per chunk: all lanes evaluate the causal CNN and lane 0 arithmetic-codes the known symbols. The same kernel writes the v29 adaptive duplicate-palette table. Model selection is also on the GPU (every 4th voxel), and the 14 CPU threads handle the xz/PPMd side streams. Exact scoring (`--cnn-score-stride 1`) is 10,108,021 B, only 0.2% smaller than stride 4, and takes much longer. The one-model row skips model selection entirely. The CUDA range encode itself is ~2 s; the 256-model encode time is dominated by the ~139 s scoring pass. The 3080 Ti rows use `--threads 14` (28 logical CPUs, 13.44-CPU quota); the 3090 rows use `--threads 5` (5.3-vCPU quota). The lower CPU quota slows the side streams, not the CUDA encoder. All four archives are byte-exact.

### Hybrid PAQ + CNN

`--voxel-codec hybrid` runs the PAQ model in `y,z,x` so its causal contexts
match the CNN's 13 taps, then mixes the PAQ and CNN `P(bit=0)` at each bit with
eight per-bit-position weight sets. The PAQ model and mixer are CPU code. On
macOS the CNN convolution is an exact int8 -> int32 GEMM on the Metal GPU,
batched over a whole 4,096-voxel section (128x32 tile, 16x16 threads); the
bias/ReLU and the 32 -> 71 output head stay in int64 on the CPU. Other targets,
and `VOXC_METAL=0`, use the scalar path. `VOXC_METAL=1` makes a missing Metal
device a hard error instead of a fallback. The GPU and scalar paths produce
identical logits and byte-identical archives.

On full `New World` with the 256 pack model 0 and the default 8 contexts it is
**10,010,548 B** in **166 s** encode with Metal (the 16-context scalar path was
395 s) and about **100 s** decode with the AArch64 dot-product kernel (338 s
scalar), byte-exact; that is 1.2% below the 256-model CNN and 7.5% below
PAQ. The previous 16-context hybrid was 9,994,247 B and
decoded in 107 s. On NW3
`r.0.0` with the embedded CNN it is 740,199 B in 27 s / 28 s; that embedded
model is NW3-overfit and loses to PAQ on the full world. On the dense
`r.0.-1` region (1,024 chunks) the default 8-context hybrid is 2,920,634 B,
37.1 s encode and about 23–27 s decode; the 16-context version was
2,905,438 B, 42.7 s encode / 29 s decode. Unpack/compare is byte-exact.

### New World (2)

`New World (2)` is 90 region files, 70,225 chunks, 4.79 GB of decompressed NBT
and 644 MB of `.mca` files. Baselines are Linear V1 conversions of the same
regions; default rows use `--vpaq-search 0`, GPU-only unless the device says
more than one GPU.

| | bytes | device | encode | decode | vs region files | vs zlib payload |
|---|---:|---|---:|---:|---:|---:|
| original `.mca` files | 644.01 MB | — | — | — | 1.00x | 0.75x |
| Minecraft zlib payloads | 483.03 MB | — | — | — | 1.33x | 1.00x |
| Linear V1, zstd 6 | 420.56 MB | Apple M4 | 8.4 s | 11.1 s | 1.53x | 1.15x |
| Linear V1, zstd 19 | 340.26 MB | Apple M4 | 138.5 s | 10.9 s | 1.89x | 1.42x |
| **default (v25, 2^13)** | **160.27 MB** | **RTX 3090, 12.3 CPU quota** | **343.4 s** | **355.5 s** | **4.02x** | **3.01x** |
| default (v25, 2^10) | 162.05 MB | RTX 3090, 12.3 CPU quota | 319.2 s | 349.8 s | 3.97x | 2.98x |
| default (v25, 2^10) | 162.05 MB | 2x RTX 3070, 1 GPU, 24 threads | 416.3 s | 433.4 s | 3.97x | 2.98x |
| **default (v25, 2^10)** | **162.05 MB** | **2x RTX 3070, 2 GPUs, 24 threads** | **216.9 s** | **256.2 s** | **3.97x** | **2.98x** |
| default (v25, 2^13) | 160.27 MB | 4x RTX 5070 Ti, 12 threads | 245.3 s | 177.6 s | 4.02x | 3.01x |
| default (v25, 2^10) | 162.05 MB | 4x RTX 5070 Ti, 12 threads | 248.1 s | 178.1 s | 3.97x | 2.98x |
| CNN, 256 models (`--cnn-try 256`, stride 4, CUDA encode) | **150.06 MB** | RTX 3090, 5.3 vCPU | 3068 s | 467 s | 4.29x | 3.22x |
| CNN, 1 model (`--cnn-try 1`, CUDA encode) | 184.09 MB | RTX 3090, 5.3 vCPU | 670 s | 429 s | 3.50x | 2.62x |

The CNN rows use the tracked 256-model pack, stride-4 scoring, and the CUDA
range encoder on a 24 GB 3090 with a 5.3-vCPU quota (`--threads 5`). Both are
byte-exact. The 256-model archive is **6.4% smaller** than the 160.27 MB PAQ
default; the 1-model archive is 14.9% larger.

The Linear rows were measured with `LinearTools/convert_region_files.py` on
the 10-core M4: encode is `mca2linear`, decode is `linear2mca`. The 2^13
archive SHA is `f5551409…b06e`; all 2^10 rows are `b7ea92c5…9f88`. The 2^13 world needs a 24 GB-class GPU: on an 8 GB 3070 its
6.9 GB index buffer leaves no room for the tables. At 2^10 the slot allocator
sizes tables from the memory left after that buffer, so the 8 GB cards fit.

The 2x3070 2^10 row scales 1.92x encode and 1.69x decode over one 3070. The
one-GPU 2^10 run is wave-limited (~2,400 slots, ~28 waves); two GPUs get
~12,000 slots each (~3 waves). The 2x3070 combination beats one 3090 at 2^10
because it has two independent memory systems, a smaller per-GPU working set,
and 24 host CPUs versus the 3090's 12.3-CPU quota; it is not a single-GPU
comparison.

On the 4x5070 Ti the 2^13 kernel is 88.8 s versus 256.7 s on the 3090, but
wall decode is 177.6 s versus 355.5 s: the 12-CPU host recompute is 30.1 s and
the remaining host stages dominate. 2^10 is no faster (178.1 s) and grows the
archive 1.11%; on 16 GB cards stay at 2^13.

The 2^13 archive is 2.12x smaller than Linear zstd 19 and 2.62x smaller than
Linear zstd 6; at 2^10 the factors are 2.10x and 2.60x.

### Previous model (v11, `flags=0`)

Kept for comparison; these are not the current default.

| | bytes | device | encode | decode | vs region files | vs zlib payload |
|---|---:|---|---:|---:|---:|---:|
| voxel-aware PAQ, fixed 16-context model | 13.97 MB | RTX 4070 Ti SUPER | 118.1 s | — | 3.76x | 2.33x |
| voxel-aware PAQ, queued GPU config search | 14.09 MB | 2× RTX 5070 | 191.6 s | 19.0 s | 3.73x | 2.30x |
| voxel-aware PAQ, 500 configs/chunk | 14.00 MB | 2× RTX 5070 | 1586.7 s | 16.2 s | 3.76x | 2.32x |
| voxel-aware PAQ, fixed 16-context model | 14.04 MB | Apple M4 (CPU) | 156.2 s | 99.7 s | 3.75x | 2.31x |
| voxel-aware PAQ, tiny 4-context model | 15.38 MB | Apple M4 (CPU) | 121.7 s | 61.4 s | 3.42x | 2.11x |
| voxel-aware PAQ, fixed 16-context model | 14.04 MB | RTX 5070 (1 GPU) | 137.4 s | 23.3 s | 3.75x | 2.31x |

The default is one xz stream over all chunk NBT. It is decoded by the same NBT
path as everything else; no voxel transform is needed.

The Linear rows are the classic xymb Linear V1 format, converted from the same
12 `.mca` files with `LinearTools/convert_region_files.py mca2linear` at zstd
levels 6 (the tool default) and 19. Level 6 gives 28.03 MB; level 19 gives
22.48 MB. The default codec is 2.08x smaller than Linear at level 19, and 2.59x
smaller than Linear's default level 6.

### CPU threading on M4

One region file (`r.0.0.mca`: 794 chunks, 25.96 MB decompressed NBT) with
`--paq-scope chunk`, xz skeleton, default 16-context model, on the same Apple
M4 (10 logical cores: 4 performance + 6 efficiency):

| run | encode | decode | archive |
|---|---:|---:|---:|
| `--threads 0` (serial) | 14.50 s | 9.63 s | 1,471,651 B |
| `--threads 10` | 7.07 s | 1.76 s | 1,471,651 B |

The two archives have the same SHA-256
(`3767b1b8e5eb861f2148e016922e63f964d305d3e0cbf91be1ab435e11fc346d`), and both
`verify` runs report **0 mismatches**. Encode is **2.05x** and decode is
**5.47x** faster. The single xz skeleton pass is still serial, so it bounds
pack scaling; unpack also compresses the rebuilt `.mca` on the worker pool.
Region scope parallelises regions rather than chunks, so a single region-scope
archive has no chunk-level parallelism by definition.

### Skeleton composition, heightmap residual and light recomputation

The packer records the NBT skeleton's xz-coded bytes by top-level field
category. Each category is compressed on its own with the same coder as the
skeleton stream (`xz -9e` by default), so the sum is a composition estimate;
the archive itself uses one skeleton stream.

Before light recomputation, on the full world (`New World`, 7,314 chunks,
fixed default model, CPU, xz skeleton), the composition was:

| category | xz-coded |
|---|---:|
| palette / `block_states` | 709.0 KB |
| biomes | 111.7 KB |
| heightmaps | 42.4 KB |
| block light | 831.8 KB |
| sky light | 668.4 KB |
| block entities | 43.5 KB |
| entities | 580 B |
| other | 631.9 KB |
| **skeleton total** | **127.82 MB** | **3.41 MB** |

#### Heightmap residual (archive v16)

Pack recomputes all six standard 9-bit heightmap arrays from the decoded block
states. It first learns the block-state -> heightmap-type mask table from the
stored arrays, exactly as before, then always removes every standard 9-bit
field. Differences from the recomputed `y - min_y + 1` values become a per-type
residual: zero costs nothing, otherwise the encoder picks the smallest of a
sparse exception list, an equal-delta RLE, or a dense delta list. All records
share one PAQ stream, so repeated column positions and deltas are predicted
across chunks. Insertion positions are stored only when a `Heightmaps` compound
is not in vanilla key order; nonstandard keys stay untouched, and original NBT
bytes and key order are restored exactly.

Measured with `--vpaq-search 0` and otherwise default options, byte-exact:

| input | v15 exact-only | v16 residual | saving | residual exceptions |
|---|---:|---:|---:|---:|
| `New World` | 12,398,565 B | 12,350,530 B | 48,035 B (0.39%) | 31,148 columns, 31.1 KB raw -> 8.9 KB PAQ |
| `r.0.0.mca` | 1,297,346 B | 1,293,512 B | 3,834 B (0.30%) | 918 columns, 2.9 KB raw -> 806 B PAQ |

The full-world row was measured before the light change was added; it uses the
same fixed `flags=60` model and reports **0 mismatches**. The exact-only v15
format already dropped every field that matched, so the residual mainly removes
the few stale or non-vanilla columns that previously forced a whole field to be
stored.

#### Block and sky light residual (archive v17)

Light is recomputed on the CPU after block decode, for both CPU and GPU decode
paths. Block light is seeded from block-state emission (torch 14, glowstone/lava
15, redstone components and the other usual emitters) and propagated through
non-opaque blocks with the block's opacity as attenuation. Sky light starts at
15 in columns with direct sky exposure and propagates through the same
opacity grid. The opacity and emission tables are deliberately conservative;
any stale, custom or cross-chunk-border difference is carried as a residual.

Every standard 2048-byte `BlockLight`/`SkyLight` array is removed from its
section compound. The light residual uses the same sparse/RLE/dense choice as
heightmaps, one PAQ stream for the whole archive, and per-section original key
positions so every section's NBT key order is reconstructed exactly. A
nonstandard-length light array or any other custom key stays in the skeleton.

Small-region measurement (`r.0.0.mca`, 794 chunks, 25.96 MB NBT,
`--vpaq-search 0`, CPU, 10 threads, byte-exact):

| metric | v16 (heightmaps only) | v17 (+ block/sky light) |
|---|---:|---:|
| archive | 1,293,512 B | **1,233,550 B** |
| encode | 11.5 s | 9.8 s |
| decode | 4.21 s | 4.46 s |
| skeleton coded | 411.8 KB | 209.5 KB |
| light residual | — | 505.4 KB raw -> 142.3 KB PAQ |

v17 removes 6.72 MB of raw light arrays. 382,544 of roughly 13.4 million
recomputed nibbles differ (2.87%): 99,070 block-light and 283,474 sky-light
nibbles. The coded residual is 142.3 KB against 178.9 KB for the original two
light categories, so light recomputation saves about 37 KB directly and the
whole archive shrinks by 59,962 B (4.64%) versus v16. Decode pays about 0.25 s
for the propagation passes; encode is faster because xz sees much less
skeleton. The full/large-world light benchmark is deferred until every CPU
model is ported to CUDA; no full-world v17 run is claimed here.

#### Dedicated light-residual model (archive v18)

v17 fed the sparse/RLE light records to the generic byte PAQ model, which never
saw the light field it was predicting. v18 codes the residual nibbles directly
in `src/lres.rs`. Each array becomes runs of equal nonzero residuals separated
by zero gaps: sparse arrays use run length 1, equal-delta runs become one event,
and zero runs cost only their gap. Gaps, run lengths and deltas are coded by a
context mixer. Block and sky light use separate models and separate streams;
they do not share a context set. The per-array metadata (removed fields and
their section/field positions) stays in a small generic-PAQ stream.

The contexts include the recomputed light value at the event, the left, below
and back recomputed values, the section y and x/z position, and the zero-run
length. Sky light additionally uses the direct-sky surface: the event's height
above/below the column's top-exposure value and that heightmap value itself,
plus its own recomputed sky neighbours. Block light additionally uses the
emitter strength at the event and the strongest emitter in the surrounding
3x3x3 cells. Decode reconstructs the same v17 sparse record and applies it with
the existing residual code, so the restored NBT is unchanged.

Measurements on `r.0.0.mca` (794 chunks, `--vpaq-search 0`, CPU, 10 threads),
with v17 and v18 packed and unpacked in the same session, byte-exact
(0 mismatches):

| metric | v17 | v18 |
|---|---:|---:|
| archive | 1,233,550 B | **1,184,069 B** |
| decode | ~5.6 s | ~5.3 s |
| light residual coded | 142.3 KB | **92.8 KB** |
| block light | 77.4 KB | 43,352 B |
| sky light | 64.0 KB | 48,023 B |
| light manifest | (in residual) | 1,458 B |

The dedicated residual is 49,497 B smaller than the generic-PAQ residual and
the archive is 49,481 B smaller (4.01%). Decode is slightly faster (about
5--6% over three warm runs) because the 505 KB generic-PAQ residual stream is
gone. The full/large-world v18 benchmark is not claimed here.

The light-residual model stays on the CPU. Block and sky light are one serial
range-coded stream each; CUDA handles only the voxel streams, so `--gpu-lib`
does not change the light bytes.

#### Dedicated PPMd palette stream (archive v19)

Every section's `block_states` compound is serialized byte-exactly, removed from
the xz skeleton, and concatenated into one palette stream. The placeholder in
the skeleton keeps the field's exact position, so section key order and NBT byte
order are unchanged; the chunk table records how many palette tags belong to
each chunk. Decode restores those tags before the voxel stream is read, then
rewrites the section data arrays as before.

The palette stream uses `ppmd-rust` 1.5.2 (`PPMd7`, no unsafe), order 32, with
the same reduced-memory rule as 7-Zip's `CEncProps::Normalize`: the ultra
level's 256 MiB default is cut to the smallest power of two covering 16x the
input. For the 3,237,643-byte palette stream on `r.0.0.mca` this selects 64 MiB
(`mem26`), exactly what `7zz -m0=PPMd:o32` chooses for that file. The Rust encoder
produced the same 44,099-byte PPMd stream byte-for-byte (the 7z container adds a
138-byte next header). If PPMd errors or does not beat xz, pack falls back to an
xz palette stream and the decoder accepts either coder.

Measurements on `r.0.0.mca` (794 chunks, CPU, 10 threads, byte-exact decode):

| metric | v18 | v19 |
|---|---:|---:|
| archive | 1,184,069 B | **1,138,157 B** |
| palette stream coded | 81,936 B (xz) | **44,099 B (PPMd7)** |
| non-palette skeleton coded | 209.5 KB (whole skeleton) | **117.9 KB** |
| palette table overhead | - | 1,588 B (794 x u16) |

The palette stream is 37,837 B smaller than its xz-coded v18 form, and the whole
archive is **45,912 B smaller (3.88%)**. `verify` reported **0 mismatches**.
The full/large-world v19 benchmark is not claimed here.

#### Block-aware PPMd palette transform (archive v20)

v19 fed the raw named `block_states` bytes to PPMd7. v20 first rewrites them
into a token stream (`src/palette.rs`): every block-state string is split into
namespace, block id, property keys and property values plus the
`ns:id[k=v,...]` shape; global dictionaries for namespaces, block ids, property
keys and property values replace the repeated strings with varint ids, and the
palette list element type, compound field order and `__data_vpaq` sentinel
become small shape tokens.

Exactness is enforced twice. A string is tokenized only when re-joining its
parts reproduces it exactly, so modded names, duplicate entries, arbitrary
property order and nonstandard strings fall through to literal tokens instead of
being normalised. Encode also re-parses the whole stream and verifies that
re-serialising every tag reproduces the input byte for byte, otherwise the
transform is skipped. Decode rebuilds the exact tag trees through
`nbt::write_named`, so the palette stream and palette order are unchanged.

The token stream goes to the same `ppmd-rust` PPMd7 coder with the same order 32
and reduced memory. New packs use the block transform, with xz as the fallback
when the transform cannot reproduce the input exactly. Generic raw PPMd7 and xz
are decode-only for older archives; generic PPMd7 never beat the block stream.

Measurements (CPU, order 32, byte-exact decode) on five region files:

| input | raw | generic PPMd7 | block PPMd7 | margin |
|---|---:|---:|---:|---:|
| `r.0.0.mca` | 3,237,643 B | 44,099 B | **43,977 B** | 122 B (0.28%) |
| `r.-1.0.mca` | 758,463 B | 8,931 B | **8,770 B** | 161 B (1.80%) |
| `r.-1.-1.mca` | 1,878,610 B | 25,633 B | **25,457 B** | 176 B (0.69%) |
| `r.1.0.mca` | 5,727,283 B | 79,012 B | **78,185 B** | 827 B (1.05%) |
| `r.0.-1.mca` | 6,957,700 B | 103,613 B | **101,433 B** | 2,180 B (2.10%) |

The transform wins on every region file tried. On `r.0.0.mca` the archive is
1,138,043 B versus 1,138,157 B for v19: 114 B smaller (122 B off the palette,
minus 8 B for the stored token length). `verify` reported **0 mismatches**. Encoding
and decoding are also faster because PPMd sees a smaller stream: on `r.0.0` the
palette coder took 42.6/39.6 ms (generic) versus 29.3/29.4 ms (token).

#### Dedicated heightmap residual and compact light manifest (archive v21)

v20 still fed two residual side streams to the generic byte PAQ: the heightmap
records and the light manifest. v21 replaces both.

* **Heightmaps (`src/hres.rs`).** The residual columns are coded directly with
  a context-mixing model whose contexts are the heightmap type, the x/z column,
  the left/back recomputed heights, the left/back already-decoded stored heights,
  the zero/nonzero gap and run length, the previous delta and the sparse /
  equal-delta-RLE / dense record type (the old size heuristic still picks it, so
  the coded stream keeps that classification). Chunks with an all-zero residual
  in canonical key order collapse into one consecutive-zero run per archive, so
  a fully recomputable region costs a handful of bits instead of one record per
  chunk. Noncanonical chunks keep their explicit insertion positions. Decode
  recomputes the heights from the restored blocks, decodes stored arrays once in
  archive order, then rebuilds the `Heightmaps` compound byte-exactly.
* **Light manifest.** The BlockLight/SkyLight mask and each removed array's
  section/field position now use a compact deterministic varint layout. Sky
  sections are usually contiguous; block light is usually a subset of the sky
  sections at one field position, so it becomes a 32-bit section bitmap plus
  position exceptions, with explicit pairs for anything else. Pack tries raw,
  zlib -9 and xz -9e and stores the winner and both lengths; all three are exact.
  The dedicated block/sky nibble PAQ streams are unchanged.

Measurement on `worlds/New World (2)/dimensions/minecraft/overworld/region/r.0.0.mca`
(1,024 chunks, CPU, `--threads 0`, default voxel model; no large-world run).
This region has zero heightmap exceptions, so the heightmap gain is small; the
sparse/heavy tests below cover the non-zero residual path.

| metric | v20 | v21 |
|---|---:|---:|
| archive | 2,482,202 B | **2,481,234 B** (-968 B) |
| heightmap residual | 3,072 B raw -> 10 B PAQ | **6 B** dedicated model |
| light manifest | 37,385 B raw -> 3,353 B PAQ | **11,065 B raw -> 2,396 B xz** |
| block light residual | 96,754 B | 96,754 B (unchanged) |
| sky light residual | 88,241 B | 88,241 B (unchanged) |
| encode / decode | 49.8 s / — | 48.8 s / 39.4 s |

A threaded pack produced the same archive bytes; threaded `verify` took
19.7 s encode and 10.1 s decode, also with 0 mismatches.

`unpack` + `compare` reported **0 mismatches**. Both CPU and GPU paths decode
the same archive: the CPU-coded light stream is unchanged, while the heightmap
residual and the light manifest are always reconstructed on the CPU host before
chunks are finished. Tests cover zero, sparse, heavy (all six types) and
noncanonical heightmap residual, plus a sparse/non-contiguous light manifest
round-trip. Full numbers and commands are in
[`results/RESIDUAL_MODELS.md`](results/RESIDUAL_MODELS.md).

#### Dedicated biome-aware PPMd stream (archive v22)

v21 left every section's `biomes` compound in the xz skeleton. v22 moves each
exact named `biomes` tag to a dedicated stream, leaving the same empty-compound
placeholder at the original field position, and codes that stream with
`ppmd-rust` PPMd7 order 32 and 7-Zip's reduced memory. The transform
(`src/biomes.rs`) first rewrites the stream into tokens:

* every biome name in a `palette` list becomes an id in a global name
  dictionary, and each complete palette becomes an id in a palette dictionary;
* a packed `data` long array is unpacked to one id per 4x4x4 cell when the
  original packing re-packs to the exact same longs and every id is inside the
  palette;
* the id array is run-length coded with left (x) and up (z) neighbour
  prediction inside the section and a prediction from the previous array at the
  same cell (the section below); a hit stores a one-byte prediction code plus
  the run length, a miss adds the literal id;
* complete arrays already seen become ids in a pattern dictionary. This is the
  common case because the 24 sections of a chunk usually share one 4x4x4 biome
  pattern.

A `biomes` compound is tokenized only when every field can be rebuilt
byte-exactly. Modded biome names, duplicate palette entries, a `data` field
before `palette`, extra fields and noncanonical packing stay as literal fields
or literal tags, and encode re-parses the whole stream and verifies that
re-serialising every tag reproduces the input byte for byte. Decode rebuilds the
exact tag tree in field order, so palettes, data and NBT key order are
unchanged. The archive stores no per-chunk biome count: every non-raw skeleton
still has one placeholder per moved tag, so decode counts them during its
existing skeleton scan.

New packs use the biome-aware token stream, with xz as the fallback when the
transform cannot reproduce the input exactly. Generic PPMd7 and xz remain
decode-only for older archives; generic PPMd7 and the field-aware PAQ coder
never beat the token stream. The standalone stream result on the three-region
set is **2,288,990 B raw -> 14,668 B** (token 279,610 B) versus **16,776 B**
for xz -9e and **17,491 B** for generic PPMd7 (both measured), a
**2,108 B (12.57%)** margin over xz. On `r.0.0.mca` alone it is
974,541 B -> 9,258 B versus xz 10,508 B and generic PPMd7 10,043 B.

End-to-end archives (CPU, `--vpaq-search 0 --threads 10`, v22 against a v21
build of the same commit):

| input | v21 archive | v22 archive | margin |
|---|---:|---:|---:|
| `r.0.0.mca` | 1,137,740 B | **1,134,011 B** | **3,729 B (0.33%)** |
| `r.0.0` + `r.-1.0` + `r.-1.-1` | 2,082,200 B | **2,073,445 B** | **8,755 B (0.42%)** |

The whole skeleton shrinks because the biome bytes leave the xz stream
(117.9 KB to 104.9 KB on `r.0.0`) and the dedicated stream adds 9.3 KB, so the
archive win is larger than the standalone biome margin. Both archives were
unpacked and compared against the source with **0 mismatches**; repeated packs
are byte-identical. A delta-from-previous-array token was also measured and
lost to the run/prediction stream (r.0.0 10,312 B vs 9,258 B), so it is not
used.

Full numbers are in [`results/BIOME_TRANSFORM.md`](results/BIOME_TRANSFORM.md).

#### NBT-tokenised xz skeleton (archive v23)

v22 fed the remaining skeleton to raw `xz -9e`. The skeleton is still full of
NBT framing: every compound field repeats `(key, type)`, every string repeats
its value, and list/array/compound counts use 4-byte big-endian lengths. v23
first rewrites that stream with `src/ntok.rs`:

* compound `(key, type)` headers become ids in a field dictionary; every string
  (names and payloads) becomes an id in a global string dictionary. Both
  dictionaries grow in first-use order, so no table is stored: an id equal to
  the current size means "new definition follows";
* list element types stay explicit; counts and string/byte-array lengths become
  varints;
* bare top-level `TAG_End` items (the `other` category's chunk terminators)
  round-trip as a one-byte opcode.

`encode` parses every top-level item and re-serialises it, rejecting the
stream unless the bytes match exactly; decode rebuilds through
`nbt::write_named`, so key order and payloads are unchanged. Pack tries raw
`xz -9e` and `ntok` + `xz -9e` and keeps the smaller. The skeleton coder byte is
`2` for raw xz and `3` for xz + ntok, so raw xz stays a decode fallback and no
extra length field is needed (xz decompresses to EOF, then code 3 runs
`ntok::decode`).

Measured on the three-region set and `r.0.0` (see
[`results/NBT_XZ.md`](results/NBT_XZ.md)), the whole skeleton is:

| input | raw | raw xz | ntok + xz | margin |
|---|---:|---:|---:|---:|
| `r.0.0` | 3,962,654 B | 104,880 B | **91,620 B** | **13,260 B (12.6%)** |
| three regions | 6,986,826 B | 180,384 B | **159,220 B** | **21,164 B (11.7%)** |

End-to-end archives (CPU, `--vpaq-search 0 --threads 10`, v23 against v22):

| input | v22 archive | v23 archive | margin |
|---|---:|---:|---:|
| `r.0.0.mca` | 1,134,011 B | **1,120,751 B** | **13,260 B (1.17%)** |
| `r.0.0` + `r.-1.0` + `r.-1.-1` | 2,073,445 B | **2,052,281 B** | **21,164 B (1.02%)** |

Both archives were unpacked and compared with the source with **0 mismatches**;
a repeated pack was byte-identical. The same measurements explain the negative
results: tokenising biomes and coding it with xz **loses** 500 B to raw xz
(PPMd over the tokens wins instead), NBT tokens coded with PPMd lose badly, and
zigzag-varint integers and chunk reordering lose to the fixed-width,
current-order streams. Those variants are documented and not integrated.

#### Compressed archive header metadata (archive v24)

v23 still stored the archive header tables verbatim: the voxel-PAQ parameters,
the region table including all 1,024 timestamps per region, the chunk table, the
voxel stream length table, and a standalone zlib heightmap mask table. On the
whole New World those tables add up to 211,802 B, about 1.9% of the archive,
even though very little of that is entropy -- most timestamps are zero, chunk
fields repeat, and stream lengths are small integers.

v24 writes the tables, in archive order, into one metadata blob at the front of
the archive: voxel-PAQ parameters, region table, chunk table, stream lengths,
then the raw heightmap mask table. The blob is coded with whichever of raw,
`zlib -9` and `xz -9e` is smallest; the coder byte and the raw/coded lengths are
stored, so decode is deterministic and independent of the zlib/liblzma build.
Stream lengths move into the blob (they used to sit next to the streams); every
other stream keeps its v23 position.

Per-table sizes, measured on the packed archives:

| input | block | raw | zlib -9 | xz -9e |
|---|---|---:|---:|---:|
| `r.0.0` | voxel-PAQ params | 13 | 21 | 72 |
| | region table (1 x timestamps) | 4,116 | 358 | 364 |
| | chunk table (794) | 11,120 | 4,131 | 2,984 |
| | stream lengths (794) | 6,356 | 1,064 | 880 |
| | heightmap mask table | 6,461 | 1,127 | 1,132 |
| | **combined blob** | **28,066** | **7,046** | **5,156** |
| New World | voxel-PAQ params | 13 | 21 | 72 |
| | region table (12 x timestamps) | 49,348 | 2,734 | 2,120 |
| | chunk table (7,314) | 102,400 | 36,205 | 23,316 |
| | stream lengths (7,314) | 58,516 | 9,531 | 6,832 |
| | heightmap mask table | 8,832 | 1,519 | 1,480 |
| | **combined blob** | **219,109** | **51,511** | **33,176** |

The combined blob beats coding each table separately on both inputs (sum of the
per-table minima: 5,362 B for `r.0.0`, 33,761 B for the world). The light
manifest already stored a coder byte and picked the smallest of raw/zlib/xz in
v21; on these archives xz wins for it too (raw 6,012 -> zlib 1,525 / xz **1,468**
B on `r.0.0`; raw 59,014 -> zlib 13,456 / xz **11,928** B on the world), so its
format is unchanged. The heightmap mask table alone would pick zlib on `r.0.0`
(1,127 vs 1,132 B) and xz on the world (1,480 vs 1,519 B); joining it to the
metadata blob is 40 B smaller than a separate table on `r.0.0` and 19 B larger
on the world, while saving the extra coder byte and length field.

End-to-end archives (CPU, `--vpaq-search 0 --threads 10`, v24 against v23):

| input | v23 archive | v24 archive | margin |
|---|---:|---:|---:|
| `r.0.0.mca` | 1,120,751 B | **1,103,188 B** | **17,563 B (1.57%)** |
| New World (12 regions) | 11,011,083 B | **10,832,474 B** | **178,609 B (1.62%)** |

Both archives were unpacked and compared with the source with **0 mismatches**;
metadata is 28,066 -> 5,173 B on `r.0.0` and 219,109 -> 33,193 B on the world
(the stored section includes the 1-byte coder and two 8-byte lengths). A repeat
pack with 3 threads instead of 10 produced the same archive bytes.

Only v29 archives are accepted: any other version byte is rejected with
`unsupported archive version`, so an archive written by an older build must be
re-packed from its source region files. Corrupt metadata coders,
damaged coded payloads and truncations at every header/stream boundary return
an error instead of panicking. Tests cover empty, single-region and
multi-region metadata tables, all-zero and sparse timestamp tables, and exact
region-file round-trips.

#### One CPU thread vs one CUDA thread (voxel-PAQ)

The measurement encoded the same chunks with one pinned CPU thread and one CUDA
thread (`vpaq_bench_kernel<<<1,1>>>`) using the v18 default voxel model
(`table_bits=17` at the time, `flags=60`) and the identical per-section arrays from
`codec::collect_vpaq_chunk`. Twelve chunks spread over `r.0.0.mca` (585,728
voxels) were timed for 1 warmup + 5 iterations after excluding allocation and
copies. On an RTX 3070 one CUDA thread is **11.57x slower per voxel** than one
Xeon E5-2650 v4 core: 30,492 vs 2,635 ns/voxel and 3,811.5 vs 329.4 ns/bit
(steady; setup is <0.1% of the time). Three runs gave 11.57--11.78x, and the CPU
and GPU streams were byte-identical for all 12 chunks. The one thread occupies
1 of 46 SMs and 1 of 5,888 lanes at 1,905--1,965 MHz; the GPU's strength is many
independent chunks, not single-thread latency. See
[`results/THREAD_BENCH.md`](results/THREAD_BENCH.md).

### Voxel-aware PAQ (default)

The generic byte PAQ was the wrong model for this data. `src/vpaq.rs` codes the
section's local palette indices directly and gives the mixer real 3-D contexts:

* order-0 (palette size + bit prefix),
* left voxel, below voxel, back voxel,
* left + below + back combined,
* current run length in the row,
* left + below, below + back, left + run,
* section height `y`, and `y` combined with the palette size,
* two voxels back in x, y and z,
* the below-left diagonal,
* left + back.

That is sixteen contexts; the default model also adds the occupancy and
indirect model families described below, plus a bias input. A binary range coder
codes each index as 8 bits, even when the local palette is smaller. Variable bit-width was
tried and regressed by about 0.5 MB: with many different block ids and palette
sizes, the meaning of each bit position keeps changing, so the bit-position
models lose their shared statistics. The high zero bits of a small index are
almost free, while changing the code width is not. At the first y layer of a section the
below neighbour comes from the previous section's top y=15 layer when that
section is directly below it in the chunk, and is zero otherwise. The default is
one model per Minecraft chunk. Sections with palettes above 256 entries stay
raw, and their local indices are kept in `u8` buffers.

Four model switches are on in the default archive (`flags=60`) and are the only
ones accepted for new encodes:

* `flags=4`: a 4-bit observation count per table entry. The update shift depends
  on the count, so a fresh slot moves fast (base shift minus 2, thresholds at 6
  and 10 observations) and a confident slot moves slowly (base plus 1, then
  plus 2). This makes `table_shift=1` better than the old `table_shift=3`.
* `flags=8`: a 12-bit hash tag per table entry. Two contexts that hash to the
  same index but carry different tags reset the slot instead of silently
  sharing its probability. The slot is `u32`: probability, 4-bit count, tag.
* `flags=16`: an indirect bit-history model. A context (palette size, left,
  below, back, run, y) maps through the same hash/tag table to an 8-bit state
  (5-bit probability level, 3-bit count); the state indexes a shared per-bit
  probability map. Its prediction is an extra mixer input.
* `flags=32`: a 2x2x2 occupancy input. The eight cells of the block
  `{x-1,x} x {y-1,y} x {z-1,z}` are hashed by air (local index 0) or solid,
  ignoring exact block ids. Out-of-section cells are 0, except `y == 0`, where
  the carried cross-section below layer is used when available.

The older APM (`1`), class-mixer (`2`), match (`64`), two-stage SSE (`128`),
gradient (`256`), block-class (`512`) and section-histogram (`1024`) bits are
**decode-only**. All of them measured worse, and the search over 32 candidates
on `r.0.0.mca` found no winner outside `flags=60`. The model implementation
stays so archives written with any of those bits still decode; `pack` and
`--vpaq-params` reject them for new archives.

The default is `flags=60` and `table_shift=1`. When the count switch (`flags=4`)
is cleared, raise `table_shift` back to 3: the faster base rate only pays
together with the count schedule. Fixed-model measurements on `New World`,
RTX 4070 Ti SUPER, 13.97 MB (v11) baseline:

| model | archive | GPU encode |
|---|---:|---:|
| v11 `flags=0`, `table_shift=3` | 13,970,929 B | 118.1 s |
| counts + tags (`flags=12`, `table_shift=1`) | 13,562,080 B | 113.1 s |
| + indirect (`flags=28`) | 13,560,488 B | 118.1 s |
| + occupancy (`flags=44`) | 13,553,850 B | 115.3 s |
| + both (default, `flags=60`) | 13,552,615 B | 120.9 s |

The default fixed model is **13,552,615 B** (2.99% smaller than v11), and the
CUDA and CPU encoders produce byte-identical archives
(`6e96df5a…9d2b36`). GPU decode of the fixed archive takes 32.7 s and the Rust
decoder 67.9 s; both compare with **0 mismatches** over all 7,314 chunks. The
same model is ported to CUDA (`src/gpu.rs` + `gpu/paq_cuda.cu`) for both
encode and decode.

The CUDA configuration search is per unit: every searched chunk is tested with
N configurations, and the winning configuration is stored for that chunk. One
warp owns one chunk and lane `l` tests configuration `l`, so a warp covers up to
32 configs with the chunk's section bytes shared across its lanes. Each lane
keeps its own model tables, weights, indirect map, match table and APM/SSE
tables; a full 32-lane warp needs about 123 MiB of search state (3.84 MiB per
(config, chunk) slot). `N > 32` loops over configuration groups in the same
warp, while `N < 32` leaves the unused lanes masked. The search spans the whole
world: every chunk is tested with 16 configs by default. Each generated config
independently chooses a random number of context models from 1 to 16, so the
search covers small and large models in the same pass. The model family runs
out of useful diversity well before 17k configs; 16 already produces only a
handful of distinct winners. Search models use up to 2^15 tables; the fixed
baseline keeps the same model and wins per chunk whenever the tuned stream is not
smaller. The per-chunk parameter table costs a few tens of KB, so the archive
can still be slightly larger than the fixed-model archive even when every tuned
stream is no worse. Search candidates always share `flags=DEFAULT_FLAGS`; a
caller that supplies a config with different flags is handled by the original
per-(config, chunk) thread kernel instead of the warp kernel.

### Global atomic search queue

The default scheduler is one **global (chunk, config-group) warp queue** shared
by all usable GPUs. It replaces the old static split in which each GPU was
assigned a fixed contiguous range of chunks and ran every configuration on that
range.

* A single host `AtomicU64` is the job counter. Each device's producer thread
  claims a contiguous range with `fetch_add` and launches one batch kernel; no
  mutex is used and no chunk or config is pre-assigned to a GPU.
* Inside a batch, every resident warp claims its next job with a device-local
  `atomicAdd` (lane 0 claims, then broadcasts) and exits on its own when the
  batch is drained. There is no `__syncthreads()` in the job loop: a warp
  running a 16-context config cannot stall a warp running a 1-context config.
* Logical job indices are multiplied by a stride coprime with the job count
  before they are used, so a batch is spread over the whole world instead of
  being a contiguous run of chunks with similar cost.
* The warp width is read from the device (`cudaDevAttrWarpSize`) and used for
  every block, lane and slot size; no width is hardcoded. When the device
  reports the validated packing width and all candidates share the encode
  flags, a warp packs `configs_per_warp = min(n_cfgs, warp_size)` configs and
  `chunks_per_warp = warp_size / configs_per_warp` chunks. If `n_cfgs` does
  not divide the warp width, the trailing lanes are idle padding and their
  results are ignored. Any other warp width, a failed device query or mixed
  flags falls back to the flat (config, chunk) scheduler.
  `VOXC_VPAQ_SEARCH_PACK=flat` forces that fallback for an A/B parity run.
* Each device's worker grid is sized from its own queried SM count, max
  threads per block, max threads per SM, actual kernel occupancy, max warps/SM
  and memory, not from an even split over devices. A larger or faster GPU has
  more resident warps and claims proportionally more work.
* The queue reports per-GPU jobs, worker busy seconds, wall time, worker idle
  (tail), the cross-GPU last-wave idle, and the measured cost of the host
  `fetch_add` and device `atomicAdd` claims. It also prints each device's
  queried warp size, SM count, max warps/SM, and the packing that was used.
  `nvidia-smi` is sampled during the search window to report both GPUs'
  utilisation.
* Results are still stored per (config, chunk), so every chunk keeps its own
  winning configuration.

`--vpaq-search-sched queue` is the default; `--vpaq-search-sched static` keeps
the old range split for A/B comparison on the same region.
`scripts/ab_search.sh` packs, unpacks and compares both modes on the same
region (override `ROOT`, `OUT`, `GPUS`, `SEARCH`). Compare the two archives
with `sha256sum`: both schedulers must choose the same per-chunk winners.
`scripts/ab_packing.sh` does the same for `VOXC_VPAQ_SEARCH_PACK=packed` versus
`flat`; the archives must match byte-for-byte and the logs show the search
times.

`--vpaq-search-units` selects how many chunks are searched; `--vpaq-search`
selects how many configurations each of those chunks sees. Reducing either
reduces total (config, chunk) jobs.

### Search scheduler A/B on 2 x RTX 5070

Same region (12 region files, 7,314 chunks, 117,024 config-chunk jobs, 16
configs per chunk), same seed. Full details and raw logs are in
[`results/AB_RESULTS.md`](results/AB_RESULTS.md).

| scheduler | search | tests/min | archive | mismatches | GPU 0 / GPU 1 util |
|---|---:|---:|---:|---:|---:|
| **queue** (default) | **55.1 s** | **127,492** | **14.09 MB** | **0** | 97% / 84% |
| static chunk ranges | 63.6 s | 110,396 | 14.09 MB | 0 | 99% / 98% |

The queue is 13.4% faster in search and its archive is byte-identical to the
static one (`sha256 68a4f208...`), so the scheduler changes only distribution,
not winners. Queue job split was 62,240 / 54,784 (53.2% / 46.8%) with a 7.0 s
cross-GPU tail. Global host `fetch_add` cost 0.022 ms over 11 claims; device
per-job `atomicAdd` averaged 0.399 us and 0.0735% of aggregate GPU wall time.

### One warp per chunk on RTX 3070

Same single region file (`r.0.0.mca`, 794 chunks), one RTX 3070, default queue
scheduler and seed. Times are the search phase only; the archive is compared
with the previous (config, chunk)-per-thread kernel.

| configs | previous | one warp/chunk | speedup | tests/min (old -> new) | archive |
|---:|---:|---:|---:|---:|---|
| 8 | 38.9 s | 30.9 s | 1.26x | 9,804 -> 12,320 | identical |
| 16 | 70.7 s | 60.7 s | 1.16x | 10,788 -> 12,565 | identical |

For both settings the CPU `search` command and the GPU `pack --search-all-csv`
report identical coded bytes and wins for every candidate, and the two kernels
produce the same archive SHA-256. When `N > 32` the final configuration group
has fewer than 32 active lanes (for example 8 of 32 at `N = 40`), so config
counts that are not a multiple of 32 are expected to be slower than the flat
kernel despite identical output; counts up to 32 are the target case.

### Per-candidate search statistics

`voxel-codec search <region-dir|file.mca> --vpaq-search N --search-csv path`
runs the same deterministic candidate set as the CUDA search on the CPU and
reports, for every candidate, its id, flags, table/context/learning parameters,
coded bytes over the searched chunks, chunks won, and whether it is CPU-only.
It also writes one row per distinct final per-chunk winner. The command never
writes an archive; the fixed default model and the archive version are
unchanged. `pack`/`verify` with `--gpu-lib` write the same candidate and winner
rows from the actual CUDA search. The 32-candidate measurement on
`r.0.0.mca`, including the exact flag values that never won, is in
[`results/SEARCH_RESULTS.md`](results/SEARCH_RESULTS.md).

## Archive format

```
VOXC, version 25
u8  paq scope       0 = chunk, 1 = region
u8  skeleton coder  2 = xz, 3 = xz over the NBT token stream
                    (`src/ntok.rs`); 0 (zlib) is decode-only and never
                    written
metadata            coder u8 (0 = raw, 1 = zlib -9, 2 = xz -9e),
                    raw length, coded length, bytes. In order:
                      vpaq params: count, then per model table_bits,
                        table_shift, weight_shift, flags u16, ctx_mask u16,
                        weight_init u16
                      regions: x, z, 1024 timestamps, first chunk, count
                      chunks: local index, original compression, flags u8
                        (bit 0 raw, bits 1..6 removed heightmap types,
                        bit 7 light residual present), NBT length,
                        skeleton length, palette entry count u16
                      stream lengths: count, then one u64 per stream
                      heightmap table: key count, then per key u16 length,
                        bytes, u8 type mask
skeleton            non-palette, non-biome skeleton: raw length, coded
                    length, bytes (raw xz for coder 2, xz of the NBT
                    token stream for coder 3)
palette             coder u8 (2 = PPMd7 over the block-aware token
                    stream; 0 = raw PPMd7 and 1 = xz are decode-only),
                    order u32, memory u32,
                    raw length, token length (0 for coders 0/1),
                    coded length, bytes
biomes              coder u8 (2 = PPMd7 over the biome-aware token
                    stream; 0 = raw PPMd7 and 1 = xz are decode-only),
                    order u32, memory u32,
                    raw length, token length (0 for coders 0/1),
                    coded length, bytes
heightmap residual  coded length, dedicated heightmap-PAQ bytes (`src/hres.rs`)
light manifest      coder u8 (0 = raw, 1 = zlib, 2 = xz), raw length,
                    coded length, bytes; per chunk with bit 7: mask and
                    compact section/position layout
light block         coded length, dedicated light-PAQ bytes
light sky           coded length, dedicated light-PAQ bytes
streams             bytes (their lengths are in the metadata blob)
```

Only version 25 is accepted; an archive with any other version byte is
rejected.

The chunk table's palette entry count splits the concatenated palette stream
into per-chunk slices. Each slice is a sequence of complete named `block_states`
tags, while the skeleton keeps only an empty placeholder at the original field
position. Decode parses those tags back into the sections before any voxel
decode. The biome stream is split the same way, but its per-chunk counts are
read from the empty `biomes` placeholders in each skeleton instead of adding a
table. PPMd7 stores no end marker (as in 7-Zip); the raw length bounds decode.

The heightmap residual is one adaptive stream in archive order. It codes a
consecutive-zero run for canonical exact chunks, and for every other masked
chunk the order mode, insertion positions, a nonzero-type mask and one
equal-delta run list per nonzero type, with heightmap-aware contexts. The light
manifest stores the BlockLight/SkyLight mask and each removed array's
section/field insertion position in a compact varint layout, then writes the
smallest of raw/zlib/xz. The block and sky residual nibbles are coded by separate
dedicated models and written as two streams. Decode rebuilds the sparse light
record from the manifest and those two streams, then applies it.

The region and chunk tables preserve the present-chunk set and timestamps; the
chunk NBT length is checked on decode. Nothing a game needs is inferred from
the archive's file name.

## Verification

```sh
cargo test --release
cargo run --release -- verify <region-dir>
```

`verify` packs the world, unpacks it to a temporary directory, and compares the
decompressed NBT of every chunk plus each region's timestamps and present-chunk
set. The reported `mismatches` must be 0.

## Files

| file | role |
|---|---|
| `src/main.rs` | CLI |
| `src/codec.rs` | voxel-PAQ archive format, pack/unpack/verify |
| `src/palette.rs` | block-aware palette token transform |
| `src/biomes.rs` | biome-aware palette/data/pattern token transform |
| `src/ntok.rs` | NBT field/string dictionary token stream for the xz skeleton |
| `src/lres.rs` | dedicated block/sky light-residual PAQ model |
| `src/hres.rs` | dedicated heightmap-residual PAQ model |
| `src/nbt.rs` | byte-exact NBT reader/writer and block-state keys |
| `src/region.rs` | `.mca` container reader/writer |
| `src/greedy.rs` | 16^3 section constants |
| `src/paq.rs` | range coder and logistic probability helpers |
| `src/gpu.rs` | CUDA voxel-PAQ FFI, device filter, multi-GPU queue (`--features cuda`) |
| `gpu/paq_cuda.cu` | CUDA voxel-PAQ encode/decode/search kernels and C ABI |

## License

MIT-0 (MIT No Attribution). See [`LICENSE`](LICENSE).

## Limits

* The archive is one file; unpack loads the non-palette NBT skeleton and the
  palette stream into memory and writes every region.
* CPU voxel-PAQ work is parallel across chunks (chunk scope) or regions
  (region scope); a single region-scope stream is sequential by definition.
  GPU encode and search use the queue across all usable devices.
* Only layout-valid Anvil region files are accepted; a truncated chunk or an
  unsupported compression type is an error, not silently dropped.
