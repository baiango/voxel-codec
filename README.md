# voxel-codec

A lossless packer for Minecraft Java Anvil worlds. It reads a `region/`
directory, packs the **whole world** into one archive, and rebuilds every
region file byte-for-byte at the uncompressed-NBT level.

**Default: voxel-aware PAQ.** Each section's palette indices are coded directly
with contexts taken from the actual 3-D neighbours (left, below, back), so
stone next to stone is predicted as stone instead of being rediscovered from a
byte history. The default scope is one model per Minecraft chunk; the remaining
NBT skeleton is xz -9e. With the GPU per-chunk config search on `New World`
that is **14.12 MB** against 32.49 MB of Minecraft zlib payloads and 52.59 MB
of `.mca` files.

Other modes remain available:
* `--coder huffman` / `paq` with `--transform boxes`: box stream coders.
* `--coder vpaq` is the default. `--transform` is ignored for it.

Section transforms for the non-vpaq coders:
* `--transform idxy`: index unpacking + xz; 17.50 MB.
* `--transform none`: keep the original packed NBT; 19.28 MB.
* `--transform idx` / `idxz`: flat / Morton index order; 17.74 MB for `idx`.
* `--transform rle1` / `rle2` / `rle2y` / `rle2z`: run-length variants.
* `--transform boxes`: greedy 3-D boxes, entropy-coded by Huffman or PAQ;
  best measured box result was 27.06 MB.

A **chunk** below means one Minecraft chunk (a 16 x height x 16 NBT column),
not a 16^3 section. The transforms operate per section; PAQ scopes and GPU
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

# Optional 2-byte RLE transform
cargo run --release -- pack <region-dir> <out.voxc> --transform rle2

# Optional box transform + PAQ (per region)
cargo run --release -- pack <region-dir> <out.voxc> \
  --transform boxes --coder paq --paq-scope region

# GPU voxel-PAQ: encode/decode, plus a configuration search
cargo run --release --features cuda -- pack <region-dir> out.voxc \
  --coder vpaq --gpu-lib /path/to/libpaq_cuda.so

# Search 32 configs per sampled chunk instead of the default 2x GPU cores
cargo run --release --features cuda -- pack <region-dir> out.voxc \
  --coder vpaq --gpu-lib /path/to/libpaq_cuda.so \
  --vpaq-search 32

# Dump transformed NBT with Minecraft-chunk offsets, then search PAQ
voxel-codec dump-nbt <region-dir> world.nbt --transform idxy
cargo run --release --features cuda -- gpu-search world.nbt \
  --offsets world.nbt.chunks --mode bytes \
  --lib /path/to/libpaq_cuda.so --configs 64 --gpus 1

# GPU PAQ configuration search over box symbols
cargo run --release --features cuda -- gpu-search world.boxes \
  --lib /path/to/libpaq_cuda.so --configs 64 --gpus 1
```

Options:

| option | values | meaning |
|---|---|---|
| `--transform` | `idxy`, `none`, `idx`, `idxz`, `idxd`, `idxdz`, `rle1`, `rle2`, `rle2y`, `rle2z`, `boxes` | section transform for non-vpaq coders (ignored by `vpaq`) |
| `--coder` | `vpaq` (default), `huffman`, `paq` | voxel-aware PAQ, or box-stream Huffman/PAQ |
| `--paq-scope` | `chunk` (default), `region` | reset the PAQ model per chunk or per region |
| `--skeleton` | `xz` (default), `zlib`, `paq` | coder for the NBT stream |
| `--gpu-lib` | path to `libpaq_cuda.so` | CUDA voxel-PAQ encode/decode and config search; needs `--features cuda` |
| `--gpus` | `1` (default), `2`, ... | devices used by `--gpu-lib` |
| `--vpaq-search` | `0` disables; default 16 | configurations tested per chunk |
| `--vpaq-search-units` | `0` (whole world) | optional chunk limit for the search |

`pack` also accepts a single `.mca`; it just produces a one-region archive.
`stat <dir>` prints the uncompressed/on-disk baseline without packing.

## Measured on `New World`

Minecraft 26.3 (`DataVersion` 5023), 12 region files, 7,314 chunks,
241.50 MB of decompressed chunk NBT. Machine: Apple Silicon M4.

| | bytes | vs region files | vs zlib payload |
|---|---:|---:|---:|
| original `.mca` files | 52.59 MB | 1.00x | 0.62x |
| Minecraft zlib payloads | 32.49 MB | 1.62x | 1.00x |
| zstd -19 on tar of `.mca` files | 35.26 MB | 1.49x | 0.92x |
| Linear V1, zstd 6 (default) | 28.03 MB | 1.88x | 1.16x |
| Linear V1, zstd 19 | 22.48 MB | 2.34x | 1.45x |
| **default: voxel-aware PAQ, GPU config search + xz** | **14.12 MB** | **3.73x** | **2.30x** |
| voxel-aware PAQ, fixed model + xz | 14.15 MB | 3.72x | 2.30x |
| voxel-aware PAQ (region) + xz | 15.06 MB | 3.49x | 2.16x |
| idxy index unpacking + xz | 17.50 MB | 3.01x | 1.86x |
| idx index unpacking + xz | 17.74 MB | 2.96x | 1.83x |
| xz -9e over complete NBT (no transform) | 19.28 MB | 2.73x | 1.68x |
| 2-byte RLE + xz skeleton | 19.50 MB | 2.70x | 1.67x |
| 1-byte RLE + xz skeleton | 21.11 MB | 2.49x | 1.54x |
| boxes + best cost threshold | 27.06 MB | 1.94x | 1.20x |
| boxes + PAQ per region + xz skeleton | 28.86 MB | 1.82x | 1.13x |
| boxes + PAQ per chunk + xz skeleton | 31.67 MB | 1.66x | 1.03x |
| boxes + PAQ per chunk, CUDA + xz skeleton | 31.46 MB | 1.67x | 1.03x |
| boxes + Huffman + xz skeleton | 40.01 MB | 1.31x | 0.81x |

The default is one xz stream over all chunk NBT. It is decoded by the same NBT
path as everything else; no voxel transform is needed.

The zstd row is the 12 `.mca` files tarred into one stream (52.61 MB tar) and
compressed with `zstd -19`, giving 35.26 MB. Almost all of its gain over the raw
files is removing the 4 KiB sector padding.

The Linear rows are the classic xymb Linear V1 format, converted from the same
12 `.mca` files with `LinearTools/convert_region_files.py mca2linear` at zstd
levels 6 (the tool default) and 19. Level 6 gives 28.03 MB; level 19 gives
22.48 MB. The default codec is 1.17x smaller than Linear at level 19, and 1.45x
smaller than Linear's default level 6.

### Why the box transform is off

The box transform reduces the block data to about 1.0 bit per voxel, but that
is roughly what Minecraft's own palette + zlib already achieves on the same
block data (~23.2 MB). The transformed stream also destroys the long-range
palette/chunk redundancy that xz exploits in the original NBT.

Measured attempts:

- single-order greedy + PAQ per region: 28.86 MB;
- multi-order greedy (8 scan/grow variants) + merge: box count -2.2%, but the
  PAQ box stream grew +13% (23.95 -> 27.12 MB), so it was rejected;
- per-section box budget, leaving noisy sections raw: 30.44 MB at 650 boxes,
  28.95 at 500, **27.06 at 400**, 24.65 at 300, 19.28 at 0 (all raw; the
  default Huffman stream has no empty PAQ per-chunk overhead).

PAQ on the complete NBT was also tested, including 64 random configurations
through the CUDA byte mode on an 11 MB sample (1 MB from each region). The best
config reached **0.759 bits/byte**, against **0.473** for xz -9e and **0.530**
for zstd -19 on the same sample. On the complete NBT, CPU PAQ produces 21.25 MB
against xz's 19.28 MB archive. The GPU byte model is table-limited and has no
APM, but the gap is large enough that xz remains the right choice.

Boxes lose to index unpacking. The box path remains for PAQ/CUDA experiments,
but `idxy` + xz is the shipping default.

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

That is sixteen contexts plus a bias input. A binary range coder codes each
index; the mixer adapts per bit position. The default is one model per
Minecraft chunk. Sections with palettes above 256 entries stay raw.

Two more model variants are selectable through `flags` in `--vpaq-params`, and
the CUDA search tests them:

* `flags=1`: an SSE/APM stage after the mixer, conditioned on bit position and
  the empty/left/below/run class;
* `flags=2`: eight mixer weight sets selected by that same class;
* `flags=3`: both.

On the test region the APM variant tied the base model, the class-mixer variant
was about 2% worse, and the search still selected `flags=0`. They remain in the
search space so another world can choose them, but the 15-context base model is
the one that wins on `New World`.

Measured: **14.15 MB** with a fixed per-chunk model, full-world verification
0 mismatches. The same model is ported to CUDA (`src/gpu.rs` +
`gpu/paq_cuda.cu`) for both encode and decode.

The CUDA configuration search is per unit: every searched chunk is tested with
N configurations, and the winning configuration is stored for that chunk. The
parallel job is a (configuration, chunk) pair, so one config on ten chunks and
ten configs on one chunk are both ten jobs. The grid is sized to the device and
grid-strides over every pair, which keeps the GPU loaded until the last wave.
The search spans the whole world: every chunk is tested with 16 configs by
default. Each generated config independently chooses a random number of context
models from 1 to 16, so the search covers small and large models in the same
pass. The world defines the job space; the GPU decides how many jobs run at
once. The model family runs out of useful diversity well before 17k configs;
16 already produces only a handful of distinct winners. Search models use up
to 2^15 tables; the fixed baseline keeps up to 2^17 and wins per chunk whenever
the tuned stream is not smaller, so the search cannot regress.

Measured with the search over the whole world: **14.12 MB**, 0 mismatches.
Full-world encode was 372.7 s (search, tuned and baseline encodes, xz); GPU
decode was 32.6 s.
`--vpaq-search-units` selects how many chunks are searched; `--vpaq-search`
selects how many configurations each of those chunks sees. Reducing either
reduces total (config, chunk) jobs.

### Index-unpacking path

`--transform idxy` (the default) converts each section's packed indices into
one byte per voxel, in vertical-column order (`x`, `z`, then `y` fastest). `idx`
uses the flat `x + 16*(z + 16*y)` order and `idxz` a Morton order. Sections
with a palette above 256 entries stay raw.

Expanding the bits makes the index sequence explicit, and vertical order turns
soil/stone/air columns into long byte runs that xz compresses well. This is the
first transform that beats plain xz on the complete NBT:

| transform | archive |
|---|---:|
| idxy | **17.50 MB** |
| idx | 17.74 MB |
| none | 19.28 MB |

Verified full-world: 7,314 Minecraft chunks, 0 mismatches, byte-exact.

### RLE path

`--transform rle1` and `--transform rle2` replace `data` with runs of local
palette indices, scanned in the section's flat `x + 16*(z + 16*y)` order:

- **rle1**: one byte per run, high nibble `length - 1` (1..16), low nibble
  palette index. Only sections with a palette of at most 16 entries.
- **rle2**: two bytes per run, `length - 1` (1..256) then palette index. Only
  sections with a palette of at most 256 entries.

Sections that do not fit the palette limit are left raw. The run bytes replace
`data` as a `ByteArray` in the skeleton, so they share the xz stream; decoding
expands them back to 4,096 indices and repacks the original long array.

RLE2 nearly matches plain xz on this world (19.50 vs 19.28 MB) and encodes
faster, but no transform is still smaller. RLE1 loses more because most
sections have more than 16 palette entries and stay raw.

### Box path details

When enabled, each `sections[i].block_states.data` is decoded to 4096 indices,
described as greedy boxes (grow Y, then Z, then X, air omitted), and the boxes
are entropy-coded. A section is only replaced when the encoder proves the
recovered indices repack to the original long array exactly. NBT that does not
round-trip is stored raw.

The palette reader handles every Minecraft 26.x shape: bare
`"minecraft:stone"`, `{"": "minecraft:stone"}`,
`{"id": ..., "properties": {...}}`, and older `Name`/`Properties`.

Huffman uses eight field streams. PAQ is a context-mixing bitwise coder with
same-field history, interleaved-stream contexts, a block-id context, logistic
mixing, and APM; the CUDA build is the same core without APM and with 15-bit
tables. The archive records the PAQ parameters, so GPU-encoded archives decode
on the CPU without CUDA.

## Archive format

```
VOXC, version 6
u8  box coder       0 = huffman, 1 = paq
u8  paq scope       0 = chunk, 1 = region
u8  skeleton coder  0 = zlib, 1 = paq, 2 = xz
paq params          10 x u16 (PAQ only)
palette             u16-length strings, id 0 is minecraft:air
huffman tables      8 x 257 code lengths (huffman only)
regions             x, z, 1024 timestamps, first chunk, chunk count
chunks              local index, original compression, raw flag, NBT length, skeleton length
skeleton            raw length, coded length, bytes
streams             count, lengths, bytes
```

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
| `src/codec.rs` | archive format, optional voxel transform, pack/unpack/verify |
| `src/nbt.rs` | byte-exact NBT reader/writer and block-state keys |
| `src/region.rs` | `.mca` container reader/writer |
| `src/greedy.rs` | 16^3 greedy box decomposition |
| `src/huff.rs` | canonical Huffman streams |
| `src/paq.rs` | PAQ-style context-mixing coder |
| `src/gpu.rs` | optional CUDA PAQ FFI + random configuration search (`--features cuda`) |
| `gpu/paq_cuda.cu` | CUDA PAQ encoder, search kernel, and C ABI |

## Limits

* The archive is one stream; unpack loads the NBT skeleton into memory and
  writes every region.
* PAQ is single-threaded and deliberately slow; it is only used with the box
  transform.
* Only layout-valid Anvil region files are accepted; a truncated chunk or an
  unsupported compression type is an error, not silently dropped.
