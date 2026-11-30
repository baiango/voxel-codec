# voxel-codec

A lossless codec for Minecraft Java Anvil worlds. It reads a `region/`
directory, packs the **whole world** into one archive, and rebuilds every
region file byte-for-byte at the uncompressed-NBT level.

Two entropy coders are available for the voxel stream, and the PAQ coder has a
per-chunk and a per-region mode:

* `--coder huffman` -- eight static canonical Huffman streams, one per box
  field. Fast.
* `--coder paq` -- a PAQ-style bitwise context-mixing coder. Slower and
  smaller. `--paq-scope chunk` (default) resets the model and flushes a stream
  for every chunk; `--paq-scope region` keeps one model for a whole region.

The non-voxel NBT (light, biomes, heightmaps, entities, block entities,
palettes) is compressed separately with `zlib`, `xz -9e` (default), or PAQ. A
`zstd -19` baseline is included in the results table.

## Usage

```sh
# Whole world -> one archive (best compression)
cargo run --release -- pack \
  "worlds/New World/dimensions/minecraft/overworld/region" \
  "New World.voxc" --coder paq --paq-scope region

# Rebuild region files
cargo run --release -- unpack "New World.voxc" /tmp/region-out

# Pack + unpack + compare every decompressed chunk
cargo run --release -- verify \
  "worlds/New World/dimensions/minecraft/overworld/region" \
  --coder paq --paq-scope chunk

# Fast entropy coder
cargo run --release -- pack <region-dir> <out.voxc> --coder huffman

# GPU-encoded archive (CUDA produces the per-chunk PAQ bitstreams)
cargo run --release --features cuda -- pack <region-dir> out.voxc \
  --coder paq --paq-scope chunk \
  --gpu-lib /path/to/libpaq_cuda.so --gpus 1

# GPU PAQ configuration search
cargo run --release --features cuda -- gpu-search world.boxes \
  --lib /path/to/libpaq_cuda.so --configs 64 --gpus 1

# Per-region PAQ models (separate stream per region, still one archive)
cargo run --release -- pack <region-dir> <out.voxc> \
  --coder paq --paq-scope region
```

Options:

| option | values | meaning |
|---|---|---|
| `--coder` | `huffman` (default), `paq` | voxel-box entropy coder |
| `--paq-scope` | `chunk` (default), `region` | reset the PAQ model per chunk or per region |
| `--skeleton` | `xz` (default), `zlib`, `paq` | coder for non-voxel NBT |
| `--gpu-lib` | path to `libpaq_cuda.so` | encode per-chunk PAQ streams on CUDA; needs `--features cuda`, `--coder paq --paq-scope chunk` |
| `--gpus` | `1` (default), `2`, ... | devices used by `--gpu-lib` |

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
| **PAQ per region + xz skeleton** | **28.86 MB** | **1.82x** | **1.13x** |
| PAQ per chunk + xz skeleton | 31.67 MB | 1.66x | 1.03x |
| PAQ per chunk, CUDA + xz skeleton | 31.46 MB | 1.67x | 1.03x |
| Huffman + xz skeleton | 40.01 MB | 1.31x | 0.81x |

Full-world PAQ round-trip: **7,314 chunks, 0 mismatches, byte-exact** in both
scopes; per-chunk mode encodes in 136 s and decodes in 76 s, per-region mode in
149 s and 89 s. Per-chunk resets the model 7,314 times and pays for it: 31.67 MB
against 28.86 MB for per-region, but it is still 21% below Huffman's 40.01 MB. Huffman with the
xz skeleton takes ~72 s to encode
(about 52 s of that is `xz -9e`) and ~4 s to decode; with `--skeleton zlib` the
whole Huffman encode is under 6 s.

The CUDA row was produced by the FFI path on an RTX 3080 and decoded by the
normal Rust decoder: 7,314 chunks, 0 mismatches. Encode 112 s (including
`xz -9e`), decode 184 s. The GPU model has no APM and 15-bit tables; its
parameters are stored in the archive so decoding needs no GPU.

For reference, the same world's on-disk layout wastes 20 MB in 4 KiB sector
padding (52.59 MB of files against 32.49 MB of actual zlib payload), which is
why "vs region files" flatters every codec.

The zstd row is the 12 `.mca` files tarred into one stream (52.61 MB tar) and
compressed with `zstd -19`, giving 35.26 MB. Compressing each `.mca` separately
sums to 35.29 MB, so almost all of the gain is removing the 4 KiB sector
padding, not finding cross-region redundancy.

## Archive format

```
VOXC, version 6
u8  box coder       0 = huffman, 1 = paq
u8  paq scope       0 = chunk, 1 = region
u8  skeleton coder  0 = zlib, 1 = paq, 2 = xz
paq params          10 x u16 (PAQ only; includes APM/table settings)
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

## What the encoder does

### Voxels

Each `sections[i].block_states.data` long array is decoded to 4096 block-state
indices. The section is then described as **greedy 3-D boxes** of one global
block id: grow in y, then z, then x, consuming each voxel once. Air (id 0) is
never stored; the decoder starts from an all-air section. This world's
~46,600 mixed sections collapse to 15.56 M boxes; the PAQ-coded box stream is
about 1.0 bit per voxel, against the 4-8 bits per voxel stored by the game.

The global block palette handles every palette shape Minecraft 26.x writes:

* `"minecraft:stone"` (bare string),
* `{"": "minecraft:stone"}` (one-entry compound),
* `{"id": "minecraft:oak_stairs", "properties": {...}}`,
* older `{"Name": ..., "Properties": {...}}`.

A section's `data` is only replaced when the encoder proves that re-packing the
recovered indices reproduces the original long array exactly. NBT that does not
round-trip is stored raw, so decoding cannot silently change a chunk.

### Entropy: Huffman

A box is eight symbols: x0 delta, x-width, y0 delta, y-height, z0 delta,
z-width, block id low byte, block id high byte. Each field has its own
canonical Huffman table (12-bit limit, escape symbol), built once for the whole
world. Origins are delta-coded because the greedy scan emits boxes in z/x/y
order.

### Entropy: PAQ

`src/paq.rs` is a compact PAQ-style coder:

* LZMA-style binary range coder,
* five same-field context models (orders 0-4),
* four interleaved-stream context models,
* a previous-box block-id context,
* logistic mixing with per-field/per-bit weights,
* an APM/SSE stage keyed by the field's last symbol.

Block id is coded before the geometry, so every extent/origin field has the
current box's material as context. Both encoder and decoder start from the same
tables and update them online, so no model is shipped.

`--paq-scope chunk` gives every chunk a fresh model and its own range-coded
stream (7,314 streams for this world). `--paq-scope region` gives each region a
fresh model and stream instead, so the model warms up far less often. In both
cases the NBT skeleton is one shared stream.

### Skeleton

Everything that is not block data stays as a byte-exact NBT skeleton. The
skeleton stream is compressed as one blob (so chunks and regions share
long-range matches) with `xz -9e` by default. `--skeleton zlib` is much faster;
`--skeleton paq` uses the same context mixer on bytes and was slightly worse
than xz on this world.

## Verification

```sh
cargo test --release
cargo run --release -- verify <region-dir> --coder paq --paq-scope chunk
```

`verify` packs the world, unpacks it to a temporary directory, and compares the
decompressed NBT of every chunk plus each region's timestamps and present-chunk
set. The reported `mismatches` must be 0; the run above was 0 for all 7,314
chunks.

## Files

| file | role |
|---|---|
| `src/main.rs` | CLI |
| `src/codec.rs` | archive format, voxel transform, pack/unpack/verify |
| `src/nbt.rs` | byte-exact NBT reader/writer and block-state keys |
| `src/region.rs` | `.mca` container reader/writer |
| `src/greedy.rs` | 16^3 greedy box decomposition |
| `src/huff.rs` | canonical Huffman streams |
| `src/paq.rs` | PAQ-style context-mixing coder |
| `src/gpu.rs` | optional CUDA PAQ FFI + random configuration search (`--features cuda`) |
| `gpu/paq_cuda.cu` | CUDA PAQ encoder, search kernel, and C ABI |

## Limits

* The archive is whole-world by design; unpack loads the skeleton stream into
  memory and writes every region.
* PAQ is single-threaded and deliberately slow. `--coder huffman` is the fast
  path.
* Only layout-valid Anvil region files are accepted; a truncated chunk or an
  unsupported compression type is an error, not silently dropped.
