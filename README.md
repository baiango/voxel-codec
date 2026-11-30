# voxel-codec

A lossless packer for Minecraft Java Anvil worlds. It reads a `region/`
directory, packs the **whole world** into one archive, and rebuilds every
region file byte-for-byte at the uncompressed-NBT level.

**Default: no voxel transform.** Every chunk's decompressed NBT is kept as one
byte-exact stream and compressed with `xz -9e`. On `New World` that is
**19.28 MB** against 32.49 MB of Minecraft zlib payloads and 52.59 MB of
`.mca` files.

An optional box transform (`--transform boxes`) replaces each section's packed
`data` array with greedy 3-D boxes, entropy-coded by Huffman or PAQ. It is off
by default because the measurements say it loses: the best box configuration
found was 27.06 MB, and the ordinary PAQ variants were 28.86-31.67 MB.

## Usage

```sh
# Whole world -> one archive (default: xz over complete NBT)
cargo run --release -- pack \
  "worlds/New World/dimensions/minecraft/overworld/region" \
  "New World.voxc"

# Rebuild region files
cargo run --release -- unpack "New World.voxc" /tmp/region-out

# Pack + unpack + compare every decompressed chunk
cargo run --release -- verify \
  "worlds/New World/dimensions/minecraft/overworld/region"

# Optional box transform + PAQ (per region)
cargo run --release -- pack <region-dir> <out.voxc> \
  --transform boxes --coder paq --paq-scope region

# GPU-encoded boxes (CUDA produces the per-chunk PAQ bitstreams)
cargo run --release --features cuda -- pack <region-dir> out.voxc \
  --transform boxes --coder paq --paq-scope chunk \
  --gpu-lib /path/to/libpaq_cuda.so --gpus 1

# GPU PAQ configuration search
cargo run --release --features cuda -- gpu-search world.boxes \
  --lib /path/to/libpaq_cuda.so --configs 64 --gpus 1
```

Options:

| option | values | meaning |
|---|---|---|
| `--transform` | `none` (default), `boxes` | replace section data with greedy boxes |
| `--coder` | `huffman` (default), `paq` | box-stream entropy coder (only with `--transform boxes`) |
| `--paq-scope` | `chunk` (default), `region` | reset the PAQ model per chunk or per region |
| `--skeleton` | `xz` (default), `zlib`, `paq` | coder for the NBT stream |
| `--gpu-lib` | path to `libpaq_cuda.so` | encode per-chunk PAQ streams on CUDA; implies `--transform boxes` and needs `--features cuda` |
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
| **default: xz -9e over complete NBT** | **19.28 MB** | **2.73x** | **1.68x** |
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

The curve is monotonic toward **no transform**. Keeping the complete NBT and
letting xz find cross-section/cross-chunk matches beats every box variant
tested. The transform remains in the tree for box/PAQ/CUDA experiments and for
worlds where a different distribution might favour it.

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
