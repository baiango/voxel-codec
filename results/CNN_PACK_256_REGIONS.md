# 256 region models from a 500-region world

This is the requested pipeline: generate a large world, pick 256 regions, and
train **one model per region on that region's own chunks**.

## World and selection

- `CNN Big`, NW2 amplified settings, seed `-412345678901234567`.
- 497,025 chunks in 576 region files, 4.9 GB.
- 484 regions are completely generated (1024 chunks); the 92 partial edge
  regions are excluded from the candidate set.
- Each region is represented by the mean of 64 evenly spaced chunk feature
  vectors (71-block histogram + 24-section non-air profile).
- Farthest-point sampling chooses the **256 most spread-out regions** of the
  484. Selected regions all have 1024 chunks.
- `scripts/select_region_models.py` writes `region_selection.json` and stages
  the chosen `.mca` files.

## Training

- `scripts/train_region_pack.py`, one model per selected region.
- Every present chunk of the region (1024), 2 epochs, batch 32, from scratch.
- No warm start, no neighbor chunks, no chunk clustering.
- 21.2 s/region on the RTX 3070 (mean over the first 64). The first 192 models
  were trained there; the remaining 64 were finished on an RTX 3080 Ti after
  the first box was replaced.
- Model `mNNN.bin` corresponds to selection rank `NNN`; the pack is built in
  rank order.

Artifact:

| file | bytes | FNV-1a64 | SHA-256 |
|---|---:|---|---|
| `assets/cnn_pack_256.bin` | 5,116,168 | `0x20492723bcab086f` | `a5348f62b95a6a5497124b719541ce88f0665a6335409beb8f8f56036e61d654` |

The pack is tracked in git and reusable across worlds. It is not embedded in
`.voxc` archives, so decoding still needs the file.

## The palette bug behind the earlier bad numbers

The first evaluation was much worse than the model's own loss. The cause was
not the pack or the training: the world's palette entries use

```nbt
{"id": "minecraft:sculk_vein", "properties": {...}}
```

The Python trainer's `pname()` did not recognise `Name` on those entries and
returned the empty string, which is vocabulary token 0. The Rust
`palette_name()` also did not recognise the `id` form, but fell back to air
(token 1). Every property-bearing block (stairs, slabs, sculk veins, walls,
carpets, ...) was therefore fed to the model as air at encode time, while the
model had learned token 0 for it. On `r.-7.8` that alone inflated the voxel
stream from 0.227 to 0.438 b/vox.

Fix: `palette_name()` now maps the `id` form to the empty vocabulary token,
matching the trainer. This is archive version **29**; legacy versions are not decoded.

There was a second, smaller bug: `local_prefix` gave every local palette entry
that maps to the same global token the *full* token probability, inflating the
normalisation. New artifacts set a flag that splits the probability between
duplicates. This is worth ~2.5% on the old-world test.

## Held-out results

All test regions are among the 228 full regions **not selected** for training.
16 chunks per region, spread across the region. Bytes are the whole archive.

| held-out region | PAQ | shipped 1×32 | **256 region models** |
|---|---:|---:|---:|
| `r.-1.-4` | 43,776 | 42,780 | **42,631** |
| `r.-10.-3` | 33,186 | 33,012 | **31,459** |
| `r.-10.8` | **35,811** | 37,534 | 37,942 |

b/vox over 16 × 98,304 voxels:

| region | PAQ | shipped | 256 region models |
|---|---:|---:|---:|
| `r.-1.-4` | 0.22266 | 0.21759 | 0.21683 |
| `r.-10.-3` | 0.16879 | 0.16791 | 0.16001 |
| `r.-10.8` | 0.18214 | 0.19091 | 0.19298 |

The pack is **smaller than PAQ on 2 of 3 held-out regions** (−2.6% on
`r.-1.-4`, −5.2% on `r.-10.-3`) and 5.9% larger on `r.-10.8`. It also beats the
shipped single model on the first two. Byte-exact unpack: 0 mismatches on
`r.-1.-4` and `r.-10.-3`.

As an in-sample sanity check, on the training region `r.-7.8` its own model
encodes 16 chunks in 63,067 B versus PAQ 65,759 B (−4.1%).

## Reproduce

```sh
python3 scripts/select_region_models.py \
  --region "$WORLD/dimensions/minecraft/overworld/region" \
  --per-region 64 --min-chunks 512 --select 256 \
  --stage selected_regions --out region_selection.json

python3 scripts/train_region_pack.py \
  --selection region_selection.json --region-dir selected_regions \
  --epochs 2 --batch 32 --out-dir region_models \
  --pack assets/cnn_pack_256.bin

voxel-codec pack REGION out.voxc \
  --voxel-codec cnn --cnn-model-pack assets/cnn_pack_256.bin --cnn-try 256 \
  --gpu-lib target/release/build/*/out/libpaq_cuda.so
voxel-codec unpack out.voxc DECODED \
  --cnn-model-pack assets/cnn_pack_256.bin \
  --gpu-lib target/release/build/*/out/libpaq_cuda.so
```

`--cnn-try 256` runs model selection and the voxel range encode on the GPU.
Without `--gpu-lib` the same encode is scalar on the CPU and much slower.

## CUDA range encode

`cnn_encode_kernel` mirrors the decoder: one warp per chunk, all lanes evaluate
the causal CNN, and lane 0 keeps the LZMA-style range encoder and writes the
v29 table plus the known symbol paths. It consumes the same
`indices`/`plens`/`maps` buffers as the scorer and produces one stream per
chunk. On NW3 it writes exactly the CPU encoder's bytes (773,387 B embedded,
931,651 B for pack model 0), so the CPU and CUDA encoders are interchangeable.

The full-world range encode is ~2 s. The 256-model encode time is dominated by
the stride-4 scoring pass (~139 s), not the encoder.

## CUDA decode

`gpu/cnn_cuda.cu` is a real decoder, not cuDNN: one warp per chunk, with the
range coder and the causal feedback on the device. It uses the same integer
math as `src/cnn.rs` (`__dp4a` int8 conv, int64 1x1 logits, fixed-point softmax,
local-palette tree, LZMA-style range decoder).

`build.rs` compiles it into the same `libpaq_cuda.so` as the voxel-PAQ kernels:

```sh
cargo build --release --features cuda
voxel-codec unpack out.voxc decoded/ \
  --cnn-model-pack assets/cnn_pack_256.bin \
  --gpu-lib target/release/build/*/out/libpaq_cuda.so
```

It requires chunk scope and an external `--cnn-model-pack`; other combinations
return an explicit error instead of silently falling back.

On a 196-chunk region with the 256 pack:

| decode | time |
|---|---:|
| CPU (`--threads 4`) | 27.5 s |
| CUDA (`--gpu-lib`, 3080 Ti) | 2.3 s |

Both decode byte-exact. This is ~12× on this archive; the remaining 2.3 s is
mostly NBT skeleton/palette reconstruction on the CPU.

## CUDA encode

`--cnn-try N` no longer range-encodes every candidate on the CPU. The GPU runs
a teacher-forced scorer (`cnn_score_sections`): one warp per (section, model),
same int8 fixed-point math, producing ideal bits per candidate. The winner is
then range-encoded once on the CPU, so the stored stream is still the normal
deterministic CNN stream.

```sh
voxel-codec pack region/ out.voxc \
  --voxel-codec cnn --cnn-model-pack assets/cnn_pack_256.bin \
  --cnn-try 256 --gpu-lib target/release/build/*/out/libpaq_cuda.so
```

On the 196-chunk `CNN Amp` region:

| step | result |
|---|---:|
| CUDA 256-model encode (stride-4 scoring + CUDA range encode) | **8 s** |
| CUDA decode | 2 s |
| archive | **416,397 B** |
| byte-exact | yes |
| PAQ | 456,791 B |

The GPU selects a model per chunk by ideal cross-entropy, then its range
encoder writes the stream for that model. `--cnn-score-stride` is applied
inside the scoring kernel (every Nth voxel).

Encoder optimizations (same archive size, byte-exact):

- fixed-point class probabilities run one class per lane instead of serially on lane 0,
- `__log2f` replaces `log2(double)` in the cost,
- the scorer no longer builds the 257-entry local-prefix array (it only needs
  the total and the actual symbol's probability), removing a 2 KB/voxel fill,
- the scorer indexes `map[idxbuf]` directly instead of copying a 4 KB `glob`
  buffer, raising occupancy.

That took the 196-chunk 256-try CPU encode from 106 s to 35 s. Stride-4
scoring cuts the scoring pass to 20 s, and the CUDA range encoder now writes
the winner's stream on the device; the whole 196-chunk archive is 8 s.
`--cnn-score-stride 1` is the exact-scoring reference.

### Decode kernel speedup

The first CUDA decoder computed the 71 fixed-point class probabilities
serially on lane 0. They now run one class per lane, with a warp max and a
cheap prefix sum on lane 0. The CNN prepass and the biome index pass are also
parallel now, and the biome stream uses a non-allocating `skip_named`.

Full `New World` (7,314 chunks):

| | before | after |
|---|---:|---:|
| CNN kernel | 15.0 s | **7.34 s** |
| CNN decode end-to-end | 24 s | **15 s** |
| PAQ decode (same biome/prepass fixes) | 51 s | **31 s** |

Both remain byte-exact. `VOXC_PROFILE=1` prints the kernel/prepass/biome split.

## Full `New World`

7,314 chunks, 12 regions, 241.50 MB NBT. 256 models, stride-4 scoring, byte-exact.

| | bytes | encode | decode |
|---|---:|---:|---:|
| CNN, 256 models, stride 4 (CUDA encode) | **10,128,763** | **153 s** | 11 s |
| CNN, 1 model (CUDA encode) | 10,666,418 | 21 s | 11 s |
| voxel-PAQ | 10,827,036 | 88 s | 31 s |

Exact scoring (`--cnn-score-stride 1`) gives 10,108,021 B, only 0.2% smaller
than stride 4, and takes much longer.

The same two archives on the 5.3-vCPU RTX 3090 take 189 s (256 models) and
28 s (1 model), with 12 s and 11 s GPU decode; both byte-exact. The bytes are
identical to the 3080 Ti rows above.

## New World (2)

90 regions, 70,225 chunks, 4.79 GB NBT. The 256-model pack was trained on the
separate `CNN Big` world; these rows are pure cross-world reuse.

| | bytes | encode | decode |
|---|---:|---:|---:|
| CNN, 256 models, stride 4 | **150,056,633** | 3068 s | 467 s |
| CNN, 1 model | 184,087,522 | 670 s | 429 s |
| voxel-PAQ | 160.27 MB | 343.4 s | 355.5 s |

Both CNN archives decode byte-exact (90 regions, 0 mismatches). The 256-model
archive is 6.4% smaller than PAQ; the 1-model archive is 14.9% larger. The
encode host was a 24 GB RTX 3090 with a 5.3-vCPU quota (`--threads 5`), so the
CPU-side streams dominate the 1-model time.

## v29 adaptive local-index table

The old 44% f32 result ignored the local palette index: it scored only the
collapsed 71-name token. The codec also has to say which local entry is used.
On NW3 that uniform split cost 0.0761 b/vox; the empirical entry entropy is
0.0285 b/vox. v29 writes a small per-section frequency table for duplicate
palette entries and uses it in `local_prefix`.

NW3 `r.0.0` (460 chunks, 23.88 MB NBT), current shipped model:

| | bytes | vs PAQ |
|---|---:|---:|
| voxel-PAQ | 851,994 | 1.000 |
| v28, uniform duplicate split | 845,269 | 0.992 |
| v29, adaptive table | **773,387** | **0.908** |

Byte-exact for CPU and CUDA decode; the CUDA encoder produces the same bytes as the CPU encoder on NW3.

Full `New World`: 10,128,763 B vs PAQ 10,827,036 (−6.4%), encode 153 s,
GPU decode 11 s, byte-exact. One model: 10,666,418 B (−1.5%), 21 s.
The 196-chunk `CNN Amp` set: 416,397 B (−8.8%), 8 s. The CUDA range
encoder is bit-identical to the CPU encoder; on NW3 both produce exactly
773,387 B. The range encode itself is ~2 s on the full world; the 256-model
time is dominated by the ~139 s stride-4 scoring pass.
