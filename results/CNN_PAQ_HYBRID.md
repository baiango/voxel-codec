# Per-voxel PAQ + CNN hybrid

`--voxel-codec hybrid` codes the local palette index with PAQ and the embedded
single CNN. The PAQ model runs in `y,z,x` so its causal contexts match the
CNN's taps. At each bit, eight per-bit-position mixers combine

```
logit(P(bit=0)) = w0[bitpos] * logit(paq_p0)
                + w1[bitpos] * logit(cnn_p0)
                + b[bitpos]
```

and the result is range-coded. The CNN table is the v29 adaptive frequency
table; the PAQ state and the CNN predictor both advance in `y,z,x`.

## NW3 `r.0.0` (460 chunks, 23.88 MB NBT)

| coder | archive | encode | decode | byte-exact |
|---|---:|---:|---:|---|
| voxel-PAQ | 851,994 | 3 s | — | yes |
| CNN, embedded single model | 773,387 | 20 s | — | yes |
| **hybrid, PAQ + CNN** | **740,199** | **27 s** | **28 s** | **yes** |

The hybrid is 4.3% below CNN and 13.1% below PAQ. Its 582.8 KB voxel stream is
smaller than the CNN's 615,961 B voxel stream on the same chunks.

The PAQ model and mixer run on the CPU; the CNN convolution optionally runs on
the Metal GPU on macOS. The eight weight sets are fixed in the build
(`src/cnn.rs`, `DEFAULT_MIX_*`).

The embedded single CNN is trained on NW3 data, so the `r.0.0` advantage does
not generalize. Full `New World`:

| coder | archive | encode | decode | byte-exact |
|---|---:|---:|---:|---|
| **hybrid, default 8 contexts, 256 pack model 0, Metal conv + dotprod decode** | **10,010,548** | **78 s** | **43 s** | **yes** |
| hybrid, 16 contexts, earlier build | 9,994,247 | 158 s | 107 s | yes |
| hybrid, 16 contexts, scalar | 9,994,247 | 395 s | 338 s | yes |
| hybrid, embedded CNN | 10,939,655 | 517 s | 367 s | yes |
| CNN 256, best per chunk | 10,128,763 | 153 s | 11 s | yes |
| CNN, 1 model | 10,666,418 | 670 s | 429 s | yes |
| voxel-PAQ | 10,827,036 | 88 s | 31 s | yes |

The default 8-context hybrid is **1.2% smaller than the 256-model CNN** and
**7.5% smaller than the 16-context PAQ default** (10,827,036 B). The previous
16-context hybrid was 9,994,247 B, 1.33% below CNN and 7.69% below PAQ. The
8-context PAQ option (11,225,903 B) is available with
`--vpaq-params ctx_mask=255`. It uses model 0 only; no per-chunk CNN selection
was run. The embedded-model hybrid is 1.0% larger than PAQ on the full world,
confirming that the `r.0.0` embedded result was same-region overfit.

## Metal convolution (encode)

The CNN convolution is a per-section int8 GEMM: `A` is `[4096 x 416]`
(13 taps x 32 embedding bytes), `W` is `[416 x 32]` (the model's `conv`
array), and the output is `[4096 x 32]` int32. The Metal kernel uses a 128x32
output tile with a 16x16 threadgroup and 8x2 outputs per thread. Accumulation
is int32; the maximum `|sum|` for K=416 is `416 * 128 * 128 = 6.8M`, so it
matches the scalar int64 result exactly. The bias/ReLU and the 32 -> 71 output
head stay on the CPU in int64.

Conv-only benchmark, 64,000 sections (the full-world CNN workload), Apple M4:

| path | time | exact |
|---|---:|---|
| Metal, 32 sections per dispatch | 19.9 s | yes |
| Metal, one section per dispatch (integrated path) | 33.2 s | yes |
| NEON `vdotq_s32` | 112.6 s | yes |
| BNNS int8 1x1 conv -> int32 | 584.3 s | yes |
| custom SME2 `SMOPA` | SIGILL | blocked by macOS |

The integrated encoder calls Metal once per section and leaves the rest of the
hybrid unchanged. Full `New World` encode is **78 s** with the default 8
contexts, about 5x faster than the 16-context scalar path (395 s). The
8-context archive is **10,010,548 B**; Metal and scalar produce the same
bytes. The dense `r.0.-1` region is **21.1 s encode / 11.5 s decode** at 8
threads (50.5 s decode at one thread), byte-exact. `VOXC_METAL=0` forces the
scalar path; `VOXC_METAL=1` requires Metal. On non-macOS targets the scalar
path is used automatically.

## Decode (AArch64 dot product)

The decoder cannot batch the whole section: the PAQ range coder is serial and
the CNN's left `(x-1)` tap is causal. The 13-tap convolution itself can still be
made cheap. The model keeps a transposed `conv_t[co][k]`, and `logits` uses the
AArch64 `sdot` instruction (16 int8 MACs per instruction, int32 accumulation).
The result is exact for the same reason as the Metal kernel: the largest 13-tap
sum is 6.8M, so int32 cannot overflow.

`logits` cost per 4,096-voxel section, Apple M4:

| path | time | speedup |
|---|---:|---:|
| scalar i64 | 20.1 ms | 1x |
| AArch64 `sdot`, 4 channels per group | 1.26 ms | 15.9x |

Full `New World` decode is **42.7 s** with the default 8-context model
(338 s scalar baseline), byte-exact. The dense `r.0.-1` region is **11.5 s**
at 8 threads or **50.5 s** at one thread (172 s scalar). The same dispatcher
also accelerates the pure CNN codec's CPU decode. The remaining decode time is
the PAQ model, range coder and NBT side streams; the 32 -> 71 output head stays
in int64 and was not the bottleneck after the conv change. AArch64 without
`dotprod`, and all other targets, keep the scalar implementation.

The 8-context default is hybrid-only: on the dense region it costs +0.52%
archive size, and on the full-world hybrid it costs +0.16%. Plain PAQ keeps the
16-context default; after the packed-slot and lookup-table changes it encodes
in 40.3 s and decodes in 25.5 s (8 threads) at the same 10,827,036 B. The
8-context PAQ option is 11,225,903 B (+3.7%) and remains available for a faster
stream. The archive stores `ctx_mask`, so both defaults and any older archive
decode unchanged.

### Per-chunk CNN model selection (negative)

The hybrid decoder already accepts a per-chunk `cnn_model` id, and the CNN
codec gains 5% from selecting among the 256 pack models. I tried per-chunk
selection for the hybrid using a sampled CNN likelihood score (every 64th
voxel, summed probability of the true token), then encoded the chunk once with
the winning model.

| workload | model 0 | selected |
|---|---:|---:|
| dense `r.0.-1` | 2,920,634 | 2,920,634 (model 0 for every chunk) |
| full `New World` | 10,010,548 | 10,124,711 (**+1.14%**) |

Full-world encode also rose from 78.3 s to 197.7 s. The CNN-only likelihood
does not correlate with the hybrid-coded size: specialized CNN models fit the
CNN probability better but mix worse with PAQ, and the general model 0 is
better for the hybrid. Reverted; the hybrid keeps model 0.

An exact selection that tries full hybrid encodes for each candidate would
avoid a regression (it can always keep model 0), but at 256 models it is far
too expensive. A 2-4 model exact try is possible, but model 0 already wins on
the dense region and the upside is unlikely to justify the cost.

### Per-thread BNNS FC row batch (negative)

I wired a thread-local BNNS FullyConnected filter (`n_threads=1` per worker)
into the hybrid decoder, with a 16-voxel row batch for the 12 non-left taps
and a NEON left tap. It was exact — all voxels matched and the dense archive
compared byte-exact — and the isolated BNNS M=16 kernel was fast:

| isolated kernel | time |
|---|---:|
| BNNS FC M=16, K=416/N=32 | 0.69 us/row (43.5 ns/voxel) |
| NEON per voxel | 2.55 us/row (160 ns/voxel) |

But end-to-end decode was worse:

| dense r.0.-1 | 1 thread | 8 threads |
|---|---:|---:|
| BNNS row path | 69.5-70.9 s | 13.3-15.6 s |
| NEON dot-product | **52.4-52.6 s** | **12.0-13.7 s** |

The row-feature build, left-tap/head work, and AMX contention erase the
isolated kernel win; at K=416/N=32 the AMX tiles are underfilled. Reverted.
The current per-thread NEON path is better for this model. BNNS should be
revisited only for a larger model: at K=2048/N=128 it reaches ~1.09 TMAC/s
aggregate at 8 threads, versus ~0.44 TMAC/s at the current size.
