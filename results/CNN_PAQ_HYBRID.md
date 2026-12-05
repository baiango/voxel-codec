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
| **hybrid, 256 pack model 0, Metal conv** | **9,994,247** | **158 s** | **338 s** | **yes** |
| hybrid, 256 pack model 0, scalar conv | 9,994,247 | 395 s | 338 s | yes |
| hybrid, embedded CNN | 10,939,655 | 517 s | 367 s | yes |
| CNN 256, best per chunk | 10,128,763 | 153 s | 11 s | yes |
| CNN, 1 model | 10,666,418 | 670 s | 429 s | yes |
| voxel-PAQ | 10,827,036 | 88 s | 31 s | yes |

The 256-pack hybrid is **1.33% smaller than the 256-model CNN** and **7.69%
smaller than PAQ**. It uses model 0 only; no per-chunk CNN selection was run.
The embedded-model hybrid is 1.0% larger than PAQ on the full world, confirming
that the `r.0.0` embedded result was same-region overfit.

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
hybrid unchanged. Full `New World` encode is **158 s**, 2.5x faster than the
395 s scalar path, with the same 9,994,247-byte archive and SHA-256 as the
scalar build. A dense 1,024-chunk region (`r.0.-1`) is 42.7 s versus 115.5 s
forced-scalar, byte-identical, and its unpack/compare is byte-exact.
`VOXC_METAL=0` forces the scalar path; `VOXC_METAL=1` requires Metal. On
non-macOS targets the scalar path is used automatically.
