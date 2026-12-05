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

The hybrid is CPU-only. The eight weight sets are fixed in the build
(`src/cnn.rs`, `DEFAULT_MIX_*`).

The embedded single CNN is trained on NW3 data, so the `r.0.0` advantage does
not generalize. Full `New World`:

| coder | archive | encode | decode | byte-exact |
|---|---:|---:|---:|---|
| **hybrid, 256 pack model 0** | **9,994,247** | **395 s** | **338 s** | **yes** |
| hybrid, embedded CNN | 10,939,655 | 517 s | 367 s | yes |
| CNN 256, best per chunk | 10,128,763 | 153 s | 11 s | yes |
| CNN, 1 model | 10,666,418 | 670 s | 429 s | yes |
| voxel-PAQ | 10,827,036 | 88 s | 31 s | yes |

The 256-pack hybrid is **1.33% smaller than the 256-model CNN** and **7.69%
smaller than PAQ**. It uses model 0 only; no per-chunk CNN selection was run.
The embedded-model hybrid is 1.0% larger than PAQ on the full world, confirming
that the `r.0.0` embedded result was same-region overfit.
