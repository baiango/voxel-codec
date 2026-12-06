# CNN width vs hybrid ratio (single region)

Measured how CNN capacity trades against hybrid archive size when the model
is trained on **one region only**. The working model is the 13-tap causal
convolution plus the 71-token output head; its width is `E = COUT = W`.

## Setup

- Region: `worlds/New World/dimensions/minecraft/overworld/region/r.0.-1.mca`
  (1024 chunks, all terrain-dense).
- Every width is trained from scratch on this region; the shipped 32x32
  artifact is not one of the points.
- Train on 512 chunks, hold out 128 chunks from the same region.
- 5 epochs, Adam `1e-3`, batch 8, then the existing int8 quantization.
- Held-out metric: the hybrid voxel stream (PAQ + CNN) over the 1579 coded
  sections in those 128 chunks (6,467,584 voxels). Encode and decode are both
  run; every decoded section is asserted equal to the input.
- PAQ-only baseline on the same chunks: **264,638 B**.
- Width cost is `13*W^2 + 71*W` MACs/voxel (conv + output head).

The model is not stored in the archive; the archive records only the pack hash.
Model bytes below are therefore a distribution/latency cost, not archive bytes.

## Results

| W | model bytes | val stream B | bits/voxel | vs PAQ | vs W=32 | MACs/voxel | val loss (b/tok) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 7,521 | 226,773 | 0.2805 | 14.31% | -3.74% | 4,464 | 0.14577 |
| 32 | 19,985 | 218,604 | 0.2704 | 17.40% | 0.00% | 15,584 | 0.13681 |
| 48 | 39,105 | 214,356 | 0.2651 | 19.00% | 1.94% | 33,360 | 0.13343 |
| 64 | 64,881 | 211,854 | 0.2621 | 19.95% | 3.09% | 57,792 | 0.13074 |
| 80 | 97,313 | 210,888 | 0.2609 | 20.31% | 3.53% | 88,880 | 0.13014 |
| 96 | 136,401 | 209,882 | 0.2596 | 20.69% | 3.99% | 126,624 | 0.12981 |

Single-thread hybrid encode/decode over the same 128 held-out chunks, one
pass:

| W | encode ms | decode ms |
|---:|---:|---:|
| PAQ only | 5,345 | 5,409 |
| 16 | 8,885 | 8,816 |
| 32 | 9,879 | 9,728 |
| 48 | 12,041 | 12,129 |
| 64 | 16,268 | 16,069 |
| 80 | 21,691 | 21,307 |
| 96 | 30,293 | 29,113 |

The absolute times are thermally noisy on the M4 laptop; the MACs/voxel column
is the stable cost measure. A separate two-pass alternating run on a 32-chunk
subset showed the same shape. Timings are single-thread; a pack run divides the
chunks across `--threads`.

## Diminishing returns

The curve flattens quickly:

| step | stream saved / 128 chunks | full region (x8) | model added | MAC multiplier |
|---|---:|---:|---:|---:|
| 16 -> 32 | 8,169 | 65,352 | 12,464 | 3.5x |
| 32 -> 48 | 4,248 | 33,984 | 19,120 | 2.1x |
| 48 -> 64 | 2,502 | 20,016 | 25,776 | 1.7x |
| 64 -> 80 | 966 | 7,728 | 32,432 | 1.5x |
| 80 -> 96 | 1,006 | 8,048 | 39,088 | 1.4x |

- **32 -> 64** captures most of the gain: 3.09 of the total 3.99 percentage
  points, for +44.9 KB of model and 3.7x the convolution work.
- **64 -> 96** adds only 0.90 percentage points (1.17% of the stream) but
  more than doubles the model (64.9 KB -> 136.4 KB) and roughly doubles the
  compute again.
- Per held-out chunk, the 96-wide model saves 68 B over 32-wide. Over the full
  1024-chunk region that is ~69.8 KB saved for 116.4 KB of extra model, so the
  large widths only pay for themselves when the model is reused.

## Break-even against model size

If the per-region model must ship alongside its archive, relative to W=32:

| W | full-region stream saving | extra model | net |
|---:|---:|---:|---:|
| 48 | +33,984 | 19,120 | **+14,864** |
| 64 | +54,000 | 44,896 | +9,104 |
| 80 | +61,728 | 77,328 | -15,600 |
| 96 | +69,776 | 116,416 | -46,640 |

With the model shipped per region, **48 is the best net size**, with 64 close.
W=80/96 lose more in model bytes than they save in the stream. If the model is
out-of-band (the current design: a shared pack supplied to the decoder), the
archive-only winner is 96, but the incremental ratio gain over 64 is under 1%.

## Conclusion

- Ratio saturates around **W=48-64**. Beyond 64 the stream shrinks by well
  under 1% per doubling of model and compute.
- For a model shipped with each region, use **48** (or 64 if the model is
  shared); for an out-of-band shared model, 64 is the practical knee and 96 is
  only worth it if decode compute is cheap.
- This matches the BNNS scaling result: at the current `K=416/N=32` shape the
  CPU decode path is underfilled, so adding width buys little ratio for a lot
  of MACs. A larger model should only be paired with a batched/GPU decode path.

## Reproduce

```text
WIDTHS=16,32,48,64,80,96 scripts/cnn_size_sweep.sh
```

The script trains each width, rebuilds with `VOXC_CNN_E`/`VOXC_CNN_COUT`, and
runs the ignored `cnn_size_val_stream` benchmark. It restores the shipped
artifact and default build on exit.

## Caveats

- One region only, with held-out chunks from the same region. Cross-region
  generalization is not measured; the shipped `cnn_pack_256.bin` is already a
  256-region pack.
- All widths use the same 5-epoch budget. Train and validation loss are still
  falling at W=96, so the saturation is partly a training-budget effect; more
  epochs could shift the curve but is unlikely to remove the quadratic cost.
- The CNN mixer weights are the existing fixed `DEFAULT_MIX_*` values, tuned
  for the 32-wide model; a width-specific mixer could change absolute bytes.
