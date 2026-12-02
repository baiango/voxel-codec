# Hybrid CPU + GPU decode (v25)

World: 12 regions, 7,314 chunks, 10.83 MB archive,
SHA `e998565b603362e307196f5a27827fbe5a300c0c6345f121f1255242eec0ac98`.
GPU: RTX 3060 Ti (8 GB, 38 SMs), 9 CPU threads.

Baseline is GPU decode with cost ordering (`e822d6e`). The hybrid splits chunks
by actual coded stream length: the CPU gets the longest streams, the GPU gets
the rest; both decode concurrently and the results are merged by archive index.

## Share sweep

| CPU share of coded bytes | decode | mismatches |
|---:|---:|---:|
| 0 (GPU only) | 38.35 s | 0 |
| 0.20 | 33.33 s | 0 |
| 0.25 | 32.11 s | 0 |
| 0.28 | 31.47 s | 0 |
| 0.30 | **30.97 s** | 0 |
| 0.32 | 32.30 s | 0 |
| 0.38 | 36.68 s | 0 |

Best split on this box: **0.30**, 30.97 s (repeat 30.97 s), about 19% faster
than GPU-only. The curve is flat around 0.28-0.32 and rises sharply above 0.35.

## Thread budget

| threads | share 0.28 | share 0.30 |
|---:|---:|---:|
| 9 | 31.45 s | **30.97 s** |
| 8 | 31.82 s | 32.97 s |

Leaving a thread for the CUDA driver is worse here. Nine workers win.

## Region check

Single `r.0.0.mca` (794 chunks): hybrid share 0.30 decodes in 10.93 s versus
11.2-11.6 s GPU-only, byte-exact. The gain is small because the region has only
25 warps and fewer CPU chunks to overlap.

## Notes

- Opt-in: `VOXC_HYBRID=<share>`. It requires chunk scope and one voxel-PAQ
  configuration; other archives fail loudly.
- The split uses coded stream lengths (`stream_slices[i].len()`), not
  `chunk_sec` deltas (those are section counts, 24 for every chunk).
- Memory: the decoded-index buffer is `sections * 4096` bytes, about 719 MB for
  this world, plus roughly 180-230 MB of CPU-side buffers.
- The best share depends on the CPU/GPU rate ratio. 0.30 is measured on this
  box; it is not auto-calibrated.
- All runs compared byte-exactly against the original world.
