# GPU decode job ordering (v25)

World: 12 regions, 7,314 chunks, 10.83 MB archive,
SHA `e998565b603362e307196f5a27827fbe5a300c0c6345f121f1255242eec0ac98`.
GPU: RTX 3060 Ti (8 GB, 38 SMs), 9 CPU threads.

## Block-size sweep

`warps_per_block` was the only change; archive bytes are identical.

| warps/block | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| encode kernel | 33.46 s | 33.69 s | 33.63 s | 34.63 s |
| decode kernel | 34.13 s | 34.35 s | 34.35 s | 35.24 s |

Block-to-SM tail is not the limiter. 4 warps/block remains the default.

## Cost ordering

Decode jobs are sorted by the actual coded stream length (descending) within
each model-configuration group, then padded to a whole warp. The existing
result copy maps every decoded range back by archive index, so the archive
bytes do not change.

| run | decode | kernel | mismatches |
|---|---:|---:|---:|
| archive order (run 1) | 40.53 s | 34.29 s | 0 |
| archive order (run 2) | 40.52 s | 34.30 s | 0 |
| cost order (run 1) | 37.94 s | 31.72 s | 0 |
| cost order (run 2) | 37.96 s | 31.73 s | 0 |
| auto (`warps > SMs`) | 38.29 s | 32.08 s | 0 |

World decode improves by about 6% (kernel about 7%).

On a single `r.0.0.mca` region (794 chunks, 25 warps < 38 SMs) the difference
is within run-to-run noise (11.2-11.7 s), so cost ordering is automatic:

```
ceil(chunks / warp_size) > SMs
```

`VOXC_GPU_ORDER=1` forces it on, `VOXC_GPU_ORDER=0` forces archive order.
`VOXC_GPU_GROUP=0` disables both configuration grouping and cost ordering.

## Why the gain is smaller than the host bound

Bucketing the 7,314 coded stream lengths into warps gives:

```
sum of warp maxima: archive order 434,606 B -> cost order 276,333 B (-36%)
SM round-robin max/mean: 1.463 -> 1.336 (-9%)
```

The kernel is latency-bound, so a 36% drop in sum-of-warp-max does not
translate one-to-one. The measured 6% is the part that survives.

## Not tested

- persistent kernel with warp-level atomic claims;
- cost ordering for GPU encode.

Hybrid CPU+GPU decode was evaluated and removed: the optimal CPU share is
hardware-specific (0.30 on the 3060 Ti, 0.20 on the 3090, and 0.30 regressed on
the 3090). A fixed share is not portable, and the dynamic work queue was slower
because the faster side drains it.
