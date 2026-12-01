# One warp per chunk: CUDA voxel-PAQ search

Run date: 2026-12-02. GPU: NVIDIA GeForce RTX 3070 (8 GB, sm_86) via
`ssh -p 12703 root@115.73.222.54`. Data: `r.0.0.mca` (794 chunks) and the
12-region `region/` world (7,314 chunks) under `/workspace/voxel-gpu`.

## Change

The search kernel now assigns one Minecraft chunk to one warp. Lane `l` tests
configuration `l`; `N < 32` masks the unused lanes and `N > 32` loops over
configuration groups in the same warp. Every lane still owns a full model slot
(tables, weights, iprob, match table, APM/SSE tables and extension buffer), so
memory is unchanged per (config, chunk) test. A full 32-lane warp needs
4,024,448 B per lane, i.e. 122.8 MiB.

Candidates from `search_configs` all use `flags=DEFAULT_FLAGS` (60). The C ABI
checks this on the host; if any candidate has different flags it uses the
previous per-(config, chunk) thread kernel, which does not assume shared flags.

## Correctness

### Full archive SHA parity on `r.0.0.mca`

Same seed (`0x5eed1234`), same candidate list, one RTX 3070, default queue
scheduler. The previous library was built from `HEAD`; the new library is this
change.

| configs | previous archive SHA-256 | warp archive SHA-256 | result |
|---:|---|---|---|
| 8 | `46c6a500…69e3e1` | `46c6a500…69e3e1` | identical |
| 16 | `3de730ce…a80ab` | `3de730ce…a80ab` | identical |
| 40 | `2072e00a…32a05` | `2072e00a…32a05` | identical |

`pack --search-all-csv` rows (candidate coded bytes and chunk wins) are also
identical between the two kernels for 8, 16 and 40 configs.

### CPU vs GPU

For 8 and 16 configs the CPU command

```sh
voxel-codec search r.0.0.mca --vpaq-search N --threads 10 --search-all-csv cpu.csv
```

and the GPU `pack --search-all-csv` run produce byte-identical candidate rows:
same flags, table/context parameters, coded bytes and wins, and the same final
per-chunk winner rows. Since the GPU and CPU encoders are already byte-exact for
a fixed parameter set, identical winners imply identical archives.

### Kernel-level size parity

A small harness called `vpaq_search_chunks_cuda` directly on five synthetic
chunks with `N = 1, 8, 16, 40, 64`, plus one mixed-flag case (`N = 8` with the
last candidate using `FLAG_MATCH`). The full per-(config, chunk) size arrays
from the previous and new libraries were byte-identical in every case. This
covers the `N < 32` mask, `N > 32` group loop, an incomplete final group, and
the mixed-flag fallback.

## Search speed on `r.0.0.mca`

Clean measurements before the GPU box was shared with other jobs. One RTX 3070,
one device, default queue scheduler, same seed and candidates. Times are the
search phase; `tests/min` is config-chunk tests per minute.

| configs | previous | one warp/chunk | speedup | tests/min (old -> new) |
|---:|---:|---:|---:|---:|
| 8 | 38.9 s | 30.9 s | 1.26x | 9,804 -> 12,320 |
| 16 | 70.7 s | 60.7 s | 1.16x | 10,788 -> 12,565 |

The static scheduler also produced the same N=8 archive with the warp kernel
(21.9 s, 17,396 tests/min on this one-device box), but it is not an A/B against
the previous static kernel here.

## `N > 32` tradeoff

The group loop keeps one chunk per warp, as required. A final group with fewer
than 32 configs leaves lanes idle: at `N = 40` the second group uses 8 of 32
lanes, so that case is expected to be slower than the flat kernel even though
its archive is identical. Counts up to 32, which include the default 16, are the
target case. A full-world N=16 A/B was not run because the shared GPU was busy
with concurrent benchmark jobs during the window; the r.0.0 numbers above are
the clean measurements.
