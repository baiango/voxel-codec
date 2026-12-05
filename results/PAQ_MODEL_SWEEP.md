# PAQ mixer and context-model sweep

All runs use the dense `r.0.-1` region (1,024 chunks), the hybrid codec, 8
contexts unless noted, Metal encode and 8 threads. Archive sizes are exact;
timings are noisy and not the deciding metric here. The baseline is
`ctx_mask=0x00ff`, `flags=60`, `table_shift=1`, `weight_shift=13`,
`weight_init=8192`, which gives **2,920,634 B**.

## 8-context subsets

All of these have the same decode cost; only the context definitions differ.

| mask | contexts | archive | vs baseline |
|---:|---|---:|---:|
| `0x00ff` | 0–7 (current default) | 2,920,634 | — |
| `0x5555` | 0,2,4,6,8,10,12,14 | 2,926,787 | +0.21% |
| `0xf00f` | 0–3, 12–15 | 2,927,671 | +0.24% |
| `0x0ff0` | 4–11 | 2,931,720 | +0.38% |
| `0x0f0f` | 0–3, 8–11 | 2,941,355 | +0.71% |
| `0xaaaa` | 1,3,5,7,9,11,13,15 | 2,941,316 | +0.71% |
| `0x3333` | 0,1,4,5,8,9,12,13 | 2,957,545 | +1.26% |
| `0xff00` | 8–15 | 2,998,521 | +2.67% |

The current first-eight set is already the best 8-context subset. The last
eight are notably worse.

## Mixer hyperparameters

| parameter | archive | vs baseline |
|---|---:|---:|
| `weight_shift=8` | 2,996,671 | +2.60% |
| `weight_shift=9` | 2,912,153 | −0.29% |
| `weight_shift=10` | **2,892,343** | **−0.97%** |
| `weight_shift=11` | 2,895,246 | −0.87% |
| `weight_shift=12` | 2,905,677 | −0.51% |
| `weight_shift=13` | 2,920,634 | — |
| `weight_shift=14` | 2,940,644 | +0.69% |
| `weight_shift=15` | 2,965,913 | +1.55% |
| `weight_init=4096` | 2,919,499 | −0.04% |
| `weight_init=16384` | 2,929,839 | +0.32% |
| `table_shift=2` | 2,936,762 | +0.55% |
| `table_shift=3` | 2,959,019 | +1.31% |

On the dense region, `weight_shift=10` is 0.97% smaller. But the full world
disagrees:

| full `New World` | archive | decode |
|---|---:|---:|
| `weight_shift=13` (default) | 10,010,548 | ~48–53 s |
| `weight_shift=10` | 10,066,951 | 55.4 s |

So `weight_shift=10` is **0.56% larger** on the full world. The dense region
overfits the learning-rate choice; the full-world default 13 is retained.
`weight_init` and `table_shift` do not improve the baseline.

## Optional context models

These are decode-only in normal builds; testing them required a temporary
`ENCODE_FLAGS = ALL_FLAGS` build, since reverted. Sizes are dense-region.

| `flags` | added model | archive | vs `flags=60` |
|---:|---|---:|---:|
| 60 | baseline | 2,920,634 | — |
| 316 | gradient contexts | 2,916,248 | −0.15% |
| 61 | APM | 2,920,525 | −0.004% |
| 124 | match model | 2,920,689 | +0.002% |
| 188 | two-stage SSE | 2,921,702 | +0.04% |
| 62 | class-selected mixer | 2,927,416 | +0.23% |
| 318 | class + gradient | 2,937,369 | +0.57% |
| 1340 | gradient + histogram | 2,988,455 | +2.32% |
| 1084 | histogram | 2,992,651 | +2.47% |
| 1086 | class + histogram | 3,006,994 | +2.96% |
| 1342 | class + gradient + histogram | 3,017,051 | +3.30% |

Only the gradient contexts are slightly smaller (−0.15%), and they add four
context tables and decode work. The histogram model is clearly harmful here;
class-mix and SSE/APM do not help. None is worth adopting.

## Conclusion

No mixer or context-model change beat the current default on the real
workload. Keep:

- `ctx_mask = 0x00ff` (first eight contexts)
- `flags = 60` (`COUNT | TAG | INDIRECT | OCC`)
- `table_shift = 1`
- `weight_shift = 13`
- `weight_init = 8192`

The important lesson is that the dense region is not a reliable proxy for the
full world: the `weight_shift=10` win there reversed sign on `New World`.
