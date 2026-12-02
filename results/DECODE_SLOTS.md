# GPU decode slot compaction (v25)

Default model `flags=60` only uses 18 probability tables (16 contexts +
occupancy + indirect). The CUDA slot allocator reserved 29, plus APM, match and
extension state that `flags=60` never touches.

| per-slot state | before | after |
|---|---:|---:|
| tables | 29 x 8192 x 4 = 950,272 B | 18 x 8192 x 4 = 589,824 B |
| weights | 7,680 B | 7,680 B |
| indirect probs | 4,096 B | 4,096 B |
| APM | 80,256 B | 0 |
| match | 32,768 B | 0 |
| extension | 256 B | 0 |
| **total** | **1,075,328 B** | **601,600 B** |

At 60% of free device memory this takes the RTX 3060 Ti from roughly 4,400
slots to roughly 7,900, so the 7,314-chunk world runs in one wave instead of
two. Reset also skips the 11 dead tables. The union of the archive's flags
selects the allocation; APM/match/ext are allocated only when a flag uses them.

## Measurements

RTX 3060 Ti, 9 threads, 12 regions / 7,314 chunks, archive SHA
`e998565b...ac98`, every run compared byte-exact.

| run | baseline | compact |
|---|---:|---:|
| GPU-only | 38.42 s | 38.38 s |
| hybrid 0.30, run 1 | 35.25 s | 31.23 s |
| hybrid 0.30, run 2 | 31.97 s | 30.82 s |
| hybrid 0.30, run 3 | 31.57 s | 31.25 s |
| median | 31.97 s | 31.23 s |

The GPU-only path is flat. Hybrid improves about 2.3% (median), with the host
noise on this box larger than the effect. A search archive for `r.0.0` (8
configs/chunk) also decoded byte-exact.

Only `flags=60` archives were measured. Older archives with gradient, block
class, histogram, APM or match flags use the corresponding larger allocation;
the live-table count covers those, but they have not been round-tripped on a
GPU in this test set.

## Not kept

Parallelizing the GPU decode prepass (E) measured neutral/slightly negative
(30.85/30.92 baseline vs 31.12/30.52 s), so it was reverted.
