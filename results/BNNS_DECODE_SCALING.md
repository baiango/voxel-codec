# BNNS FullyConnected decode scaling

Benchmarked the decode shape: one row batch of **M=16**, one BNNS FC filter
per thread with `n_threads=1`, int8 input/weights and int32 output. This is the
shape a hybrid decoder would use for the 12-tap row partial.

## Per-thread throughput (M=16)

| K | N=32 | N=64 | N=128 | N=256 |
|---:|---:|---:|---:|---:|
| 416 | 276 | 580 | 571 | **848** |
| 1024 | 302 | 529 | 647 | 647 |
| 2048 | 359 | 613 | 694 | 740 |
| 4096 | 214 | 348 | 751 | 770 |
| 8192 | 319 | 707 | 697 | 777 |

Values are GMAC/s. Times per row are 0.7–43 µs.

## Where it saturates

- **N=32 is inefficient.** The AMX 16×16 tiles are underfilled; throughput is
  only 214–359 GMAC/s.
- **N=64 is the first good width**, and N=128/256 are best.
- For N=128/256, throughput plateaus at **~0.75–0.8 TMAC/s** once
  **K≈2048–4096**. Doubling K from 4096 to 8192 does not improve it
  (770 → 777 at N=256; 751 → 697 at N=128).
- The practical per-thread wall is therefore **K≈2k–4k, N≈128–256,
  ~0.75–0.85 TMAC/s**. Beyond that, decode time scales linearly with K·N.

## Per-thread pool

With 8 independent per-thread filters (one per decode worker):

| model | aggregate |
|---|---:|
| K=416, N=32 | 435 GMAC/s |
| K=2048, N=128 | **1093 GMAC/s** |

The pool saturates near **~1.1 TMAC/s**, not 8× the single-thread rate, because
the AMX units/cache are shared. Per-thread filters still beat one BNNS filter
with internal `n_threads=8` (806 GMAC/s at K=2048/N=128).

## Implications

- The current model (K=416, N=32) is far below the wall but also far from
  efficient: N=32 underfills AMX. A larger model with **N=64–256** gets much
  more work per MAC.
- A larger CNN should target **N multiple of 64** and **K≈2k–4k** to stay on
  the efficient side of the BNNS wall.
- Past that size, BNNS decode is throughput-limited; more model capacity should
  go to the GPU (encode, or a batched decode design), not to wider CPU FC.

## Caveat

This is the isolated conv kernel. The earlier end-to-end hybrid BNNS row
experiment was exact but slower because the row-feature build, left-tap/head,
and AMX contention dominated at the current K=416/N=32. The scaling table is
for deciding whether a *larger* model would make BNNS decode worthwhile.
