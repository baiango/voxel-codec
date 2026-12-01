# One CPU thread vs one CUDA thread: voxel-PAQ encode

RTX 3070 (one CUDA thread) vs one Xeon E5-2650 v4 core

Run date: 2026-12-01 13:13 UTC.

Input `r.0.0.mca`: 1024 chunks in the region (1024 codable), 12 spread across it. Both encoders used the v18 default model `table_bits=17`, `table_shift=1`, `weight_shift=13`, `weight_init=8192`, `flags=60` and the same per-section arrays (palette indices, palette lengths, block classes, below-layer flags).

The CPU side is one calling thread and a chunk-scope model; the CUDA side is a kernel launched as `<<<1,1>>>`, so one thread encodes every selected chunk. Each chunk starts from a fresh model state (CPU `VoxelModel::reset`, CUDA `vpaq_reset`). `steady` includes that per-chunk reset and excludes allocation and host/device copies. `incl. setup` adds CPU model allocation per chunk and, for the GPU, the one-time allocation/copy cost amortized over the 12 chunks. `5` timed iterations, `1` warmup.

## Device

| item | value |
|---|---|
| CPU | Intel(R) Xeon(R) CPU E5-2650 v4 @ 2.20GHz (24 threads, max 2900.0000 MHz) |
| GPU | NVIDIA GeForce RTX 3070 |
| SMs | 46 |
| compute capability | 8.6 |
| max SM clock | 1905 MHz |
| memory clock | 7001 MHz |
| observed SM clock | 1905..1965 MHz (median 1950) |
| one CUDA thread occupies | 1 of 46 SMs, 1 lane |

## Aggregate

| metric | CPU thread | CUDA thread | GPU / CPU |
|---|---:|---:|---:|
| steady ns / voxel | 2601.85 | 30657.07 | 11.783x |
| steady ns / bit | 325.231 | 3832.134 | 11.783x |
| incl. setup ns / voxel | 2604.48 | 30658.22 | 11.771x |
| per-chunk ms (median) | 122.86 | 1451.61 | 11.783x |

Setup: CPU model allocation 0.63 ms/chunk; GPU allocation + copies 0.67 ms for the whole 12 chunk batch. Voxels: 585728 (4685824 bits).

CPU and GPU produced byte-identical streams for all 12 chunks (SHA-identical per chunk), so the timings code the same symbols with the same model.
Encoded: 24406 B total (0.3333 bits/voxel).

## Per chunk

| chunk | sections | voxels | CPU ms | CUDA ms | GPU / CPU | CPU ns/voxel | CUDA ns/voxel |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 15 | 61440 | 158.931 | 1866.308 | 11.743x | 2586.77 | 30376.11 |
| 85 | 8 | 32768 | 85.696 | 1014.567 | 11.839x | 2615.25 | 30962.12 |
| 170 | 16 | 65536 | 170.138 | 2001.857 | 11.766x | 2596.10 | 30545.92 |
| 256 | 10 | 40960 | 107.227 | 1268.965 | 11.834x | 2617.84 | 30980.59 |
| 341 | 9 | 36864 | 96.421 | 1145.012 | 11.875x | 2615.60 | 31060.44 |
| 426 | 9 | 36864 | 96.693 | 1144.353 | 11.835x | 2622.96 | 31042.56 |
| 512 | 13 | 53248 | 138.682 | 1632.260 | 11.770x | 2604.46 | 30653.92 |
| 597 | 13 | 53248 | 138.511 | 1629.829 | 11.767x | 2601.23 | 30608.26 |
| 682 | 17 | 69632 | 178.932 | 2086.522 | 11.661x | 2569.67 | 29964.99 |
| 768 | 10 | 40960 | 107.016 | 1263.815 | 11.810x | 2612.70 | 30854.85 |
| 853 | 11 | 45056 | 117.494 | 1389.242 | 11.824x | 2607.74 | 30833.68 |
| 938 | 12 | 49152 | 128.235 | 1513.974 | 11.806x | 2608.94 | 30801.88 |
