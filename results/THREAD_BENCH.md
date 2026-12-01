# One CPU thread vs one CUDA thread: voxel-PAQ encode

Run date: 2026-12-01. Host: Vast.ai instance `ssh -p 12703
root@115.73.222.54`, NVIDIA GeForce RTX 3070 (8 GB, sm_86), driver 595.99.02,
CUDA 13.2. Input: `r.0.0.mca` (1,024 chunks). Twelve chunks spread evenly over
the region (585,728 voxels, 4,685,824 bits). No large-world run.

Both encoders used the **v18 voxel-PAQ default model** and the same section
arrays: `table_bits=17` (2^17 entries per context table), `ctx_mask=0xffff`,
`table_shift=1`, `weight_shift=13`, `weight_init=8192`, `flags=60`
(counts + tags + indirect + occupancy). The model parameters are the v18
defaults; the surrounding tree also carries an unrelated palette-stream
experiment, which does not change the voxel model or these parameters.

## Headline

| metric | one CPU thread | one CUDA thread | GPU-core / CPU-core |
|---|---:|---:|---:|
| steady **ns / voxel** | **2,634.89** | **30,492.18** | **11.572x** |
| steady **ns / bit** | **329.361** | **3,811.523** | **11.572x** |
| steady per-chunk ms (median) | 124.60 | 1,443.82 | 11.572x |
| incl. setup ns / voxel | 2,635.30 | 30,493.35 | 11.571x |

Three runs on the same box and input gave **11.572x**, **11.688x** and
**11.783x** (spread 1.8%), so the result is stable. The repeat files for the last
run are `THREAD_BENCH_run2.*`. CPU and GPU produced **byte-identical streams
for all 12 chunks** (24,406 B total) every time, so both timings code the same
symbols with the same model.

`ns / bit` is simply `ns / voxel / 8`: every voxel is coded as eight binary
decisions. Setup is negligible against these chunk times: CPU model allocation
is 0.53--0.63 ms per chunk; GPU allocation and host-to-device copies are
0.67--0.69 ms for the whole 12-chunk batch. "Incl. setup" therefore barely
moves the numbers.

## What is measured

* **CPU:** the calling thread only (`taskset -c 2`), no worker pool. A
  chunk-scope `VoxelModel` encodes every section of one chunk, then the model is
  rewound with `VoxelModel::reset()` for the next chunk, exactly the state of the
  fresh per-chunk model the archive path builds. The reset is inside the timed
  region; allocation is not.
* **CUDA:** `vpaq_bench_kernel<<<1, 1>>>`. The grid has one block of one
  thread, so exactly one CUDA thread runs. It walks the selected chunks in
  order, calls the same `vpaq_encode_chunk` as the production kernel (which
  resets the tables per chunk), and records `clock64()` around every chunk. The
  per-chunk times are the iteration's CUDA-event wall time distributed by those
  cycle counts.
* **Same input:** both sides consume the arrays from
  `codec::collect_vpaq_chunk` (4096 local palette indices, palette length, block
  classes and below-layer flag per section), with the same chunk order and the
  same per-chunk section ranges.
* **Excluded:** `.mca` read and zlib decompression, NBT parsing, the xz skeleton,
  heightmap and light recomputation, archive assembly and I/O. Those are CPU-side
  archive work shared by both paths, not voxel-PAQ section coding. Model
  allocation/copies are reported separately as setup.
* **Timing:** 1 warmup plus 5 timed iterations over 12 chunks; per-chunk medians.
  The GPU side reports 1,905--1,965 MHz observed SM clock during the timed
  kernels (median 1,950--1,965 MHz across runs).

## GPU clock / SM layout

| item | value |
|---|---|
| GPU | NVIDIA GeForce RTX 3070 (GA104, Ampere) |
| SMs | 46 |
| compute capability | 8.6 (sm_86) |
| CUDA cores / SM | 128 FP32 (5,888 total) |
| warp schedulers / SM | 4 |
| max SM clock (CUDA attribute) | 1,905 MHz |
| max SM clock (nvidia-smi) | 2,100 MHz |
| observed SM clock under load | 1,905--1,965 MHz (median 1,950--1,965) |
| memory clock | 7,001 MHz |
| memory / bus | 8 GB GDDR6, 256-bit |
| board power limit | 120 W |
| occupancy of this benchmark | 1 block x 1 thread = **1 of 46 SMs, 1 of 5,888 lanes** |

One active thread uses one lane on one SM; the other 45 SMs and 5,887 lanes are
idle. This is deliberately the "one core vs one core" measurement, not the
GPU's normal many-chunk throughput mode.

## Per-chunk results

| chunk | sections | voxels | CPU ms | CUDA ms | GPU / CPU | CPU ns/voxel | CUDA ns/voxel |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 15 | 61,440 | 160.969 | 1,856.242 | 11.532x | 2,619.93 | 30,212.28 |
| 85 | 8 | 32,768 | 86.950 | 1,009.086 | 11.605x | 2,653.50 | 30,794.88 |
| 170 | 16 | 65,536 | 172.130 | 1,991.038 | 11.567x | 2,626.50 | 30,380.83 |
| 256 | 10 | 40,960 | 108.788 | 1,262.137 | 11.602x | 2,655.95 | 30,813.88 |
| 341 | 9 | 36,864 | 97.748 | 1,138.827 | 11.651x | 2,651.57 | 30,892.66 |
| 426 | 9 | 36,864 | 97.799 | 1,138.204 | 11.638x | 2,652.97 | 30,875.75 |
| 512 | 13 | 53,248 | 140.488 | 1,623.451 | 11.556x | 2,638.37 | 30,488.49 |
| 597 | 13 | 53,248 | 140.112 | 1,621.043 | 11.570x | 2,631.32 | 30,443.26 |
| 682 | 17 | 69,632 | 181.024 | 2,075.368 | 11.465x | 2,599.72 | 29,804.80 |
| 768 | 10 | 40,960 | 108.126 | 1,257.080 | 11.626x | 2,639.80 | 30,690.44 |
| 853 | 11 | 45,056 | 119.437 | 1,381.781 | 11.569x | 2,650.86 | 30,668.08 |
| 938 | 12 | 49,152 | 129.755 | 1,505.867 | 11.605x | 2,639.88 | 30,636.94 |

The per-chunk ratio is flat (11.47--11.65x) across 8--17-section chunks, so the
aggregate is not driven by one terrain type or one unusually large chunk.

## Repeat run (run 2)

| metric | one CPU thread | one CUDA thread | GPU-core / CPU-core |
|---|---:|---:|---:|
| steady ns / voxel | 2,601.85 | 30,657.07 | 11.783x |
| steady ns / bit | 325.231 | 3,832.134 | 11.783x |
| incl. setup ns / voxel | 2,604.48 | 30,658.22 | 11.771x |
| per-chunk ms (median) | 122.86 | 1,451.61 | 11.783x |

The repeat encodes the same 24,406 B, byte-identical to the CPU streams.

## Interpretation

A single CUDA thread is **about 11.6x slower per voxel** than a single Xeon
E5-2650 v4 thread on this model. The coder is inherently serial (a range coder
consumes one bit at a time) and the default model keeps ~9.4 MB of context
tables live (16 voxel contexts, occupancy and indirect tables at 2^17 32-bit
entries). That exceeds the RTX 3070's 4 MB L2, so one thread's random table
lookups are global-memory latency, while the CPU core has its 256 KB L2 and a
30 MB shared L3 to absorb much of the same working set. A single lane also
issues only one instruction stream per SM. The GPU's advantage is the opposite
axis: one independent chunk per resident thread, thousands of threads, and no
cross-thread dependency. The production encode path uses that throughput model;
this benchmark does not.

## Reproduce

```sh
# on the CUDA box
cd /root/voxel-codec
nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -arch=sm_86 \
  -o /root/libpaq_cuda.so gpu/paq_cuda.cu
cargo build --release --features cuda --bin thrbench
taskset -c 2 ./target/release/thrbench \
  --lib /root/libpaq_cuda.so --chunks 12 --iters 5 --warmup 1 \
  --gpu-device 0 --csv results/THREAD_BENCH.csv \
  --md results/THREAD_BENCH.md r.0.0.mca
```

Raw data: [`THREAD_BENCH.csv`](THREAD_BENCH.csv) (main run),
[`THREAD_BENCH_run2.csv`](THREAD_BENCH_run2.csv) (repeat),
[`THREAD_BENCH.log`](THREAD_BENCH.log) and
[`THREAD_BENCH_run2.log`](THREAD_BENCH_run2.log).
