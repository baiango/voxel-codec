# Voxel-PAQ search: global atomic queue vs static chunk ranges

Run date: 2026-11-30. Host: 2 x NVIDIA GeForce RTX 5070 (12 GB, sm_120),
`ssh -p 40756 root@125.240.239.50`, repo `/workspace/voxel-codec`, input
`/workspace/voxel-gpu/region` (12 `.mca` files, 7,314 chunks, 241.50 MB
decompressed NBT, 52.59 MB region files), CUDA library
`/workspace/voxel-gpu/libpaq_cuda.so` rebuilt from `gpu/paq_cuda.cu` with
`nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC -arch=sm_120`.

Both modes ran on the same region with the same seed and search space:
16 configs per chunk, whole world, `--gpus 2`, default `VOXC_VPAQ_SEED`.
Search models use 1-16 context models, so job cost varies substantially.

## A/B results

| mode | search | config-chunk tests/min | archive | mismatches | GPU 0 util | GPU 1 util | full encode | decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **queue** (global atomic) | **55.1 s** | **127,492** | **14,092,723 B (14.09 MB)** | **0** | 97% | 84% | 191.6 s | 19.0 s |
| static (chunk ranges) | 63.6 s | 110,396 | 14,092,723 B (14.09 MB) | 0 | 99% | 98% | 198.9 s | 19.3 s |

Queue is 13.4% faster in search (55.1 s vs 63.6 s) and 15.5% higher test
throughput. Both modes select exactly the same per-chunk winners: the two
archives are byte-identical.

```
68a4f2080f6e53b874a628aee525aa930b73aee8ad9487b2040a77bb429f1080  full_queue.voxc
68a4f2080f6e53b874a628aee525aa930b73aee8ad9487b2040a77bb429f1080  full_static.voxc
```

Both archives were unpacked with GPU decode and compared chunk-by-chunk
against the original region with `voxel-codec compare`:

```
files 12, chunks 7314, NBT 241.50 MB, mismatches 0  (byte-exact)
```

## Queue work distribution and tail

117,024 jobs (7,314 chunks x 16 configs) were claimed through one host
`fetch_add` counter of logical job indices. Each device claims a batch and its
resident threads pull individual jobs with a device-local `atomicAdd` until the
batch is empty. No mutex is used and there is no `__syncthreads()` in the job
loop. Logical indices are scattered by a stride coprime with the job count so a
batch is not one contiguous run of chunks.

* Worker grid: 6,848 threads per GPU (sized from each GPU's own SM count and
  occupancy), 13,696 threads total.
* Device batch: 13,696 jobs per claim (2 jobs per resident thread); 11 host
  `fetch_add` calls in total.
* Jobs completed: GPU 0 = 62,240 (53.2%), GPU 1 = 54,784 (46.8%).
* Worker wall time: GPU 0 = 52.0 s, GPU 1 = 45.0 s.
* Cross-GPU last-wave idle: 7.0 s (GPU 1 exited while GPU 0 finished the tail).
* Worker idle from thread-busy time: reported as 0.0% on both GPUs after
  clamping (clock64 thread-time slightly exceeds `slots x wall`, so this is a
  lower bound on idle, not a precise tail measurement).
* `nvidia-smi` sampled during the search window: GPU 0 = 97%, GPU 1 = 84%.
  The static run keeps both GPUs at 99%/98% by burning them on pre-assigned
  ranges, but finishes later. The queue's lower GPU-1 number is the 7 s tail
  after it drained its share.

## Atomic overhead

* Global host counter: 11 `fetch_add` calls, 0.022 ms summed, 0.00004% of the
  55.1 s search.
* Device-local per-job claims: 178,656 `atomicAdd` calls (117,024 jobs plus the
  final empty claim per thread per batch), 0.399 us mean, 71.28 ms summed,
  0.0735% of aggregate GPU wall time.
* Tail, atomics and job distribution are printed by `pack` as
  `vpaq queue jobs`, `vpaq queue busy` and `vpaq queue atomics`.

## Reproduce

```sh
cd /workspace/voxel-codec
./scripts/ab_search.sh
```

The script packs the region in queue and static modes, unpacks each archive
with GPU decode, runs `compare` against the original region, and writes
`sha256.txt` plus per-phase logs. Raw logs are in `results/ab/`.

## Raw logs

* `results/ab/queue.log` - queue pack (search, queue metrics, archive)
* `results/ab/static.log` - static pack
* `results/ab/queue_unpack.log`, `results/ab/static_unpack.log` - GPU decode
* `results/ab/queue_compare.log`, `results/ab/static_compare.log` - mismatches
* `results/ab/sha256.txt` - archive identity
