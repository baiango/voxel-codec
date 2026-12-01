# Voxel-PAQ search candidate statistics: r.0.0.mca

Run date: 2026-12-01. Host: Apple M4, 10 logical cores, 16 GB. This host has no
CUDA device or `libpaq_cuda`, so the measurement uses the new
`voxel-codec search` command: the same deterministic `search_configs(seed)`
candidate set as the CUDA search, encoded on the CPU. It never writes an
archive, so the default model and archive version are unchanged.

Scope: one region file only, `worlds/New World/dimensions/minecraft/overworld/region/r.0.0.mca`
(794 chunks, 25.96 MB decompressed NBT). **The full-region run was stopped and
its partial output discarded. Do not run full/large-world benchmarks until all
CPU-only models are ported to CUDA.**

```sh
target/release/voxel-codec search \
  "worlds/New World/dimensions/minecraft/overworld/region/r.0.0.mca" \
  --vpaq-search 32 --threads 10 \
  --search-csv results/search/r00_32.csv
```

## Summary

| input | chunks | candidates | searched | config-chunk tests | search | candidate wins | final per-chunk winners |
|---|---:|---:|---:|---:|---:|---|---|
| `r.0.0.mca` | 794 | 32 | 794/794 | 25,408 | 92.2 s | id 0 (flags 60) 792; id 15 (flags 205) 2 | id 0 694; baseline (flags 60, table 2^17) 98; id 15 2 |

The seed is the default `0x5eed1234`. Candidate 0 is the search baseline config:
`flags=60`, `table_bits=14`, `ctx_mask=0xffff`, `table_shift=1`,
`weight_shift=13`, `weight_init=8192`. The fixed pack baseline is
`flags=60`, `table_bits=17`, `ctx_mask=0xffff`, `table_shift=1`,
`weight_shift=13`, `weight_init=8192`; it wins the 98 chunks where the tuned
stream is not smaller, exactly as the pack fallback does.

`cpu_only` means `flags & CPU_ONLY_FLAGS != 0`, where
`CPU_ONLY_FLAGS = MATCH | SSE2 | GRAD | BLOCK_CLASS | HIST`
(`64 | 128 | 256 | 512 | 1024`). `voxel-codec search` deliberately does not mask
these bits, so the CPU-only models are measured. The CUDA search in
`pack --gpu-lib` still masks them before calling the kernels.

## Candidates

| id | kind | flags | table_bits | ctx_mask | table_shift | weight_shift | weight_init | coded bytes | wins |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| 0 | gpu | 60 | 14 | 0xffff | 1 | 13 | 8192 | 859,292 | 792 |
| 1 | cpu-only | 1880 | 15 | 0x2010 | 5 | 12 | 8192 | 1,118,116 | 0 |
| 2 | cpu-only | 910 | 14 | 0x3998 | 3 | 15 | 1024 | 1,021,864 | 0 |
| 3 | cpu-only | 1984 | 15 | 0xdada | 3 | 10 | 512 | 1,086,104 | 0 |
| 4 | cpu-only | 321 | 15 | 0xffff | 2 | 13 | 1024 | 896,544 | 0 |
| 5 | cpu-only | 1546 | 13 | 0x008e | 1 | 12 | 24576 | 1,141,576 | 0 |
| 6 | cpu-only | 760 | 15 | 0xc714 | 2 | 9 | 24576 | 1,172,641 | 0 |
| 7 | cpu-only | 2047 | 14 | 0xfbfe | 6 | 16 | 8192 | 1,508,625 | 0 |
| 8 | cpu-only | 626 | 14 | 0x2000 | 7 | 15 | 16384 | 1,524,154 | 0 |
| 9 | cpu-only | 201 | 15 | 0xd891 | 4 | 10 | 512 | 1,010,466 | 0 |
| 10 | cpu-only | 619 | 15 | 0x0f57 | 6 | 16 | 4096 | 1,311,969 | 0 |
| 11 | cpu-only | 89 | 13 | 0xffff | 2 | 9 | 4096 | 1,248,461 | 0 |
| 12 | cpu-only | 1129 | 15 | 0x379d | 3 | 16 | 2048 | 996,673 | 0 |
| 13 | cpu-only | 1062 | 14 | 0x0480 | 4 | 14 | 49152 | 1,696,138 | 0 |
| 14 | cpu-only | 1054 | 15 | 0xffbf | 4 | 14 | 32768 | 2,109,016 | 0 |
| 15 | cpu-only | 205 | 13 | 0x8ce2 | 2 | 12 | 16384 | 881,761 | 2 |
| 16 | cpu-only | 821 | 13 | 0xddfe | 4 | 15 | 8192 | 1,013,449 | 0 |
| 17 | gpu | 33 | 15 | 0x4c04 | 7 | 16 | 49152 | 1,954,785 | 0 |
| 18 | cpu-only | 1018 | 15 | 0x4004 | 5 | 16 | 8192 | 1,338,932 | 0 |
| 19 | cpu-only | 1922 | 14 | 0xff3f | 2 | 15 | 12288 | 1,193,729 | 0 |
| 20 | gpu | 63 | 15 | 0x7ffe | 7 | 10 | 12288 | 1,132,422 | 0 |
| 21 | cpu-only | 1242 | 15 | 0xffff | 1 | 13 | 49152 | 1,254,464 | 0 |
| 22 | cpu-only | 1926 | 13 | 0x4023 | 7 | 16 | 32768 | 2,996,156 | 0 |
| 23 | cpu-only | 470 | 14 | 0xabea | 7 | 12 | 16384 | 1,210,684 | 0 |
| 24 | cpu-only | 1134 | 13 | 0x18e4 | 6 | 12 | 2048 | 1,292,671 | 0 |
| 25 | cpu-only | 1896 | 15 | 0x186b | 1 | 14 | 49152 | 1,365,558 | 0 |
| 26 | cpu-only | 1678 | 15 | 0x50c7 | 6 | 16 | 512 | 1,975,425 | 0 |
| 27 | cpu-only | 1316 | 14 | 0x500c | 2 | 10 | 512 | 1,063,546 | 0 |
| 28 | cpu-only | 1166 | 15 | 0xffdf | 6 | 10 | 32768 | 1,141,125 | 0 |
| 29 | cpu-only | 1121 | 15 | 0xb41e | 5 | 16 | 32768 | 1,430,345 | 0 |
| 30 | cpu-only | 1607 | 14 | 0x8bfc | 5 | 13 | 32768 | 1,484,333 | 0 |
| 31 | cpu-only | 1253 | 15 | 0x9d7f | 5 | 13 | 4096 | 1,048,380 | 0 |

## Final per-chunk winner distribution

| candidate | flags | table_bits | ctx_mask | table_shift | weight_shift | weight_init | chunks |
|---:|---:|---:|---|---:|---:|---:|---:|
| 0 | 60 | 14 | 0xffff | 1 | 13 | 8192 | 694 |
| baseline | 60 | 17 | 0xffff | 1 | 13 | 8192 | 98 |
| 15 | 205 | 13 | 0x8ce2 | 2 | 12 | 16384 | 2 |

Total: 794 chunks.

## Exact flag combinations that never won

30 of 32 candidates never won. Exact `flags` values of those candidates:

```
33, 63, 89, 201, 321, 470, 619, 626, 760, 821, 910, 1018, 1054, 1062,
1121, 1129, 1134, 1166, 1242, 1253, 1316, 1546, 1607, 1678, 1880, 1896,
1922, 1926, 1984, 2047
```

Candidate ids that never won: 1-14, 16-31 (everything except 0 and 15).

The only winning candidate flags were `60` (candidate 0: 792 search wins,
694 final chunks) and `205` (candidate 15: 2 search wins, 2 final chunks).
The fixed baseline (`flags=60`, `table_bits=17`) also took 98 final chunks.

## Flag-bit presence, not an ablation

This table counts how many of the 32 candidate flag values contained each bit
and how many candidate wins those candidates accumulated. The random search
changes every parameter at once, so a zero here is evidence about these
specific candidates, not proof that the model is never useful in a different
parameter combination.

| flag bit | value | candidates containing it | candidate wins in total | any candidate won |
|---|---:|---:|---:|---|
| `APM` | 1 | 13 | 2 | yes |
| `CLASS_MIX` | 2 | 17 | 0 | no |
| `COUNT` | 4 | 16 | 794 | yes |
| `TAG` | 8 | 19 | 794 | yes |
| `INDIRECT` | 16 | 12 | 792 | yes |
| `OCC` | 32 | 16 | 792 | yes |
| `MATCH` | 64 | 19 | 2 | yes |
| `SSE2` | 128 | 14 | 2 | yes |
| `GRAD` | 256 | 12 | 0 | no |
| `BLOCK_CLASS` | 512 | 15 | 0 | no |
| `HIST` | 1024 | 18 | 0 | no |

## GPU-compatible subset

Only candidates 0, 17 and 20 are GPU-compatible (`flags & CPU_ONLY_FLAGS == 0`):

| id | flags | wins |
|---:|---:|---:|
| 0 | 60 | 792 |
| 17 | 33 | 0 |
| 20 | 63 | 0 |

In this search, the GPU-compatible flags `33` (APM + OCC) and `63` (all six GPU
flags) never won, while `60` did. The real CUDA search masks the CPU-only bits
of every candidate, so its actual candidate set and winners must be measured on
a CUDA host with `--search-csv`; no CUDA host was available here.

## Pruning candidates (measurement only)

Do not remove models or change `DEFAULT_FLAGS` from this result. It is a
single-region, 32-candidate random search and not a controlled ablation. It does
show that, among these 32 candidates, the 30 flag values listed above never win
and are the first candidates to drop from a larger search sweep on a CUDA host.
The CPU-only bits `GRAD` (256), `BLOCK_CLASS` (512) and `HIST` (1024), and the
GPU bit `CLASS_MIX` (2), appear only in zero-win candidates here.

Raw data: [`results/search/r00_32.csv`](search/r00_32.csv) and the terminal log
[`results/search/r00_32.log`](search/r00_32.log).
