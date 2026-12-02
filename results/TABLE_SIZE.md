# Voxel-PAQ table-size sweep (v25)

Model: default `flags=60`, `table_shift=1`, chunk scope, `--vpaq-search 0`.
Archive size is exact bytes; tick values are wall time from `pack` / `verify`.

The encode times below include the former per-category skeleton diagnostic,
which recompressed each category separately just to print a size table. It
cost 19.8 s per small-world encode (about 20% of CPU encode and 30% of CUDA
encode) and has been removed. Decode times and archive sizes are unaffected.

The CUDA encode path now also overlaps skeleton, palette, biome and light
coding with the voxel kernel. On the loaded benchmark box that took the
small-world CUDA encode from 46.3 s to 33.9 s with the same archive; the
CPU path is unchanged because its voxel pass already uses every thread.

## Full small world (12 regions, 7,314 chunks, CPU 10 threads)

| table bits | entries | model/chunk | archive bytes | vs 2^17 | encode |
|---:|---:|---:|---:|---:|---:|
| 13 | 8,192 | 0.59 MB | **10,825,131** | **-7,975** | **50.0 s** |
| 15 | 32,768 | 2.36 MB | 10,828,138 | -4,968 | 53.7 s |
| 16 | 65,536 | 4.72 MB | 10,828,090 | -5,016 | 56.8 s |
| 17 (old default) | 131,072 | 9.44 MB | 10,833,106 | 0 | 68.5 s |

Smaller tables are both **smaller and faster** here. 2^13 beats the old default
by 7,975 B (0.074%) and 18.5 s of encode.

## Region r.0.0.mca, CPU 10 threads

| table bits | archive bytes | encode | decode |
|---:|---:|---:|---:|
| 12 | 1,106,393 | 8.6 s | 4.5 s |
| 13 | **1,105,913** | 7.4 s | 4.9 s |
| 14 | 1,106,233 | 8.4 s | 4.7 s |
| 15 | 1,106,146 | 7.1 s | 3.7 s |
| 16 | 1,106,073 | 6.5 s | 3.7 s |
| 17 | 1,106,640 | 6.6 s | 3.8 s |

All rows 0 mismatches.

## Region r.0.0.mca, CUDA (RTX 3070, one device)

| table bits | encode | decode | mismatches |
|---:|---:|---:|---:|
| 12 | 16.45 s | **9.05 s** | 0 |
| 13 | 16.49 s | **9.12 s** | 0 |
| 14 | 16.63 s | 9.31 s | 0 |
| 15 | 16.73 s | 9.24 s | 0 |
| 16 | 16.75 s | 9.46 s | 0 |
| 17 | 22.62 s | **15.05 s** | 0 |

CUDA decode drops **39%** (15.05 -> 9.05 s) from 2^17 to 2^12/2^13. The model
tables are the reset target and the residency limit: 18 tables x entries x 4 B,
so 2^17 costs 9.44 MB per chunk, 2^13 costs 0.59 MB.

## Below 2^12 (CPU size, GPU decode time)

CPU and GPU archives are byte-identical, so size comes from the CPU sweep and
the GPU sweep only contributes timing.

| table | archive bytes | vs 2^17 | GPU encode | GPU decode |
|---:|---:|---:|---:|---:|
| 2^8 | 1,155,169 | +48,529 | - | - |
| 2^9 | 1,132,637 | +26,077 | - | - |
| 2^10 | 1,118,239 | +11,599 | 16.37 s | **8.83 s** |
| 2^11 | 1,111,421 | +4,781 | 16.31 s | 8.98 s |
| 2^12 | 1,106,393 | -247 | 16.47 s | 9.08 s |
| 2^13 | 1,105,913 | -727 | 16.50 s | 9.13 s |
| 2^17 | 1,106,640 | 0 | 22.62 s | 15.05 s |

Decode is flat below 2^12: 8.83 s at 2^10 vs 9.08 s at 2^12, while the archive
costs 11.6 KB more. The knee is 2^12-2^13.

## Full small world on CUDA (RTX 3070, --threads 12, 0 mismatches)

All 7,314 codable chunks fit in one wave at every size below 2^13, so this
sweep isolates reset traffic and per-access cost rather than residency.

| table | archive bytes | vs 2^13 | GPU encode | GPU decode |
|---:|---:|---:|---:|---:|
| 2^10 | 10,950,000 (approx) | +125 KB | 61.5 s | 32.7 s |
| 2^11 | 10,881,226 | +56,095 | 61.7 s | 32.8 s |
| 2^12 | 10,831,374 | +6,243 | 61.8 s | 33.0 s |
| 2^13 | 10,825,131 | 0 | 61.9 s | 36.1 s |

Decode difference 2^13 -> 2^12 is 3.1 s and scales with the reset traffic:
7,314 chunks x 18 x entries x 4 B is 4.3 GB at 2^13 versus 2.2 GB at 2^12.
Below 2^12 it is flat (33.0 -> 32.8 -> 32.7 s) while the archive grows.

## Conclusion

2^13 is the best default for archive size (10,825,131 B, the smallest measured)
and it is the fastest CPU encode. On the full world it is 3.1 s slower to decode
on CUDA than 2^12, which costs 6,243 B (0.06%). Below 2^12 costs 50-125 KB for
under 0.3 s, so it is not worth it. Default stays 2^13; 2^12 is the speed/
size trade to use when decode time matters more than 6 KB.
