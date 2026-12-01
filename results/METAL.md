# Metal voxel-PAQ benchmark (Apple M4)

Minimal Metal backend for the default voxel-PAQ model (`flags=60`):
16 neighbours + occupancy + indirect, counts/tags, u8 sections and the
cross-section below layer. One Metal thread per Minecraft chunk, model reset
per chunk, identical arithmetic to `src/vpaq.rs`.

- Device: Apple M4, 10-core GPU, unified memory
- Input: `New World/r.0.0.mca`, 454 codable chunks, 5,057 sections, 20,713,472 voxels
- CPU baseline: 10 threads
- Metal batch: 448 chunks resident at once

## Parity

Every encoded stream is byte-identical to the CPU:

- 454/454 chunks, encode parity
- Metal and CPU decode both reproduce the input indices exactly
- coded payload SHA-256 `443ea1a4d85209aa9ec100983aec0b5915be84402ad2303ee2b5c45e96895483`
- decoded indices SHA-256 `a838ebd2b6839a7abfcd3a488901a1b4aa3d21ab31499ee3215e8bc4262f5d57`

## Speed (Metal vs 10 CPU threads)

Table size sweep, 448-chunk batch, same-run CPU baseline:

| table bits | model/chunk | stream B | encode ns/voxel CPU / Metal | enc ratio | decode ns/voxel CPU / Metal | dec ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 12 | 1.2 MB | 857,768 | 192.1 / 595.3 | 3.10x | 190.1 / 578.2 | 3.04x |
| 13 | 2.4 MB | 857,296 | 196.9 / 617.6 | 3.14x | 192.6 / 606.2 | 3.15x |
| 14 | 4.7 MB | 857,592 | 184.4 / 648.8 | 3.52x | 182.7 / 632.5 | 3.46x |
| 15 | 9.4 MB | 857,505 | 186.0 / 672.2 | 3.62x | 187.3 / 655.9 | 3.50x |
| 16 | 18.9 MB | 857,448 | 187.5 / 675.1 | 3.60x | 191.7 / 663.8 | 3.46x |
| 17 | 37.7 MB | 857,987 | 202.7 / 741.0 | 3.66x | 197.8 / 722.3 | 3.65x |

Batch sweep at 2^17:

| batch | encode ratio | decode ratio |
|---:|---:|---:|
| 32 | 19.93x | 17.54x |
| 256 | 4.23x | 4.11x |
| 384 | 4.68x | 4.45x |
| 448 | 4.17x | 4.06x |

Smaller tables shrink the Metal gap (3.0x at 2^12 vs 3.7x at 2^17) because the
model no longer exceeds cache, but Metal never reaches CPU speed. Ratio spread
between runs is about ±15%, so the ordering matters more than the exact value.

Metal is slower than the CPU at every batch size tested. Small batches are much
worse because only that many chunk models can run at once; the M4 GPU has 10
cores and each chunk needs its own 1.2-9.4 MB model.

## Conclusion

Metal does not speed up voxel PAQ on M4. The serial range coder plus large
per-chunk model tables keep the GPU latency-bound, exactly as the single-thread
test showed. The backend is kept for measurement and correctness, not as a
production path.
