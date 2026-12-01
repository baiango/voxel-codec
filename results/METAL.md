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

| table bits | batch | encode ns/voxel | Metal/CPU | decode ns/voxel | Metal/CPU |
|---:|---:|---:|---:|---:|---:|
| 17 | 448 | 755.8 | 4.17x | 734.6 | 4.06x |
| 16 | 448 | 685.2 | 4.12x | 667.1 | 3.85x |
| 14 | 448 | 655.5 | 4.06x | 629.7 | 3.51x |
| 17 | 256 | 769.1 | 4.23x | 744.2 | 4.11x |
| 17 | 32 | 4253.8 | 19.93x | 4285.2 | 17.54x |

Metal is slower than the CPU at every batch size tested. Small batches are much
worse because only that many chunk models can run at once; the M4 GPU has 10
cores and each chunk needs its own 1.2-9.4 MB model.

## Conclusion

Metal does not speed up voxel PAQ on M4. The serial range coder plus large
per-chunk model tables keep the GPU latency-bound, exactly as the single-thread
test showed. The backend is kept for measurement and correctness, not as a
production path.
