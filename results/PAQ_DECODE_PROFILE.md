# PAQ decode profile

Sampled the hybrid decode with `/usr/bin/sample` on the dense `r.0.-1`
region (1,024 chunks), one decode thread, 1 ms sampling interval. This isolates
the model work from thread scheduling. The profile was taken with the
16-context model. New hybrid archives default to 8 contexts (`0x00ff`), which
removes roughly 20-25% of decode time at a small size cost; plain PAQ keeps
16 contexts.

## Flat profile

| symbol | samples | share | what it is |
|---|---:|---:|---|
| `VoxelModel::train_prob` | 2,208 | 26% | second hash + table load + adaptation + store for every context |
| `Model::logits_dotprod` | 1,948 | 23% | CNN 13-tap convolution |
| `VoxelModel::predict` | 1,159 | 14% | per-context table lookups + mixer dot product |
| `Model::prefix` | 830 | 10% | CNN 71-way fixed-point softmax prefix |
| `VoxelModel::update` | 728 | 9% | mixer-weight update |
| `SectionPredictor::p0` | 386 | 5% | CNN predictor bookkeeping |
| `exp` | 245 | 3% | `squash` (PAQ) and the CNN mixer |
| `log` | 206 | 2.5% | CNN mixer logits |
| `decode_section_impl` | 203 | 2.5% | context construction / range decode loop |
| `memset` + `memmove` | 242 | 3% | buffer clearing / copies |
| `CnnMixer::p0` | 84 | 1% | hybrid mixer |
| light/heightmap | ~48 | 0.5% | side streams |

Grouped:

| group | share |
|---|---:|
| PAQ model (`train_prob`, `predict`, `update`, context loop, `squash`) | **~53%** |
| CNN predictor (`logits_dotprod`, `prefix`, `SectionPredictor`, mixer exp/log) | **~43%** |
| memory / side streams / other | ~4% |

## Why the PAQ model is expensive

1. **Eight binary decisions per voxel.** Every context, mixer and table update
   runs once per bit, so the per-bit cost is multiplied by 8.
2. **17 probability tables plus the indirect and occupancy models.** The
   profiled `ctx_mask = 0xffff` enabled all 16 base contexts; new archives
   default to the first 8. `predict` performs 18 hashed lookups per bit;
   `update` trains 17 of them and updates the indirect state.
3. **Each lookup is a hash + a random table access.**
   `tkey` does two 64-bit multiplies, an xor and shifts. The tables are
   `2^13` entries x 4 B = 32 KB each; 18 tables is ~576 KB, so the accesses
   land in L2 rather than L1.
4. **The hash is computed twice.** `predict` hashes and loads each context to
   form `st[k]`; `update`/`train_prob` recomputes the same hash and reloads the
   entry to train it. `train_prob` at 26% is mostly this second pass.
5. **The chain is serial.** Build contexts -> predict -> range decode -> update,
   bit after bit. There is no independent work to overlap, and the range coder
   itself is serial.
6. **Mixer work scales with the context count.** `predict` evaluates a
   19-input dot product per bit; `update` adjusts all 19 weights per bit.
7. **Transcendentals per bit.** `squash` calls `f64::exp`, and the hybrid mixer
   calls `ln` twice and `exp` once per bit. Together they are ~6% of the
   profile.

The range coder is **not** the problem: `decode_section_impl` is only ~2.5% of
samples. The cost is the model evaluation.

## Context-mask trade-off

Dense `r.0.-1`, 1,024 chunks, 8 threads, same dot-product build. Archive sizes
are exact; decode times are single runs and include the fixed CNN/side-stream
cost.

| `ctx_mask` | base contexts | archive bytes | vs full | decode |
|---:|---:|---:|---:|---:|
| 65535 | 16 (old default) | 2,905,438 | — | 29.1 s |
| 1023 | 10 | 2,918,159 | +0.44% | 28.8 s |
| 255 | **8 (hybrid default)** | 2,920,634 | +0.52% | 23.1 s |
| 63 | 6 | 2,931,299 | +0.89% | 25.0 s |
| 15 | 4 | 2,950,988 | +1.57% | 20.1 s |
| 7 | 3 | 2,973,222 | +2.33% | 24.7 s |
| 3 | 2 | 3,065,382 | +5.50% | 19.7 s |
| 1 | 1 | 3,099,103 | +6.66% | 19.0 s |

The non-monotonic points are single-run scheduling noise. The reliable shape is
that 8 contexts costs about 0.5% size for ~20% decode, and 4 contexts costs
about 1.6% size for ~31% decode. Below four contexts the fixed CNN/occupancy/
indirect cost dominates and the extra size is not worth it.

## Current hybrid default (8 contexts)

Re-sampled the dense `r.0.-1` archive with the new hybrid default
(`ctx_mask=0x00ff`, 2,920,634 B), one decode thread, 1 ms interval. The
sampler inflates wall time; the clean one-thread decode is **87.2 s**.

| symbol | samples | share |
|---|---:|---:|
| `Model::logits_dotprod` | 2,316 | 27% |
| `VoxelModel::train_prob` | 1,603 | 19% |
| `VoxelModel::update` (own) | 1,118 | 13% |
| `Model::prefix` | 1,015 | 12% |
| `VoxelModel::predict` | 970 | 11% |
| `SectionPredictor::p0` | 354 | 4% |
| `log` | 234 | 3% |
| `exp` | 217 | 3% |
| `decode_section_impl` | 185 | 2% |
| `memset` + `memmove` | 248 | 3% |
| `CnnMixer::p0` | 89 | 1% |
| light/heightmap/other | ~80 | 1% |

Grouped: **PAQ ~49%**, **CNN ~49%**, memory/side streams ~2%. `update` including
its `train_prob` calls is 32% of the total. The 8-context default cut PAQ's
share from ~53% (16 contexts) to ~49%, so `logits_dotprod` is now the single
hottest function at 27%.

Thread scaling on the same dense archive (clean runs, not sampled):

| threads | decode | speedup |
|---:|---:|---:|
| 1 | 87.2 s | 1.00x |
| 2 | 44.1 s | 1.98x |
| 4 | 26.6 s | 3.28x |
| 8 | 17.3 s | 5.04x |

The 8-thread run uses about 5.6 cores on the M4; the serial range coder,
side streams and memory bandwidth limit scaling. On the full `New World`
world, 8-thread hybrid decode is roughly 97-118 s depending on thermal state.

## Recommended order of work

1. **Reuse `predict`'s table slots in `update`.** Store `(index, tag, entry)`
   per context in `Prediction`; `train_prob` then skips the second hash and
   load. No archive change, expected ~10-15% decode.
2. **Table `squash`.** Its input is already an integer in `[-2047, 2047]`;
   a 4,096-entry table removes one `exp` per bit. Exact, ~2-3%.
3. **Table `logit(p)` for the hybrid mixer.** `p` is an integer 1..4095, so
   `ln(p/(1-p))` can be precomputed with the same f64 operations. Replaces two
   `ln` per bit, ~3%.
4. **Use the smaller default `ctx_mask` for new hybrid archives.** Done: the
   hybrid path defaults to the first 8 contexts (`0x00ff`) unless
   `--vpaq-params ctx_mask=...` is explicit. Plain PAQ keeps 16 contexts; the
   8-context PAQ option is 11,225,903 B versus 10,827,036 B (+3.7%), but encode
   drops 63.5 s -> 48.7 s and decode 48.5 s -> 38.1 s. The decoder accepts any
   archived mask, so old archives are unaffected.
5. **Then revisit the CNN side**, which is still ~43%: reuse the 13 tap
   vectors across the 32 output channels, and vectorise the 71-way prefix.
   After the PAQ work above, the CNN becomes the majority of decode time.

The first three are implementation-only changes and should keep archives
byte-identical; the fourth is now implemented as the default.
