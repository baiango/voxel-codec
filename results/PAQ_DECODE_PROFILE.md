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

Dense `r.0.-1`, 1,024 chunks, 8 threads, **current build**. Archive sizes are
exact; decode times are best-of-two runs because the machine is thermally
noisy.

| `ctx_mask` | base contexts | archive bytes | vs 16 | decode |
|---:|---:|---:|---:|---:|
| 65535 | 16 | 2,905,438 | — | 14.5 s |
| 1023 | 10 | 2,918,159 | +0.44% | — |
| 255 | **8 (hybrid default)** | 2,920,634 | +0.52% | 12.2 s |
| 63 | 6 | 2,931,299 | +0.89% | 11.3 s |
| 15 | 4 | 2,950,988 | +1.57% | 11.6 s |
| 7 | 3 | 2,973,222 | +2.33% | — |
| 3 | 2 | 3,065,382 | +5.50% | — |
| 1 | 1 | 3,099,103 | +6.66% | 10.7 s |

The earlier pre-optimization measurements were 29.1/23.1/20.1 s for 16/8/4
contexts. After the slot/table/prefix/conv changes, the fixed CNN and
side-stream cost is a larger share, so reducing contexts buys less: **16 to 8
is still worth it (~16% decode for +0.52% size), but 8 to 4 is only ~5% on the
dense region for +1.04% size.** The 8-context default remains the sweet spot.

Full `New World`, current build:

| contexts | archive bytes | decode, 8 threads |
|---:|---:|---:|
| 16 | 9,994,247 | 58.8–62.8 s |
| **8 (default)** | **10,010,548** | **48.2–53.0 s** |
| 4 | 10,051,966 | 56.2 s (single run) |

On the full world, 8 contexts is ~15–20% faster than 16 for **+0.16%** size.
Four contexts costs another +0.41% but did not clearly beat 8 in the noisy
full-world runs. So the default stays at 8; dropping to 4 is no longer an
attractive trade.

## Current hybrid default (8 contexts, after optimizations)

Re-sampled the dense `r.0.-1` archive after three implementation changes:
packed `(index, tag, entry)` slots reused by `update`, 4,096-entry
`squash`/`logit` tables, `local_prefix` computing only the palette's global
tokens, and four output channels per convolution group. One decode thread,
1 ms interval; the clean one-thread decode is **50.5 s** (was 87.2 s).

| symbol | samples | share |
|---|---:|---:|
| `Model::logits_dotprod` | 2,512 | 30% |
| `VoxelModel::predict` | 2,094 | 25% |
| `VoxelModel::update` | 1,672 | 20% |
| `Model::local_prefix` | 767 | 9% |
| `decode_section_impl` | 328 | 4% |
| `exp` | 266 | 3% |
| `SectionPredictor::p0` | 240 | 3% |
| `memset` + `memmove` | 299 | 3.5% |
| `CnnMixer::p0` | 101 | 1% |
| light/heightmap/other | ~150 | 2% |

Grouped: **PAQ ~51%**, **CNN ~44%**, memory/side streams ~5%. `train_prob` is
now inlined into `update`, so it no longer appears separately; the `predict`
share includes the slot hashing. The profile is flatter than before: the
largest item is still the CNN convolution at 30%, followed by PAQ `predict`
and `update`.

Thread scaling on the same dense archive (clean runs, not sampled):

| threads | decode | speedup |
|---:|---:|---:|
| 1 | 50.5 s | 1.00x |
| 2 | 26.7 s | 1.89x |
| 4 | 16.8 s | 3.00x |
| 8 | 11.47 s | 4.40x |

On the full `New World` world, the same build encodes in **78.3 s** and
decodes in **42.7 s** with 8 threads, byte-exact and with the same
10,010,548-byte archive.

A single-thread sample of the full `New World` decode has the same shape:
`logits_dotprod` 29%, `predict` 26%, `update` 19%, `local_prefix` 8.5%,
`decode_section_impl` 4%, memory/side streams ~6%. Grouped: **PAQ ~52%**,
**CNN ~43%**, other ~5%. The dense region is therefore a good proxy for the
full-world hot path; it just has a higher share of coded voxels.

### Hash cost

Dense `r.0.-1` has 12,634 coded sections = 413,990,912 bits. The clean
one-thread decode is 50.5 s, or **122 ns/bit**. Microbenchmark
(`bench_paq_hash`, release, hot tables):

| operation | time |
|---|---:|
| `tkey` hash alone | **0.8-1.0 ns** |
| `tkey` + table load + stretch (`prob_input`) | **1.1-1.4 ns** |
| `predict`, 1 context + mixer + squash | 17-25 ns |
| `predict`, 8 contexts, default flags | 36-41 ns |

The hybrid does about **10 hashes per bit** (8 contexts + occupancy +
indirect), roughly **8-10 ns/bit**, or **6-9% of decode** and about **20-25%
of `predict`**. The hash is not the bottleneck: it is two 64-bit multiplies
(~3-4 cycles), and the table load is mostly hidden. The fixed 30-input
mixer/`Prediction` bookkeeping is 17-25 ns/bit, and occupancy + indirect add
another ~10-17 ns/bit. That is where further PAQ work would pay.

The hash microbenchmark is kept as an ignored test:

```text
cargo test --release --lib bench_paq_hash -- --ignored --nocapture
```

### Why not CRC32 or xxHash?

Measured on the same single-`u64` lookup:

| hash | time |
|---|---:|
| current `tkey` | **0.73-0.83 ns** |
| hardware CRC32C | **0.54-0.58 ns** |
| xxHash64, 8-byte short path | **1.33-1.60 ns** |

CRC32C is ~1.3-1.5x faster; xxHash64 is about **2x slower**. Neither was
adopted.

**CRC32C** is faster, but it is hardware-specific and linear over GF(2), and
the hash determines the table slot: using it would require a new archive
version or hash-mode, a software fallback, and re-encoding. The end-to-end win
is only ~2%.

**xxHash64** is portable, so the cross-platform objection does not apply, but
it is slower here because it is designed for long byte streams: the 8-byte
short path still runs the round, the `rotl(27)` update, and the avalanche
(5 multiplies, 2 rotates, several xors). It would also change every table slot
and therefore require a new archive version. XXH3 is the short-input variant;
it was not benchmarked, but the current two-multiply mix is already ~0.8 ns, so
there is little room for a meaningful end-to-end gain.

The multiplicative `tkey` is already near the minimum for a single packed
integer, is portable, and keeps every archive byte-compatible. A CRC32C or
xxHash hash-mode could be added as a new archive version if the ~2% is worth
the format and re-encoding cost, but it is not a drop-in change.

### PAQ per-bit breakdown

Microbenchmark of `predict` and `predict+update` on the same dense context
pattern (8 contexts, default flags unless noted):

| operation | time |
|---|---:|
| `tkey` hash | 0.82-0.87 ns |
| `tkey` + table load + stretch | 1.22-1.26 ns |
| `predict`, 1 context | 15.9-16.0 ns |
| `predict`, 8 contexts, flags=0 | 22.1-22.3 ns |
| `predict`, 8 contexts, default flags | 21.3-22.0 ns |
| `update`, 1 context | 11.9-12.5 ns |
| `update`, 8 contexts, flags=0 | 17.3-18.8 ns |
| `update`, 8 contexts, default flags | 20.7-21.2 ns |

`predict(1)` is almost entirely fixed cost: the 30-input mixer dot, `squash`,
and `st`/`slots` bookkeeping. Each extra context adds only ~0.9 ns; each table
training adds ~0.8 ns. Occupancy + indirect add ~3-4 ns to `update`.

So the PAQ cost is roughly:

| component | per bit |
|---|---:|
| fixed mixer / `Prediction` / `st`+`slots` bookkeeping | ~28 ns |
| 8 context hashes + table loads/stretch | ~7-10 ns |
| 8 table trainings (slot-cached) | ~6-7 ns |
| occupancy + indirect | ~3-4 ns |

The fixed mixer and per-bit bookkeeping are the largest PAQ component, not the
hash or the context tables. That is also why the active-input list did not
help: the constant 30-element loop is already unrolled, and shrinking it
dynamically added more overhead than the zero multiplies it removed.

### Negative result: active-input mixer

I tried precomputing `active: [u8; NIN]` from `ctx_mask`/flags and looping over
`active[..n_active]` in both `predict`'s dot product and `update`'s weight
update. It is exact — inactive `st` entries are zero and their weights never
change — and it slightly improved the isolated `predict` microbenchmark, but it
regressed real decode:

| threads | fixed 30-input loop | active list |
|---:|---:|---:|
| 1 | 51.2 s | 51.7 s |
| 8 | 10.65 s | 11.15 s |

LLVM fully unrolls/vectorizes the constant 30-element loop; the active list
adds an index load per iteration and blocks that unrolling. The inactive terms
are cheap zero multiplies. Reverted.

### Negative result: scratch reuse

I also tested a reusable per-section `Prediction` scratch with
`predict_into`/`update_with` and an APM guard, avoiding the per-bit
`Prediction` move and re-zeroing. It was exact — the dense hybrid and full
PAQ16 archives stayed byte-identical — and it skipped the decode-only APM work
for the default flags. A/B decode was within noise: at 8 threads the scratch
was ~1.5% faster in one pair (10.35 -> 10.27 s), while the 1-thread runs were
mixed and strongly thermal-dependent. Encode A/B was dominated by the same
variance (23–34 s for both binaries). Reverted; the compiler already manages
the fixed arrays well, and the complexity is not justified by the measured
gain.

## Recommended order of work

1. **Reuse `predict`'s table slots in `update`.** Done. Full-world plain-PAQ
   encode fell from 63.5 s to 40.3 s and decode from 48.5 s to 25.5 s; the
   archive stayed byte-identical.
2. **Table `squash`.** Done: its input is an integer in `[-2047, 2047]`.
3. **Table `logit(p)` for the hybrid mixer.** Done: `p` is an integer 1..4095,
   so the two `ln` calls per bit are lookups with the same f64 values.
4. **Use the smaller default `ctx_mask` for new hybrid archives.** Done: the
   hybrid path defaults to the first 8 contexts (`0x00ff`) unless
   `--vpaq-params ctx_mask=...` is explicit. Plain PAQ keeps 16 contexts; the
   8-context PAQ option is 11,225,903 B versus 10,827,036 B (+3.7%) and remains
   available for a faster stream. The decoder accepts any archived mask, so old
   archives are unaffected.
5. **CNN side.** Done for the convolution (four output channels per group, so
   each tap's embedding is loaded once per four rows) and the prefix
   (`local_prefix` computes only the palette's global tokens). The CNN is now
   ~44% of decode; further wins would need a structurally cheaper conv or a
   batched decode.

The first three changes are implementation-only and kept archives
byte-identical; the fourth is the hybrid default.
