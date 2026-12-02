You are Qwen4 Max, acting as a senior CUDA + Rust engineer. This is a
design-review and code-generation task answered in chat. You do NOT have the
repository, a shell, or a GPU. Do not invent benchmark numbers or claim you ran
anything. Produce analysis, a concrete design, and code that a human can apply.

# Project

`voxel-codec` is a lossless Minecraft Anvil codec. A whole world becomes one
archive; unpacking must reproduce every decompressed chunk NBT byte for byte.
Block-state indices are coded with a voxel-aware PAQ model. On the GPU, the
current design is one CUDA thread per Minecraft chunk.

# Current GPU execution

From `gpu/paq_cuda.cu`, both encode and decode look like this:

```cuda
__global__ void vpaq_decode_kernel(..., int n_chunks, ..., int slots_total) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint64_t wave = 0; wave < (uint64_t)n_chunks; wave += slots_total) {
        uint64_t job = wave + slot;
        if (job < (uint64_t)n_chunks) {
            // one complete chunk model + range decoder in this thread
            // a = chunk_sec[job], b = chunk_sec[job + 1]
        }
        __syncthreads();
    }
}
```

The encode kernel (`vpaq_kernel`) has the same shape and calls
`vpaq_encode_chunk` for one chunk.

Launch parameters:

```cuda
int block = vpaq_block_threads(caps, 4, err, err_len); // 4 warps = 128 threads
// slots = min(memory-limited slots, n_chunks rounded up to block)
vpaq_kernel<<<slots / block, block>>>(...);
```

Each slot owns one chunk model:

- ~0.59 MiB of PAQ tables at the default `table_bits = 13`
- 18 context tables plus weights/APM/match state
- `vpaq_slots()` limits slots by free device memory (60% of free memory) and
  rounds up to a whole block
- slots are reused across waves; `__syncthreads()` is per block

Host side:

- chunks are stored in dense `Vec`s indexed by archive position;
- each region stores `(first_chunk, n_chunks)`, so a region is a contiguous
  slice, not a lookup;
- decode has an optional grouping pass: if per-chunk `VpaqParams` differ and
  `VOXC_GPU_GROUP != 0`, it sorts chunks by model configuration and pads each
  configuration group to a whole warp. With the default archive all chunks
  share one configuration, so this pass is skipped.

Data layout is already "one chunk per lane". A warp holds 32 chunks.

# Measured facts (do not re-measure; use these)

Benchmark world: 12 regions, 7,314 chunks, 241.50 MB decompressed NBT,
10.83 MB archive, SHA-256:

```
e998565b603362e307196f5a27827fbe5a300c0c6345f121f1255242eec0ac98
```

- all 7,314 chunks have exactly 24 coded sections;
- palette sizes range from 1 to 75 entries;
- 7,314 chunks = 228 full warps + 18 lanes (one partial warp at the end);
- 4-warp blocks => 58 blocks;
  - RTX 3070 (46 SMs): 12 SMs x 2 blocks (8 warps), 34 SMs x 1 block (4 warps)
  - RTX 3060 Ti (38 SMs): 20 SMs x 2 blocks (8 warps), 18 SMs x 1 block (4 warps)
- 1-warp blocks => 229 blocks;
  - RTX 3070: 4-5 warps/SM
  - RTX 3060 Ti: 6-7 warps/SM
- current GPU decode wall is about 37 s on the 3070 (11 workers), voxel stage
  about 34 s; CUDA encode is about 34 s after overlapping side streams.
- the model is latency-bound, not bandwidth-bound; more warps/SM hide latency.

# Already tested on an RTX 3060 Ti (38 SMs, 9 threads)

`warps_per_block` was swept 1, 2, 4, 8 on the full 7,314-chunk world. Kernel
times (the launch parameter was the only change; archive SHA unchanged):

| warps/block | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| encode kernel | 33.46 s | 33.69 s | 33.63 s | 34.63 s |
| decode kernel | 34.13 s | 34.35 s | 34.35 s | 35.24 s |

That is flat within noise. Block-to-SM tail is NOT the limiter, and simply
changing the block size is not an acceptable answer. Any packing proposal must
explain how it beats these measurements.

A rough cost model (sum of `4096 * log2(palette_size)` per chunk) gives
max/mean chunk cost 2.83. Randomly assigning whole chunks to the 38 SMs gives
a worst-SM/mean of 1.13; perfect greedy balancing gives 1.001. So even perfect
cost-aware balancing is bounded to roughly 10%, and warp-level packing is
further bounded by the heaviest chunk. The real lever is the number of
independent warps or the serial work per chunk, not repacking the same 229
warps.

CPU-only decode on the same box is 85.4 s (9 threads, 0 mismatches); GPU decode
is 40.5 s. The hybrid split was implemented and swept: best CPU share 0.30 of
coded bytes gives 31.0 s, byte-exact; 8 workers is worse. Only improvements
(adaptive share, per-region split, different merge) are worth proposing now.

Cost ordering by actual coded stream length was also tested. On the full world
it reduced decode from 40.5 s to 38.0 s (kernel 34.3 s to 31.7 s), byte-exact.
On a single 794-chunk region the difference is within noise (11.2-11.7 s), so
it is enabled only when `ceil(chunks / warp) > SMs`. The atomic-claim variant
has not been tested.

# The idea to evaluate

The author's words: "put the chunks in a HashMap instead of a vector" and
"fit 32 chunks in a GPU warp".

Interpret this as a scheduling question, not a literal data-structure request:

1. A warp already has 32 chunks (one per lane). The only partial warp is the
   final one (18/32 lanes).
2. The visible imbalance is blocks-to-SMs: 58 blocks over 46 or 38 SMs.
3. Work per chunk is not uniform: 24 sections each, but palette sizes 1-75
   change the bits per voxel.
4. A HashMap may be a poor way to form warp batches (hashing, allocation,
   nondeterministic iteration). A dense bucket array / counting sort may be
   better. Evaluate this honestly.

# What I need from you

1. **Diagnosis.** Is the real limit total warp count, block/SM tail, per-warp
   work variance, memory-driven slots, or something else? Where exactly are
   lanes or SMs idle today?
2. **Design.** Propose how to make each warp carry 32 useful chunks and how to
   distribute warps over SMs. Do NOT retest `warps_per_block` alone; it is
   already flat. Consider instead:
   - packing chunks into warps by model configuration and/or estimated cost,
     then balancing warps across SMs (upper bound about 10%);
   - merging or padding the final partial warp;
   - persistent grid-stride / atomic-claim scheduling vs static slots;
   - whether grouping by palette size or estimated bits helps;
   - decoding disjoint chunk sets on CPU and GPU concurrently, which raises
     the number of independent warps without a format change;
   - whether intra-chunk parallelism is possible without changing the archive
     format (the model is serial across sections, so assume it is not unless
     you can prove byte-identical output).
3. **Code.** Show concrete changes for the relevant functions:
   - `src/codec.rs`: host-side ordering/grouping, launch inputs, result copy;
   - `gpu/paq_cuda.cu`: kernel and launch changes;
   - `src/gpu.rs`: only if the FFI changes.
   Use full replacement functions or unified diffs. Keep names and style
   consistent with the snippets above.
4. **Correctness.** Explain why the output archive bytes do not change:
   one model per chunk, same stream per chunk, same parameter/stream order.
   If a proposal changes the format, say so and treat it as a separate option.
5. **Expected effect.** Give a reasoned estimate or bound, not a fabricated
   measurement. State what would need to be timed on the GPU to confirm it.
6. **Risks.** Divergence, padding waste, slot memory, `__syncthreads()`,
   occupancy, determinism, and any failure modes.

# Hard constraints

- Lossless: existing archives must decode to the same NBT bytes.
- Do not change the PAQ model, range coder, or archive format to solve a
  scheduling problem.
- Do not add silent clamps or fallbacks; invalid parameters must fail loudly.
- Do not hardcode device constants: warp size, SM count, and memory come from
  runtime device properties.
- Keep CPU and GPU output byte-identical.
- Avoid a `HashMap` unless the access pattern genuinely needs one; justify it.
- Do not claim a speedup without a measurement plan.

# Output format

Use these sections:

```
## Diagnosis
## Recommended design
## Code changes
## Correctness argument
## Expected effect and measurement plan
## Risks
```

Keep the answer focused on scheduling and byte-exactness.
