# GLM 5.4 task: 32 chunks in a GPU warp

You are GLM 5.4, acting as a senior CUDA + Rust engineer. This is a
design-review and code-generation task answered in chat. You do NOT have the
repository, a shell, or a GPU. Do not invent benchmark numbers or claim you ran
anything. Produce analysis, concrete code, and a measurement plan.

# Project

`voxel-codec` is a lossless Minecraft Anvil codec. A whole world becomes one
archive; unpacking must reproduce every decompressed chunk NBT byte for byte.
Block-state indices are coded with a voxel-aware PAQ model.

# Current GPU scheduling

Both encode and decode use one CUDA thread per Minecraft chunk:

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

Launch:

```cuda
int block = vpaq_block_threads(caps, 4, err, err_len); // 4 warps = 128 threads
vpaq_kernel<<<slots / block, block>>>(...);
```

- One slot owns one chunk model, about 0.59 MiB of PAQ tables at the default
  `table_bits = 13`.
- `vpaq_slots()` limits slots by free device memory and rounds up to a block.
- Slots are reused across waves; `__syncthreads()` is per block.
- A warp already holds 32 chunks, one per lane.
- Every chunk has 24 coded sections; palette sizes range from 1 to 75, so bits
  per voxel and per-chunk cost vary.
- Host chunks are dense `Vec`s indexed by archive position; regions are
  contiguous `(first, n)` slices.
- Decode has an optional grouping pass: it groups chunks by `VpaqParams`, pads
  each group to a warp, and can sort each group by coded stream length. Results
  are copied back by archive index, so archive bytes are unchanged.

# Measured facts (use these; do not re-measure)

World: 12 regions, 7,314 chunks, 241.50 MB decompressed NBT, 10.83 MB archive,
SHA-256:

```
e998565b603362e307196f5a27827fbe5a300c0c6345f121f1255242eec0ac98
```

- 7,314 chunks = 228 full warps + 18 lanes (229 warps).
- RTX 3060 Ti: 38 SMs, 8 GB, 9 CPU threads. RTX 3070: 46 SMs, 11 CPU threads.
- GPU decode wall: 40.5 s on the 3060 Ti; kernel about 34.3 s.
- CPU-only decode: 85.4 s on the same box, 0 mismatches.
- GPU encode wall: about 38 s; kernel about 33.6 s.
- The model is latency-bound, not bandwidth-bound.

# Already tested (do not propose these as the answer)

1. **`warps_per_block` = 1, 2, 4, 8** on the full world:

   | warps/block | 1 | 2 | 4 | 8 |
   |---|---:|---:|---:|---:|
   | encode kernel | 33.46 s | 33.69 s | 33.63 s | 34.63 s |
   | decode kernel | 34.13 s | 34.35 s | 34.35 s | 35.24 s |

   Flat within noise. Block-to-SM tail is not the limiter.

2. **`HashMap` instead of a vector**: rejected. Chunks are dense and indexed;
   a permutation is needed, not an associative lookup. A stable sort is enough.

3. **Cost ordering by coded stream length** (decode): 40.5 s -> 38.0 s
   (kernel 34.3 -> 31.7 s), byte-exact. On a 794-chunk region the difference is
   within noise. It is enabled automatically when
   `ceil(chunks / warp) > SMs`.

4. **Hybrid CPU + GPU decode** was implemented and swept after this brief:
   best CPU share 0.30 of coded bytes, full-world decode 38.3 s -> 31.0 s,
   byte-exact; 8 CPU workers is worse. Do not re-propose the basic split; only
   propose improvements (adaptive share, per-region split, or a different
   merge) that beat 31.0 s.

The current bottleneck is that 229 warps is all the independent work the
one-chunk-per-thread model provides. Repacking those warps cannot add more.

# The actual question

The author says "solve 32 chunks in a warp". The warp is already 32 chunks.
Your job is to answer the next question: **how do we get more independent warps
or make each warp finish sooner without changing existing archive bytes?**

Evaluate these, in order of expected value:

1. **Hybrid CPU + GPU decode.** Implemented and measured; do not re-propose
   the basic split. Only propose improvements: an adaptive share, per-region
   splitting, or a different merge that beats 31.0 s on the 3060 Ti.
   For reference, GPU and CPU rates are 181 and 86 chunks/s, and fixed
   post-decode work is about 6 s.
2. **Persistent warp-claim kernel.** A warp atomically claims 32 jobs, lanes
   process them, outputs scatter by archive index. Heavy warps claim first.
   This can only fix SM imbalance, not add warps. Is it worth it given that
   block-size changes are flat? Give a bound and the code if yes.
3. **Intra-chunk parallelism.** One warp per chunk, using the 24 sections as
   lanes, would create ~7,300 warps instead of 229. The model is serial across
   sections today, so this requires independent per-section state and a format
   change. Quantify the likely compression cost and design the smallest
   byte-compatible version, if one exists. Treat this as a separate option, not
   a scheduling tweak.
4. **Reduce serial work per chunk.** Shorter dependent-load chains, table
   layout, or hot-set caching. Only propose this if you can name the exact
   inner-loop change.

# What I need from you

1. **Diagnosis.** Given the measured data, what is the best remaining lever and
   why? Be explicit about the ceiling imposed by 229 warps.
2. **Design.** Pick one primary design (hybrid, claim, or section-parallel),
   and say why the others lose.
3. **Code.** Show concrete Rust/CUDA changes:
   - `src/codec.rs`: splitting/merging, ordering, launch inputs;
   - `gpu/paq_cuda.cu`: kernel or launch changes;
   - `src/gpu.rs`: only if the FFI changes.
   Use full replacement functions or unified diffs. Keep the existing names
   and style.
4. **Correctness.** Explain why decoded NBT and encoded archive bytes do not
   change. If a design changes the format, say so explicitly and isolate it.
5. **Expected effect.** Give a reasoned bound and a measurement plan. Do not
   claim numbers you did not measure.
6. **Risks.** Divergence, memory, slot lifetime, synchronization, determinism,
   and failure modes.

# Hard constraints

- Lossless: existing archives must decode to the same bytes.
- Do not change the PAQ model, range coder, or archive format to solve a
  scheduling problem unless that is the explicitly chosen option.
- No silent clamps or fallbacks; invalid parameters fail loudly.
- No hardcoded device constants: warp size, SM count, and memory come from
  runtime device properties.
- Keep CPU and GPU output byte-identical.
- Do not use a `HashMap` where a dense array or permutation is correct.
- Do not propose block-size or occupancy changes as the main fix; they are
  measured flat.
- Do not claim a speedup without a measurement plan.

# Output format

```
## Diagnosis
## Recommended design
## Code changes
## Correctness argument
## Expected effect and measurement plan
## Risks
```

Keep the answer focused on getting more independent work out of the GPU, not
on restating that a warp has 32 lanes.
