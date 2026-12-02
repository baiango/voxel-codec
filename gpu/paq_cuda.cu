// CUDA voxel-PAQ encoder, decoder and configuration search for the voxel
// codec.
//
// One CUDA thread owns one Minecraft chunk and runs the bitwise coder
// sequentially, exactly like the CPU implementation. Parallelism comes from
// many independent chunks (and, for the search, many configurations), not from
// parallelising a single arithmetic coder (which is inherently serial). Each
// thread gets its own model tables in GPU global memory; a wave of jobs resets
// those tables, then all threads encode.
//
// The C ABI is consumed by src/gpu.rs. Encode and decode are bit-identical to
// src/vpaq.rs, so either side can read the other's streams. Light residuals
// and the Huffman/box experiments always run on the CPU.

#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

static std::vector<int16_t> make_stretch();
static std::vector<int16_t> make_squash();

struct RangeCounter {
    uint64_t low;
    uint32_t range;
    uint64_t cache_size;
    uint64_t bytes;
    uint8_t cache;
    uint8_t* out;
    /// Hard output limit. Zero-length or oversized streams set `*overflow`
    /// instead of writing past the buffer. The sentinel capacity means the
    /// existing PAQ paths keep writing unchecked.
    uint64_t cap;
    int* overflow;

    __host__ __device__ void init(uint8_t* sink) {
        low = 0;
        range = 0xFFFFFFFFu;
        cache_size = 1;
        bytes = 0;
        cache = 0;
        out = sink;
        cap = ~0ULL;
        overflow = nullptr;
    }

    __host__ __device__ void init_capped(uint8_t* sink, uint64_t limit, int* fail) {
        init(sink);
        cap = limit;
        overflow = fail;
    }

    __host__ __device__ void shift_low() {
        if ((uint32_t)low < 0xFF000000u || (low >> 32) != 0) {
            uint8_t carry = (uint8_t)(low >> 32);
            uint8_t temp = cache;
            do {
                if (out) {
                    if (bytes < cap) {
                        out[bytes] = (uint8_t)(temp + carry);
                    } else if (overflow) {
                        *overflow = 1;
                    }
                }
                bytes++;
                temp = 0xFF;
            } while (--cache_size != 0);
            cache = (uint8_t)(low >> 24);
        }
        cache_size++;
        low = (low & 0x00FFFFFFu) << 8;
    }

    __host__ __device__ void encode(int bit, int prob0) {
        if (prob0 < 1) prob0 = 1;
        if (prob0 > 4095) prob0 = 4095;
        uint32_t bound = (range >> 12) * (uint32_t)prob0;
        if (bit == 0) {
            range = bound;
        } else {
            low += bound;
            range -= bound;
        }
        while (range < (1u << 24)) {
            range <<= 8;
            shift_low();
        }
    }

    __host__ __device__ void finish() {
        for (int i = 0; i < 5; i++) shift_low();
    }
};

__device__ __forceinline__ int dclamp(int x, int lo, int hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

// ---------------------------------------------------------------- voxel PAQ
// One thread per Minecraft chunk. Contexts are the actual left/below/back
// voxels and the row run length, exactly like src/vpaq.rs. The parameter block
// is shared with the Rust model so the GPU can search configurations and the
// CPU can decode any stream the GPU writes.

// Every layout constant comes from src/layout.rs through this generated
// header, so the Rust model and these kernels cannot drift apart.
#include "vpaq_layout.h"

// CUDA-side tuning. These describe this kernel's scheduling, not the model
// layout, so Rust does not need them.
static constexpr int VPAQ_PACKING_WARP = 32;
static constexpr int VPAQ_QUEUE_BATCH = 2;
static constexpr int VPAQ_CLASS_STRIDE = VPAQ_SECTION_CLASSES;
static constexpr int VPAQ_FLAG_MIX = VPAQ_FLAG_CLASS_MIX;
static constexpr int VPAQ_SEARCH_FLAGS =
    VPAQ_FLAG_COUNT | VPAQ_FLAG_TAG | VPAQ_FLAG_INDIRECT | VPAQ_FLAG_OCC;

// Layout hash of the generated header. Rust compares it at load time so a
// library built from a different `src/layout.rs` is rejected instead of
// producing wrong streams.
extern "C" unsigned long long vpaq_layout_hash_cuda(void) {
    return VPAQ_LAYOUT_HASH;
}

// Parameter block shared with `VpaqParams` in src/vpaq.rs.
struct VpaqParamsC {
    int table_bits;
    int ctx_mask;
    int table_shift;
    int weight_shift;
    int weight_init;
    int flags;
};

__device__ __forceinline__ uint64_t vpaq_key(int slot, uint64_t ctx, uint32_t prefix) {
    uint64_t key = ctx ^ ((uint64_t)(slot + 1) * 0x9E3779B97F4A7C15ULL);
    key ^= (uint64_t)prefix * 0xC2B2AE3D27D4EB4FULL;
    return key * 0x9E3779B97F4A7C15ULL;
}

__device__ __forceinline__ uint32_t vpaq_tag(uint64_t key) {
    return (uint32_t)((key >> 44) & VPAQ_TAG_MASK);
}

__device__ __forceinline__ uint32_t vpaq_make_entry(int prob, uint32_t count, uint32_t tag) {
    return ((uint32_t)prob & 0xFFFFu) | ((count & VPAQ_COUNT_MAX) << 16)
        | ((tag & VPAQ_TAG_MASK) << VPAQ_TAG_SHIFT);
}

__device__ __forceinline__ int vpaq_prob(uint32_t e) {
    return (int)(e & 0xFFFFu);
}

__device__ __forceinline__ uint32_t vpaq_count(uint32_t e) {
    return (e >> 16) & VPAQ_COUNT_MAX;
}

__device__ __forceinline__ uint32_t vpaq_entry_tag(uint32_t e) {
    return e >> VPAQ_TAG_SHIFT;
}

__device__ __forceinline__ int vpaq_adapt_shift(int base, uint32_t count) {
    int delta = (count < 6) ? -2 : (count < 10 ? 1 : 2);
    return dclamp(base + delta, 1, 12);
}

__device__ __forceinline__ uint32_t vpaq_state_entry(uint32_t state, uint32_t tag) {
    return (state & 0xFFu) | ((tag & VPAQ_TAG_MASK) << VPAQ_TAG_SHIFT);
}

__device__ __forceinline__ uint32_t vpaq_state(uint32_t e) {
    return e & 0xFFu;
}

// One step of the indirect model's 8-bit state machine; mirrors `ind_next`.
__device__ __forceinline__ uint32_t vpaq_ind_next(uint32_t state, int bit) {
    int level = (int)(state >> 3);
    int count = (int)(state & 7u);
    int p = (level << 7) + 64;
    int target = bit ? 4095 : 0;
    int np = p + ((target - p) >> (2 + count));
    int nl = dclamp((np + 64) >> 7, 0, 31);
    int nc = count < 7 ? count + 1 : 7;
    return (uint32_t)((nl << 3) | nc);
}

// Match-table entry: predicted symbol in the low byte, a 4-bit hit count, and
// the same 12-bit hash tag used by the probability tables.

__device__ __forceinline__ uint8_t vpaq_match_sym(uint32_t e) {
    return (uint8_t)(e & 0xFFu);
}

__device__ __forceinline__ uint32_t vpaq_match_count(uint32_t e) {
    return (e >> 8) & VPAQ_MATCH_COUNT_MAX;
}

__device__ __forceinline__ uint32_t vpaq_make_match_entry(uint8_t sym, uint32_t count, uint32_t tag) {
    return (uint32_t)sym | ((count & VPAQ_MATCH_COUNT_MAX) << 8)
        | ((tag & VPAQ_TAG_MASK) << VPAQ_TAG_SHIFT);
}

__device__ __forceinline__ int vpaq_match_bucket(uint32_t count) {
    if (count == 0) return 0;
    if (count <= 2) return 1;
    if (count <= 7) return 2;
    return 3;
}

// Value of the already-decoded high bits of the predicted symbol, and the next
// bit, or -1 when the coded prefix has diverged from the prediction.
__device__ __forceinline__ int vpaq_match_bit(uint8_t sym, int bitpos, uint32_t prefix) {
    uint32_t decoded = prefix & ((1u << bitpos) - 1u);
    uint32_t high = (uint32_t)sym >> (8 - bitpos);
    if (decoded != high) return -1;
    return (int)((sym >> (7 - bitpos)) & 1u);
}

// Occupancy of the 2x2x2 block {x-1,x} x {y-1,y} x {z-1,z}; bit 0 is the cell
// being coded and stays 0. Mirrors `occ_mask` in src/vpaq.rs.
__device__ __forceinline__ uint64_t vpaq_occ_mask(const uint8_t* sec, int x, int y,
                                                   int z, const uint8_t* below_layer) {
    uint64_t mask = 0;
    for (int dz = 0; dz < 2; dz++) {
        for (int dy = 0; dy < 2; dy++) {
            for (int dx = 0; dx < 2; dx++) {
                int bit = dz * 4 + dy * 2 + dx;
                if (dx == 0 && dy == 0 && dz == 0) continue;
                int nx = x - dx, nz = z - dz;
                if (nx < 0 || nz < 0) continue;
                uint8_t v;
                if (dy == 0) {
                    v = sec[nx + 16 * (nz + 16 * y)];
                } else if (y > 0) {
                    v = sec[nx + 16 * (nz + 16 * (y - 1))];
                } else {
                    v = below_layer ? below_layer[nx + 16 * nz] : 0;
                }
                if (v) mask |= 1ULL << bit;
            }
        }
    }
    return mask;
}

// Neighbour class used by the second SSE stage and the gradient models.
__device__ __forceinline__ int vpaq_neighbour_class(int left, int below, int back, int run) {
    int edge = (left != below || below != back) ? 1 : 0;
    return (left == 0) | ((below == 0) << 1) | ((back == 0) << 2)
        | ((run > 0) << 3) | (edge << 4);
}

__device__ __forceinline__ int vpaq_palette_bucket4(int palette_len) {
    if (palette_len <= 3) return 0;
    if (palette_len <= 8) return 1;
    if (palette_len <= 16) return 2;
    return 3;
}

__device__ __forceinline__ int vpaq_run_bucket(int run) {
    if (run == 0) return 0;
    if (run == 1) return 1;
    if (run <= 3) return 2;
    return 3;
}

// Classify one local palette id. Ids outside the palette use the same fallback
// as `class_at` in src/vpaq.rs.
__device__ __forceinline__ int vpaq_class_at(const uint8_t* classes, int palette_len, int v) {
    if (classes && v >= 0 && v < palette_len) return classes[v];
    return v == 0 ? VPAQ_CLASS_AIR : VPAQ_CLASS_OTHER;
}

// Frequency ranking of a section's local palette indices, capped at eight.
// Ties are broken by the local index, exactly like `section_top`.
__device__ inline void vpaq_section_top(const uint8_t* sec, int palette_len,
                                        uint8_t* top, int* top_len_out) {
    uint32_t counts[256];
    uint8_t used[256];
    for (int i = 0; i < 256; i++) {
        counts[i] = 0;
        used[i] = 0;
    }
    for (int i = 0; i < 4096; i++) counts[sec[i]]++;
    int top_len = palette_len < VPAQ_HIST_TOP ? palette_len : VPAQ_HIST_TOP;
    for (int slot = 0; slot < top_len; slot++) {
        int best = 0;
        uint32_t best_count = 0;
        bool have = false;
        for (int v = 0; v < palette_len; v++) {
            if (used[v]) continue;
            uint32_t count = counts[v];
            if (!have || count > best_count) {
                best = v;
                best_count = count;
                have = true;
            }
        }
        used[best] = 1;
        top[slot] = (uint8_t)best;
    }
    *top_len_out = top_len;
}

__device__ inline void vpaq_rank_buckets(const uint8_t* top, int top_len, uint8_t* out) {
    for (int i = 0; i < 256; i++) out[i] = 4;
    for (int pos = 0; pos < top_len; pos++) {
        int bucket = pos == 0 ? 0 : (pos == 1 ? 1 : (pos <= 3 ? 2 : 3));
        out[top[pos]] = (uint8_t)bucket;
    }
}

__device__ inline void vpaq_encode_hist_meta(const uint8_t* top, int top_len,
                                             uint16_t* hist_meta, RangeCounter& rc) {
    for (int pos = 0; pos < top_len; pos++) {
        uint8_t v = top[pos];
        for (int bitpos = 0; bitpos < 8; bitpos++) {
            int bit = (v >> (7 - bitpos)) & 1;
            int slot = pos * 8 + bitpos;
            int p = dclamp((int)(hist_meta[slot] >> 4), 1, 4095);
            rc.encode(bit, 4096 - p);
            int cur = (int)hist_meta[slot];
            int target = bit ? 65535 : 0;
            hist_meta[slot] = (uint16_t)(cur + ((target - cur) >> 4));
        }
    }
}


__device__ inline void vpaq_init_apm(uint16_t* table, int ctxs, const int16_t* squash) {
    for (int b = 0; b < 8; b++) {
        for (int c = 0; c < ctxs; c++) {
            for (int j = 0; j < VPAQ_APM_NODES; j++) {
                int x = -2048 + j * 128;
                x = dclamp(x, -2047, 2047);
                table[(b * ctxs + c) * VPAQ_APM_NODES + j] =
                    (uint16_t)(squash[x + 2048] << 4);
            }
        }
    }
}

// Number of probability tables a model actually touches. The CUDA slot
// allocator reserves only this many, and reset skips the rest. The values are
// the highest active input plus one, so a warp's per-input indexing is
// unchanged.
__host__ __device__ __forceinline__ int vpaq_live_tables(uint16_t flags) {
    int n = VPAQ_IND_IN + 1; // 16 contexts + occupancy + indirect
    if (flags & VPAQ_FLAG_GRAD) n = VPAQ_GRAD_IN + VPAQ_GRAD_N;
    if (flags & VPAQ_FLAG_BLOCK_CLASS) n = VPAQ_BC_IN + VPAQ_BC_N;
    if (flags & VPAQ_FLAG_HIST) n = VPAQ_HIST_CLS_IN + 1;
    return n;
}

__device__ inline void vpaq_reset(const VpaqParamsC& p, uint32_t* tbase, int ctx_stride,
                                  uint32_t tsize, int* weights, uint16_t* apm,
                                  uint16_t* iprob, uint32_t* match_table, uint16_t* ext,
                                  const int16_t* squash) {
    const int live = vpaq_live_tables((uint16_t)p.flags);
    for (int i = 0; i < live; i++)
        for (uint32_t j = 0; j < tsize; j++) tbase[i * ctx_stride + j] = VPAQ_PROB_INIT;
    for (uint32_t j = 0; j < tsize; j++) tbase[VPAQ_IND_IN * ctx_stride + j] = VPAQ_FRESH_STATE;
    for (int j = 0; j < VPAQ_IPROB_N; j++) iprob[j] = (uint16_t)VPAQ_PROB_INIT;
    for (int b = 0; b < 8; b++) {
        for (int s = 0; s < VPAQ_MIX_SETS; s++) {
            int* w = weights + (b * VPAQ_MIX_SETS + s) * VPAQ_NIN;
            for (int k = 0; k < VPAQ_NIN - 1; k++) w[k] = p.weight_init;
            w[VPAQ_NIN - 1] = 0;
        }
    }
    if (p.flags & VPAQ_FLAG_APM)
        vpaq_init_apm(apm, VPAQ_APM_CTX, squash);
    if (p.flags & VPAQ_FLAG_SSE2) {
        vpaq_init_apm(apm + VPAQ_SSE1_OFF, VPAQ_SSE1_CTX, squash);
        vpaq_init_apm(apm + VPAQ_SSE2_OFF, VPAQ_SSE2_CTX, squash);
    }
    if (p.flags & VPAQ_FLAG_MATCH) {
        for (uint32_t j = 0; j < tsize; j++) match_table[j] = 0;
        for (int j = 0; j < VPAQ_MATCH_PROB_N; j++) ext[j] = (uint16_t)VPAQ_PROB_INIT;
    }
    if (p.flags & VPAQ_FLAG_HIST) {
        for (int j = 0; j < VPAQ_HIST_META_N; j++)
            ext[VPAQ_MATCH_PROB_N + j] = (uint16_t)VPAQ_PROB_INIT;
    }
}

__device__ inline int vpaq_apm_refine(const uint16_t* table, int base, int pin,
                                      int* idx_out, int* wt_out, const int16_t* stretch) {
    int s = stretch[dclamp(pin, 1, 4095)];
    int t = (s + 2048) * 32;
    int i = t >> 12;
    int wt = t & 4095;
    int p0 = (int)(table[base + i] >> 4);
    int p1 = (int)(table[base + i + 1] >> 4);
    *idx_out = i;
    *wt_out = wt;
    return dclamp((p0 * (4096 - wt) + p1 * wt) >> 12, 1, 4095);
}

__device__ inline bool vpaq_match_lookup(const uint32_t* match_table, uint32_t tmask,
                                         uint64_t pattern, uint8_t* sym_out,
                                         int* bucket_out) {
    uint64_t key = vpaq_key(VPAQ_MATCH_IN, pattern, 0);
    uint32_t idx = (uint32_t)((key >> 24) & tmask);
    uint32_t e = match_table[idx];
    uint32_t count = vpaq_match_count(e);
    if (count == 0 || vpaq_entry_tag(e) != vpaq_tag(key)) return false;
    *sym_out = vpaq_match_sym(e);
    *bucket_out = vpaq_match_bucket(count);
    return true;
}

__device__ inline int vpaq_match_input(const uint16_t* match_prob, bool have,
                                       uint8_t sym, int bucket, int bitpos,
                                       uint32_t prefix, const int16_t* stretch) {
    if (!have) return 0;
    int bit = vpaq_match_bit(sym, bitpos, prefix);
    if (bit < 0) return 0;
    int slot = (bitpos * 2 + bit) * VPAQ_MATCH_BUCKETS + bucket;
    int p = dclamp((int)(match_prob[slot] >> 4), 1, 4095);
    return stretch[p];
}

// Build the exact context vector used by `VoxelModel::contexts`. `run` is the
// current row run length, `bucket` the palette size bucket, and `hist_rank` the
// per-local-id section rank map when the histogram model is on.
__device__ inline void vpaq_contexts(const uint8_t* sec, int x, int y, int z,
                                     int palette_len, int run, uint64_t bucket,
                                     const uint8_t* below_layer, const uint8_t* classes,
                                     const uint8_t* hist_rank, bool hist_on,
                                     uint64_t* ctx, int* nclass_out) {
    int i = x + 16 * (z + 16 * y);
    int left = x > 0 ? sec[i - 1] : 0;
    int below = y > 0 ? sec[i - 256] : (below_layer ? below_layer[x + 16 * z] : 0);
    int back = z > 0 ? sec[i - 16] : 0;
    uint64_t left2 = x > 1 ? sec[i - 2] : 0;
    uint64_t below2 = y > 1 ? sec[i - 512] : 0;
    uint64_t back2 = z > 1 ? sec[i - 32] : 0;
    uint64_t diag = (x > 0 && y > 0) ? sec[i - 257] : 0;
    int nclass = vpaq_neighbour_class(left, below, back, run);
    ctx[0] = bucket;
    ctx[1] = (uint64_t)left;
    ctx[2] = (uint64_t)below;
    ctx[3] = (uint64_t)back;
    ctx[4] = (uint64_t)left | ((uint64_t)below << 8) | ((uint64_t)back << 16);
    ctx[5] = (uint64_t)left | ((uint64_t)below << 8) | ((uint64_t)(run & 0xff));
    ctx[6] = (uint64_t)left | ((uint64_t)below << 8);
    ctx[7] = (uint64_t)below | ((uint64_t)back << 8);
    ctx[8] = (uint64_t)left | ((uint64_t)(run & 0xff) << 8);
    ctx[9] = (uint64_t)y;
    ctx[10] = (uint64_t)y | (bucket << 8);
    ctx[11] = left2;
    ctx[12] = below2;
    ctx[13] = back2;
    ctx[14] = diag;
    ctx[15] = (uint64_t)left | ((uint64_t)back << 8);
    ctx[VPAQ_OCC_IN] = vpaq_occ_mask(sec, x, y, z, below_layer);
    ctx[VPAQ_IND_IN] = bucket | ((uint64_t)left << 8) | ((uint64_t)below << 16)
        | ((uint64_t)back << 24) | ((uint64_t)run << 32) | ((uint64_t)y << 40);
    ctx[VPAQ_GRAD_IN] = (uint64_t)(uint8_t)(left - below);
    ctx[VPAQ_GRAD_IN + 1] = (uint64_t)(uint8_t)(below - back);
    ctx[VPAQ_GRAD_IN + 2] =
        (uint64_t)((int64_t)left + (int64_t)below - 2 * (int64_t)back);
    ctx[VPAQ_GRAD_IN + 3] = (uint64_t)nclass;
    int bc_left = vpaq_class_at(classes, palette_len, left);
    int bc_below = vpaq_class_at(classes, palette_len, below);
    int bc_back = vpaq_class_at(classes, palette_len, back);
    ctx[VPAQ_BC_IN] = (uint64_t)bc_left;
    ctx[VPAQ_BC_IN + 1] = (uint64_t)bc_below;
    ctx[VPAQ_BC_IN + 2] = (uint64_t)bc_back;
    ctx[VPAQ_BC_IN + 3] = (uint64_t)(bc_left | (bc_below << 3) | (bc_back << 6));
    uint64_t hleft = (hist_on && hist_rank) ? (uint64_t)hist_rank[left] : 0;
    ctx[VPAQ_HIST_IN] = hleft;
    ctx[VPAQ_HIST_CLS_IN] = hleft | ((uint64_t)nclass << 3);
    ctx[VPAQ_MATCH_IN] = (uint64_t)left | ((uint64_t)below << 8)
        | ((uint64_t)back << 16) | ((uint64_t)run << 24);
    *nclass_out = nclass;
}

__device__ inline int vpaq_predict(const VpaqParamsC& p, const uint64_t* ctx,
                                   uint32_t prefix, int bitpos, int mix_set, int cls,
                                   int sse1_cls, int sse2_cls, int* w, uint32_t* tbase,
                                   int ctx_stride, uint32_t tmask, const int16_t* stretch,
                                   const int16_t* squash, uint16_t* apm, uint16_t* iprob,
                                   uint32_t* match_table, const uint16_t* match_prob,
                                   int* st, int* pm_out, int* apm_used,
                                   int* apm_base, int* apm_i, int* apm_wt) {
    for (int k = 0; k < VPAQ_NCTX; k++) {
        if (p.ctx_mask & (1 << k)) {
            uint64_t key = vpaq_key(k, ctx[k], prefix);
            uint32_t idx = (uint32_t)((key >> 24) & tmask);
            uint32_t e = tbase[k * ctx_stride + idx];
            int prob = ((p.flags & VPAQ_FLAG_TAG) && vpaq_entry_tag(e) != vpaq_tag(key))
                ? (int)VPAQ_PROB_INIT
                : vpaq_prob(e);
            st[k] = stretch[dclamp(prob >> 4, 1, 4095)];
        } else {
            st[k] = 0;
        }
    }
    if (p.flags & VPAQ_FLAG_OCC) {
        uint64_t key = vpaq_key(VPAQ_OCC_IN, ctx[VPAQ_OCC_IN], prefix);
        uint32_t idx = (uint32_t)((key >> 24) & tmask);
        uint32_t e = tbase[VPAQ_OCC_IN * ctx_stride + idx];
        int prob = ((p.flags & VPAQ_FLAG_TAG) && vpaq_entry_tag(e) != vpaq_tag(key))
            ? (int)VPAQ_PROB_INIT
            : vpaq_prob(e);
        st[VPAQ_OCC_IN] = stretch[dclamp(prob >> 4, 1, 4095)];
    } else {
        st[VPAQ_OCC_IN] = 0;
    }
    if (p.flags & VPAQ_FLAG_INDIRECT) {
        uint64_t key = vpaq_key(VPAQ_IND_IN, ctx[VPAQ_IND_IN], prefix);
        uint32_t idx = (uint32_t)((key >> 24) & tmask);
        uint32_t e = tbase[VPAQ_IND_IN * ctx_stride + idx];
        uint32_t state = ((p.flags & VPAQ_FLAG_TAG) && vpaq_entry_tag(e) != vpaq_tag(key))
            ? VPAQ_FRESH_STATE
            : vpaq_state(e);
        st[VPAQ_IND_IN] = stretch[dclamp((int)(iprob[(bitpos << 8) | state] >> 4), 1, 4095)];
    } else {
        st[VPAQ_IND_IN] = 0;
    }
    if (p.flags & VPAQ_FLAG_GRAD) {
        for (int k = 0; k < VPAQ_GRAD_N; k++) {
            uint64_t key = vpaq_key(VPAQ_GRAD_IN + k, ctx[VPAQ_GRAD_IN + k], prefix);
            uint32_t idx = (uint32_t)((key >> 24) & tmask);
            uint32_t e = tbase[(VPAQ_GRAD_IN + k) * ctx_stride + idx];
            int prob = ((p.flags & VPAQ_FLAG_TAG) && vpaq_entry_tag(e) != vpaq_tag(key))
                ? (int)VPAQ_PROB_INIT
                : vpaq_prob(e);
            st[VPAQ_GRAD_IN + k] = stretch[dclamp(prob >> 4, 1, 4095)];
        }
    } else {
        for (int k = 0; k < VPAQ_GRAD_N; k++) st[VPAQ_GRAD_IN + k] = 0;
    }
    if (p.flags & VPAQ_FLAG_BLOCK_CLASS) {
        for (int k = 0; k < VPAQ_BC_N; k++) {
            uint64_t key = vpaq_key(VPAQ_BC_IN + k, ctx[VPAQ_BC_IN + k], prefix);
            uint32_t idx = (uint32_t)((key >> 24) & tmask);
            uint32_t e = tbase[(VPAQ_BC_IN + k) * ctx_stride + idx];
            int prob = ((p.flags & VPAQ_FLAG_TAG) && vpaq_entry_tag(e) != vpaq_tag(key))
                ? (int)VPAQ_PROB_INIT
                : vpaq_prob(e);
            st[VPAQ_BC_IN + k] = stretch[dclamp(prob >> 4, 1, 4095)];
        }
    } else {
        for (int k = 0; k < VPAQ_BC_N; k++) st[VPAQ_BC_IN + k] = 0;
    }
    if (p.flags & VPAQ_FLAG_HIST) {
        for (int k = 0; k < 2; k++) {
            int in = VPAQ_HIST_IN + k;
            uint64_t key = vpaq_key(in, ctx[in], prefix);
            uint32_t idx = (uint32_t)((key >> 24) & tmask);
            uint32_t e = tbase[in * ctx_stride + idx];
            int prob = ((p.flags & VPAQ_FLAG_TAG) && vpaq_entry_tag(e) != vpaq_tag(key))
                ? (int)VPAQ_PROB_INIT
                : vpaq_prob(e);
            st[in] = stretch[dclamp(prob >> 4, 1, 4095)];
        }
    } else {
        st[VPAQ_HIST_IN] = 0;
        st[VPAQ_HIST_CLS_IN] = 0;
    }
    if (p.flags & VPAQ_FLAG_MATCH) {
        uint8_t sym = 0;
        int bucket = 0;
        bool have = vpaq_match_lookup(match_table, tmask, ctx[VPAQ_MATCH_IN],
                                      &sym, &bucket);
        st[VPAQ_MATCH_IN] = vpaq_match_input(match_prob, have, sym, bucket,
                                             bitpos, prefix, stretch);
    } else {
        st[VPAQ_MATCH_IN] = 0;
    }
    st[VPAQ_NIN - 1] = 256;
    long long dot = 0;
    for (int k = 0; k < VPAQ_NIN; k++) dot += (long long)w[k] * st[k];
    int xp = dclamp((int)(dot >> 16), -2047, 2047);
    int pm = squash[xp + 2048];
    *pm_out = pm;
    *apm_used = 0;
    int pp = pm;
    if (p.flags & VPAQ_FLAG_APM) {
        int base = (bitpos * VPAQ_APM_CTX + cls) * VPAQ_APM_NODES;
        pp = vpaq_apm_refine(apm, base, pp, &apm_i[0], &apm_wt[0], stretch);
        apm_base[0] = base;
        *apm_used |= 1;
    }
    if (p.flags & VPAQ_FLAG_SSE2) {
        int base1 = (bitpos * VPAQ_SSE1_CTX + sse1_cls) * VPAQ_APM_NODES;
        pp = vpaq_apm_refine(apm + VPAQ_SSE1_OFF, base1, pp,
                             &apm_i[1], &apm_wt[1], stretch);
        apm_base[1] = base1;
        *apm_used |= 2;
        int base2 = (bitpos * VPAQ_SSE2_CTX + sse2_cls) * VPAQ_APM_NODES;
        pp = vpaq_apm_refine(apm + VPAQ_SSE2_OFF, base2, pp,
                             &apm_i[2], &apm_wt[2], stretch);
        apm_base[2] = base2;
        *apm_used |= 4;
    }
    return pp;
}

__device__ __forceinline__ void vpaq_train_prob(const VpaqParamsC& p, uint32_t* tbase,
                                                int ctx_stride, uint32_t tmask, int k,
                                                uint64_t ctx, uint32_t prefix, int bit) {
    uint64_t key = vpaq_key(k, ctx, prefix);
    uint32_t idx = (uint32_t)((key >> 24) & tmask);
    uint32_t tag = vpaq_tag(key);
    uint32_t* t = &tbase[k * ctx_stride + idx];
    uint32_t e = *t;
    bool tag_on = (p.flags & VPAQ_FLAG_TAG) != 0;
    bool collides = tag_on && vpaq_entry_tag(e) != tag;
    int cur = collides ? (int)VPAQ_PROB_INIT : vpaq_prob(e);
    uint32_t count = (collides || !(p.flags & VPAQ_FLAG_COUNT)) ? 0 : vpaq_count(e);
    int shift = (p.flags & VPAQ_FLAG_COUNT) ? vpaq_adapt_shift(p.table_shift, count)
                                            : p.table_shift;
    int target = bit ? 65535 : 0;
    int prob = cur + ((target - cur) >> shift);
    if (p.flags & VPAQ_FLAG_COUNT) {
        if (count < VPAQ_COUNT_MAX) count++;
    }
    *t = vpaq_make_entry(prob, count, tag_on ? tag : vpaq_entry_tag(e));
}

__device__ inline void vpaq_finish_symbol(const VpaqParamsC& p, const uint64_t* ctx,
                                          uint8_t sym, uint32_t* match_table,
                                          uint32_t tmask) {
    if (!(p.flags & VPAQ_FLAG_MATCH)) return;
    uint64_t key = vpaq_key(VPAQ_MATCH_IN, ctx[VPAQ_MATCH_IN], 0);
    uint32_t idx = (uint32_t)((key >> 24) & tmask);
    uint32_t tag = vpaq_tag(key);
    uint32_t e = match_table[idx];
    bool same = vpaq_match_count(e) != 0 && vpaq_entry_tag(e) == tag
        && vpaq_match_sym(e) == sym;
    uint32_t count = same ? (vpaq_match_count(e) + 1) : 1;
    if (count > VPAQ_MATCH_COUNT_MAX) count = VPAQ_MATCH_COUNT_MAX;
    match_table[idx] = vpaq_make_match_entry(sym, count, tag);
}

__device__ inline void vpaq_update(const VpaqParamsC& p, const uint64_t* ctx,
                                   uint32_t prefix, int bit, int pm, int* w,
                                   uint32_t* tbase, int ctx_stride, uint32_t tmask,
                                   int* st, uint16_t* apm, uint16_t* iprob, int bitpos,
                                   int cls, int sse1_cls, int sse2_cls,
                                   uint32_t* match_table, uint16_t* match_prob,
                                   int apm_used, const int* apm_base,
                                   const int* apm_i, const int* apm_wt) {
    (void)cls; (void)sse1_cls; (void)sse2_cls;
    int err = (bit << 12) - pm;
    for (int k = 0; k < VPAQ_NIN; k++) {
        int nw = w[k] + ((err * st[k]) >> p.weight_shift);
        w[k] = dclamp(nw, -(1 << 22), (1 << 22));
    }
    for (int k = 0; k < VPAQ_NCTX; k++) {
        if (!(p.ctx_mask & (1 << k))) continue;
        vpaq_train_prob(p, tbase, ctx_stride, tmask, k, ctx[k], prefix, bit);
    }
    if (p.flags & VPAQ_FLAG_OCC) {
        vpaq_train_prob(p, tbase, ctx_stride, tmask, VPAQ_OCC_IN,
                        ctx[VPAQ_OCC_IN], prefix, bit);
    }
    if (p.flags & VPAQ_FLAG_GRAD) {
        for (int k = 0; k < VPAQ_GRAD_N; k++)
            vpaq_train_prob(p, tbase, ctx_stride, tmask, VPAQ_GRAD_IN + k,
                            ctx[VPAQ_GRAD_IN + k], prefix, bit);
    }
    if (p.flags & VPAQ_FLAG_BLOCK_CLASS) {
        for (int k = 0; k < VPAQ_BC_N; k++)
            vpaq_train_prob(p, tbase, ctx_stride, tmask, VPAQ_BC_IN + k,
                            ctx[VPAQ_BC_IN + k], prefix, bit);
    }
    if (p.flags & VPAQ_FLAG_HIST) {
        vpaq_train_prob(p, tbase, ctx_stride, tmask, VPAQ_HIST_IN,
                        ctx[VPAQ_HIST_IN], prefix, bit);
        vpaq_train_prob(p, tbase, ctx_stride, tmask, VPAQ_HIST_CLS_IN,
                        ctx[VPAQ_HIST_CLS_IN], prefix, bit);
    }
    if (p.flags & VPAQ_FLAG_INDIRECT) {
        uint64_t key = vpaq_key(VPAQ_IND_IN, ctx[VPAQ_IND_IN], prefix);
        uint32_t idx = (uint32_t)((key >> 24) & tmask);
        uint32_t tag = vpaq_tag(key);
        uint32_t* t = &tbase[VPAQ_IND_IN * ctx_stride + idx];
        uint32_t e = *t;
        bool tag_on = (p.flags & VPAQ_FLAG_TAG) != 0;
        bool collides = tag_on && vpaq_entry_tag(e) != tag;
        uint32_t old_state = collides ? VPAQ_FRESH_STATE : vpaq_state(e);
        uint32_t new_state = vpaq_ind_next(old_state, bit);
        int slot = (bitpos << 8) | (int)old_state;
        int cur = iprob[slot];
        int target = bit ? 65535 : 0;
        iprob[slot] = (uint16_t)(cur + ((target - cur) >> VPAQ_IND_SHIFT));
        *t = vpaq_state_entry(new_state, tag_on ? tag : vpaq_entry_tag(e));
    }
    if (p.flags & VPAQ_FLAG_MATCH) {
        uint8_t sym = 0;
        int bucket = 0;
        if (vpaq_match_lookup(match_table, tmask, ctx[VPAQ_MATCH_IN], &sym, &bucket)) {
            int pred_bit = vpaq_match_bit(sym, bitpos, prefix);
            if (pred_bit >= 0) {
                int slot = (bitpos * 2 + pred_bit) * VPAQ_MATCH_BUCKETS + bucket;
                int cur = match_prob[slot];
                int target = bit ? 65535 : 0;
                match_prob[slot] = (uint16_t)(cur + ((target - cur) >> 4));
            }
        }
    }
    int target = bit ? 65535 : 0;
    int shift = p.table_shift + 4;
    if (shift > 10) shift = 10;
    for (int stage = 0; stage < 3; stage++) {
        if (!(apm_used & (1 << stage))) continue;
        uint16_t* table = apm;
        if (stage == 1) table = apm + VPAQ_SSE1_OFF;
        else if (stage == 2) table = apm + VPAQ_SSE2_OFF;
        for (int j = 0; j < 2; j++) {
            int idx = apm_base[stage] + apm_i[stage] + j;
            int cur = table[idx];
            int weight = j == 0 ? 4096 - apm_wt[stage] : apm_wt[stage];
            int delta = (((target - cur) >> shift) * weight) >> 12;
            table[idx] = (uint16_t)(cur + delta);
        }
    }
}

__device__ inline void vpaq_encode_section(const uint8_t* sec, int palette_len,
                                           const uint8_t* below_layer, const uint8_t* classes,
                                           const VpaqParamsC& p, uint32_t* tbase,
                                           int ctx_stride, uint32_t tmask, int* weights,
                                           uint16_t* apm, uint16_t* iprob,
                                           uint32_t* match_table, uint16_t* ext,
                                           const int16_t* stretch, const int16_t* squash,
                                           RangeCounter& rc) {
    uint16_t* match_prob = ext;
    uint16_t* hist_meta = ext + VPAQ_MATCH_PROB_N;
    uint64_t bucket = (uint64_t)(palette_len < 255 ? palette_len : 255);
    bool hist_on = (p.flags & VPAQ_FLAG_HIST) != 0;
    uint8_t hist_rank[256];
    if (hist_on) {
        uint8_t top[VPAQ_HIST_TOP];
        int top_len = 0;
        vpaq_section_top(sec, palette_len, top, &top_len);
        vpaq_rank_buckets(top, top_len, hist_rank);
        vpaq_encode_hist_meta(top, top_len, hist_meta, rc);
    }
    for (int z = 0; z < 16; z++) {
        for (int y = 0; y < 16; y++) {
            int run = 0;
            for (int x = 0; x < 16; x++) {
                int i = x + 16 * (z + 16 * y);
                int v = sec[i];
                int left = x > 0 ? sec[i - 1] : 0;
                int below = y > 0 ? sec[i - 256]
                                  : (below_layer ? below_layer[x + 16 * z] : 0);
                uint64_t ctx[VPAQ_NIN - 1];
                int nclass = 0;
                vpaq_contexts(sec, x, y, z, palette_len, run, bucket, below_layer,
                              classes, hist_rank, hist_on, ctx, &nclass);
                int cls = (left == 0) | ((below == 0) << 1) | ((run > 0) << 2);
                int mix_set = (p.flags & VPAQ_FLAG_MIX) ? cls : 0;
                int sse1_cls = vpaq_palette_bucket4(palette_len) * 4 + vpaq_run_bucket(run);
                int sse2_cls = (y / 4) * 32 + nclass;
                uint32_t prefix = 1;
                for (int bitpos = 0; bitpos < 8; bitpos++) {
                    int bit = (v >> (7 - bitpos)) & 1;
                    int* w = weights + (bitpos * VPAQ_MIX_SETS + mix_set) * VPAQ_NIN;
                    int st[VPAQ_NIN];
                    int pm = 0;
                    int apm_used = 0, apm_base[3] = {0, 0, 0};
                    int apm_i[3] = {0, 0, 0}, apm_wt[3] = {0, 0, 0};
                    int pf = vpaq_predict(p, ctx, prefix, bitpos, mix_set, cls,
                                          sse1_cls, sse2_cls, w, tbase, ctx_stride,
                                          tmask, stretch, squash, apm, iprob,
                                          match_table, match_prob, st, &pm,
                                          &apm_used, apm_base, apm_i, apm_wt);
                    rc.encode(bit, 4096 - pf);
                    vpaq_update(p, ctx, prefix, bit, pm, w, tbase, ctx_stride, tmask,
                                st, apm, iprob, bitpos, cls, sse1_cls, sse2_cls,
                                match_table, match_prob, apm_used, apm_base,
                                apm_i, apm_wt);
                    prefix = (prefix << 1) | (uint32_t)bit;
                }
                vpaq_finish_symbol(p, ctx, (uint8_t)v, match_table, tmask);
                if (v == left) run++; else run = 0;
            }
        }
    }
}

__device__ uint64_t vpaq_encode_chunk(const uint8_t* idx, uint32_t sec_start,
                                      uint32_t sec_end, const uint16_t* palettes,
                                      const uint8_t* below, const uint8_t* classes,
                                      const VpaqParamsC& p, uint32_t* tbase,
                                      int ctx_stride, uint32_t tsize, uint32_t tmask,
                                      int* wslot, uint16_t* apm, uint16_t* iprob,
                                      uint32_t* match_table, uint16_t* ext,
                                      const int16_t* stretch, const int16_t* squash,
                                      uint8_t* out, uint64_t out_cap, int* overflow) {
    vpaq_reset(p, tbase, ctx_stride, tsize, wslot, apm, iprob, match_table, ext, squash);
    RangeCounter rc;
    rc.init_capped(out, out_cap, overflow);
    for (uint32_t sec = sec_start; sec < sec_end; sec++) {
        const uint8_t* below_layer =
            (sec > sec_start && below[sec])
                ? idx + (uint64_t)(sec - 1) * 4096 + 16 * 16 * 15
                : nullptr;
        const uint8_t* cls = classes + (uint64_t)sec * VPAQ_CLASS_STRIDE;
        vpaq_encode_section(idx + (uint64_t)sec * 4096, palettes[sec], below_layer,
                            cls, p, tbase, ctx_stride, tmask, wslot, apm, iprob,
                            match_table, ext, stretch, squash, rc);
    }
    rc.finish();
    return rc.bytes;
}

// Single-thread benchmark kernel. Launched as  so exactly one CUDA
// thread encodes every chunk sequentially: no other lane is active, and the
// per-chunk clock64 deltas are one core's voxel-PAQ work. The model is reset by
// `vpaq_encode_chunk` at the start of each chunk, exactly like the real kernel.
__global__ void vpaq_bench_kernel(const uint8_t* idx, const uint16_t* palettes,
                                  const uint8_t* below, const uint8_t* classes,
                                  const uint32_t* chunk_sec, int n_chunks,
                                  const VpaqParamsC* params, uint8_t* out,
                                  const uint64_t* out_offsets, uint64_t* out_lens,
                                  uint64_t* chunk_cycles,
                                  uint32_t* tables, int* weights, uint16_t* apms,
                                  uint16_t* iprobs, uint32_t* match_tables, uint16_t* exts,
                                  const int16_t* stretch, const int16_t* squash,
                                  int ctx_stride) {
    VpaqParamsC p = params[0];
    uint32_t tsize = 1u << p.table_bits;
    uint32_t tmask = tsize - 1;
    uint32_t* tbase = tables;
    int* wslot = weights;
    uint16_t* apm = apms;
    uint16_t* iprob = iprobs;
    uint32_t* match_table = match_tables;
    uint16_t* ext = exts;
    for (int job = 0; job < n_chunks; job++) {
        unsigned long long t0 = clock64();
        uint32_t a = chunk_sec[job], b = chunk_sec[job + 1];
        int overflow = 0;
        uint64_t cap = (uint64_t)(b - a) * 4096ull + 64ull;
        out_lens[job] = vpaq_encode_chunk(idx, a, b, palettes, below, classes, p,
                                         tbase, ctx_stride, tsize, tmask, wslot, apm,
                                         iprob, match_table, ext, stretch, squash,
                                         out + out_offsets[job], cap, &overflow);
        chunk_cycles[job] = clock64() - t0;
    }
}

// Decoder side. Mirrors RangeDecoder in src/paq.rs byte for byte.
struct RangeDecoderC {
    const uint8_t* buf;
    uint64_t len;
    uint64_t pos;
    uint32_t code;
    uint32_t range;

    __device__ void init(const uint8_t* b, uint64_t n) {
        buf = b;
        len = n;
        pos = 0;
        code = 0;
        range = 0xFFFFFFFFu;
        for (int i = 0; i < 5; i++) code = (code << 8) | (uint32_t)next();
    }

    __device__ uint8_t next() {
        uint8_t b = pos < len ? buf[pos] : 0;
        pos++;
        return b;
    }

    __device__ int decode(int prob0) {
        int p = dclamp(prob0, 1, 4095);
        uint32_t bound = (range >> 12) * (uint32_t)p;
        int bit;
        if (code < bound) {
            range = bound;
            bit = 0;
        } else {
            code -= bound;
            range -= bound;
            bit = 1;
        }
        while (range < (1u << 24)) {
            range <<= 8;
            code = (code << 8) | (uint32_t)next();
        }
        return bit;
    }
};

__device__ inline void vpaq_decode_hist_meta(int top_len, uint16_t* hist_meta,
                                             uint8_t* top, RangeDecoderC& rd) {
    for (int pos = 0; pos < top_len; pos++) {
        int v = 0;
        for (int bitpos = 0; bitpos < 8; bitpos++) {
            int slot = pos * 8 + bitpos;
            int p = dclamp((int)(hist_meta[slot] >> 4), 1, 4095);
            int bit = rd.decode(4096 - p);
            int cur = (int)hist_meta[slot];
            int target = bit ? 65535 : 0;
            hist_meta[slot] = (uint16_t)(cur + ((target - cur) >> 4));
            v = (v << 1) | bit;
        }
        top[pos] = (uint8_t)v;
    }
}

__device__ inline void vpaq_decode_section(uint8_t* sec, int palette_len,
                                           const uint8_t* below_layer, const uint8_t* classes,
                                           const VpaqParamsC& p, uint32_t* tbase,
                                           int ctx_stride, uint32_t tmask, int* weights,
                                           uint16_t* apm, uint16_t* iprob,
                                           uint32_t* match_table, uint16_t* ext,
                                           const int16_t* stretch, const int16_t* squash,
                                           RangeDecoderC& rd) {
    uint16_t* match_prob = ext;
    uint16_t* hist_meta = ext + VPAQ_MATCH_PROB_N;
    uint64_t bucket = (uint64_t)(palette_len < 255 ? palette_len : 255);
    bool hist_on = (p.flags & VPAQ_FLAG_HIST) != 0;
    uint8_t hist_rank[256];
    if (hist_on) {
        uint8_t top[VPAQ_HIST_TOP] = {0};
        int top_len = palette_len < VPAQ_HIST_TOP ? palette_len : VPAQ_HIST_TOP;
        vpaq_decode_hist_meta(top_len, hist_meta, top, rd);
        vpaq_rank_buckets(top, top_len, hist_rank);
    }
    for (int z = 0; z < 16; z++) {
        for (int y = 0; y < 16; y++) {
            int run = 0;
            for (int x = 0; x < 16; x++) {
                int i = x + 16 * (z + 16 * y);
                int left = x > 0 ? sec[i - 1] : 0;
                int below = y > 0 ? sec[i - 256]
                                  : (below_layer ? below_layer[x + 16 * z] : 0);
                uint64_t ctx[VPAQ_NIN - 1];
                int nclass = 0;
                vpaq_contexts(sec, x, y, z, palette_len, run, bucket, below_layer,
                              classes, hist_rank, hist_on, ctx, &nclass);
                int cls = (left == 0) | ((below == 0) << 1) | ((run > 0) << 2);
                int mix_set = (p.flags & VPAQ_FLAG_MIX) ? cls : 0;
                int sse1_cls = vpaq_palette_bucket4(palette_len) * 4 + vpaq_run_bucket(run);
                int sse2_cls = (y / 4) * 32 + nclass;
                uint32_t prefix = 1;
                int sym = 0;
                for (int bitpos = 0; bitpos < 8; bitpos++) {
                    int* w = weights + (bitpos * VPAQ_MIX_SETS + mix_set) * VPAQ_NIN;
                    int st[VPAQ_NIN];
                    int pm = 0;
                    int apm_used = 0, apm_base[3] = {0, 0, 0};
                    int apm_i[3] = {0, 0, 0}, apm_wt[3] = {0, 0, 0};
                    int pf = vpaq_predict(p, ctx, prefix, bitpos, mix_set, cls,
                                          sse1_cls, sse2_cls, w, tbase, ctx_stride,
                                          tmask, stretch, squash, apm, iprob,
                                          match_table, match_prob, st, &pm,
                                          &apm_used, apm_base, apm_i, apm_wt);
                    int bit = rd.decode(4096 - pf);
                    vpaq_update(p, ctx, prefix, bit, pm, w, tbase, ctx_stride, tmask,
                                st, apm, iprob, bitpos, cls, sse1_cls, sse2_cls,
                                match_table, match_prob, apm_used, apm_base,
                                apm_i, apm_wt);
                    sym = (sym << 1) | bit;
                    prefix = (prefix << 1) | (uint32_t)bit;
                }
                vpaq_finish_symbol(p, ctx, (uint8_t)sym, match_table, tmask);
                if (sym >= palette_len) {
                    sec[i] = 0;
                    run = 0;
                } else {
                    sec[i] = (uint8_t)sym;
                    if (sym == left) run++; else run = 0;
                }
            }
        }
    }
}

__device__ void vpaq_decode_chunk(const uint8_t* stream, uint64_t stream_len,
                                  uint32_t sec_start, uint32_t sec_end,
                                  const uint16_t* palettes, const uint8_t* below,
                                  const uint8_t* classes, uint8_t* out,
                                  const VpaqParamsC& p, uint32_t* tbase,
                                  int ctx_stride, uint32_t tsize, uint32_t tmask,
                                  int* wslot, uint16_t* apm, uint16_t* iprob,
                                  uint32_t* match_table, uint16_t* ext,
                                  const int16_t* stretch, const int16_t* squash) {
    vpaq_reset(p, tbase, ctx_stride, tsize, wslot, apm, iprob, match_table, ext, squash);
    RangeDecoderC rd;
    rd.init(stream, stream_len);
    for (uint32_t sec = sec_start; sec < sec_end; sec++) {
        const uint8_t* below_layer =
            (sec > sec_start && below[sec])
                ? out + (uint64_t)(sec - 1) * 4096 + 16 * 16 * 15
                : nullptr;
        const uint8_t* cls = classes + (uint64_t)sec * VPAQ_CLASS_STRIDE;
        vpaq_decode_section(out + (uint64_t)sec * 4096, palettes[sec], below_layer,
                            cls, p, tbase, ctx_stride, tmask, wslot, apm, iprob,
                            match_table, ext, stretch, squash, rd);
    }
}

__global__ void vpaq_kernel(const uint8_t* idx, const uint16_t* palettes,
                            const uint8_t* below, const uint8_t* classes,
                            const uint32_t* chunk_sec,
                            int n_chunks, const VpaqParamsC* params, uint8_t* out,
                            const uint64_t* out_offsets, uint64_t* out_lens,
                            uint32_t* tables, int* weights, uint16_t* apms,
                            uint16_t* iprobs, uint32_t* match_tables, uint16_t* exts,
                            const int16_t* stretch,
                            const int16_t* squash, int slots_total, int ctx_stride,
                            int* errors) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint64_t wave = 0; wave < (uint64_t)n_chunks; wave += slots_total) {
        uint64_t job = wave + slot;
        bool active = job < (uint64_t)n_chunks;
        if (active) {
            VpaqParamsC p = params[job];
            uint32_t tsize = 1u << p.table_bits;
            uint32_t tmask = tsize - 1;
            uint32_t* tbase = tables + (uint64_t)slot * (VPAQ_NIN - 1) * ctx_stride;
            int* wslot = weights + (uint64_t)slot * 8 * VPAQ_MIX_SETS * VPAQ_NIN;
            uint16_t* apm = apms + (uint64_t)slot * VPAQ_APM_TOTAL;
            uint16_t* iprob = iprobs + (uint64_t)slot * VPAQ_IPROB_N;
            uint32_t* match_table = match_tables + (uint64_t)slot * ctx_stride;
            uint16_t* ext = exts + (uint64_t)slot * VPAQ_EXT_N;
            uint32_t a = chunk_sec[job], b = chunk_sec[job + 1];
            uint64_t cap = (uint64_t)(b - a) * 4096ull + 64ull;
            errors[job] = 0;
            out_lens[job] = vpaq_encode_chunk(idx, a, b, palettes, below, classes, p,
                                             tbase, ctx_stride, tsize, tmask, wslot, apm,
                                             iprob, match_table, ext, stretch, squash,
                                             out + out_offsets[job], cap, &errors[job]);
        }
        __syncthreads();
    }
}

// One GPU thread per (configuration, unit) job. A job is one config tested on
// one chunk/region; 1 config x 10 chunks and 10 configs x 1 chunk are both ten
// cores' worth of work. The grid is sized to fill the device and grid-strides
// over all jobs, so every core stays loaded until the last wave.
__global__ void vpaq_search_kernel(const uint8_t* idx, const uint16_t* palettes,
                                   const uint8_t* below, const uint8_t* classes,
                                   const uint32_t* chunk_sec,
                                   int n_chunks, const VpaqParamsC* cfgs, int n_cfgs,
                                   unsigned long long* sizes, uint32_t* tables,
                                   int* weights, uint16_t* apms, uint16_t* iprobs,
                                   uint32_t* match_tables, uint16_t* exts,
                                   const int16_t* stretch, const int16_t* squash,
                                   int slot_stride) {
    uint64_t n_jobs = (uint64_t)n_chunks * (uint64_t)n_cfgs;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint64_t slot = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int ctx_stride = slot_stride;
    uint32_t* tbase = tables + slot * (VPAQ_NIN - 1) * ctx_stride;
    int* wslot = weights + slot * 8 * VPAQ_MIX_SETS * VPAQ_NIN;
    uint16_t* apm = apms + slot * VPAQ_APM_TOTAL;
    uint16_t* iprob = iprobs + slot * VPAQ_IPROB_N;
    uint32_t* match_table = match_tables + slot * ctx_stride;
    uint16_t* ext = exts + slot * VPAQ_EXT_N;
    for (uint64_t job = slot; job < n_jobs; job += stride) {
        int unit = (int)(job / (uint64_t)n_cfgs);
        int cfg = (int)(job % (uint64_t)n_cfgs);
        VpaqParamsC p = cfgs[cfg];
        uint32_t tsize = 1u << p.table_bits;
        uint32_t tmask = tsize - 1;
        uint32_t a = chunk_sec[unit], b = chunk_sec[unit + 1];
        uint64_t n = vpaq_encode_chunk(idx, a, b, palettes, below, classes, p, tbase,
                                       ctx_stride, tsize, tmask, wslot, apm, iprob,
                                       match_table, ext, stretch, squash, nullptr, 0ull, nullptr);
        sizes[job] = (unsigned long long)n;
    }
}

// One batch of global job indices, handed to one device by the host scheduler.
// The device-local counter starts at 0 for every batch; each thread claims its
// next job with atomicAdd and exits on its own when the batch is drained. There
// is no __syncthreads() and no fixed job-per-lane assignment, so a thread with
// an expensive configuration (up to 16 context models) cannot stall a fast
// neighbour. Claims, busy cycles and jobs are accumulated into per-device
// counters across all batches.
__global__ void vpaq_search_batch_kernel(
    const uint8_t* idx, const uint16_t* palettes, const uint8_t* below,
    const uint8_t* classes,
    const uint32_t* chunk_sec, int n_chunks, const VpaqParamsC* cfgs, int n_cfgs,
    uint64_t job_start, uint64_t job_end, uint64_t n_jobs,
    uint64_t perm_stride, unsigned long long* batch_counter,
    unsigned long long* sizes, unsigned long long* device_jobs,
    unsigned long long* device_busy_cycles,
    uint32_t* tables, int* weights, uint16_t* apms, uint16_t* iprobs,
    uint32_t* match_tables, uint16_t* exts,
    const int16_t* stretch, const int16_t* squash,
    unsigned long long* claims, unsigned long long* atomic_cycles,
    int slot_stride) {
    uint64_t slot = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int ctx_stride = slot_stride;
    uint32_t* tbase = tables + slot * (VPAQ_NIN - 1) * ctx_stride;
    int* wslot = weights + slot * 8 * VPAQ_MIX_SETS * VPAQ_NIN;
    uint16_t* apm = apms + slot * VPAQ_APM_TOTAL;
    uint16_t* iprob = iprobs + slot * VPAQ_IPROB_N;
    uint32_t* match_table = match_tables + slot * ctx_stride;
    uint16_t* ext = exts + slot * VPAQ_EXT_N;
    uint64_t local_jobs = 0, local_busy = 0;
    uint64_t local_claims = 0, local_atomic = 0;

    for (;;) {
        unsigned long long t0 = clock64();
        uint64_t off = atomicAdd(batch_counter, 1ULL);
        local_atomic += clock64() - t0;
        local_claims++;
        uint64_t logical = job_start + off;
        if (logical >= job_end) break;
        // Scatter consecutive logical job indices across the whole job space.
        // Without this, one batch would be a contiguous group of chunks whose
        // costs can be very different from another batch's. The stride is
        // coprime with n_jobs, so the map is a bijection and no job is missed.
        uint64_t job = (logical * perm_stride) % n_jobs;
        int unit = (int)(job / (uint64_t)n_cfgs);
        int cfg = (int)(job % (uint64_t)n_cfgs);
        VpaqParamsC p = cfgs[cfg];
        uint32_t tsize = 1u << p.table_bits;
        uint32_t tmask = tsize - 1;
        uint32_t a = chunk_sec[unit], b = chunk_sec[unit + 1];
        unsigned long long j0 = clock64();
        uint64_t n = vpaq_encode_chunk(idx, a, b, palettes, below, classes, p, tbase,
                                       ctx_stride, tsize, tmask, wslot, apm, iprob,
                                       match_table, ext, stretch, squash, nullptr, 0ull, nullptr);
        local_busy += clock64() - j0;
        sizes[job] = n;
        local_jobs++;
    }
    if (local_jobs) {
        atomicAdd(device_jobs, local_jobs);
        atomicAdd(device_busy_cycles, local_busy);
    }
    if (local_claims) {
        atomicAdd(claims, local_claims);
        atomicAdd(atomic_cycles, local_atomic);
    }
}

// Every warp runs up to `warp_size` tests. Lane l handles
//   chunk_in_group = l / configs_per_warp,  config = l % configs_per_warp,
// where configs_per_warp = min(n_cfgs, warp_size) and chunks_per_warp =
// warp_size / configs_per_warp. With n_cfgs = 8 on a 32-wide warp a warp tests
// four chunks x eight configs; with n_cfgs = 1 it tests 32 chunks. All lanes
// execute identical instructions (the per-lane params are data); the input
// section bytes, palette lengths and below/class vectors are shared by the
// config lanes of one chunk group. With n_cfgs > warp_size,
// configs_per_warp = warp_size and one warp tests one chunk at a time. When
// n_cfgs does not divide warp_size, the last warp_size % configs_per_warp lanes
// are idle padding and their results are ignored.
//
// Memory: one slot is
//   (VPAQ_NIN - 1) * 32768 * 4  tables     3,801,088 B
//   8 * VPAQ_MIX_SETS * VPAQ_NIN * 4 weights    7,680 B
//   VPAQ_IPROB_N * 2            iprob          4,096 B
//   VPAQ_APM_TOTAL * 2          apm/sse       80,256 B
//   32768 * 4                   match        131,072 B
//   VPAQ_EXT_N * 2              ext              256 B
//                                             ---------
//                                              4,024,448 B (3.84 MiB)
// so a full 32-lane warp needs 122.8 MiB. Only the active lanes
// (configs_per_warp * chunks_per_warp) get a slot; idle lanes map to slot 0
// without touching it.
//
// Returns 1 when this lane encoded a (config, chunk) test. `slot` is
// `warp * active_slots + lane` for an active lane.
__device__ __forceinline__ int vpaq_search_warp_lane(
    const uint8_t* idx, const uint16_t* palettes, const uint8_t* below,
    const uint8_t* classes, const uint32_t* chunk_sec,
    const VpaqParamsC* cfgs, int n_cfgs, int n_chunks, int configs_per_warp,
    int chunks_per_warp, int n_chunk_groups, uint64_t warp_job, int lane,
    uint64_t slot, uint32_t* tables, int* weights, uint16_t* apms,
    uint16_t* iprobs, uint32_t* match_tables, uint16_t* exts,
    const int16_t* stretch, const int16_t* squash,
    unsigned long long* sizes, int ctx_stride) {
    int chunk_group = (int)(warp_job % (uint64_t)n_chunk_groups);
    int group = (int)(warp_job / (uint64_t)n_chunk_groups);
    int chunk_in_group = lane / configs_per_warp;
    int cfg = group * configs_per_warp + lane % configs_per_warp;
    if (chunk_in_group >= chunks_per_warp) return 0;
    uint64_t chunk =
        (uint64_t)chunk_group * (uint64_t)chunks_per_warp + (uint64_t)chunk_in_group;
    if (chunk >= (uint64_t)n_chunks || cfg >= n_cfgs) return 0;
    uint32_t* tbase =
        tables + slot * (uint64_t)(VPAQ_NIN - 1) * (uint64_t)ctx_stride;
    int* wslot = weights + slot * 8 * VPAQ_MIX_SETS * VPAQ_NIN;
    uint16_t* apm = apms + slot * VPAQ_APM_TOTAL;
    uint16_t* iprob = iprobs + slot * VPAQ_IPROB_N;
    uint32_t* match_table = match_tables + slot * ctx_stride;
    uint16_t* ext = exts + slot * VPAQ_EXT_N;
    VpaqParamsC p = cfgs[cfg];
    uint32_t tsize = 1u << p.table_bits;
    uint32_t tmask = tsize - 1;
    uint32_t a = chunk_sec[chunk], b = chunk_sec[chunk + 1];
    uint64_t n = vpaq_encode_chunk(idx, a, b, palettes, below, classes, p, tbase,
                                   ctx_stride, tsize, tmask, wslot, apm, iprob,
                                   match_table, ext, stretch, squash, nullptr, 0ull, nullptr);
    sizes[chunk * (uint64_t)n_cfgs + (uint64_t)cfg] = (unsigned long long)n;
    return 1;
}

// Static warp search. One logical job is a (chunk-group, config-group) pair;
// warp jobs are grid-strided, so every warp stays on one chunk group at a time.
__global__ void vpaq_search_warp_kernel(
    const uint8_t* idx, const uint16_t* palettes, const uint8_t* below,
    const uint8_t* classes, const uint32_t* chunk_sec, int n_chunks,
    const VpaqParamsC* cfgs, int n_cfgs, int configs_per_warp,
    int chunks_per_warp, int n_chunk_groups, uint64_t n_jobs, int warp_size,
    unsigned long long* sizes, uint32_t* tables, int* weights,
    uint16_t* apms, uint16_t* iprobs, uint32_t* match_tables, uint16_t* exts,
    const int16_t* stretch, const int16_t* squash, int slot_stride) {
    int lane = (int)(threadIdx.x % (unsigned)warp_size);
    int warps_per_block = (int)(blockDim.x / (unsigned)warp_size);
    uint64_t warp =
        (uint64_t)blockIdx.x * warps_per_block + (uint64_t)(threadIdx.x / (unsigned)warp_size);
    uint64_t stride = (uint64_t)gridDim.x * warps_per_block;
    int active_slots = configs_per_warp * chunks_per_warp;
    uint64_t lane_slot = lane < active_slots ? (uint64_t)lane : 0;
    uint64_t slot = warp * (uint64_t)active_slots + lane_slot;
    for (uint64_t job = warp; job < n_jobs; job += stride) {
        vpaq_search_warp_lane(idx, palettes, below, classes, chunk_sec, cfgs,
                              n_cfgs, n_chunks, configs_per_warp, chunks_per_warp,
                              n_chunk_groups, job, lane, slot, tables, weights,
                              apms, iprobs, match_tables, exts, stretch, squash,
                              sizes, slot_stride);
    }
}

// Queue version of the warp search. The host hands each device a batch of
// logical (chunk-group, config-group) indices; warps claim those indices with a
// device-local atomicAdd, so a warp that draws expensive configurations cannot
// stall a neighbouring warp. Lane 0 performs the claim and broadcasts it with
// __shfl_sync. Busy cycles and completed tests are accumulated per lane, so the
// existing per-device utilisation report keeps its meaning.
__global__ void vpaq_search_warp_batch_kernel(
    const uint8_t* idx, const uint16_t* palettes, const uint8_t* below,
    const uint8_t* classes, const uint32_t* chunk_sec, int n_chunks,
    const VpaqParamsC* cfgs, int n_cfgs, int configs_per_warp,
    int chunks_per_warp, int n_chunk_groups, int warp_size,
    uint64_t job_start, uint64_t job_end, uint64_t n_jobs, uint64_t perm_stride,
    unsigned long long* batch_counter, unsigned long long* sizes,
    unsigned long long* device_jobs, unsigned long long* device_busy_cycles,
    uint32_t* tables, int* weights, uint16_t* apms, uint16_t* iprobs,
    uint32_t* match_tables, uint16_t* exts, const int16_t* stretch,
    const int16_t* squash, unsigned long long* claims,
    unsigned long long* atomic_cycles, int slot_stride) {
    int lane = (int)(threadIdx.x % (unsigned)warp_size);
    int warps_per_block = (int)(blockDim.x / (unsigned)warp_size);
    uint64_t warp =
        (uint64_t)blockIdx.x * warps_per_block + (uint64_t)(threadIdx.x / (unsigned)warp_size);
    int active_slots = configs_per_warp * chunks_per_warp;
    uint64_t lane_slot = lane < active_slots ? (uint64_t)lane : 0;
    uint64_t slot = warp * (uint64_t)active_slots + lane_slot;
    uint64_t local_jobs = 0, local_busy = 0;
    uint64_t local_claims = 0, local_atomic = 0;

    for (;;) {
        unsigned long long t0 = clock64();
        uint64_t off = 0;
        if (lane == 0) off = atomicAdd(batch_counter, 1ULL);
        off = __shfl_sync(__activemask(), off, 0, warp_size);
        if (lane == 0) {
            local_atomic += clock64() - t0;
            local_claims++;
        }
        uint64_t logical = job_start + off;
        if (logical >= job_end) break;
        uint64_t job = (logical * perm_stride) % n_jobs;
        unsigned long long j0 = clock64();
        int active = vpaq_search_warp_lane(
            idx, palettes, below, classes, chunk_sec, cfgs, n_cfgs, n_chunks,
            configs_per_warp, chunks_per_warp, n_chunk_groups, job, lane, slot,
            tables, weights, apms, iprobs, match_tables, exts, stretch, squash,
            sizes, slot_stride);
        if (active) {
            local_busy += clock64() - j0;
            local_jobs++;
        }
    }
    if (local_jobs) atomicAdd(device_jobs, local_jobs);
    if (local_busy) atomicAdd(device_busy_cycles, local_busy);
    if (lane == 0) {
        if (local_claims) atomicAdd(claims, local_claims);
        if (local_atomic) atomicAdd(atomic_cycles, local_atomic);
    }
}

__global__ void vpaq_decode_kernel(const uint8_t* streams, const uint64_t* stream_off,
                                   const uint64_t* stream_len, const uint16_t* palettes,
                                   const uint8_t* below, const uint8_t* classes,
                                   const uint32_t* chunk_sec,
                                   int n_chunks, const VpaqParamsC* params, uint8_t* out,
                                   uint32_t* tables, int* weights, uint16_t* apms,
                                   uint16_t* iprobs, uint32_t* match_tables, uint16_t* exts,
                                   const int16_t* stretch,
                                   const int16_t* squash, int slots_total, int ctx_stride,
                                   int table_stride, int apm_stride, int match_stride,
                                   int ext_stride) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint64_t wave = 0; wave < (uint64_t)n_chunks; wave += slots_total) {
        uint64_t job = wave + slot;
        bool active = job < (uint64_t)n_chunks;
        if (active) {
            VpaqParamsC p = params[job];
            uint32_t tsize = 1u << p.table_bits;
            uint32_t tmask = tsize - 1;
            uint32_t* tbase = tables + (uint64_t)slot * table_stride;
            int* wslot = weights + (uint64_t)slot * 8 * VPAQ_MIX_SETS * VPAQ_NIN;
            uint16_t* apm = apms + (uint64_t)slot * apm_stride;
            uint16_t* iprob = iprobs + (uint64_t)slot * VPAQ_IPROB_N;
            uint32_t* match_table = match_tables + (uint64_t)slot * match_stride;
            uint16_t* ext = exts + (uint64_t)slot * ext_stride;
            uint32_t a = chunk_sec[job], b = chunk_sec[job + 1];
            vpaq_decode_chunk(streams + stream_off[job], stream_len[job], a, b,
                              palettes, below, classes, out, p, tbase, ctx_stride, tsize,
                              tmask, wslot, apm, iprob, match_table, ext, stretch, squash);
        }
        __syncthreads();
    }
}

// Device properties queried at runtime. The warp size is used exactly as
// reported by cudaDevAttrWarpSize; no kernel assumes a particular width.
struct VpaqDeviceCaps {
    int warp_size;
    int sms;
    int max_threads_per_sm;
    int max_threads_per_block;
    int max_warps_per_sm;
    int max_regs_per_sm;
};

static const int VPAQ_MAX_TABLE_BITS = 18;
static const int VPAQ_ALL_FLAGS = VPAQ_FLAG_APM | VPAQ_FLAG_CLASS_MIX | VPAQ_FLAG_COUNT
    | VPAQ_FLAG_TAG | VPAQ_FLAG_INDIRECT | VPAQ_FLAG_OCC | VPAQ_FLAG_MATCH
    | VPAQ_FLAG_SSE2 | VPAQ_FLAG_GRAD | VPAQ_FLAG_BLOCK_CLASS | VPAQ_FLAG_HIST;

static int vpaq_write_err(char* err, int err_len, const char* fmt, ...) {
    if (err && err_len > 0) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, (size_t)err_len, fmt, ap);
        va_end(ap);
    }
    return 1;
}

static int vpaq_get_attr(int device, cudaDeviceAttr attr, const char* name, int* out,
                         char* err, int err_len) {
    cudaError_t e = cudaDeviceGetAttribute(out, attr, device);
    if (e != cudaSuccess) {
        return vpaq_write_err(err, err_len,
                              "cudaDeviceGetAttribute(%s, device %d) failed: %s",
                              name, device, cudaGetErrorString(e));
    }
    return 0;
}

// Every attribute is checked. A failed query is reported with the attribute
// name; there is no silent fallback to an assumed warp width or SM count.
static int vpaq_query_device_caps(int device, VpaqDeviceCaps* caps, char* err,
                                  int err_len) {
    *caps = VpaqDeviceCaps{};
    cudaError_t e = cudaSetDevice(device);
    if (e != cudaSuccess) {
        return vpaq_write_err(err, err_len, "cudaSetDevice(%d) failed: %s", device,
                              cudaGetErrorString(e));
    }
    int warp = 0, sms = 0, threads = 0, block_threads = 0, regs = 0;
    if (vpaq_get_attr(device, cudaDevAttrWarpSize, "cudaDevAttrWarpSize", &warp,
                      err, err_len)) return 1;
    if (vpaq_get_attr(device, cudaDevAttrMultiProcessorCount,
                      "cudaDevAttrMultiProcessorCount", &sms, err, err_len)) return 1;
    if (vpaq_get_attr(device, cudaDevAttrMaxThreadsPerMultiProcessor,
                      "cudaDevAttrMaxThreadsPerMultiProcessor", &threads, err,
                      err_len)) return 1;
    if (vpaq_get_attr(device, cudaDevAttrMaxThreadsPerBlock,
                      "cudaDevAttrMaxThreadsPerBlock", &block_threads, err,
                      err_len)) return 1;
    if (vpaq_get_attr(device, cudaDevAttrMaxRegistersPerMultiprocessor,
                      "cudaDevAttrMaxRegistersPerMultiprocessor", &regs, err,
                      err_len)) return 1;
    if (warp <= 0) {
        return vpaq_write_err(err, err_len,
                              "cudaDevAttrWarpSize: actual %d, allowed at least 1", warp);
    }
    if (sms <= 0) {
        return vpaq_write_err(err, err_len,
                              "cudaDevAttrMultiProcessorCount: actual %d, allowed at least 1", sms);
    }
    if (threads <= 0) {
        return vpaq_write_err(err, err_len,
                              "cudaDevAttrMaxThreadsPerMultiProcessor: actual %d, allowed at least 1",
                              threads);
    }
    if (block_threads < warp) {
        return vpaq_write_err(err, err_len,
                              "cudaDevAttrMaxThreadsPerBlock: actual %d, allowed at least the warp size %d",
                              block_threads, warp);
    }
    caps->warp_size = warp;
    caps->sms = sms;
    caps->max_threads_per_sm = threads;
    caps->max_threads_per_block = block_threads;
    caps->max_warps_per_sm = threads / warp;
    caps->max_regs_per_sm = regs;
    return 0;
}

static int vpaq_validate_params(const VpaqParamsC* p, int index, const char* what,
                                int max_table_bits, char* err, int err_len) {
    if (!p) {
        return vpaq_write_err(err, err_len, "%s[%d]: null parameter block", what, index);
    }
    if (p->table_bits < 8 || p->table_bits > max_table_bits) {
        return vpaq_write_err(err, err_len,
                              "%s[%d]: table_bits=%d, allowed 8..=%d", what, index,
                              p->table_bits, max_table_bits);
    }
    if (p->ctx_mask <= 0 || (p->ctx_mask & ~0xFFFF) != 0) {
        return vpaq_write_err(err, err_len,
                              "%s[%d]: ctx_mask=0x%x, allowed 0x0001..=0xffff", what,
                              index, (unsigned)p->ctx_mask);
    }
    if (p->table_shift < 1 || p->table_shift > 12) {
        return vpaq_write_err(err, err_len,
                              "%s[%d]: table_shift=%d, allowed 1..=12", what, index,
                              p->table_shift);
    }
    if (p->weight_shift < 1 || p->weight_shift > 20) {
        return vpaq_write_err(err, err_len,
                              "%s[%d]: weight_shift=%d, allowed 1..=20", what, index,
                              p->weight_shift);
    }
    if (p->weight_init < 1 || p->weight_init > (1 << 22)) {
        return vpaq_write_err(err, err_len,
                              "%s[%d]: weight_init=%d, allowed 1..=%d", what, index,
                              p->weight_init, 1 << 22);
    }
    if (p->flags < 0 || (p->flags & ~VPAQ_ALL_FLAGS) != 0) {
        return vpaq_write_err(err, err_len,
                              "%s[%d]: flags=0x%x, allowed a subset of 0x%x", what,
                              index, (unsigned)p->flags, (unsigned)VPAQ_ALL_FLAGS);
    }
    return 0;
}

static int vpaq_validate_offsets(const uint32_t* sec, int n_chunks,
                                 uint64_t n_sections, char* err, int err_len) {
    if (!sec) return vpaq_write_err(err, err_len, "null chunk section offsets");
    if (n_chunks < 1) {
        return vpaq_write_err(err, err_len,
                              "chunk count: actual %d, allowed at least 1", n_chunks);
    }
    if (sec[0] != 0) {
        return vpaq_write_err(err, err_len,
                              "chunk_sec[0]: actual %u, allowed 0", sec[0]);
    }
    for (int i = 0; i < n_chunks; i++) {
        if (sec[i + 1] < sec[i]) {
            return vpaq_write_err(err, err_len,
                                  "chunk_sec[%d]: actual %u, allowed at least chunk_sec[%d]=%u",
                                  i + 1, sec[i + 1], i, sec[i]);
        }
    }
    if ((uint64_t)sec[n_chunks] != n_sections) {
        return vpaq_write_err(err, err_len,
                              "chunk_sec[%d]: actual %u, allowed exactly the section count %llu",
                              n_chunks, sec[n_chunks],
                              (unsigned long long)n_sections);
    }
    return 0;
}

static int vpaq_validate_streams(const uint64_t* off, const uint64_t* len,
                                 int n_chunks, uint64_t streams_bytes, char* err,
                                 int err_len) {
    if (!off || !len) return vpaq_write_err(err, err_len, "null stream offset/length array");
    uint64_t end = 0;
    for (int i = 0; i < n_chunks; i++) {
        if (off[i] != end) {
            return vpaq_write_err(err, err_len,
                                  "stream_off[%d]: actual %llu, allowed exactly %llu (contiguous)",
                                  i, (unsigned long long)off[i], (unsigned long long)end);
        }
        if (len[i] > streams_bytes - end) {
            return vpaq_write_err(err, err_len,
                                  "stream_len[%d]: actual %llu, allowed at most %llu (streams_bytes %llu - offset %llu)",
                                  i, (unsigned long long)len[i],
                                  (unsigned long long)(streams_bytes - end),
                                  (unsigned long long)streams_bytes,
                                  (unsigned long long)end);
        }
        end += len[i];
    }
    if (end != streams_bytes) {
        return vpaq_write_err(err, err_len,
                              "stream lengths: actual total %llu, allowed exactly streams_bytes %llu",
                              (unsigned long long)end, (unsigned long long)streams_bytes);
    }
    return 0;
}

// `VOXC_VPAQ_SEARCH_PACK=pack` opts into the packed (chunk-group, config-group)
// scheduler for experiments. The flat (config, chunk) arbitrary-job scheduler
// is the default: on the RTX 3070, packing is faster only for n_cfg <= 8 and
// is 8-10% slower for n_cfg = 16/32/64, so it is not the default path.
static bool vpaq_pack_requested() {
    const char* s = getenv("VOXC_VPAQ_SEARCH_PACK");
    if (!s || !*s) return false;
    return strcmp(s, "flat") != 0 && strcmp(s, "0") != 0;
}

static bool vpaq_search_shared_flags(const VpaqParamsC* cfgs, int n_cfgs) {
    for (int i = 0; i < n_cfgs; i++) {
        if (cfgs[i].flags != VPAQ_SEARCH_FLAGS) return false;
    }
    return true;
}

// Packing is enabled only when the queried width matches the validated one and
// every candidate uses the same model switches. Otherwise the flat mapping is
// used, so neither correctness nor performance depends on the width.
static bool vpaq_pack_supported(int warp_size, const VpaqParamsC* cfgs, int n_cfgs) {
    return vpaq_pack_requested() && warp_size == VPAQ_PACKING_WARP
        && vpaq_search_shared_flags(cfgs, n_cfgs);
}

static int vpaq_packing_factors(int warp_size, int n_cfgs, int* configs_per_warp,
                                int* chunks_per_warp, char* err, int err_len) {
    if (warp_size <= 0) {
        return vpaq_write_err(err, err_len,
                              "packing warp size: actual %d, allowed at least 1", warp_size);
    }
    if (n_cfgs <= 0) {
        return vpaq_write_err(err, err_len,
                              "packing config count: actual %d, allowed at least 1", n_cfgs);
    }
    int c = n_cfgs < warp_size ? n_cfgs : warp_size;
    int h = warp_size / c;
    if (h < 1) {
        return vpaq_write_err(err, err_len,
                              "packing chunks per warp: actual %d, allowed at least 1 (warp_size %d / configs_per_warp %d)",
                              h, warp_size, c);
    }
    *configs_per_warp = c;
    *chunks_per_warp = h;
    return 0;
}

// Four warps per block, limited by the queried max threads per block and max
// warps per SM. The block is always a whole number of warps, so the kernel can
// find its lane with threadIdx.x % warp_size.
static int vpaq_block_threads(const VpaqDeviceCaps& caps, int warps_wanted, char* err,
                              int err_len) {
    if (caps.warp_size <= 0) {
        vpaq_write_err(err, err_len,
                       "block warp size: actual %d, allowed at least 1", caps.warp_size);
        return -1;
    }
    if (warps_wanted < 1) {
        vpaq_write_err(err, err_len,
                       "requested warps per block: actual %d, allowed at least 1",
                       warps_wanted);
        return -1;
    }
    if (caps.max_warps_per_sm <= 0) {
        vpaq_write_err(err, err_len,
                       "max warps per SM: actual %d, allowed at least 1",
                       caps.max_warps_per_sm);
        return -1;
    }
    int wanted = warps_wanted;
    if (wanted > caps.max_warps_per_sm) wanted = caps.max_warps_per_sm;
    int threads = caps.warp_size * wanted;
    if (threads > caps.max_threads_per_block)
        threads = (caps.max_threads_per_block / caps.warp_size) * caps.warp_size;
    if (threads < caps.warp_size) {
        vpaq_write_err(err, err_len,
                       "block threads: actual %d, allowed at least the warp size %d",
                       threads, caps.warp_size);
        return -1;
    }
    return threads;
}

// Bytes for one (chunk, config) model slot, i.e. one lane's tables.
static size_t vpaq_search_slot_bytes(size_t stride) {
    return (size_t)(VPAQ_NIN - 1) * stride * sizeof(uint32_t)
        + (size_t)VPAQ_IPROB_N * sizeof(uint16_t)
        + 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int)
        + (size_t)VPAQ_APM_TOTAL * sizeof(uint16_t)
        + stride * sizeof(uint32_t)
        + (size_t)VPAQ_EXT_N * sizeof(uint16_t);
}

// Number of slots to allocate, rounded up to a whole block. The old version
// silently bumped a too-small slot count up to one block, which could allocate
// more memory than the device reported free. This version never exceeds the
// memory budget: if even one block does not fit, it returns an error naming
// the actual slot capacity and the required block size.
static int vpaq_slots(uint64_t free_bytes, size_t per_slot, int jobs, int block,
                      int* slots_out, char* err, int err_len) {
    if (per_slot == 0) {
        return vpaq_write_err(err, err_len, "slot size: actual 0 bytes, allowed at least 1");
    }
    if (jobs < 1) {
        return vpaq_write_err(err, err_len, "slot jobs: actual %d, allowed at least 1", jobs);
    }
    if (block < 1) {
        return vpaq_write_err(err, err_len, "block size: actual %d, allowed at least 1", block);
    }
    uint64_t usable = (free_bytes * 3 / 5) / (uint64_t)per_slot;
    uint64_t b = (uint64_t)block;
    uint64_t blocks_by_mem = usable / b;
    if (blocks_by_mem == 0) {
        return vpaq_write_err(err, err_len,
                              "device memory fits %llu model slots of %llu bytes, but one block needs %llu slots",
                              (unsigned long long)usable, (unsigned long long)per_slot,
                              (unsigned long long)b);
    }
    uint64_t blocks_by_jobs = ((uint64_t)jobs + b - 1) / b;
    uint64_t blocks = blocks_by_mem < blocks_by_jobs ? blocks_by_mem : blocks_by_jobs;
    if (blocks > (uint64_t)INT_MAX / b) {
        return vpaq_write_err(err, err_len,
                              "slot count overflow: %llu blocks x %llu slots per block",
                              (unsigned long long)blocks, (unsigned long long)b);
    }
    *slots_out = (int)(blocks * b);
    return 0;
}

static int vpaq_alloc_common(int device, uint64_t* free_bytes, char* err, int err_len) {
    cudaError_t e = cudaSetDevice(device);
    if (e != cudaSuccess) {
        return vpaq_write_err(err, err_len, "cudaSetDevice(%d) failed: %s", device,
                              cudaGetErrorString(e));
    }
    size_t free_mem = 0, total_mem = 0;
    e = cudaMemGetInfo(&free_mem, &total_mem);
    if (e != cudaSuccess) {
        return vpaq_write_err(err, err_len, "cudaMemGetInfo(device %d) failed: %s",
                              device, cudaGetErrorString(e));
    }
    *free_bytes = (uint64_t)free_mem;
    return 0;
}

template <typename T>
static void vpaq_free_one(T*& p, cudaError_t* first_error) {
    if (!p) return;
    cudaError_t e = cudaFree(p);
    p = nullptr;
    if (e != cudaSuccess && first_error && *first_error == cudaSuccess) *first_error = e;
}

extern "C" int vpaq_encode_chunks_cuda(
    const uint8_t* idx, uint64_t idx_bytes,
    const uint16_t* palettes, const uint8_t* classes, const uint8_t* below,
    const uint32_t* chunk_sec,
    int n_chunks, int device, const VpaqParamsC* params, uint8_t* out,
    const uint64_t* out_offsets, uint64_t out_bytes, uint64_t* out_lens,
    char* err, int err_len) {
    uint8_t* d_idx = nullptr;
    uint16_t* d_pal = nullptr;
    uint8_t* d_cls = nullptr;
    uint8_t* d_below = nullptr;
    uint32_t* d_sec = nullptr;
    uint8_t* d_out = nullptr;
    uint64_t* d_off = nullptr;
    uint64_t* d_lens = nullptr;
    int* d_errors = nullptr;
    uint32_t* d_tables = nullptr;
    int* d_w = nullptr;
    uint16_t* d_iprob = nullptr;
    uint16_t* d_apm = nullptr;
    uint32_t* d_match = nullptr;
    uint16_t* d_ext = nullptr;
    int16_t* d_st = nullptr;
    int16_t* d_sq = nullptr;
    VpaqParamsC* d_params = nullptr;

    auto release = [&]() {
        cudaError_t first = cudaSuccess;
        vpaq_free_one(d_idx, &first);
        vpaq_free_one(d_pal, &first);
        vpaq_free_one(d_cls, &first);
        vpaq_free_one(d_below, &first);
        vpaq_free_one(d_sec, &first);
        vpaq_free_one(d_out, &first);
        vpaq_free_one(d_off, &first);
        vpaq_free_one(d_lens, &first);
        vpaq_free_one(d_errors, &first);
        vpaq_free_one(d_tables, &first);
        vpaq_free_one(d_w, &first);
        vpaq_free_one(d_iprob, &first);
        vpaq_free_one(d_apm, &first);
        vpaq_free_one(d_match, &first);
        vpaq_free_one(d_ext, &first);
        vpaq_free_one(d_st, &first);
        vpaq_free_one(d_sq, &first);
        vpaq_free_one(d_params, &first);
        return first;
    };
    auto fail = [&](const char* call, cudaError_t e) {
        release();
        return vpaq_write_err(err, err_len, "%s failed: %s", call, cudaGetErrorString(e));
    };
    auto failmsg = [&](const char* msg) {
        release();
        return vpaq_write_err(err, err_len, "%s", msg);
    };

    if (n_chunks < 1) {
        return failmsg("chunk count: actual value below 1, allowed at least 1");
    }
    if (idx_bytes % 4096 != 0) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "idx_bytes: actual %llu, allowed a multiple of 4096 bytes per section",
                 (unsigned long long)idx_bytes);
        return failmsg(msg);
    }
    uint64_t n_sections = idx_bytes / 4096;
    if (vpaq_validate_offsets(chunk_sec, n_chunks, n_sections, err, err_len)) {
        release();
        return 1;
    }
    if (idx_bytes && !idx) return failmsg("idx buffer: null with non-zero length");
    if (n_sections && !palettes) return failmsg("palettes buffer: null with non-zero section count");
    if (n_sections && !classes) return failmsg("classes buffer: null with non-zero section count");
    if (n_sections && !below) return failmsg("below buffer: null with non-zero section count");
    if (!params) return failmsg("params buffer: null");
    if (!out || !out_offsets || !out_lens) return failmsg("output buffers: null");
    for (int i = 0; i < n_chunks; i++) {
        if (vpaq_validate_params(&params[i], i, "params", VPAQ_MAX_TABLE_BITS,
                                 err, err_len)) {
            release();
            return 1;
        }
    }
    if (out_offsets[0] != 0) {
        char msg[160];
        snprintf(msg, sizeof(msg), "out_offsets[0]: actual %llu, allowed 0",
                 (unsigned long long)out_offsets[0]);
        return failmsg(msg);
    }
    for (int i = 0; i < n_chunks; i++) {
        if (out_offsets[i] >= out_bytes) {
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "out_offsets[%d]: actual %llu, allowed less than out_bytes %llu",
                     i, (unsigned long long)out_offsets[i],
                     (unsigned long long)out_bytes);
            return failmsg(msg);
        }
        if (i > 0 && out_offsets[i] < out_offsets[i - 1]) {
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "out_offsets[%d]: actual %llu, allowed at least out_offsets[%d]=%llu",
                     i, (unsigned long long)out_offsets[i], i - 1,
                     (unsigned long long)out_offsets[i - 1]);
            return failmsg(msg);
        }
    }

    uint64_t free_bytes = 0;
    if (vpaq_alloc_common(device, &free_bytes, err, err_len)) {
        release();
        return 1;
    }
    VpaqDeviceCaps caps;
    if (vpaq_query_device_caps(device, &caps, err, err_len)) {
        release();
        return 1;
    }
    int block = vpaq_block_threads(caps, 4, err, err_len);
    if (block < 0) {
        release();
        return 1;
    }

    cudaError_t e;
    if ((e = cudaMalloc(&d_idx, idx_bytes ? idx_bytes : 1)) != cudaSuccess) return fail("cudaMalloc(idx)", e);
    if ((e = cudaMemcpy(d_idx, idx, idx_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(idx)", e);
    if ((e = cudaMalloc(&d_pal, (n_sections ? n_sections : 1) * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(palettes)", e);
    if ((e = cudaMemcpy(d_pal, palettes, n_sections * sizeof(uint16_t), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(palettes)", e);
    if ((e = cudaMalloc(&d_cls, (n_sections ? n_sections : 1) * VPAQ_CLASS_STRIDE)) != cudaSuccess) return fail("cudaMalloc(classes)", e);
    if ((e = cudaMemcpy(d_cls, classes, n_sections * VPAQ_CLASS_STRIDE, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(classes)", e);
    if ((e = cudaMalloc(&d_below, n_sections ? n_sections : 1)) != cudaSuccess) return fail("cudaMalloc(below)", e);
    if ((e = cudaMemcpy(d_below, below, n_sections, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(below)", e);
    if ((e = cudaMalloc(&d_sec, sizeof(uint32_t) * (size_t)(n_chunks + 1))) != cudaSuccess) return fail("cudaMalloc(chunk_sec)", e);
    if ((e = cudaMemcpy(d_sec, chunk_sec, sizeof(uint32_t) * (size_t)(n_chunks + 1), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(chunk_sec)", e);
    if ((e = cudaMalloc(&d_off, sizeof(uint64_t) * (size_t)n_chunks)) != cudaSuccess) return fail("cudaMalloc(out_offsets)", e);
    if ((e = cudaMemcpy(d_off, out_offsets, sizeof(uint64_t) * (size_t)n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(out_offsets)", e);
    if ((e = cudaMalloc(&d_lens, sizeof(uint64_t) * (size_t)n_chunks)) != cudaSuccess) return fail("cudaMalloc(out_lens)", e);
    if ((e = cudaMalloc(&d_errors, sizeof(int) * (size_t)n_chunks)) != cudaSuccess) return fail("cudaMalloc(errors)", e);
    if ((e = cudaMemset(d_errors, 0, sizeof(int) * (size_t)n_chunks)) != cudaSuccess) return fail("cudaMemset(errors)", e);
    if ((e = cudaMalloc(&d_out, out_bytes ? out_bytes : 1)) != cudaSuccess) return fail("cudaMalloc(out)", e);
    auto stretch = make_stretch();
    auto squash = make_squash();
    if ((e = cudaMalloc(&d_st, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("cudaMalloc(stretch)", e);
    if ((e = cudaMalloc(&d_sq, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("cudaMalloc(squash)", e);
    if ((e = cudaMemcpy(d_st, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(stretch)", e);
    if ((e = cudaMemcpy(d_sq, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(squash)", e);
    int max_bits = 8;
    for (int i = 0; i < n_chunks; i++)
        if (params[i].table_bits > max_bits) max_bits = params[i].table_bits;
    int ctx_stride = 1 << max_bits;
    size_t per_slot = (size_t)(VPAQ_NIN - 1) * (size_t)ctx_stride * sizeof(uint32_t)
        + (size_t)VPAQ_IPROB_N * sizeof(uint16_t)
        + 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int)
        + (size_t)VPAQ_APM_TOTAL * sizeof(uint16_t)
        + (size_t)ctx_stride * sizeof(uint32_t)
        + (size_t)VPAQ_EXT_N * sizeof(uint16_t);
    int slots = 0;
    if (vpaq_slots(free_bytes, per_slot, n_chunks, block, &slots, err, err_len)) {
        release();
        return 1;
    }
    if ((e = cudaMalloc(&d_tables, (size_t)slots * (VPAQ_NIN - 1) * (size_t)ctx_stride * sizeof(uint32_t))) != cudaSuccess) return fail("cudaMalloc(tables)", e);
    if ((e = cudaMalloc(&d_w, (size_t)slots * 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int))) != cudaSuccess) return fail("cudaMalloc(weights)", e);
    if ((e = cudaMalloc(&d_iprob, (size_t)slots * VPAQ_IPROB_N * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(iprob)", e);
    if ((e = cudaMalloc(&d_apm, (size_t)slots * VPAQ_APM_TOTAL * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(apm)", e);
    if ((e = cudaMalloc(&d_match, (size_t)slots * (size_t)ctx_stride * sizeof(uint32_t))) != cudaSuccess) return fail("cudaMalloc(match)", e);
    if ((e = cudaMalloc(&d_ext, (size_t)slots * VPAQ_EXT_N * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(ext)", e);
    if ((e = cudaMalloc(&d_params, sizeof(VpaqParamsC) * (size_t)n_chunks)) != cudaSuccess) return fail("cudaMalloc(params)", e);
    if ((e = cudaMemcpy(d_params, params, sizeof(VpaqParamsC) * (size_t)n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(params)", e);
    vpaq_kernel<<<slots / block, block>>>(d_idx, d_pal, d_below, d_cls, d_sec, n_chunks, d_params,
                                    d_out, d_off, d_lens, d_tables, d_w, d_apm, d_iprob,
                                    d_match, d_ext, d_st, d_sq, slots, ctx_stride, d_errors);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail("kernel launch (vpaq_kernel)", e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail("cudaDeviceSynchronize", e);
    if ((e = cudaMemcpy(out, d_out, out_bytes ? out_bytes : 1, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("cudaMemcpy(out)", e);
    if ((e = cudaMemcpy(out_lens, d_lens, sizeof(uint64_t) * (size_t)n_chunks, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("cudaMemcpy(out_lens)", e);
    {
        std::vector<int> overflowed((size_t)n_chunks);
        if ((e = cudaMemcpy(overflowed.data(), d_errors, sizeof(int) * (size_t)n_chunks, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("cudaMemcpy(errors)", e);
        for (int i = 0; i < n_chunks; i++) {
            if (overflowed[(size_t)i]) {
                return vpaq_write_err(err, err_len,
                    "chunk %d overran its %llu-byte output slot; refusing the stream",
                    i, (unsigned long long)out_lens[i]);
            }
        }
    }
    cudaError_t free_error = release();
    if (free_error != cudaSuccess) return fail("cudaFree", free_error);
    return 0;
}

// One-thread voxel-PAQ benchmark. Allocates and copies all inputs once (setup),
// then launches vpaq_bench_kernel for `warmup` untimed iterations and
// `iters` timed iterations. The per-chunk clock64 cycles are written to
// cycles[iter*n_chunks + chunk]. iter_ms[iter] is the CUDA-event wall time of
// that iteration, so a caller can convert cycles to ns (the SM clock can boost
// or drop during the run). The encoded streams remain in `out` from the last
// timed iteration for a byte-for-byte CPU/GPU comparison.
extern "C" int vpaq_bench_1t_cuda(
    const uint8_t* idx, uint64_t idx_bytes,
    const uint16_t* palettes, const uint8_t* classes, const uint8_t* below,
    const uint32_t* chunk_sec, int n_chunks, int device,
    const VpaqParamsC* params, uint8_t* out, const uint64_t* out_offsets,
    uint64_t out_bytes, uint64_t* out_lens,
    int warmup, int iters, double* setup_ms, double* iter_ms,
    uint64_t* cycles, int* clock_khz, int* sms, int* cc_major,
    int* cc_minor, int* mem_clock_khz, char* err, int err_len) {
    uint8_t* d_idx = nullptr;
    uint16_t* d_pal = nullptr;
    uint8_t* d_cls = nullptr;
    uint8_t* d_below = nullptr;
    uint32_t* d_sec = nullptr;
    uint8_t* d_out = nullptr;
    uint64_t* d_off = nullptr;
    uint64_t* d_lens = nullptr;
    uint64_t* d_cycles = nullptr;
    uint32_t* d_tables = nullptr;
    int* d_w = nullptr;
    uint16_t* d_iprob = nullptr;
    uint16_t* d_apm = nullptr;
    uint32_t* d_match = nullptr;
    uint16_t* d_ext = nullptr;
    int16_t* d_st = nullptr;
    int16_t* d_sq = nullptr;
    VpaqParamsC* d_params = nullptr;
    cudaEvent_t ev0 = nullptr;
    cudaEvent_t ev1 = nullptr;

    auto release = [&]() {
        cudaError_t first = cudaSuccess;
        if (ev0) {
            cudaError_t x = cudaEventDestroy(ev0);
            ev0 = nullptr;
            if (x != cudaSuccess && first == cudaSuccess) first = x;
        }
        if (ev1) {
            cudaError_t x = cudaEventDestroy(ev1);
            ev1 = nullptr;
            if (x != cudaSuccess && first == cudaSuccess) first = x;
        }
        vpaq_free_one(d_idx, &first);
        vpaq_free_one(d_pal, &first);
        vpaq_free_one(d_cls, &first);
        vpaq_free_one(d_below, &first);
        vpaq_free_one(d_sec, &first);
        vpaq_free_one(d_out, &first);
        vpaq_free_one(d_off, &first);
        vpaq_free_one(d_lens, &first);
        vpaq_free_one(d_cycles, &first);
        vpaq_free_one(d_tables, &first);
        vpaq_free_one(d_w, &first);
        vpaq_free_one(d_iprob, &first);
        vpaq_free_one(d_apm, &first);
        vpaq_free_one(d_match, &first);
        vpaq_free_one(d_ext, &first);
        vpaq_free_one(d_st, &first);
        vpaq_free_one(d_sq, &first);
        vpaq_free_one(d_params, &first);
        return first;
    };
    auto fail = [&](const char* call, cudaError_t e) {
        release();
        return vpaq_write_err(err, err_len, "%s failed: %s", call, cudaGetErrorString(e));
    };
    auto failmsg = [&](const char* msg) {
        release();
        return vpaq_write_err(err, err_len, "%s", msg);
    };

    if (n_chunks < 1) return failmsg("chunk count: actual value below 1, allowed at least 1");
    if (iters < 1) return failmsg("timed iterations: actual value below 1, allowed at least 1");
    if (warmup < 0) return failmsg("warmup iterations: actual value below 0, allowed at least 0");
    if (!out || !out_offsets || !out_lens || !params || !setup_ms || !iter_ms
        || !cycles || !clock_khz || !sms || !cc_major || !cc_minor
        || !mem_clock_khz) {
        return failmsg("benchmark output pointers: null");
    }
    if (idx_bytes % 4096 != 0) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "idx_bytes: actual %llu, allowed a multiple of 4096 bytes per section",
                 (unsigned long long)idx_bytes);
        return failmsg(msg);
    }
    uint64_t n_sections = idx_bytes / 4096;
    if (vpaq_validate_offsets(chunk_sec, n_chunks, n_sections, err, err_len)) {
        release();
        return 1;
    }
    if (vpaq_validate_params(&params[0], 0, "params", VPAQ_MAX_TABLE_BITS, err,
                             err_len)) {
        release();
        return 1;
    }
    if (idx_bytes && !idx) return failmsg("idx buffer: null with non-zero length");
    if (n_sections && !palettes) return failmsg("palettes buffer: null with non-zero section count");
    if (n_sections && !classes) return failmsg("classes buffer: null with non-zero section count");
    if (n_sections && !below) return failmsg("below buffer: null with non-zero section count");
    if (out_offsets[0] != 0) {
        char msg[160];
        snprintf(msg, sizeof(msg), "out_offsets[0]: actual %llu, allowed 0",
                 (unsigned long long)out_offsets[0]);
        return failmsg(msg);
    }
    for (int i = 0; i < n_chunks; i++) {
        if (out_offsets[i] >= out_bytes) {
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "out_offsets[%d]: actual %llu, allowed less than out_bytes %llu",
                     i, (unsigned long long)out_offsets[i],
                     (unsigned long long)out_bytes);
            return failmsg(msg);
        }
        if (i > 0 && out_offsets[i] < out_offsets[i - 1]) {
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "out_offsets[%d]: actual %llu, allowed at least out_offsets[%d]=%llu",
                     i, (unsigned long long)out_offsets[i], i - 1,
                     (unsigned long long)out_offsets[i - 1]);
            return failmsg(msg);
        }
    }
    if ((uint64_t)n_chunks > UINT64_MAX / (uint64_t)iters) {
        return failmsg("benchmark cycle count: n_chunks x iters overflows uint64");
    }

    uint64_t free_bytes = 0;
    if (vpaq_alloc_common(device, &free_bytes, err, err_len)) {
        release();
        return 1;
    }
    auto setup_start = std::chrono::steady_clock::now();

    cudaError_t e;
    if ((e = cudaMalloc(&d_idx, idx_bytes ? idx_bytes : 1)) != cudaSuccess) return fail("cudaMalloc(idx)", e);
    if ((e = cudaMemcpy(d_idx, idx, idx_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(idx)", e);
    if ((e = cudaMalloc(&d_pal, (n_sections ? n_sections : 1) * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(palettes)", e);
    if ((e = cudaMemcpy(d_pal, palettes, n_sections * sizeof(uint16_t), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(palettes)", e);
    if ((e = cudaMalloc(&d_cls, (n_sections ? n_sections : 1) * VPAQ_CLASS_STRIDE)) != cudaSuccess) return fail("cudaMalloc(classes)", e);
    if ((e = cudaMemcpy(d_cls, classes, n_sections * VPAQ_CLASS_STRIDE, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(classes)", e);
    if ((e = cudaMalloc(&d_below, n_sections ? n_sections : 1)) != cudaSuccess) return fail("cudaMalloc(below)", e);
    if ((e = cudaMemcpy(d_below, below, n_sections, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(below)", e);
    if ((e = cudaMalloc(&d_sec, sizeof(uint32_t) * (size_t)(n_chunks + 1))) != cudaSuccess) return fail("cudaMalloc(chunk_sec)", e);
    if ((e = cudaMemcpy(d_sec, chunk_sec, sizeof(uint32_t) * (size_t)(n_chunks + 1), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(chunk_sec)", e);
    if ((e = cudaMalloc(&d_params, sizeof(VpaqParamsC))) != cudaSuccess) return fail("cudaMalloc(params)", e);
    if ((e = cudaMemcpy(d_params, params, sizeof(VpaqParamsC), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(params)", e);
    if ((e = cudaMalloc(&d_off, sizeof(uint64_t) * (size_t)n_chunks)) != cudaSuccess) return fail("cudaMalloc(out_offsets)", e);
    if ((e = cudaMemcpy(d_off, out_offsets, sizeof(uint64_t) * (size_t)n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(out_offsets)", e);
    if ((e = cudaMalloc(&d_lens, sizeof(uint64_t) * (size_t)n_chunks)) != cudaSuccess) return fail("cudaMalloc(out_lens)", e);
    if ((e = cudaMalloc(&d_cycles, sizeof(uint64_t) * (size_t)n_chunks * (size_t)iters)) != cudaSuccess) return fail("cudaMalloc(cycles)", e);
    if ((e = cudaMalloc(&d_out, out_bytes ? out_bytes : 1)) != cudaSuccess) return fail("cudaMalloc(out)", e);
    auto stretch = make_stretch();
    auto squash = make_squash();
    if ((e = cudaMalloc(&d_st, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("cudaMalloc(stretch)", e);
    if ((e = cudaMalloc(&d_sq, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("cudaMalloc(squash)", e);
    if ((e = cudaMemcpy(d_st, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(stretch)", e);
    if ((e = cudaMemcpy(d_sq, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(squash)", e);
    int ctx_stride = 1 << params[0].table_bits;
    // One GPU thread uses one slot's tables.
    if ((e = cudaMalloc(&d_tables, (size_t)(VPAQ_NIN - 1) * (size_t)ctx_stride * sizeof(uint32_t))) != cudaSuccess) return fail("cudaMalloc(tables)", e);
    if ((e = cudaMalloc(&d_w, (size_t)8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int))) != cudaSuccess) return fail("cudaMalloc(weights)", e);
    if ((e = cudaMalloc(&d_iprob, (size_t)VPAQ_IPROB_N * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(iprob)", e);
    if ((e = cudaMalloc(&d_apm, (size_t)VPAQ_APM_TOTAL * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(apm)", e);
    if ((e = cudaMalloc(&d_match, (size_t)ctx_stride * sizeof(uint32_t))) != cudaSuccess) return fail("cudaMalloc(match)", e);
    if ((e = cudaMalloc(&d_ext, (size_t)VPAQ_EXT_N * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(ext)", e);
    if ((e = cudaEventCreate(&ev0)) != cudaSuccess) return fail("cudaEventCreate(ev0)", e);
    if ((e = cudaEventCreate(&ev1)) != cudaSuccess) return fail("cudaEventCreate(ev1)", e);
    *setup_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - setup_start).count();

    // Device attributes describe the core the single thread runs on and the
    // layout around it (SM count, max SM and memory clocks).
    if (vpaq_get_attr(device, cudaDevAttrClockRate, "cudaDevAttrClockRate",
                      clock_khz, err, err_len)) { release(); return 1; }
    if (vpaq_get_attr(device, cudaDevAttrMultiProcessorCount,
                      "cudaDevAttrMultiProcessorCount", sms, err, err_len)) {
        release(); return 1;
    }
    if (vpaq_get_attr(device, cudaDevAttrComputeCapabilityMajor,
                      "cudaDevAttrComputeCapabilityMajor", cc_major, err,
                      err_len)) { release(); return 1; }
    if (vpaq_get_attr(device, cudaDevAttrComputeCapabilityMinor,
                      "cudaDevAttrComputeCapabilityMinor", cc_minor, err,
                      err_len)) { release(); return 1; }
    if (vpaq_get_attr(device, cudaDevAttrMemoryClockRate,
                      "cudaDevAttrMemoryClockRate", mem_clock_khz, err,
                      err_len)) { release(); return 1; }
    if (*clock_khz <= 0 || *sms <= 0 || *mem_clock_khz <= 0 || *cc_major < 0
        || *cc_minor < 0) {
        char msg[256];
        snprintf(msg, sizeof(msg),
                 "device attributes: clock_khz=%d, sms=%d, mem_clock_khz=%d, cc=%d.%d (clocks and SMs must be > 0, CC >= 0)",
                 *clock_khz, *sms, *mem_clock_khz, *cc_major, *cc_minor);
        return failmsg(msg);
    }

    for (int it = -warmup; it < iters; it++) {
        uint64_t* cyc = d_cycles + (it < 0 ? 0 : (size_t)it * (size_t)n_chunks);
        if ((e = cudaEventRecord(ev0)) != cudaSuccess)
            return fail("cudaEventRecord(ev0)", e);
        vpaq_bench_kernel<<<1, 1>>>(d_idx, d_pal, d_below, d_cls, d_sec, n_chunks,
                                    d_params, d_out, d_off, d_lens, cyc, d_tables,
                                    d_w, d_apm, d_iprob, d_match, d_ext, d_st, d_sq,
                                    ctx_stride);
        if ((e = cudaEventRecord(ev1)) != cudaSuccess)
            return fail("cudaEventRecord(ev1)", e);
        if ((e = cudaGetLastError()) != cudaSuccess) return fail("kernel launch (vpaq_bench_kernel)", e);
        if ((e = cudaEventSynchronize(ev1)) != cudaSuccess)
            return fail("cudaEventSynchronize", e);
        if (it >= 0) {
            float ms = 0.0f;
            if ((e = cudaEventElapsedTime(&ms, ev0, ev1)) != cudaSuccess)
                return fail("cudaEventElapsedTime", e);
            iter_ms[it] = (double)ms;
        }
    }
    if ((e = cudaMemcpy(out, d_out, out_bytes ? out_bytes : 1, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("cudaMemcpy(out)", e);
    if ((e = cudaMemcpy(out_lens, d_lens, sizeof(uint64_t) * (size_t)n_chunks, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("cudaMemcpy(out_lens)", e);
    if ((e = cudaMemcpy(cycles, d_cycles, sizeof(uint64_t) * (size_t)n_chunks * (size_t)iters, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("cudaMemcpy(cycles)", e);
    cudaError_t free_error = release();
    if (free_error != cudaSuccess) return fail("cudaFree/cudaEventDestroy", free_error);
    return 0;
}

extern "C" int vpaq_search_chunks_cuda(
    const uint8_t* idx, uint64_t idx_bytes,
    const uint16_t* palettes, const uint8_t* classes, const uint8_t* below,
    const uint32_t* chunk_sec,
    int n_chunks, const VpaqParamsC* cfgs, int n_cfgs, int slot_bits, int max_slot_bits, int device,
    uint64_t* sizes, char* err, int err_len) {
    uint8_t* d_idx = nullptr;
    uint16_t* d_pal = nullptr;
    uint8_t* d_cls = nullptr;
    uint8_t* d_below = nullptr;
    uint32_t* d_sec = nullptr;
    VpaqParamsC* d_cfgs = nullptr;
    unsigned long long* d_sizes = nullptr;
    uint32_t* d_tables = nullptr;
    int* d_w = nullptr;
    uint16_t* d_iprob = nullptr;
    uint16_t* d_apm = nullptr;
    uint32_t* d_match = nullptr;
    uint16_t* d_ext = nullptr;
    int16_t* d_st = nullptr;
    int16_t* d_sq = nullptr;

    auto release = [&]() {
        cudaError_t first = cudaSuccess;
        vpaq_free_one(d_idx, &first);
        vpaq_free_one(d_pal, &first);
        vpaq_free_one(d_cls, &first);
        vpaq_free_one(d_below, &first);
        vpaq_free_one(d_sec, &first);
        vpaq_free_one(d_cfgs, &first);
        vpaq_free_one(d_sizes, &first);
        vpaq_free_one(d_tables, &first);
        vpaq_free_one(d_w, &first);
        vpaq_free_one(d_iprob, &first);
        vpaq_free_one(d_apm, &first);
        vpaq_free_one(d_match, &first);
        vpaq_free_one(d_ext, &first);
        vpaq_free_one(d_st, &first);
        vpaq_free_one(d_sq, &first);
        return first;
    };
    auto fail = [&](const char* call, cudaError_t e) {
        release();
        return vpaq_write_err(err, err_len, "%s failed: %s", call, cudaGetErrorString(e));
    };
    auto failmsg = [&](const char* msg) {
        release();
        return vpaq_write_err(err, err_len, "%s", msg);
    };

    if (n_chunks < 1) return failmsg("chunk count: actual value below 1, allowed at least 1");
    if (n_cfgs < 1) return failmsg("config count: actual value below 1, allowed at least 1");
    if (max_slot_bits < 8 || max_slot_bits > VPAQ_MAX_TABLE_BITS) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "max_slot_bits: actual %d, allowed 8..=%d", max_slot_bits,
                 VPAQ_MAX_TABLE_BITS);
        return failmsg(msg);
    }
    if (slot_bits < 8 || slot_bits > max_slot_bits) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "search slot_bits: actual %d, allowed 8..=%d", slot_bits,
                 max_slot_bits);
        return failmsg(msg);
    }
    if (idx_bytes % 4096 != 0) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "idx_bytes: actual %llu, allowed a multiple of 4096 bytes per section",
                 (unsigned long long)idx_bytes);
        return failmsg(msg);
    }
    uint64_t n_sections = idx_bytes / 4096;
    if (vpaq_validate_offsets(chunk_sec, n_chunks, n_sections, err, err_len)) {
        release();
        return 1;
    }
    if (!cfgs || !sizes) return failmsg("search configs or sizes buffer: null");
    if (idx_bytes && !idx) return failmsg("idx buffer: null with non-zero length");
    if (n_sections && !palettes) return failmsg("palettes buffer: null with non-zero section count");
    if (n_sections && !classes) return failmsg("classes buffer: null with non-zero section count");
    if (n_sections && !below) return failmsg("below buffer: null with non-zero section count");
    for (int i = 0; i < n_cfgs; i++) {
        if (vpaq_validate_params(&cfgs[i], i, "configs", slot_bits, err, err_len)) {
            release();
            return 1;
        }
    }
    if ((uint64_t)n_chunks > UINT64_MAX / (uint64_t)n_cfgs)
        return failmsg("search result count: n_chunks x n_cfgs overflows uint64");

    uint64_t free_bytes = 0;
    if (vpaq_alloc_common(device, &free_bytes, err, err_len)) {
        release();
        return 1;
    }
    VpaqDeviceCaps caps;
    if (vpaq_query_device_caps(device, &caps, err, err_len)) {
        release();
        return 1;
    }
    int block = vpaq_block_threads(caps, 4, err, err_len);
    if (block < 0) {
        release();
        return 1;
    }

    cudaError_t e;
    if ((e = cudaMalloc(&d_idx, idx_bytes ? idx_bytes : 1)) != cudaSuccess) return fail("cudaMalloc(idx)", e);
    if ((e = cudaMemcpy(d_idx, idx, idx_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(idx)", e);
    if ((e = cudaMalloc(&d_pal, (n_sections ? n_sections : 1) * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(palettes)", e);
    if ((e = cudaMemcpy(d_pal, palettes, n_sections * sizeof(uint16_t), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(palettes)", e);
    if ((e = cudaMalloc(&d_cls, (n_sections ? n_sections : 1) * VPAQ_CLASS_STRIDE)) != cudaSuccess) return fail("cudaMalloc(classes)", e);
    if ((e = cudaMemcpy(d_cls, classes, n_sections * VPAQ_CLASS_STRIDE, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(classes)", e);
    if ((e = cudaMalloc(&d_below, n_sections ? n_sections : 1)) != cudaSuccess) return fail("cudaMalloc(below)", e);
    if ((e = cudaMemcpy(d_below, below, n_sections, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(below)", e);
    if ((e = cudaMalloc(&d_sec, sizeof(uint32_t) * (size_t)(n_chunks + 1))) != cudaSuccess) return fail("cudaMalloc(chunk_sec)", e);
    if ((e = cudaMemcpy(d_sec, chunk_sec, sizeof(uint32_t) * (size_t)(n_chunks + 1), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(chunk_sec)", e);
    if ((e = cudaMalloc(&d_cfgs, sizeof(VpaqParamsC) * (size_t)n_cfgs)) != cudaSuccess) return fail("cudaMalloc(configs)", e);
    if ((e = cudaMemcpy(d_cfgs, cfgs, sizeof(VpaqParamsC) * (size_t)n_cfgs, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(configs)", e);
    size_t n_sizes = (size_t)n_chunks * (size_t)n_cfgs;
    if ((e = cudaMalloc(&d_sizes, sizeof(unsigned long long) * n_sizes)) != cudaSuccess) return fail("cudaMalloc(sizes)", e);
    if ((e = cudaMemset(d_sizes, 0, sizeof(unsigned long long) * n_sizes)) != cudaSuccess) return fail("cudaMemset(sizes)", e);
    auto stretch = make_stretch();
    auto squash = make_squash();
    if ((e = cudaMalloc(&d_st, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("cudaMalloc(stretch)", e);
    if ((e = cudaMalloc(&d_sq, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("cudaMalloc(squash)", e);
    if ((e = cudaMemcpy(d_st, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(stretch)", e);
    if ((e = cudaMemcpy(d_sq, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("cudaMemcpy(squash)", e);
    size_t slot_stride = (size_t)1 << slot_bits;
    size_t per_slot = vpaq_search_slot_bytes(slot_stride);
    bool packed = vpaq_pack_supported(caps.warp_size, cfgs, n_cfgs);
    int warp_size = caps.warp_size;
    int configs_per_warp = 1, chunks_per_warp = 1;
    if (packed && vpaq_packing_factors(warp_size, n_cfgs, &configs_per_warp,
                                       &chunks_per_warp, err, err_len)) {
        release();
        return 1;
    }
    int active_slots = packed ? configs_per_warp * chunks_per_warp : 1;
    int n_chunk_groups = packed
        ? (n_chunks + chunks_per_warp - 1) / chunks_per_warp
        : n_chunks;
    int n_groups = packed
        ? (n_cfgs + configs_per_warp - 1) / configs_per_warp
        : 1;
    uint64_t n_jobs = packed
        ? (uint64_t)n_chunk_groups * (uint64_t)n_groups
        : (uint64_t)n_chunks * (uint64_t)n_cfgs;
    // A packed job covers configs_per_warp * chunks_per_warp tests. When there
    // are fewer packed jobs than a couple of device waves, the flat scheduler
    // exposes more independent warps and wins; fall back instead of keeping a
    // slower path. n_cfg = 1 on a small region is the common case.
    if (packed && n_jobs < (uint64_t)caps.sms * 2) {
        packed = false;
        configs_per_warp = 1;
        chunks_per_warp = 1;
        active_slots = 1;
        n_chunk_groups = n_chunks;
        n_groups = 1;
        n_jobs = (uint64_t)n_chunks * (uint64_t)n_cfgs;
    }
    // One warp per block spreads the (memory-limited) resident warps over as
    // many SMs as possible instead of stacking several warps on a few SMs.
    if (packed) block = warp_size;
    int warps_per_block = packed ? block / warp_size : 1;
    if (warps_per_block < 1) {
        return failmsg("warps per block: actual 0, allowed at least 1");
    }
    int unit = packed ? warps_per_block : block;
    int occ = 0;
    uint64_t core_fit = 0;
    uint64_t mem_fit = 0;
    if (packed) {
        if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                 &occ, vpaq_search_warp_kernel, block, 0)) != cudaSuccess) {
            return fail("cudaOccupancyMaxActiveBlocksPerMultiprocessor(vpaq_search_warp_kernel)", e);
        }
        if (occ < 1) {
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "occupancy for vpaq_search_warp_kernel: actual %d blocks/SM, allowed at least 1",
                     occ);
            return failmsg(msg);
        }
        int warps_per_sm = occ * warps_per_block;
        if (warps_per_sm > caps.max_warps_per_sm) warps_per_sm = caps.max_warps_per_sm;
        core_fit = (uint64_t)caps.sms * (uint64_t)warps_per_sm;
        size_t per_resident = per_slot * (size_t)active_slots;
        mem_fit = ((uint64_t)free_bytes * 3 / 5) / (uint64_t)per_resident;
    } else {
        if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                 &occ, vpaq_search_kernel, block, 0)) != cudaSuccess) {
            return fail("cudaOccupancyMaxActiveBlocksPerMultiprocessor(vpaq_search_kernel)", e);
        }
        if (occ < 1) {
            char msg[192];
            snprintf(msg, sizeof(msg),
                     "occupancy for vpaq_search_kernel: actual %d blocks/SM, allowed at least 1",
                     occ);
            return failmsg(msg);
        }
        uint64_t threads_per_sm = (uint64_t)occ * (uint64_t)block;
        if (threads_per_sm > (uint64_t)caps.max_threads_per_sm)
            threads_per_sm = (uint64_t)caps.max_threads_per_sm;
        core_fit = (uint64_t)caps.sms * threads_per_sm;
        mem_fit = ((uint64_t)free_bytes * 3 / 5) / (uint64_t)per_slot;
    }
    uint64_t max_blocks = mem_fit / (uint64_t)unit;
    if (max_blocks < 1) {
        char msg[224];
        snprintf(msg, sizeof(msg),
                 "device memory fits %llu %s, but one launch unit needs %d; increase free memory or reduce table_bits",
                 (unsigned long long)mem_fit, packed ? "resident warps" : "resident threads",
                 unit);
        return failmsg(msg);
    }
    uint64_t wanted = core_fit < n_jobs ? core_fit : n_jobs;
    uint64_t wanted_blocks = (wanted + (uint64_t)unit - 1) / (uint64_t)unit;
    uint64_t grid = wanted_blocks < max_blocks ? wanted_blocks : max_blocks;
    if (grid < 1) grid = 1;
    if (grid > (uint64_t)INT_MAX) {
        char msg[160];
        snprintf(msg, sizeof(msg), "grid size: actual %llu blocks, allowed at most %d",
                 (unsigned long long)grid, INT_MAX);
        return failmsg(msg);
    }
    size_t slots = packed
        ? (size_t)grid * (size_t)warps_per_block * (size_t)active_slots
        : (size_t)grid * (size_t)block;
    if ((e = cudaMalloc(&d_tables, slots * (VPAQ_NIN - 1) * slot_stride * sizeof(uint32_t))) != cudaSuccess) return fail("cudaMalloc(tables)", e);
    if ((e = cudaMalloc(&d_w, slots * 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int))) != cudaSuccess) return fail("cudaMalloc(weights)", e);
    if ((e = cudaMalloc(&d_iprob, slots * VPAQ_IPROB_N * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(iprob)", e);
    if ((e = cudaMalloc(&d_apm, slots * VPAQ_APM_TOTAL * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(apm)", e);
    if ((e = cudaMalloc(&d_match, slots * slot_stride * sizeof(uint32_t))) != cudaSuccess) return fail("cudaMalloc(match)", e);
    if ((e = cudaMalloc(&d_ext, slots * VPAQ_EXT_N * sizeof(uint16_t))) != cudaSuccess) return fail("cudaMalloc(ext)", e);
    if (packed) {
        vpaq_search_warp_kernel<<<(unsigned)grid, block>>>(
            d_idx, d_pal, d_below, d_cls, d_sec, n_chunks, d_cfgs, n_cfgs,
            configs_per_warp, chunks_per_warp, n_chunk_groups, n_jobs, warp_size,
            d_sizes, d_tables, d_w, d_apm, d_iprob, d_match, d_ext,
            d_st, d_sq, (int)slot_stride);
    } else {
        vpaq_search_kernel<<<(unsigned)grid, block>>>(d_idx, d_pal, d_below, d_cls, d_sec, n_chunks,
                                            d_cfgs, n_cfgs, d_sizes, d_tables, d_w, d_apm,
                                            d_iprob, d_match, d_ext, d_st, d_sq,
                                            (int)slot_stride);
    }
    if ((e = cudaGetLastError()) != cudaSuccess) return fail("kernel launch (search)", e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail("cudaDeviceSynchronize", e);
    size_t sizes_bytes = sizeof(unsigned long long) * n_sizes;
    auto* host_sizes = (unsigned long long*)malloc(sizes_bytes);
    if (!host_sizes) return fail("malloc(host sizes)", cudaErrorMemoryAllocation);
    if ((e = cudaMemcpy(host_sizes, d_sizes, sizes_bytes, cudaMemcpyDeviceToHost)) != cudaSuccess) {
        free(host_sizes);
        return fail("cudaMemcpy(sizes)", e);
    }
    for (size_t i = 0; i < n_sizes; i++) sizes[i] = (uint64_t)host_sizes[i];
    free(host_sizes);
    cudaError_t free_error = release();
    if (free_error != cudaSuccess) return fail("cudaFree", free_error);
    return 0;
}

// Per-device state for the global queue. Every device gets its own copy of the
// immutable job inputs, its own result array, and a device-local batch counter.
// The only cross-device state is the host scheduler's atomic job counter.
struct VpaqQueueDev {
    int dev = -1;
    uint8_t* idx = nullptr;
    uint16_t* pal = nullptr;
    uint8_t* cls = nullptr;
    uint8_t* below = nullptr;
    uint32_t* sec = nullptr;
    VpaqParamsC* cfgs = nullptr;
    uint64_t* sizes = nullptr;
    uint64_t* jobs = nullptr;
    uint64_t* busy = nullptr;
    uint64_t* claims = nullptr;
    uint64_t* atomic_cycles = nullptr;
    uint64_t* batch_counter = nullptr;
    uint32_t* tables = nullptr;
    int* weights = nullptr;
    uint16_t* apm = nullptr;
    uint16_t* iprob = nullptr;
    uint32_t* match = nullptr;
    uint16_t* ext = nullptr;
    int16_t* stretch = nullptr;
    int16_t* squash = nullptr;
    int slots = 0;
    size_t slot_stride = 0;
    int warps = 0;
    int lanes = 1;
    int block = 0;
    int warps_per_block = 1;
    int warp_size = 0;
    int sms = 0;
    int max_warps_per_sm = 0;
    int configs_per_warp = 1;
    int chunks_per_warp = 1;
    int slots_per_warp = 1;
    int packed = 0;
    int clock_khz = 0;
    int batch_jobs = 0;
    // Host-worker only.
    double ms = 0.0;
    uint64_t host_claims = 0;
    uint64_t host_atomic_ns = 0;
    cudaError_t thread_err = cudaSuccess;
};

// Global atomic (config, unit) job queue across all usable devices.
//
// The single global counter is a host `std::atomic<uint64_t>`. One host worker
// thread per device repeatedly claims a contiguous range with fetch_add and
// launches one batch kernel; inside the kernel, resident threads pull the next
// job from the batch with a device-local atomicAdd until the batch is empty.
// The host never splits chunks or configurations across devices: a larger or
// faster GPU has more resident threads and therefore claims proportionally
// more jobs. There is no mutex.
extern "C" int vpaq_search_queue_multi_cuda(
    const uint8_t* idx, uint64_t idx_bytes,
    const uint16_t* palettes, const uint8_t* classes, const uint8_t* below,
    const uint32_t* chunk_sec,
    int n_chunks, const VpaqParamsC* cfgs, int n_cfgs, int slot_bits, int max_slot_bits,
    const int* devices, int n_devices,
    uint64_t* sizes, uint64_t* device_jobs, uint64_t* device_busy_cycles,
    double* device_ms, int* device_slots, int* device_clock_khz,
    int* device_batch_jobs,
    uint64_t* worker_claims, uint64_t* worker_atomic_cycles,
    uint64_t* global_claims, double* global_atomic_ms,
    int* queue_batch,
    char* err, int err_len) {
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        return 1;
    };
    auto failmsg = [&](const char* msg) {
        if (err && err_len > 0) snprintf(err, err_len, "%s", msg);
        return 1;
    };
    if (max_slot_bits < 8 || max_slot_bits > VPAQ_MAX_TABLE_BITS) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "max_slot_bits: actual %d, allowed 8..=%d", max_slot_bits,
                 VPAQ_MAX_TABLE_BITS);
        return failmsg(msg);
    }
    if (slot_bits < 8 || slot_bits > max_slot_bits) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "search slot_bits: actual %d, allowed 8..=%d", slot_bits,
                 max_slot_bits);
        return failmsg(msg);
    }
    if (!cfgs || !sizes || !devices || !device_jobs || !device_busy_cycles
        || !device_ms || !device_slots || !device_clock_khz
        || !device_batch_jobs || !worker_claims || !worker_atomic_cycles
        || !global_claims || !global_atomic_ms || !queue_batch) {
        return failmsg("global queue pointers: null");
    }
    if (n_chunks < 1) return failmsg("chunk count: actual value below 1, allowed at least 1");
    if (n_cfgs < 1) return failmsg("config count: actual value below 1, allowed at least 1");
    if (n_devices < 1) return failmsg("device count: actual value below 1, allowed at least 1");
    if (idx_bytes % 4096 != 0) {
        char msg[192];
        snprintf(msg, sizeof(msg),
                 "idx_bytes: actual %llu, allowed a multiple of 4096 bytes per section",
                 (unsigned long long)idx_bytes);
        return failmsg(msg);
    }
    uint64_t n_sections = idx_bytes / 4096;
    if (vpaq_validate_offsets(chunk_sec, n_chunks, n_sections, err, err_len))
        return 1;
    if (idx_bytes && !idx) return failmsg("idx buffer: null with non-zero length");
    if (n_sections && !palettes) return failmsg("palettes buffer: null with non-zero section count");
    if (n_sections && !classes) return failmsg("classes buffer: null with non-zero section count");
    if (n_sections && !below) return failmsg("below buffer: null with non-zero section count");
    for (int i = 0; i < n_cfgs; i++) {
        if (vpaq_validate_params(&cfgs[i], i, "configs", slot_bits, err, err_len))
            return 1;
    }
    if ((uint64_t)n_chunks > UINT64_MAX / (uint64_t)n_cfgs)
        return failmsg("search result count: n_chunks x n_cfgs overflows uint64");
    for (int i = 0; i < n_devices; i++) {
        if (devices[i] < 0) {
            char msg[128];
            snprintf(msg, sizeof(msg), "devices[%d]: actual %d, allowed at least 0",
                     i, devices[i]);
            return failmsg(msg);
        }
    }
    *worker_claims = 0;
    *worker_atomic_cycles = 0;
    *global_claims = 0;
    *global_atomic_ms = 0.0;

    // Device caps are queried before the job space is fixed. A failed
    // attribute query is fatal: the scheduler never falls back to an assumed
    // warp width or SM count.
    std::vector<VpaqDeviceCaps> caps(n_devices);
    for (int i = 0; i < n_devices; i++) {
        if (vpaq_query_device_caps(devices[i], &caps[i], err, err_len)) return 1;
    }
    // A shared job space uses the narrowest reported width only when packing
    // is enabled (all widths must match the validated one anyway).
    int warp_size = caps[0].warp_size;
    for (int i = 1; i < n_devices; i++) {
        if (caps[i].warp_size < warp_size) warp_size = caps[i].warp_size;
    }
    bool all_pack_width = true;
    for (int i = 0; i < n_devices; i++) {
        if (caps[i].warp_size != VPAQ_PACKING_WARP) all_pack_width = false;
    }
    bool packed = all_pack_width && vpaq_pack_supported(warp_size, cfgs, n_cfgs);
    int configs_per_warp = 1, chunks_per_warp = 1;
    if (packed && vpaq_packing_factors(warp_size, n_cfgs, &configs_per_warp,
                                       &chunks_per_warp, err, err_len)) {
        return 1;
    }
    int slots_per_warp = packed ? configs_per_warp * chunks_per_warp : 1;
    int n_chunk_groups = packed
        ? (n_chunks + chunks_per_warp - 1) / chunks_per_warp
        : n_chunks;
    int n_groups = packed
        ? (n_cfgs + configs_per_warp - 1) / configs_per_warp
        : 1;
    uint64_t n_tests = (uint64_t)n_chunks * (uint64_t)n_cfgs;
    uint64_t n_jobs = packed
        ? (uint64_t)n_chunk_groups * (uint64_t)n_groups
        : n_tests;
    // See the static path: too few packed jobs cannot fill the device wave.
    uint64_t total_sms = 0;
    for (int i = 0; i < n_devices; i++) total_sms += (uint64_t)caps[i].sms;
    if (packed && n_jobs < total_sms * 2) {
        packed = false;
        configs_per_warp = 1;
        chunks_per_warp = 1;
        slots_per_warp = 1;
        n_chunk_groups = n_chunks;
        n_groups = 1;
        n_jobs = n_tests;
    }

    // Warp jobs per resident warp in one device batch (jobs per thread in the
    // flat scheduler). Larger batches amortise the host claim; smaller
    // batches make the cross-device tail finer.
    int batch_per_thread = VPAQ_QUEUE_BATCH;
    if (const char* s = getenv("VOXC_VPAQ_QUEUE_BATCH")) {
        int v = atoi(s);
        if (v >= 1 && v <= 64) batch_per_thread = v;
    }
    *queue_batch = batch_per_thread;

    std::vector<VpaqQueueDev> d(n_devices);
    cudaError_t e;
    if ((e = cudaSetDevice(devices[0])) != cudaSuccess) return fail("set device", e);

    auto release = [&]() {
        cudaError_t first = cudaSuccess;
        for (auto& b : d) {
            if (b.dev < 0) continue;
            cudaError_t se = cudaSetDevice(b.dev);
            if (se != cudaSuccess && first == cudaSuccess) first = se;
            vpaq_free_one(b.idx, &first);
            vpaq_free_one(b.pal, &first);
            vpaq_free_one(b.cls, &first);
            vpaq_free_one(b.below, &first);
            vpaq_free_one(b.sec, &first);
            vpaq_free_one(b.cfgs, &first);
            vpaq_free_one(b.sizes, &first);
            vpaq_free_one(b.jobs, &first);
            vpaq_free_one(b.busy, &first);
            vpaq_free_one(b.claims, &first);
            vpaq_free_one(b.atomic_cycles, &first);
            vpaq_free_one(b.batch_counter, &first);
            vpaq_free_one(b.tables, &first);
            vpaq_free_one(b.weights, &first);
            vpaq_free_one(b.apm, &first);
            vpaq_free_one(b.iprob, &first);
            vpaq_free_one(b.match, &first);
            vpaq_free_one(b.ext, &first);
            vpaq_free_one(b.stretch, &first);
            vpaq_free_one(b.squash, &first);
        }
        return first;
    };

    auto stretch = make_stretch();
    auto squash = make_squash();
    for (int i = 0; i < n_devices; i++) {
        auto& b = d[i];
        b.dev = devices[i];
        if ((e = cudaSetDevice(b.dev)) != cudaSuccess) { release(); return fail("set device", e); }
        if ((e = cudaMalloc(&b.idx, idx_bytes ? idx_bytes : 1)) != cudaSuccess) { release(); return fail("malloc idx", e); }
        if ((e = cudaMemcpy(b.idx, idx, idx_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) { release(); return fail("copy idx", e); }
        if ((e = cudaMalloc(&b.pal, (n_sections ? n_sections : 1) * sizeof(uint16_t))) != cudaSuccess) { release(); return fail("malloc pal", e); }
        if ((e = cudaMemcpy(b.pal, palettes, n_sections * sizeof(uint16_t), cudaMemcpyHostToDevice)) != cudaSuccess) { release(); return fail("copy pal", e); }
        if ((e = cudaMalloc(&b.cls, (n_sections ? n_sections : 1) * VPAQ_CLASS_STRIDE)) != cudaSuccess) { release(); return fail("malloc classes", e); }
        if ((e = cudaMemcpy(b.cls, classes, n_sections * VPAQ_CLASS_STRIDE, cudaMemcpyHostToDevice)) != cudaSuccess) { release(); return fail("copy classes", e); }
        if ((e = cudaMalloc(&b.below, n_sections ? n_sections : 1)) != cudaSuccess) { release(); return fail("malloc below", e); }
        if ((e = cudaMemcpy(b.below, below, n_sections, cudaMemcpyHostToDevice)) != cudaSuccess) { release(); return fail("copy below", e); }
        if ((e = cudaMalloc(&b.sec, sizeof(uint32_t) * (n_chunks + 1))) != cudaSuccess) { release(); return fail("malloc sec", e); }
        if ((e = cudaMemcpy(b.sec, chunk_sec, sizeof(uint32_t) * (n_chunks + 1), cudaMemcpyHostToDevice)) != cudaSuccess) { release(); return fail("copy sec", e); }
        if ((e = cudaMalloc(&b.cfgs, sizeof(VpaqParamsC) * n_cfgs)) != cudaSuccess) { release(); return fail("malloc cfgs", e); }
        if ((e = cudaMemcpy(b.cfgs, cfgs, sizeof(VpaqParamsC) * n_cfgs, cudaMemcpyHostToDevice)) != cudaSuccess) { release(); return fail("copy cfgs", e); }
        if ((e = cudaMalloc(&b.sizes, sizeof(uint64_t) * n_tests)) != cudaSuccess) { release(); return fail("malloc sizes", e); }
        if ((e = cudaMemset(b.sizes, 0xFF, sizeof(uint64_t) * n_tests)) != cudaSuccess) { release(); return fail("clear sizes", e); }
        if ((e = cudaMalloc(&b.jobs, sizeof(uint64_t))) != cudaSuccess) { release(); return fail("malloc jobs", e); }
        if ((e = cudaMemset(b.jobs, 0, sizeof(uint64_t))) != cudaSuccess) { release(); return fail("clear jobs", e); }
        if ((e = cudaMalloc(&b.busy, sizeof(uint64_t))) != cudaSuccess) { release(); return fail("malloc busy", e); }
        if ((e = cudaMemset(b.busy, 0, sizeof(uint64_t))) != cudaSuccess) { release(); return fail("clear busy", e); }
        if ((e = cudaMalloc(&b.claims, sizeof(uint64_t))) != cudaSuccess) { release(); return fail("malloc claims", e); }
        if ((e = cudaMemset(b.claims, 0, sizeof(uint64_t))) != cudaSuccess) { release(); return fail("clear claims", e); }
        if ((e = cudaMalloc(&b.atomic_cycles, sizeof(uint64_t))) != cudaSuccess) { release(); return fail("malloc atomic", e); }
        if ((e = cudaMemset(b.atomic_cycles, 0, sizeof(uint64_t))) != cudaSuccess) { release(); return fail("clear atomic", e); }
        if ((e = cudaMalloc(&b.batch_counter, sizeof(uint64_t))) != cudaSuccess) { release(); return fail("malloc batch counter", e); }
        if ((e = cudaMemset(b.batch_counter, 0, sizeof(uint64_t))) != cudaSuccess) { release(); return fail("clear batch counter", e); }
        if ((e = cudaMalloc(&b.stretch, sizeof(int16_t) * 4096)) != cudaSuccess) { release(); return fail("malloc stretch", e); }
        if ((e = cudaMalloc(&b.squash, sizeof(int16_t) * 4096)) != cudaSuccess) { release(); return fail("malloc squash", e); }
        if ((e = cudaMemcpy(b.stretch, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) { release(); return fail("copy stretch", e); }
        if ((e = cudaMemcpy(b.squash, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) { release(); return fail("copy squash", e); }

        int khz = 0;
        if (vpaq_get_attr(b.dev, cudaDevAttrClockRate, "cudaDevAttrClockRate", &khz,
                          err, err_len)) { release(); return 1; }
        if (khz <= 0) {
            char msg[128];
            snprintf(msg, sizeof(msg),
                     "devices[%d] clock rate: actual %d kHz, allowed at least 1",
                     i, khz);
            release();
            return failmsg(msg);
        }
        b.clock_khz = khz;

        size_t slot_stride = (size_t)1 << slot_bits;
        b.slot_stride = slot_stride;
        size_t per_slot = vpaq_search_slot_bytes(slot_stride);
        size_t per_resident = per_slot * (size_t)slots_per_warp;
        size_t free_mem = 0, total_mem = 0;
        if ((e = cudaMemGetInfo(&free_mem, &total_mem)) != cudaSuccess) {
            release();
            return fail("cudaMemGetInfo", e);
        }
        // Size this device's worker grid from its own queried SM count,
        // occupancy and max threads per SM, not from an even split over the
        // GPUs. In packed mode the memory budget is per resident warp (active
        // slots * per-slot); the flat scheduler budgets one slot per thread.
        b.warp_size = warp_size;
        b.sms = caps[i].sms;
        b.max_warps_per_sm = caps[i].max_warps_per_sm;
        b.configs_per_warp = configs_per_warp;
        b.chunks_per_warp = chunks_per_warp;
        b.slots_per_warp = slots_per_warp;
        b.packed = packed ? 1 : 0;
        // One warp per block: with memory-limited resident warps the packed
        // scheduler must spread them over SMs, not pack several per SM.
        b.block = packed ? warp_size : vpaq_block_threads(caps[i], 4, err, err_len);
        if (b.block < 0) { release(); return 1; }
        if (b.block < warp_size || b.block % warp_size != 0) {
            char msg[160];
            snprintf(msg, sizeof(msg),
                     "devices[%d] block size: actual %d, allowed a positive multiple of the warp size %d",
                     i, b.block, warp_size);
            release();
            return failmsg(msg);
        }
        b.warps_per_block = packed ? b.block / warp_size : 1;
        if (b.warps_per_block < 1) {
            char msg[160];
            snprintf(msg, sizeof(msg),
                     "devices[%d] warps per block: actual %d, allowed at least 1",
                     i, b.warps_per_block);
            release();
            return failmsg(msg);
        }
        int sms = caps[i].sms;
        int occ = 0;
        int unit = packed ? b.warps_per_block : b.block;
        uint64_t core_fit = 0;
        uint64_t mem_fit = 0;
        if (packed) {
            if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                     &occ, vpaq_search_warp_batch_kernel, b.block, 0)) != cudaSuccess) {
                release();
                return fail("cudaOccupancyMaxActiveBlocksPerMultiprocessor(vpaq_search_warp_batch_kernel)", e);
            }
            if (occ < 1) {
                char msg[192];
                snprintf(msg, sizeof(msg),
                         "devices[%d] occupancy for vpaq_search_warp_batch_kernel: actual %d blocks/SM, allowed at least 1",
                         i, occ);
                release();
                return failmsg(msg);
            }
            int warps_per_sm = occ * b.warps_per_block;
            int max_warps = caps[i].max_threads_per_sm / warp_size;
            if (max_warps < 1) {
                char msg[192];
                snprintf(msg, sizeof(msg),
                         "devices[%d] max warps per SM: actual %d, allowed at least 1",
                         i, max_warps);
                release();
                return failmsg(msg);
            }
            if (warps_per_sm > max_warps) warps_per_sm = max_warps;
            core_fit = (uint64_t)sms * (uint64_t)warps_per_sm;
            mem_fit = ((uint64_t)free_mem * 3 / 5) / (uint64_t)per_resident;
        } else {
            if ((e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                     &occ, vpaq_search_batch_kernel, b.block, 0)) != cudaSuccess) {
                release();
                return fail("cudaOccupancyMaxActiveBlocksPerMultiprocessor(vpaq_search_batch_kernel)", e);
            }
            if (occ < 1) {
                char msg[192];
                snprintf(msg, sizeof(msg),
                         "devices[%d] occupancy for vpaq_search_batch_kernel: actual %d blocks/SM, allowed at least 1",
                         i, occ);
                release();
                return failmsg(msg);
            }
            uint64_t threads_per_sm = (uint64_t)occ * (uint64_t)b.block;
            if (threads_per_sm > (uint64_t)caps[i].max_threads_per_sm)
                threads_per_sm = (uint64_t)caps[i].max_threads_per_sm;
            core_fit = (uint64_t)sms * threads_per_sm;
            mem_fit = ((uint64_t)free_mem * 3 / 5) / (uint64_t)per_slot;
        }
        uint64_t max_blocks = mem_fit / (uint64_t)unit;
        if (max_blocks < 1) {
            char msg[224];
            snprintf(msg, sizeof(msg),
                     "devices[%d] memory fits %llu %s, but one launch unit needs %d; increase free memory or reduce table_bits",
                     i, (unsigned long long)mem_fit,
                     packed ? "resident warps" : "resident threads", unit);
            release();
            return failmsg(msg);
        }
        uint64_t wanted = core_fit < n_jobs ? core_fit : n_jobs;
        uint64_t wanted_blocks = (wanted + (uint64_t)unit - 1) / (uint64_t)unit;
        uint64_t grid = wanted_blocks < max_blocks ? wanted_blocks : max_blocks;
        if (grid < 1) grid = 1;
        if (grid > (uint64_t)INT_MAX) {
            char msg[160];
            snprintf(msg, sizeof(msg),
                     "devices[%d] grid size: actual %llu blocks, allowed at most %d",
                     i, (unsigned long long)grid, INT_MAX);
            release();
            return failmsg(msg);
        }
        if (packed) {
            uint64_t warps = grid * (uint64_t)b.warps_per_block;
            uint64_t slots = warps * (uint64_t)slots_per_warp;
            if (warps > (uint64_t)INT_MAX || slots > (uint64_t)INT_MAX) {
                char msg[192];
                snprintf(msg, sizeof(msg),
                         "devices[%d] packed worker slots: actual %llu warps x %d lanes, allowed at most %d",
                         i, (unsigned long long)warps, slots_per_warp, INT_MAX);
                release();
                return failmsg(msg);
            }
            b.warps = (int)warps;
            b.lanes = slots_per_warp;
            b.slots = (int)slots;
        } else {
            b.warps = 0;
            b.lanes = 1;
            size_t slots = (size_t)grid * (size_t)b.block;
            if (slots > (size_t)INT_MAX) {
                char msg[160];
                snprintf(msg, sizeof(msg),
                         "devices[%d] slot count: actual %llu, allowed at most %d",
                         i, (unsigned long long)slots, INT_MAX);
                release();
                return failmsg(msg);
            }
            b.slots = (int)slots;
        }
        uint64_t batch = packed
            ? (uint64_t)b.warps * (uint64_t)batch_per_thread
            : (uint64_t)b.slots * (uint64_t)batch_per_thread;
        // Stop one huge first claim from taking the whole queue on a small
        // world. Each device can claim at most one fair share, so every device
        // gets a chance to pull and the cross-device tail stays fine-grained.
        uint64_t max_claim = n_jobs / (uint64_t)n_devices;
        if (max_claim < 1) max_claim = 1;
        if (batch > max_claim) batch = max_claim;
        if (batch > n_jobs) batch = n_jobs;
        if (batch < 1) batch = 1;
        b.batch_jobs = (int)batch;
        if ((e = cudaMalloc(&b.tables, (size_t)b.slots * (VPAQ_NIN - 1) * slot_stride * sizeof(uint32_t))) != cudaSuccess) { release(); return fail("malloc tables", e); }
        if ((e = cudaMalloc(&b.weights, (size_t)b.slots * 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int))) != cudaSuccess) { release(); return fail("malloc weights", e); }
        if ((e = cudaMalloc(&b.apm, (size_t)b.slots * VPAQ_APM_TOTAL * sizeof(uint16_t))) != cudaSuccess) { release(); return fail("malloc apm", e); }
        if ((e = cudaMalloc(&b.iprob, (size_t)b.slots * VPAQ_IPROB_N * sizeof(uint16_t))) != cudaSuccess) { release(); return fail("malloc iprob", e); }
        if ((e = cudaMalloc(&b.match, (size_t)b.slots * slot_stride * sizeof(uint32_t))) != cudaSuccess) { release(); return fail("malloc match", e); }
        if ((e = cudaMalloc(&b.ext, (size_t)b.slots * VPAQ_EXT_N * sizeof(uint16_t))) != cudaSuccess) { release(); return fail("malloc ext", e); }
    }

    // Coprime stride for the logical -> physical job permutation.
    uint64_t perm_stride = 2654435761ULL;
    while (std::gcd(perm_stride, n_jobs) != 1) perm_stride++;

    // The one global job counter. fetch_add hands out disjoint ranges; no lock.
    std::atomic<uint64_t> next_job{0};
    std::vector<std::thread> workers;
    workers.reserve(n_devices);
    for (int i = 0; i < n_devices; i++) {
        workers.emplace_back([&, i]() {
            auto& b = d[i];
            cudaError_t te = cudaSetDevice(b.dev);
            if (te != cudaSuccess) { b.thread_err = te; return; }
            auto t_start = std::chrono::steady_clock::now();
            for (;;) {
                auto ta = std::chrono::steady_clock::now();
                uint64_t start = next_job.fetch_add((uint64_t)b.batch_jobs,
                                                    std::memory_order_relaxed);
                b.host_atomic_ns += (uint64_t)std::chrono::duration_cast<
                    std::chrono::nanoseconds>(std::chrono::steady_clock::now() - ta).count();
                b.host_claims++;
                if (start >= n_jobs) break;
                uint64_t end = start + (uint64_t)b.batch_jobs;
                if (end > n_jobs) end = n_jobs;
                te = cudaMemsetAsync(b.batch_counter, 0, sizeof(uint64_t), 0);
                if (te != cudaSuccess) { b.thread_err = te; break; }
                if (packed) {
                    vpaq_search_warp_batch_kernel<<<
                        b.warps / b.warps_per_block, b.block>>>(
                        b.idx, b.pal, b.below, b.cls, b.sec, n_chunks, b.cfgs,
                        n_cfgs, configs_per_warp, chunks_per_warp,
                        n_chunk_groups, b.warp_size, start, end,
                        n_jobs, perm_stride,
                        (unsigned long long*)b.batch_counter,
                        (unsigned long long*)b.sizes,
                        (unsigned long long*)b.jobs,
                        (unsigned long long*)b.busy,
                        b.tables, b.weights, b.apm, b.iprob, b.match, b.ext,
                        b.stretch, b.squash,
                        (unsigned long long*)b.claims,
                        (unsigned long long*)b.atomic_cycles,
                        (int)b.slot_stride);
                } else {
                    vpaq_search_batch_kernel<<<b.slots / b.block, b.block>>>(
                        b.idx, b.pal, b.below, b.cls, b.sec, n_chunks, b.cfgs, n_cfgs, start, end,
                        n_jobs, perm_stride,
                        (unsigned long long*)b.batch_counter,
                        (unsigned long long*)b.sizes,
                        (unsigned long long*)b.jobs,
                        (unsigned long long*)b.busy,
                        b.tables, b.weights, b.apm, b.iprob, b.match, b.ext,
                        b.stretch, b.squash,
                        (unsigned long long*)b.claims,
                        (unsigned long long*)b.atomic_cycles,
                        (int)b.slot_stride);
                }
                te = cudaGetLastError();
                if (te != cudaSuccess) { b.thread_err = te; break; }
                te = cudaDeviceSynchronize();
                if (te != cudaSuccess) { b.thread_err = te; break; }
            }
            b.ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
                       std::chrono::steady_clock::now() - t_start).count();
        });
    }
    for (auto& w : workers) w.join();
    for (auto& b : d) {
        if (b.thread_err != cudaSuccess) {
            release();
            return fail("queue worker", b.thread_err);
        }
    }

    std::memset(sizes, 0xFF, sizeof(uint64_t) * n_tests);
    std::vector<uint64_t> tmp(n_tests);
    uint64_t missing = 0, duplicates = 0;
    uint64_t host_claims_total = 0, host_atomic_ns_total = 0;
    for (int i = 0; i < n_devices; i++) {
        auto& b = d[i];
        if ((e = cudaSetDevice(b.dev)) != cudaSuccess) { release(); return fail("set device", e); }
        device_ms[i] = b.ms;
        device_slots[i] = b.slots;
        device_clock_khz[i] = b.clock_khz;
        device_batch_jobs[i] = b.batch_jobs;
        host_claims_total += b.host_claims;
        host_atomic_ns_total += b.host_atomic_ns;
        if ((e = cudaMemcpy(tmp.data(), b.sizes, sizeof(uint64_t) * n_tests, cudaMemcpyDeviceToHost)) != cudaSuccess) { release(); return fail("copy sizes", e); }
        for (uint64_t j = 0; j < n_tests; j++) {
            if (tmp[j] == ~0ULL) continue;
            if (sizes[j] != ~0ULL) {
                duplicates++;
            } else {
                sizes[j] = tmp[j];
            }
        }
        if ((e = cudaMemcpy(&device_jobs[i], b.jobs, sizeof(uint64_t), cudaMemcpyDeviceToHost)) != cudaSuccess) { release(); return fail("copy jobs", e); }
        if ((e = cudaMemcpy(&device_busy_cycles[i], b.busy, sizeof(uint64_t), cudaMemcpyDeviceToHost)) != cudaSuccess) { release(); return fail("copy busy", e); }
        uint64_t c = 0, cyc = 0;
        if ((e = cudaMemcpy(&c, b.claims, sizeof(uint64_t), cudaMemcpyDeviceToHost)) != cudaSuccess) { release(); return fail("copy claims", e); }
        if ((e = cudaMemcpy(&cyc, b.atomic_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost)) != cudaSuccess) { release(); return fail("copy atomic", e); }
        *worker_claims += c;
        *worker_atomic_cycles += cyc;
    }
    for (uint64_t j = 0; j < n_tests; j++) if (sizes[j] == ~0ULL) missing++;
    if (missing || duplicates) {
        char msg[192];
        snprintf(msg, sizeof(msg), "global queue did not cover the jobs (missing %llu, duplicate %llu)",
                 (unsigned long long)missing, (unsigned long long)duplicates);
        release();
        return failmsg(msg);
    }
    *global_claims = host_claims_total;
    *global_atomic_ms = (double)host_atomic_ns_total / 1e6;
    cudaError_t free_error = release();
    if (free_error != cudaSuccess) return fail("cudaFree", free_error);
    return 0;
}

// Portable search metadata for the Rust host. The same query helper and
// packing factors used by the kernels are reported here, so the printed warp
// size, SM count and max warps/SM describe the actual scheduling decision.
struct VpaqSearchProbeC {
    int warp_size;
    int sms;
    int max_warps_per_sm;
    int max_threads_per_sm;
    int max_regs_per_sm;
    int configs_per_warp;
    int chunks_per_warp;
    int packed;
};

extern "C" int vpaq_search_probe_cuda(
    int device, const VpaqParamsC* cfgs, int n_cfgs,
    VpaqSearchProbeC* out, char* err, int err_len) {
    if (!out) return vpaq_write_err(err, err_len, "search probe output: null");
    if (n_cfgs < 1) {
        char msg[128];
        snprintf(msg, sizeof(msg), "probe config count: actual %d, allowed at least 1",
                 n_cfgs);
        return vpaq_write_err(err, err_len, "%s", msg);
    }
    if (!cfgs) return vpaq_write_err(err, err_len, "probe configs: null");
    VpaqDeviceCaps caps;
    if (vpaq_query_device_caps(device, &caps, err, err_len)) return 1;
    bool packed = vpaq_pack_supported(caps.warp_size, cfgs, n_cfgs);
    int configs_per_warp = 1, chunks_per_warp = 1;
    if (packed && vpaq_packing_factors(caps.warp_size, n_cfgs, &configs_per_warp,
                                       &chunks_per_warp, err, err_len)) {
        return 1;
    }
    out->warp_size = caps.warp_size;
    out->sms = caps.sms;
    out->max_warps_per_sm = caps.max_warps_per_sm;
    out->max_threads_per_sm = caps.max_threads_per_sm;
    out->max_regs_per_sm = caps.max_regs_per_sm;
    out->configs_per_warp = configs_per_warp;
    out->chunks_per_warp = chunks_per_warp;
    out->packed = packed ? 1 : 0;
    return 0;
}

extern "C" int vpaq_decode_chunks_cuda(
    const uint8_t* streams, const uint64_t* stream_off, const uint64_t* stream_len,
    uint64_t streams_bytes, const uint16_t* palettes, const uint8_t* classes,
    const uint8_t* below,
    const uint32_t* chunk_sec, int n_chunks, int device, const VpaqParamsC* params,
    uint8_t* out, char* err, int err_len) {
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        return 1;
    };
    auto failmsg = [&](const char* msg) {
        if (err && err_len > 0) snprintf(err, err_len, "%s", msg);
        return 1;
    };
    if (n_chunks <= 0) return 0;
    cudaError_t e;
    uint64_t free_bytes = 0;
    if (vpaq_alloc_common(device, &free_bytes, err, err_len)) return 1;
    VpaqDeviceCaps caps;
    if (vpaq_query_device_caps(device, &caps, err, err_len)) return 1;
    int block = vpaq_block_threads(caps, 4, err, err_len);
    if (block < 0) return 1;
    uint8_t* d_streams = nullptr;
    uint64_t* d_off = nullptr;
    uint64_t* d_len = nullptr;
    uint16_t* d_pal = nullptr;
    uint8_t* d_cls = nullptr;
    uint8_t* d_below = nullptr;
    uint32_t* d_sec = nullptr;
    uint8_t* d_out = nullptr;
    uint32_t* d_tables = nullptr;
    int* d_w = nullptr;
    uint16_t* d_iprob = nullptr;
    uint32_t* d_match = nullptr;
    uint16_t* d_ext = nullptr;
    auto* d_st = (int16_t*)nullptr;
    auto* d_sq = (int16_t*)nullptr;
    uint64_t n_sections = chunk_sec[n_chunks];
    uint64_t out_bytes = n_sections * 4096;
    if ((e = cudaMalloc(&d_streams, streams_bytes ? streams_bytes : 1)) != cudaSuccess) return fail("malloc streams", e);
    if ((e = cudaMemcpy(d_streams, streams, streams_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy streams", e);
    if ((e = cudaMalloc(&d_off, sizeof(uint64_t) * n_chunks)) != cudaSuccess) return fail("malloc offsets", e);
    if ((e = cudaMemcpy(d_off, stream_off, sizeof(uint64_t) * n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy offsets", e);
    if ((e = cudaMalloc(&d_len, sizeof(uint64_t) * n_chunks)) != cudaSuccess) return fail("malloc lengths", e);
    if ((e = cudaMemcpy(d_len, stream_len, sizeof(uint64_t) * n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy lengths", e);
    if ((e = cudaMalloc(&d_pal, (n_sections ? n_sections : 1) * sizeof(uint16_t))) != cudaSuccess) return fail("malloc pal", e);
    if ((e = cudaMemcpy(d_pal, palettes, n_sections * sizeof(uint16_t), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy pal", e);
    if ((e = cudaMalloc(&d_cls, (n_sections ? n_sections : 1) * VPAQ_CLASS_STRIDE)) != cudaSuccess) return fail("malloc classes", e);
    if ((e = cudaMemcpy(d_cls, classes, n_sections * VPAQ_CLASS_STRIDE, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy classes", e);
    if ((e = cudaMalloc(&d_below, n_sections ? n_sections : 1)) != cudaSuccess) return fail("malloc below", e);
    if ((e = cudaMemcpy(d_below, below, n_sections, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy below", e);
    if ((e = cudaMalloc(&d_sec, sizeof(uint32_t) * (n_chunks + 1))) != cudaSuccess) return fail("malloc sec", e);
    if ((e = cudaMemcpy(d_sec, chunk_sec, sizeof(uint32_t) * (n_chunks + 1), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy sec", e);
    if ((e = cudaMalloc(&d_out, out_bytes ? out_bytes : 1)) != cudaSuccess) return fail("malloc out", e);
    auto stretch = make_stretch();
    auto squash = make_squash();
    if ((e = cudaMalloc(&d_st, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc stretch", e);
    if ((e = cudaMalloc(&d_sq, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc squash", e);
    if ((e = cudaMemcpy(d_st, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy stretch", e);
    if ((e = cudaMemcpy(d_sq, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy squash", e);
    int max_bits = 8;
    uint16_t union_flags = 0;
    for (int i = 0; i < n_chunks; i++) {
        if (params[i].table_bits > max_bits) max_bits = params[i].table_bits;
        union_flags |= (uint16_t)params[i].flags;
    }
    int ctx_stride = 1 << max_bits;
    int n_tables = vpaq_live_tables(union_flags);
    int table_stride = n_tables * ctx_stride;
    int apm_stride = (union_flags & (VPAQ_FLAG_APM | VPAQ_FLAG_SSE2)) ? VPAQ_APM_TOTAL : 0;
    int match_stride = (union_flags & VPAQ_FLAG_MATCH) ? ctx_stride : 0;
    int ext_stride = (union_flags & (VPAQ_FLAG_MATCH | VPAQ_FLAG_HIST)) ? VPAQ_EXT_N : 0;
    size_t per_slot = (size_t)table_stride * sizeof(uint32_t)
        + (size_t)VPAQ_IPROB_N * sizeof(uint16_t)
        + 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int)
        + (size_t)apm_stride * sizeof(uint16_t)
        + (size_t)match_stride * sizeof(uint32_t)
        + (size_t)ext_stride * sizeof(uint16_t);
    int slots = 0;
    if (vpaq_slots(free_bytes, per_slot, n_chunks, block, &slots, err, err_len)) return 1;
    if ((e = cudaMalloc(&d_tables, (size_t)slots * (size_t)table_stride * sizeof(uint32_t))) != cudaSuccess) return fail("malloc tables", e);
    if ((e = cudaMalloc(&d_w, (size_t)slots * 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int))) != cudaSuccess) return fail("malloc weights", e);
    if ((e = cudaMalloc(&d_iprob, (size_t)slots * VPAQ_IPROB_N * sizeof(uint16_t))) != cudaSuccess) return fail("malloc iprob", e);
    uint16_t* d_apm = nullptr;
    if ((e = cudaMalloc(&d_apm, (size_t)slots * (size_t)apm_stride * sizeof(uint16_t) + sizeof(uint16_t))) != cudaSuccess) return fail("malloc apm", e);
    if ((e = cudaMalloc(&d_match, (size_t)slots * (size_t)match_stride * sizeof(uint32_t) + sizeof(uint32_t))) != cudaSuccess) return fail("malloc match", e);
    if ((e = cudaMalloc(&d_ext, (size_t)slots * (size_t)ext_stride * sizeof(uint16_t) + sizeof(uint16_t))) != cudaSuccess) return fail("malloc ext", e);
    VpaqParamsC* d_params = nullptr;
    if ((e = cudaMalloc(&d_params, sizeof(VpaqParamsC) * n_chunks)) != cudaSuccess) return fail("malloc params", e);
    if ((e = cudaMemcpy(d_params, params, sizeof(VpaqParamsC) * n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy params", e);
    vpaq_decode_kernel<<<slots / block, block>>>(d_streams, d_off, d_len, d_pal, d_below,
                                           d_cls, d_sec, n_chunks, d_params, d_out,
                                           d_tables, d_w, d_apm, d_iprob, d_match, d_ext,
                                           d_st, d_sq, slots, ctx_stride, table_stride,
                                           apm_stride, match_stride, ext_stride);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail("launch", e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail("sync", e);
    if ((e = cudaMemcpy(out, d_out, out_bytes ? out_bytes : 1, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("copy out", e);
    cudaFree(d_streams); cudaFree(d_off); cudaFree(d_len); cudaFree(d_pal);
    cudaFree(d_cls); cudaFree(d_below); cudaFree(d_sec); cudaFree(d_out); cudaFree(d_tables);
    cudaFree(d_w); cudaFree(d_apm); cudaFree(d_iprob); cudaFree(d_match); cudaFree(d_ext);
    cudaFree(d_st); cudaFree(d_sq);
    cudaFree(d_params);
    return 0;
}

extern "C" int vpaq_device_count_cuda(int* good, char* err, int err_len) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    int keep = 0;
    for (int i = 0; i < n; i++) {
        int major = 0, minor = 0;
        size_t free_mem = 0, total_mem = 0;
        if (cudaSetDevice(i) != cudaSuccess) continue;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, i) != cudaSuccess) continue;
        if (cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, i) != cudaSuccess) continue;
        if (cudaMemGetInfo(&free_mem, &total_mem) != cudaSuccess) continue;
        if (major >= 7 && total_mem >= (2ULL << 30)) keep++;
    }
    *good = keep;
    (void)err; (void)err_len;
    return 0;
}

extern "C" int vpaq_device_warp_size_cuda(int device, int* warp, char* err, int err_len) {
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        return 1;
    };
    cudaError_t e;
    if ((e = cudaSetDevice(device)) != cudaSuccess) return fail("set device", e);
    int v = 0;
    if ((e = cudaDeviceGetAttribute(&v, cudaDevAttrWarpSize, device)) != cudaSuccess)
        return fail("warp size", e);
    if (v <= 0) v = 32;
    *warp = v;
    return 0;
}

extern "C" int vpaq_device_sms_cuda(int device, int* sms, char* err, int err_len) {
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        return 1;
    };
    cudaError_t e;
    if ((e = cudaSetDevice(device)) != cudaSuccess) return fail("set device", e);
    int v = 0;
    if ((e = cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess)
        return fail("sm count", e);
    *sms = v;
    return 0;
}

static std::vector<int16_t> make_stretch() {
    std::vector<int16_t> t(4096);
    for (int i = 1; i < 4096; i++) {
        double p = (double)i / 4096.0;
        double v = std::log(p / (1.0 - p)) * 256.0;
        v = std::round(v);
        if (v < -2047) v = -2047;
        if (v > 2047) v = 2047;
        t[i] = (int16_t)v;
    }
    return t;
}

static std::vector<int16_t> make_squash() {
    std::vector<int16_t> t(4096);
    for (int i = 0; i < 4096; i++) {
        double x = (double)(i - 2048) / 256.0;
        double v = 4096.0 / (1.0 + std::exp(-x));
        v = std::round(v);
        if (v < 1) v = 1;
        if (v > 4095) v = 4095;
        t[i] = (int16_t)v;
    }
    return t;
}
