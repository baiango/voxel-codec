// Batched PAQ-style encoder for the voxel codec, for CUDA search over random
// model configurations.
//
// One CUDA thread owns one (config, chunk) job and runs the bitwise coder
// sequentially, exactly like the CPU implementation. Parallelism comes from
// many independent jobs, not from parallelising a single arithmetic coder
// (which is inherently serial). Each thread gets its own model tables in GPU
// global memory; a wave of jobs resets those tables, then all threads encode.
//
// Usage:
//   paq_cuda --data boxes.bin --configs part0.tsv --out results0.tsv \
//            [--chunk-boxes 32768] [--max-boxes 2000000] [--slots 8192]
//   paq_cuda --data boxes.bin --configs part0.tsv --cpu <id> <chunk>
//
// The CPU mode encodes a single chunk with the same model and is used to check
// the GPU result bit-for-bit (by compressed byte count).

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define FIELDS 8
#define MAX_TABLES 10
#define MAX_ORDERS 6
#define MAX_CROSS 4
#define MAX_NIN 12
#define MAX_TABLE_BITS 15
#define MAX_TSIZE (1 << MAX_TABLE_BITS)

struct Config {
    int id;
    int table_bits;
    int orders;
    int cross;
    int block_ctx;
    int lr_shift;
    int rate_shift;
    int weight_init;
    int mode; // 0 = 8 box fields, 1 = byte stream
};

static std::vector<int16_t> make_stretch();
static std::vector<int16_t> make_squash();

// C ABI shared with Rust. The GPU model ignores `apm`; it must be 0.
extern "C" {
struct PaqCfgC {
    int table_bits;
    int orders;
    int cross;
    int block_ctx;
    int lr_shift;
    int rate_shift;
    int weight_init;
    int apm;
    int mode;
};
}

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

__host__ __device__ __forceinline__ int table_index(int k, int field, uint64_t ctx,
                                            uint32_t prefix, int bits) {
    uint64_t key = ctx
        ^ ((uint64_t)(field + 1) * 0x9E3779B97F4A7C15ULL)
        ^ ((uint64_t)(k + 1) << 5);
    key ^= (uint64_t)prefix * 0xC2B2AE3D27D4EB4FULL;
    key *= 0x9E3779B97F4A7C15ULL;
    return (int)((key >> 24) & ((1u << bits) - 1));
}

__device__ __forceinline__ uint16_t* table_slot(uint16_t* tables, int slot, int k) {
    return tables + ((uint64_t)slot * MAX_TABLES + k) * MAX_TSIZE;
}

__device__ inline void enc_symbol(const Config& c, uint16_t* tables, int slot,
                                  int* wslot, int field, uint8_t sym,
                                  uint16_t block_ctx, uint64_t* hist,
                                  uint64_t& last_stream, RangeCounter& rc,
                                  const int16_t* stretch, const int16_t* squash) {
    uint32_t prefix = 1;
    int nin = c.orders + c.cross + c.block_ctx + 1;
    for (int bitpos = 0; bitpos < 8; bitpos++) {
        int bit = (sym >> (7 - bitpos)) & 1;
        int st[MAX_NIN];
        uint64_t h = hist[field];
        for (int k = 0; k < c.orders; k++) {
            uint64_t mask = (k == 0) ? 0 : ((1ULL << (8 * k)) - 1);
            int idx = table_index(k, field, h & mask, prefix, c.table_bits);
            int p = (int)(table_slot(tables, slot, k)[idx] >> 4);
            p = dclamp(p, 1, 4095);
            st[k] = stretch[p];
        }
        for (int j = 0; j < c.cross; j++) {
            uint64_t ctx = last_stream >> (8 * j);
            int idx = table_index(c.orders + j, field, ctx, prefix, c.table_bits);
            int p = (int)(table_slot(tables, slot, c.orders + j)[idx] >> 4);
            p = dclamp(p, 1, 4095);
            st[c.orders + j] = stretch[p];
        }
        if (c.block_ctx) {
            int k = c.orders + c.cross;
            int idx = table_index(k, field, (uint64_t)block_ctx, prefix, c.table_bits);
            int p = (int)(table_slot(tables, slot, k)[idx] >> 4);
            p = dclamp(p, 1, 4095);
            st[k] = stretch[p];
        }
        st[nin - 1] = 256; // bias

        int* w = wslot + (field * 8 + bitpos) * MAX_NIN;
        long long dot = 0;
        for (int i = 0; i < nin; i++) dot += (long long)w[i] * st[i];
        int x = dclamp((int)(dot >> 16), -2047, 2047);
        int p_mix = squash[x + 2048];
        rc.encode(bit, 4096 - p_mix);

        int err = (bit << 12) - p_mix;
        for (int i = 0; i < nin; i++) {
            int delta = (err * st[i]) >> c.lr_shift;
            int nw = w[i] + delta;
            w[i] = dclamp(nw, -(1 << 22), (1 << 22));
        }
        for (int k = 0; k < c.orders; k++) {
            uint64_t mask = (k == 0) ? 0 : ((1ULL << (8 * k)) - 1);
            int idx = table_index(k, field, h & mask, prefix, c.table_bits);
            uint16_t* t = &table_slot(tables, slot, k)[idx];
            int cur = *t;
            int target = bit ? 65535 : 0;
            *t = (uint16_t)(cur + ((target - cur) >> c.rate_shift));
        }
        for (int j = 0; j < c.cross; j++) {
            uint64_t ctx = last_stream >> (8 * j);
            int idx = table_index(c.orders + j, field, ctx, prefix, c.table_bits);
            uint16_t* t = &table_slot(tables, slot, c.orders + j)[idx];
            int cur = *t;
            int target = bit ? 65535 : 0;
            *t = (uint16_t)(cur + ((target - cur) >> c.rate_shift));
        }
        if (c.block_ctx) {
            int k = c.orders + c.cross;
            int idx = table_index(k, field, (uint64_t)block_ctx, prefix, c.table_bits);
            uint16_t* t = &table_slot(tables, slot, k)[idx];
            int cur = *t;
            int target = bit ? 65535 : 0;
            *t = (uint16_t)(cur + ((target - cur) >> c.rate_shift));
        }
        prefix = (prefix << 1) | (uint32_t)bit;
    }
    hist[field] = (hist[field] << 8) | sym;
    last_stream = (last_stream << 8) | sym;
}

__device__ uint64_t encode_chunk(const Config& c, const uint8_t* data,
                                 uint64_t start, uint64_t n, uint16_t* tables,
                                 int slot, int* wslot, const int16_t* stretch,
                                 const int16_t* squash, uint8_t* out) {
    static const int ORDER[8] = {6, 7, 0, 1, 2, 3, 4, 5};
    uint64_t hist[FIELDS];
    for (int i = 0; i < FIELDS; i++) hist[i] = 0;
    uint64_t last_stream = 0;
    uint16_t prev_block = 0;
    RangeCounter rc;
    rc.init(out);
    if (c.mode == 1) {
        for (uint64_t i = 0; i < n; i++) {
            uint8_t sym = data[start + i];
            enc_symbol(c, tables, 0, wslot, 0, sym, 0, hist, last_stream,
                       rc, stretch, squash);
        }
    } else {
        for (uint64_t i = 0; i < n; i++) {
            const uint8_t* p = data + (start + i) * 8;
            uint8_t s[8];
            for (int k = 0; k < 8; k++) s[k] = p[k];
            uint16_t cur_block = 0;
            for (int oi = 0; oi < 8; oi++) {
                int k = ORDER[oi];
                uint16_t bctx = (k == 6 || k == 7) ? prev_block : cur_block;
                // `tables` is already this slot's base; pass slot 0 so
                // table_slot() does not apply the slot offset a second time.
                enc_symbol(c, tables, 0, wslot, k, s[k], bctx, hist, last_stream,
                           rc, stretch, squash);
                if (k == 6) cur_block = s[6];
                if (k == 7) cur_block |= (uint16_t)s[7] << 8;
            }
            prev_block = cur_block;
        }
    }
    rc.finish();
    return rc.bytes;
}

__global__ void search_kernel(const Config* configs, int n_configs,
                              const uint8_t* data, uint64_t total_boxes,
                              int chunk_boxes, int num_chunks,
                              uint64_t* results, uint16_t* tables, int* weights,
                              const int16_t* stretch, const int16_t* squash,
                              int slots_total) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t total_jobs = (uint64_t)n_configs * (uint64_t)num_chunks;

    for (uint64_t wave_base = 0; wave_base < total_jobs; wave_base += slots_total) {
        uint64_t job = wave_base + slot;
        bool active = job < total_jobs;
        int cfg_idx = active ? (int)(job / num_chunks) : 0;
        int chunk = active ? (int)(job % num_chunks) : 0;
        Config c = configs[cfg_idx];

        uint16_t* tbase = tables + (uint64_t)slot * MAX_TABLES * MAX_TSIZE;
        int* wslot = weights + (uint64_t)slot * FIELDS * 8 * MAX_NIN;
        if (active) {
            // Reset this thread's tables and mixer. Each thread owns its slot,
            // so this needs no cooperation and no per-slot __syncthreads.
            for (int i = 0; i < MAX_TABLES * MAX_TSIZE; i++) tbase[i] = 32768;
            for (int i = 0; i < FIELDS * 8 * MAX_NIN; i++) wslot[i] = 0;
            int nin = c.orders + c.cross + c.block_ctx + 1;
            for (int f = 0; f < FIELDS; f++) {
                for (int b = 0; b < 8; b++) {
                    int* w = wslot + (f * 8 + b) * MAX_NIN;
                    for (int i = 0; i < nin - 1; i++) w[i] = c.weight_init;
                }
            }
        }
        __syncthreads();

        if (active) {
            uint64_t start = (uint64_t)chunk * chunk_boxes;
            uint64_t n = total_boxes - start;
            if (n > (uint64_t)chunk_boxes) n = chunk_boxes;
            uint64_t bytes = encode_chunk(c, data, start, n, tbase, slot, wslot,
                                          stretch, squash, nullptr);
            results[job] = bytes;
        }
        __syncthreads();
    }
}

__global__ void encode_kernel(Config c, const uint8_t* data,
                              const uint64_t* box_offsets, int n_chunks,
                              uint8_t* out, const uint64_t* out_offsets,
                              uint64_t* out_lens, uint16_t* tables, int* weights,
                              const int16_t* stretch, const int16_t* squash,
                              int slots_total) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint64_t wave_base = 0; wave_base < (uint64_t)n_chunks; wave_base += slots_total) {
        uint64_t job = wave_base + slot;
        bool active = job < (uint64_t)n_chunks;
        uint16_t* tbase = tables + (uint64_t)slot * MAX_TABLES * MAX_TSIZE;
        int* wslot = weights + (uint64_t)slot * FIELDS * 8 * MAX_NIN;
        if (active) {
            for (int i = 0; i < MAX_TABLES * MAX_TSIZE; i++) tbase[i] = 32768;
            for (int i = 0; i < FIELDS * 8 * MAX_NIN; i++) wslot[i] = 0;
            int nin = c.orders + c.cross + c.block_ctx + 1;
            for (int f = 0; f < FIELDS; f++)
                for (int b = 0; b < 8; b++) {
                    int* w = wslot + (f * 8 + b) * MAX_NIN;
                    for (int i = 0; i < nin - 1; i++) w[i] = c.weight_init;
                }
        }
        __syncthreads();
        if (active) {
            uint64_t start = box_offsets[job];
            uint64_t n = box_offsets[job + 1] - start;
            out_lens[job] = encode_chunk(c, data, start, n, tbase, 0, wslot,
                                         stretch, squash, out + out_offsets[job]);
        }
        __syncthreads();
    }
}

extern "C" int paq_encode_chunks_cuda(
    const uint8_t* data, uint64_t data_bytes,
    const uint64_t* box_offsets, int n_chunks,
    const PaqCfgC* cfg, int device,
    uint8_t* out, const uint64_t* out_offsets, uint64_t out_bytes,
    uint64_t* out_lens,
    char* err, int err_len) {
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) {
            snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        }
        return 1;
    };
    if (!cfg || n_chunks <= 0 || !box_offsets || !out_offsets) return 2;
    if (cfg->apm != 0) {
        if (err && err_len > 0) snprintf(err, err_len, "GPU PAQ does not implement APM");
        return 2;
    }
    Config c;
    c.id = 0;
    c.table_bits = cfg->table_bits;
    c.orders = cfg->orders;
    c.cross = cfg->cross;
    c.block_ctx = cfg->block_ctx;
    c.lr_shift = cfg->lr_shift;
    c.rate_shift = cfg->rate_shift;
    c.weight_init = cfg->weight_init;
    c.mode = cfg->mode;

    cudaError_t e;
    if ((e = cudaSetDevice(device)) != cudaSuccess) return fail("set device", e);
    uint8_t* d_data = nullptr;
    uint64_t* d_offsets = nullptr;
    uint64_t* d_out_offsets = nullptr;
    uint64_t* d_lens = nullptr;
    Config* d_cfg = nullptr;
    uint8_t* d_out = nullptr;
    uint16_t* d_tables = nullptr;
    int* d_weights = nullptr;
    auto* d_stretch = (int16_t*)nullptr;
    auto* d_squash = (int16_t*)nullptr;

    if ((e = cudaMalloc(&d_data, data_bytes)) != cudaSuccess) return fail("malloc data", e);
    if ((e = cudaMemcpy(d_data, data, data_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy data", e);
    if ((e = cudaMalloc(&d_offsets, sizeof(uint64_t) * (n_chunks + 1))) != cudaSuccess) return fail("malloc offsets", e);
    if ((e = cudaMemcpy(d_offsets, box_offsets, sizeof(uint64_t) * (n_chunks + 1), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy offsets", e);
    if ((e = cudaMalloc(&d_out_offsets, sizeof(uint64_t) * n_chunks)) != cudaSuccess) return fail("malloc out offsets", e);
    if ((e = cudaMemcpy(d_out_offsets, out_offsets, sizeof(uint64_t) * n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy out offsets", e);
    if ((e = cudaMalloc(&d_lens, sizeof(uint64_t) * n_chunks)) != cudaSuccess) return fail("malloc lens", e);
    if ((e = cudaMalloc(&d_cfg, sizeof(Config))) != cudaSuccess) return fail("malloc cfg", e);
    if ((e = cudaMemcpy(d_cfg, &c, sizeof(Config), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy cfg", e);
    if ((e = cudaMalloc(&d_out, out_bytes ? out_bytes : 1)) != cudaSuccess) return fail("malloc out", e);
    if ((e = cudaMalloc(&d_stretch, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc stretch", e);
    if ((e = cudaMalloc(&d_squash, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc squash", e);
    auto stretch = make_stretch();
    auto squash = make_squash();
    if ((e = cudaMemcpy(d_stretch, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy stretch", e);
    if ((e = cudaMemcpy(d_squash, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy squash", e);

    int slots = n_chunks < 4096 ? ((n_chunks + 255) / 256) * 256 : 4096;
    if (slots < 256) slots = 256;
    int blocks = slots / 256;
    if ((e = cudaMalloc(&d_tables, (size_t)slots * MAX_TABLES * MAX_TSIZE * sizeof(uint16_t))) != cudaSuccess) return fail("malloc tables", e);
    if ((e = cudaMalloc(&d_weights, (size_t)slots * FIELDS * 8 * MAX_NIN * sizeof(int))) != cudaSuccess) return fail("malloc weights", e);

    encode_kernel<<<blocks, 256>>>(c, d_data, d_offsets, n_chunks, d_out,
                                   d_out_offsets, d_lens, d_tables, d_weights,
                                   d_stretch, d_squash, slots);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail("launch", e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail("sync", e);
    if ((e = cudaMemcpy(out, d_out, out_bytes ? out_bytes : 1, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("copy out", e);
    if ((e = cudaMemcpy(out_lens, d_lens, sizeof(uint64_t) * n_chunks, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("copy lens", e);

    cudaFree(d_data); cudaFree(d_offsets); cudaFree(d_out_offsets); cudaFree(d_lens);
    cudaFree(d_cfg); cudaFree(d_out); cudaFree(d_tables); cudaFree(d_weights);
    cudaFree(d_stretch); cudaFree(d_squash);
    return 0;
}


// ---------------------------------------------------------------- voxel PAQ
// One thread per Minecraft chunk. Contexts are the actual left/below/back
// voxels and the row run length, exactly like src/vpaq.rs. The parameter block
// is shared with the Rust model so the GPU can search configurations and the
// CPU can decode any stream the GPU writes.

#define VPAQ_NIN 30
#define VPAQ_NCTX 16
#define VPAQ_OCC_IN 16
#define VPAQ_IND_IN 17
#define VPAQ_GRAD_IN 18
#define VPAQ_GRAD_N 4
#define VPAQ_MATCH_IN 22
#define VPAQ_BC_IN 23
#define VPAQ_BC_N 4
#define VPAQ_HIST_IN 27
#define VPAQ_HIST_CLS_IN 28

// `flags` bits, shared with src/vpaq.rs.
#define VPAQ_FLAG_APM 1
#define VPAQ_FLAG_MIX 2
#define VPAQ_FLAG_COUNT 4
#define VPAQ_FLAG_TAG 8
#define VPAQ_FLAG_INDIRECT 16
#define VPAQ_FLAG_OCC 32
#define VPAQ_FLAG_MATCH 64
#define VPAQ_FLAG_SSE2 128
#define VPAQ_FLAG_GRAD 256
#define VPAQ_FLAG_BLOCK_CLASS 512
#define VPAQ_FLAG_HIST 1024

// Per-bit-position state -> probability map of the indirect model.
#define VPAQ_IPROB_N 2048
#define VPAQ_FRESH_STATE 128u
#define VPAQ_IND_SHIFT 4

// A section's palette has at most 256 local entries. The encoder flattens the
// per-section block classes into this fixed stride so the kernel can index them
// without a second offset table.
#define VPAQ_CLASS_STRIDE 256

// Search models go up to 15 bits. The 17-bit baseline is still encoded
// separately and wins per chunk if a searched model is worse, so this keeps
// the search wave memory small without losing the safety net.
#define VPAQ_SEARCH_TBITS 15
#define VPAQ_SEARCH_TSIZE (1u << VPAQ_SEARCH_TBITS)

struct VpaqParamsC {
    int table_bits;
    int ctx_mask;
    int table_shift;
    int weight_shift;
    int weight_init;
    int flags;
};

#define VPAQ_MIX_SETS 8
#define VPAQ_APM_CTX 8
#define VPAQ_SSE1_CTX 16
#define VPAQ_SSE2_CTX 128
#define VPAQ_APM_NODES 33
// Three APM/SSE stages share one per-slot allocation. The offsets mirror the
// separate `apm`, `sse1` and `sse2` vectors in src/vpaq.rs.
#define VPAQ_APM_TOTAL (8 * (VPAQ_APM_CTX + VPAQ_SSE1_CTX + VPAQ_SSE2_CTX) * VPAQ_APM_NODES)
#define VPAQ_SSE1_OFF (8 * VPAQ_APM_CTX * VPAQ_APM_NODES)
#define VPAQ_SSE2_OFF (VPAQ_SSE1_OFF + 8 * VPAQ_SSE1_CTX * VPAQ_APM_NODES)
// match_prob (8 * 2 * 4) followed by hist_meta (HIST_TOP * 8).
#define VPAQ_MATCH_PROB_N 64
#define VPAQ_HIST_TOP 8
#define VPAQ_HIST_META_N 64
#define VPAQ_EXT_N (VPAQ_MATCH_PROB_N + VPAQ_HIST_META_N)

// Default jobs per resident thread in one device batch. Jobs have very
// different costs (a configuration can use 1--16 context models), so inside a
// batch each thread claims its next job with a device-local atomicAdd: a fast
// lane takes more work without waiting for a slow lane. A batch bigger than one
// job per thread amortises the host-side global claim and softens the tail.
#define VPAQ_QUEUE_BATCH 2

// One table entry packs the probability, a 4-bit confidence count and a 12-bit
// hash tag. This mirrors `make_entry` in src/vpaq.rs exactly.
#define VPAQ_COUNT_MAX 15u
#define VPAQ_TAG_MASK 0x0FFFu
#define VPAQ_TAG_SHIFT 20u
#define VPAQ_PROB_INIT 32768u

#define VPAQ_CLASS_AIR 0
#define VPAQ_CLASS_SOLID 1
#define VPAQ_CLASS_LIQUID 2
#define VPAQ_CLASS_TRANSPARENT 3
#define VPAQ_CLASS_FOLIAGE 4
#define VPAQ_CLASS_ORE 5
#define VPAQ_CLASS_OTHER 6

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
#define VPAQ_MATCH_COUNT_MAX 15u
#define VPAQ_MATCH_BUCKETS 4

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

__device__ inline void vpaq_reset(const VpaqParamsC& p, uint32_t* tbase, int ctx_stride,
                                  uint32_t tsize, int* weights, uint16_t* apm,
                                  uint16_t* iprob, uint32_t* match_table, uint16_t* ext,
                                  const int16_t* squash) {
    for (int i = 0; i < VPAQ_NIN - 1; i++)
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
                                      uint8_t* out) {
    vpaq_reset(p, tbase, ctx_stride, tsize, wslot, apm, iprob, match_table, ext, squash);
    RangeCounter rc;
    rc.init(out);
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

// Single-thread benchmark kernel. Launched as <<<1,1>>> so exactly one CUDA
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
        out_lens[job] = vpaq_encode_chunk(idx, a, b, palettes, below, classes, p,
                                         tbase, ctx_stride, tsize, tmask, wslot, apm,
                                         iprob, match_table, ext, stretch, squash,
                                         out + out_offsets[job]);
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
                            const int16_t* squash, int slots_total, int ctx_stride) {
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
            out_lens[job] = vpaq_encode_chunk(idx, a, b, palettes, below, classes, p,
                                             tbase, ctx_stride, tsize, tmask, wslot, apm,
                                             iprob, match_table, ext, stretch, squash,
                                             out + out_offsets[job]);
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
                                   const int16_t* stretch, const int16_t* squash) {
    uint64_t n_jobs = (uint64_t)n_chunks * (uint64_t)n_cfgs;
    uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    uint64_t slot = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int ctx_stride = (int)VPAQ_SEARCH_TSIZE;
    uint32_t* tbase = tables + slot * (VPAQ_NIN - 1) * VPAQ_SEARCH_TSIZE;
    int* wslot = weights + slot * 8 * VPAQ_MIX_SETS * VPAQ_NIN;
    uint16_t* apm = apms + slot * VPAQ_APM_TOTAL;
    uint16_t* iprob = iprobs + slot * VPAQ_IPROB_N;
    uint32_t* match_table = match_tables + slot * VPAQ_SEARCH_TSIZE;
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
                                       match_table, ext, stretch, squash, nullptr);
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
    unsigned long long* claims, unsigned long long* atomic_cycles) {
    uint64_t slot = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int ctx_stride = (int)VPAQ_SEARCH_TSIZE;
    uint32_t* tbase = tables + slot * (VPAQ_NIN - 1) * VPAQ_SEARCH_TSIZE;
    int* wslot = weights + slot * 8 * VPAQ_MIX_SETS * VPAQ_NIN;
    uint16_t* apm = apms + slot * VPAQ_APM_TOTAL;
    uint16_t* iprob = iprobs + slot * VPAQ_IPROB_N;
    uint32_t* match_table = match_tables + slot * VPAQ_SEARCH_TSIZE;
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
                                       match_table, ext, stretch, squash, nullptr);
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

__global__ void vpaq_decode_kernel(const uint8_t* streams, const uint64_t* stream_off,
                                   const uint64_t* stream_len, const uint16_t* palettes,
                                   const uint8_t* below, const uint8_t* classes,
                                   const uint32_t* chunk_sec,
                                   int n_chunks, const VpaqParamsC* params, uint8_t* out,
                                   uint32_t* tables, int* weights, uint16_t* apms,
                                   uint16_t* iprobs, uint32_t* match_tables, uint16_t* exts,
                                   const int16_t* stretch,
                                   const int16_t* squash, int slots_total, int ctx_stride) {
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
            vpaq_decode_chunk(streams + stream_off[job], stream_len[job], a, b,
                              palettes, below, classes, out, p, tbase, ctx_stride, tsize,
                              tmask, wslot, apm, iprob, match_table, ext, stretch, squash);
        }
        __syncthreads();
    }
}

static int vpaq_slots(uint64_t free_bytes, size_t per_slot, int jobs) {
    uint64_t n = (free_bytes * 3 / 5) / (uint64_t)per_slot;
    if (n < 32) n = 32;
    if (n > (uint64_t)jobs) n = (uint64_t)jobs;
    if (n > 8192) n = 8192;
    return (int)(((n + 31) / 32) * 32);
}

static int vpaq_alloc_common(int device, uint64_t* free_bytes, cudaError_t* e) {
    if ((*e = cudaSetDevice(device)) != cudaSuccess) return 1;
    size_t free_mem = 0, total_mem = 0;
    if ((*e = cudaMemGetInfo(&free_mem, &total_mem)) != cudaSuccess) return 1;
    *free_bytes = (uint64_t)free_mem;
    return 0;
}

extern "C" int vpaq_encode_chunks_cuda(
    const uint8_t* idx, uint64_t idx_bytes,
    const uint16_t* palettes, const uint8_t* classes, const uint8_t* below,
    const uint32_t* chunk_sec,
    int n_chunks, int device, const VpaqParamsC* params, uint8_t* out,
    const uint64_t* out_offsets, uint64_t out_bytes, uint64_t* out_lens,
    char* err, int err_len) {
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        return 1;
    };
    cudaError_t e;
    uint64_t free_bytes = 0;
    if (vpaq_alloc_common(device, &free_bytes, &e)) return fail("device", e);
    uint8_t* d_idx = nullptr;
    uint16_t* d_pal = nullptr;
    uint8_t* d_cls = nullptr;
    uint8_t* d_below = nullptr;
    uint32_t* d_sec = nullptr;
    uint8_t* d_out = nullptr;
    uint64_t* d_off = nullptr;
    uint64_t* d_lens = nullptr;
    uint32_t* d_tables = nullptr;
    int* d_w = nullptr;
    uint16_t* d_iprob = nullptr;
    uint32_t* d_match = nullptr;
    uint16_t* d_ext = nullptr;
    auto* d_st = (int16_t*)nullptr;
    auto* d_sq = (int16_t*)nullptr;
    if ((e = cudaMalloc(&d_idx, idx_bytes ? idx_bytes : 1)) != cudaSuccess) return fail("malloc idx", e);
    if ((e = cudaMemcpy(d_idx, idx, idx_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy idx", e);
    uint64_t n_sections = idx_bytes / 4096;
    if ((e = cudaMalloc(&d_pal, (n_sections ? n_sections : 1) * sizeof(uint16_t))) != cudaSuccess) return fail("malloc pal", e);
    if ((e = cudaMemcpy(d_pal, palettes, n_sections * sizeof(uint16_t), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy pal", e);
    if ((e = cudaMalloc(&d_cls, (n_sections ? n_sections : 1) * VPAQ_CLASS_STRIDE)) != cudaSuccess) return fail("malloc classes", e);
    if ((e = cudaMemcpy(d_cls, classes, n_sections * VPAQ_CLASS_STRIDE, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy classes", e);
    if ((e = cudaMalloc(&d_below, n_sections ? n_sections : 1)) != cudaSuccess) return fail("malloc below", e);
    if ((e = cudaMemcpy(d_below, below, n_sections, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy below", e);
    if ((e = cudaMalloc(&d_sec, sizeof(uint32_t) * (n_chunks + 1))) != cudaSuccess) return fail("malloc sec", e);
    if ((e = cudaMemcpy(d_sec, chunk_sec, sizeof(uint32_t) * (n_chunks + 1), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy sec", e);
    if ((e = cudaMalloc(&d_off, sizeof(uint64_t) * (n_chunks ? n_chunks : 1))) != cudaSuccess) return fail("malloc off", e);
    if ((e = cudaMemcpy(d_off, out_offsets, sizeof(uint64_t) * n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy off", e);
    if ((e = cudaMalloc(&d_lens, sizeof(uint64_t) * (n_chunks ? n_chunks : 1))) != cudaSuccess) return fail("malloc lens", e);
    if ((e = cudaMalloc(&d_out, out_bytes ? out_bytes : 1)) != cudaSuccess) return fail("malloc out", e);
    auto stretch = make_stretch();
    auto squash = make_squash();
    if ((e = cudaMalloc(&d_st, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc stretch", e);
    if ((e = cudaMalloc(&d_sq, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc squash", e);
    if ((e = cudaMemcpy(d_st, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy stretch", e);
    if ((e = cudaMemcpy(d_sq, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy squash", e);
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
    int slots = vpaq_slots(free_bytes, per_slot, n_chunks);
    if ((e = cudaMalloc(&d_tables, (size_t)slots * (VPAQ_NIN - 1) * (size_t)ctx_stride * sizeof(uint32_t))) != cudaSuccess) return fail("malloc tables", e);
    if ((e = cudaMalloc(&d_w, (size_t)slots * 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int))) != cudaSuccess) return fail("malloc weights", e);
    if ((e = cudaMalloc(&d_iprob, (size_t)slots * VPAQ_IPROB_N * sizeof(uint16_t))) != cudaSuccess) return fail("malloc iprob", e);
    uint16_t* d_apm = nullptr;
    if ((e = cudaMalloc(&d_apm, (size_t)slots * VPAQ_APM_TOTAL * sizeof(uint16_t))) != cudaSuccess) return fail("malloc apm", e);
    if ((e = cudaMalloc(&d_match, (size_t)slots * (size_t)ctx_stride * sizeof(uint32_t))) != cudaSuccess) return fail("malloc match", e);
    if ((e = cudaMalloc(&d_ext, (size_t)slots * VPAQ_EXT_N * sizeof(uint16_t))) != cudaSuccess) return fail("malloc ext", e);
    VpaqParamsC* d_params = nullptr;
    if ((e = cudaMalloc(&d_params, sizeof(VpaqParamsC) * n_chunks)) != cudaSuccess) return fail("malloc params", e);
    if ((e = cudaMemcpy(d_params, params, sizeof(VpaqParamsC) * n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy params", e);
    vpaq_kernel<<<slots / 32, 32>>>(d_idx, d_pal, d_below, d_cls, d_sec, n_chunks, d_params,
                                    d_out, d_off, d_lens, d_tables, d_w, d_apm, d_iprob,
                                    d_match, d_ext, d_st, d_sq, slots, ctx_stride);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail("launch", e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail("sync", e);
    if ((e = cudaMemcpy(out, d_out, out_bytes ? out_bytes : 1, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("copy out", e);
    if ((e = cudaMemcpy(out_lens, d_lens, sizeof(uint64_t) * n_chunks, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("copy lens", e);
    cudaFree(d_idx); cudaFree(d_pal); cudaFree(d_cls); cudaFree(d_below); cudaFree(d_sec);
    cudaFree(d_off); cudaFree(d_lens); cudaFree(d_out); cudaFree(d_tables);
    cudaFree(d_w); cudaFree(d_apm); cudaFree(d_iprob); cudaFree(d_match); cudaFree(d_ext);
    cudaFree(d_st); cudaFree(d_sq);
    cudaFree(d_params);
    return 0;
}

// One-thread voxel-PAQ benchmark. Allocates and copies all inputs once (setup),
// then launches vpaq_bench_kernel<<<1,1>>> for `warmup` untimed iterations and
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
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        return 1;
    };
    if (n_chunks <= 0 || iters <= 0) return fail("nothing to bench", cudaSuccess);
    cudaError_t e;
    uint64_t free_bytes = 0;
    if (vpaq_alloc_common(device, &free_bytes, &e)) return fail("device", e);
    auto setup_start = std::chrono::steady_clock::now();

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
    uint32_t* d_match = nullptr;
    uint16_t* d_ext = nullptr;
    uint16_t* d_apm = nullptr;
    VpaqParamsC* d_params = nullptr;
    auto* d_st = (int16_t*)nullptr;
    auto* d_sq = (int16_t*)nullptr;
    if ((e = cudaMalloc(&d_idx, idx_bytes ? idx_bytes : 1)) != cudaSuccess) return fail("malloc idx", e);
    if ((e = cudaMemcpy(d_idx, idx, idx_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy idx", e);
    uint64_t n_sections = idx_bytes / 4096;
    if ((e = cudaMalloc(&d_pal, (n_sections ? n_sections : 1) * sizeof(uint16_t))) != cudaSuccess) return fail("malloc pal", e);
    if ((e = cudaMemcpy(d_pal, palettes, n_sections * sizeof(uint16_t), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy pal", e);
    if ((e = cudaMalloc(&d_cls, (n_sections ? n_sections : 1) * VPAQ_CLASS_STRIDE)) != cudaSuccess) return fail("malloc cls", e);
    if ((e = cudaMemcpy(d_cls, classes, n_sections * VPAQ_CLASS_STRIDE, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy cls", e);
    if ((e = cudaMalloc(&d_below, n_sections ? n_sections : 1)) != cudaSuccess) return fail("malloc below", e);
    if ((e = cudaMemcpy(d_below, below, n_sections, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy below", e);
    if ((e = cudaMalloc(&d_sec, sizeof(uint32_t) * (n_chunks + 1))) != cudaSuccess) return fail("malloc sec", e);
    if ((e = cudaMemcpy(d_sec, chunk_sec, sizeof(uint32_t) * (n_chunks + 1), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy sec", e);
    if ((e = cudaMalloc(&d_params, sizeof(VpaqParamsC))) != cudaSuccess) return fail("malloc params", e);
    if ((e = cudaMemcpy(d_params, params, sizeof(VpaqParamsC), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy params", e);
    if ((e = cudaMalloc(&d_off, sizeof(uint64_t) * n_chunks)) != cudaSuccess) return fail("malloc off", e);
    if ((e = cudaMemcpy(d_off, out_offsets, sizeof(uint64_t) * n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy off", e);
    if ((e = cudaMalloc(&d_lens, sizeof(uint64_t) * n_chunks)) != cudaSuccess) return fail("malloc lens", e);
    if ((e = cudaMalloc(&d_cycles, sizeof(uint64_t) * (size_t)n_chunks * (size_t)iters)) != cudaSuccess) return fail("malloc cycles", e);
    if ((e = cudaMalloc(&d_out, out_bytes ? out_bytes : 1)) != cudaSuccess) return fail("malloc out", e);
    auto stretch = make_stretch();
    auto squash = make_squash();
    if ((e = cudaMalloc(&d_st, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc stretch", e);
    if ((e = cudaMalloc(&d_sq, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc squash", e);
    if ((e = cudaMemcpy(d_st, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy stretch", e);
    if ((e = cudaMemcpy(d_sq, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy squash", e);
    int ctx_stride = 1 << params[0].table_bits;
    // One GPU thread uses one slot's tables.
    if ((e = cudaMalloc(&d_tables, (size_t)(VPAQ_NIN - 1) * (size_t)ctx_stride * sizeof(uint32_t))) != cudaSuccess) return fail("malloc tables", e);
    if ((e = cudaMalloc(&d_w, (size_t)8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int))) != cudaSuccess) return fail("malloc weights", e);
    if ((e = cudaMalloc(&d_iprob, (size_t)VPAQ_IPROB_N * sizeof(uint16_t))) != cudaSuccess) return fail("malloc iprob", e);
    if ((e = cudaMalloc(&d_apm, (size_t)VPAQ_APM_TOTAL * sizeof(uint16_t))) != cudaSuccess) return fail("malloc apm", e);
    if ((e = cudaMalloc(&d_match, (size_t)ctx_stride * sizeof(uint32_t))) != cudaSuccess) return fail("malloc match", e);
    if ((e = cudaMalloc(&d_ext, (size_t)VPAQ_EXT_N * sizeof(uint16_t))) != cudaSuccess) return fail("malloc ext", e);
    cudaEvent_t ev0, ev1;
    if ((e = cudaEventCreate(&ev0)) != cudaSuccess) return fail("event", e);
    if ((e = cudaEventCreate(&ev1)) != cudaSuccess) return fail("event", e);
    *setup_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - setup_start).count();

    // Device attributes describe the core the single thread runs on and the
    // layout around it (SM count, max SM and memory clocks).
    cudaDeviceGetAttribute(clock_khz, cudaDevAttrClockRate, device);
    cudaDeviceGetAttribute(sms, cudaDevAttrMultiProcessorCount, device);
    cudaDeviceGetAttribute(cc_major, cudaDevAttrComputeCapabilityMajor, device);
    cudaDeviceGetAttribute(cc_minor, cudaDevAttrComputeCapabilityMinor, device);
    cudaDeviceGetAttribute(mem_clock_khz, cudaDevAttrMemoryClockRate, device);

    for (int it = -warmup; it < iters; it++) {
        uint64_t* cyc = d_cycles + (it < 0 ? 0 : (size_t)it * (size_t)n_chunks);
        cudaEventRecord(ev0);
        vpaq_bench_kernel<<<1, 1>>>(d_idx, d_pal, d_below, d_cls, d_sec, n_chunks,
                                    d_params, d_out, d_off, d_lens, cyc, d_tables,
                                    d_w, d_apm, d_iprob, d_match, d_ext, d_st, d_sq,
                                    ctx_stride);
        cudaEventRecord(ev1);
        if ((e = cudaGetLastError()) != cudaSuccess) return fail("launch", e);
        if ((e = cudaEventSynchronize(ev1)) != cudaSuccess) return fail("sync", e);
        if (it >= 0) {
            float ms = 0.0f;
            if ((e = cudaEventElapsedTime(&ms, ev0, ev1)) != cudaSuccess)
                return fail("elapsed", e);
            iter_ms[it] = (double)ms;
        }
    }
    if ((e = cudaMemcpy(out, d_out, out_bytes ? out_bytes : 1, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("copy out", e);
    if ((e = cudaMemcpy(out_lens, d_lens, sizeof(uint64_t) * n_chunks, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("copy lens", e);
    if ((e = cudaMemcpy(cycles, d_cycles, sizeof(uint64_t) * (size_t)n_chunks * (size_t)iters, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("copy cycles", e);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_idx); cudaFree(d_pal); cudaFree(d_cls); cudaFree(d_below); cudaFree(d_sec);
    cudaFree(d_params); cudaFree(d_off); cudaFree(d_lens); cudaFree(d_cycles); cudaFree(d_out);
    cudaFree(d_tables); cudaFree(d_w); cudaFree(d_apm); cudaFree(d_iprob);
    cudaFree(d_match); cudaFree(d_ext); cudaFree(d_st); cudaFree(d_sq);
    return 0;
}

extern "C" int vpaq_search_chunks_cuda(
    const uint8_t* idx, uint64_t idx_bytes,
    const uint16_t* palettes, const uint8_t* classes, const uint8_t* below,
    const uint32_t* chunk_sec,
    int n_chunks, const VpaqParamsC* cfgs, int n_cfgs, int device,
    uint64_t* sizes, char* err, int err_len) {
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        return 1;
    };
    if (n_chunks <= 0 || n_cfgs <= 0) return 0;
    cudaError_t e;
    uint64_t free_bytes = 0;
    if (vpaq_alloc_common(device, &free_bytes, &e)) return fail("device", e);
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
    uint32_t* d_match = nullptr;
    uint16_t* d_ext = nullptr;
    auto* d_st = (int16_t*)nullptr;
    auto* d_sq = (int16_t*)nullptr;
    if ((e = cudaMalloc(&d_idx, idx_bytes ? idx_bytes : 1)) != cudaSuccess) return fail("malloc idx", e);
    if ((e = cudaMemcpy(d_idx, idx, idx_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy idx", e);
    uint64_t n_sections = idx_bytes / 4096;
    if ((e = cudaMalloc(&d_pal, (n_sections ? n_sections : 1) * sizeof(uint16_t))) != cudaSuccess) return fail("malloc pal", e);
    if ((e = cudaMemcpy(d_pal, palettes, n_sections * sizeof(uint16_t), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy pal", e);
    if ((e = cudaMalloc(&d_cls, (n_sections ? n_sections : 1) * VPAQ_CLASS_STRIDE)) != cudaSuccess) return fail("malloc classes", e);
    if ((e = cudaMemcpy(d_cls, classes, n_sections * VPAQ_CLASS_STRIDE, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy classes", e);
    if ((e = cudaMalloc(&d_below, n_sections ? n_sections : 1)) != cudaSuccess) return fail("malloc below", e);
    if ((e = cudaMemcpy(d_below, below, n_sections, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy below", e);
    if ((e = cudaMalloc(&d_sec, sizeof(uint32_t) * (n_chunks + 1))) != cudaSuccess) return fail("malloc sec", e);
    if ((e = cudaMemcpy(d_sec, chunk_sec, sizeof(uint32_t) * (n_chunks + 1), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy sec", e);
    if ((e = cudaMalloc(&d_cfgs, sizeof(VpaqParamsC) * n_cfgs)) != cudaSuccess) return fail("malloc cfgs", e);
    if ((e = cudaMemcpy(d_cfgs, cfgs, sizeof(VpaqParamsC) * n_cfgs, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy cfgs", e);
    size_t n_sizes = (size_t)n_chunks * (size_t)n_cfgs;
    if ((e = cudaMalloc(&d_sizes, sizeof(unsigned long long) * n_sizes)) != cudaSuccess) return fail("malloc sizes", e);
    if ((e = cudaMemset(d_sizes, 0, sizeof(unsigned long long) * n_sizes)) != cudaSuccess) return fail("clear sizes", e);
    auto stretch = make_stretch();
    auto squash = make_squash();
    if ((e = cudaMalloc(&d_st, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc stretch", e);
    if ((e = cudaMalloc(&d_sq, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc squash", e);
    if ((e = cudaMemcpy(d_st, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy stretch", e);
    if ((e = cudaMemcpy(d_sq, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy squash", e);
    size_t per_thread = (size_t)(VPAQ_NIN - 1) * VPAQ_SEARCH_TSIZE * sizeof(uint32_t)
        + (size_t)VPAQ_IPROB_N * sizeof(uint16_t)
        + 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int)
        + (size_t)VPAQ_APM_TOTAL * sizeof(uint16_t)
        + (size_t)VPAQ_SEARCH_TSIZE * sizeof(uint32_t)
        + (size_t)VPAQ_EXT_N * sizeof(uint16_t);
    uint64_t n_jobs = (uint64_t)n_chunks * (uint64_t)n_cfgs;
    uint64_t fit = (free_bytes * 3 / 5) / per_thread;
    if (fit > n_jobs) fit = n_jobs;
    if (fit < 128) fit = 128;
    int block = 128;
    int grid = (int)((fit + block - 1) / block);
    size_t slots = (size_t)grid * block;
    if ((e = cudaMalloc(&d_tables, slots * (VPAQ_NIN - 1) * VPAQ_SEARCH_TSIZE * sizeof(uint32_t))) != cudaSuccess) return fail("malloc tables", e);
    if ((e = cudaMalloc(&d_w, slots * 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int))) != cudaSuccess) return fail("malloc weights", e);
    if ((e = cudaMalloc(&d_iprob, slots * VPAQ_IPROB_N * sizeof(uint16_t))) != cudaSuccess) return fail("malloc iprob", e);
    uint16_t* d_apm = nullptr;
    if ((e = cudaMalloc(&d_apm, slots * VPAQ_APM_TOTAL * sizeof(uint16_t))) != cudaSuccess) return fail("malloc apm", e);
    if ((e = cudaMalloc(&d_match, slots * VPAQ_SEARCH_TSIZE * sizeof(uint32_t))) != cudaSuccess) return fail("malloc match", e);
    if ((e = cudaMalloc(&d_ext, slots * VPAQ_EXT_N * sizeof(uint16_t))) != cudaSuccess) return fail("malloc ext", e);
    vpaq_search_kernel<<<grid, block>>>(d_idx, d_pal, d_below, d_cls, d_sec, n_chunks,
                                        d_cfgs, n_cfgs, d_sizes, d_tables, d_w, d_apm,
                                        d_iprob, d_match, d_ext, d_st, d_sq);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail("launch", e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail("sync", e);
    size_t sizes_bytes = sizeof(unsigned long long) * n_sizes;
    auto* host_sizes = (unsigned long long*)malloc(sizes_bytes);
    if (!host_sizes) return fail("host sizes", cudaErrorMemoryAllocation);
    if ((e = cudaMemcpy(host_sizes, d_sizes, sizes_bytes, cudaMemcpyDeviceToHost)) != cudaSuccess)
        return fail("copy sizes", e);
    for (size_t i = 0; i < n_sizes; i++) sizes[i] = (uint64_t)host_sizes[i];
    free(host_sizes);
    cudaFree(d_idx); cudaFree(d_pal); cudaFree(d_cls); cudaFree(d_below); cudaFree(d_sec);
    cudaFree(d_cfgs); cudaFree(d_sizes); cudaFree(d_tables); cudaFree(d_w);
    cudaFree(d_apm); cudaFree(d_iprob); cudaFree(d_match); cudaFree(d_ext);
    cudaFree(d_st); cudaFree(d_sq);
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
    int n_chunks, const VpaqParamsC* cfgs, int n_cfgs,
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
    *worker_claims = 0;
    *worker_atomic_cycles = 0;
    *global_claims = 0;
    *global_atomic_ms = 0.0;
    if (n_chunks <= 0 || n_cfgs <= 0) {
        *queue_batch = 0;
        return 0;
    }
    if (n_devices <= 0) return failmsg("no CUDA devices for the global queue");

    // Jobs per resident thread in one device batch. Larger batches amortise the
    // host claim; smaller batches make the cross-device tail finer.
    int batch_per_thread = VPAQ_QUEUE_BATCH;
    if (const char* s = getenv("VOXC_VPAQ_QUEUE_BATCH")) {
        int v = atoi(s);
        if (v >= 1 && v <= 64) batch_per_thread = v;
    }
    *queue_batch = batch_per_thread;

    uint64_t n_jobs = (uint64_t)n_chunks * (uint64_t)n_cfgs;
    std::vector<VpaqQueueDev> d(n_devices);
    cudaError_t e;
    if ((e = cudaSetDevice(devices[0])) != cudaSuccess) return fail("set device", e);

    auto release = [&]() {
        for (auto& b : d) {
            if (b.dev < 0) continue;
            cudaSetDevice(b.dev);
            if (b.idx) cudaFree(b.idx);
            if (b.pal) cudaFree(b.pal);
            if (b.cls) cudaFree(b.cls);
            if (b.below) cudaFree(b.below);
            if (b.sec) cudaFree(b.sec);
            if (b.cfgs) cudaFree(b.cfgs);
            if (b.sizes) cudaFree(b.sizes);
            if (b.jobs) cudaFree(b.jobs);
            if (b.busy) cudaFree(b.busy);
            if (b.claims) cudaFree(b.claims);
            if (b.atomic_cycles) cudaFree(b.atomic_cycles);
            if (b.batch_counter) cudaFree(b.batch_counter);
            if (b.tables) cudaFree(b.tables);
            if (b.weights) cudaFree(b.weights);
            if (b.apm) cudaFree(b.apm);
            if (b.iprob) cudaFree(b.iprob);
            if (b.match) cudaFree(b.match);
            if (b.ext) cudaFree(b.ext);
            if (b.stretch) cudaFree(b.stretch);
            if (b.squash) cudaFree(b.squash);
        }
    };

    auto stretch = make_stretch();
    auto squash = make_squash();
    uint64_t n_sections = idx_bytes / 4096;
    int block = 32;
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
        if ((e = cudaMalloc(&b.sizes, sizeof(uint64_t) * n_jobs)) != cudaSuccess) { release(); return fail("malloc sizes", e); }
        if ((e = cudaMemset(b.sizes, 0xFF, sizeof(uint64_t) * n_jobs)) != cudaSuccess) { release(); return fail("clear sizes", e); }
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
        cudaDeviceGetAttribute(&khz, cudaDevAttrClockRate, b.dev);
        b.clock_khz = khz;

        size_t per_thread = (size_t)(VPAQ_NIN - 1) * VPAQ_SEARCH_TSIZE * sizeof(uint32_t)
            + (size_t)VPAQ_IPROB_N * sizeof(uint16_t)
            + 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int)
            + (size_t)VPAQ_APM_TOTAL * sizeof(uint16_t)
            + (size_t)VPAQ_SEARCH_TSIZE * sizeof(uint32_t)
            + (size_t)VPAQ_EXT_N * sizeof(uint16_t);
        size_t free_mem = 0, total_mem = 0;
        if ((e = cudaMemGetInfo(&free_mem, &total_mem)) != cudaSuccess) { release(); return fail("mem info", e); }
        // Size this device's worker grid from its own SM count and occupancy,
        // not from an even split over the GPUs. A device with more resident
        // threads claims proportionally more jobs from the shared queue.
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, b.dev);
        int occ = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &occ, vpaq_search_batch_kernel, block, 0);
        if (occ < 1) occ = 1;
        uint64_t core_fit = (uint64_t)(sms > 0 ? sms : 1) * (uint64_t)occ * (uint64_t)block;
        uint64_t mem_fit = ((uint64_t)free_mem * 3 / 5) / per_thread;
        uint64_t fit = core_fit < mem_fit ? core_fit : mem_fit;
        if (fit > n_jobs) fit = n_jobs;
        if (fit < (uint64_t)block) fit = (uint64_t)block;
        if (fit > 8192) fit = 8192;
        int grid = (int)((fit + block - 1) / block);
        if (grid < 1) grid = 1;
        b.slots = grid * block;
        uint64_t batch = (uint64_t)b.slots * (uint64_t)batch_per_thread;
        // Stop one huge first claim from taking the whole queue on a small
        // world. Each device can claim at most one fair share, so every device
        // gets a chance to pull and the cross-device tail stays fine-grained.
        uint64_t max_claim = n_jobs / (uint64_t)n_devices;
        if (max_claim < 1) max_claim = 1;
        if (batch > max_claim) batch = max_claim;
        if (batch > n_jobs) batch = n_jobs;
        if (batch < 1) batch = 1;
        b.batch_jobs = (int)batch;
        if ((e = cudaMalloc(&b.tables, (size_t)b.slots * (VPAQ_NIN - 1) * VPAQ_SEARCH_TSIZE * sizeof(uint32_t))) != cudaSuccess) { release(); return fail("malloc tables", e); }
        if ((e = cudaMalloc(&b.weights, (size_t)b.slots * 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int))) != cudaSuccess) { release(); return fail("malloc weights", e); }
        if ((e = cudaMalloc(&b.apm, (size_t)b.slots * VPAQ_APM_TOTAL * sizeof(uint16_t))) != cudaSuccess) { release(); return fail("malloc apm", e); }
        if ((e = cudaMalloc(&b.iprob, (size_t)b.slots * VPAQ_IPROB_N * sizeof(uint16_t))) != cudaSuccess) { release(); return fail("malloc iprob", e); }
        if ((e = cudaMalloc(&b.match, (size_t)b.slots * VPAQ_SEARCH_TSIZE * sizeof(uint32_t))) != cudaSuccess) { release(); return fail("malloc match", e); }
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
                vpaq_search_batch_kernel<<<b.slots / block, block>>>(
                    b.idx, b.pal, b.below, b.cls, b.sec, n_chunks, b.cfgs, n_cfgs, start, end,
                    n_jobs, perm_stride,
                    (unsigned long long*)b.batch_counter,
                    (unsigned long long*)b.sizes,
                    (unsigned long long*)b.jobs,
                    (unsigned long long*)b.busy,
                    b.tables, b.weights, b.apm, b.iprob, b.match, b.ext,
                    b.stretch, b.squash,
                    (unsigned long long*)b.claims,
                    (unsigned long long*)b.atomic_cycles);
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

    std::memset(sizes, 0xFF, sizeof(uint64_t) * n_jobs);
    std::vector<uint64_t> tmp(n_jobs);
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
        if ((e = cudaMemcpy(tmp.data(), b.sizes, sizeof(uint64_t) * n_jobs, cudaMemcpyDeviceToHost)) != cudaSuccess) { release(); return fail("copy sizes", e); }
        for (uint64_t j = 0; j < n_jobs; j++) {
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
    for (uint64_t j = 0; j < n_jobs; j++) if (sizes[j] == ~0ULL) missing++;
    if (missing || duplicates) {
        char msg[192];
        snprintf(msg, sizeof(msg), "global queue did not cover the jobs (missing %llu, duplicate %llu)",
                 (unsigned long long)missing, (unsigned long long)duplicates);
        release();
        return failmsg(msg);
    }
    *global_claims = host_claims_total;
    *global_atomic_ms = (double)host_atomic_ns_total / 1e6;
    release();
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
    if (n_chunks <= 0) return 0;
    cudaError_t e;
    uint64_t free_bytes = 0;
    if (vpaq_alloc_common(device, &free_bytes, &e)) return fail("device", e);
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
    for (int i = 0; i < n_chunks; i++)
        if (params[i].table_bits > max_bits) max_bits = params[i].table_bits;
    int ctx_stride = 1 << max_bits;
    size_t per_slot = (size_t)(VPAQ_NIN - 1) * (size_t)ctx_stride * sizeof(uint32_t)
        + (size_t)VPAQ_IPROB_N * sizeof(uint16_t)
        + 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int)
        + (size_t)VPAQ_APM_TOTAL * sizeof(uint16_t)
        + (size_t)ctx_stride * sizeof(uint32_t)
        + (size_t)VPAQ_EXT_N * sizeof(uint16_t);
    int slots = vpaq_slots(free_bytes, per_slot, n_chunks);
    if ((e = cudaMalloc(&d_tables, (size_t)slots * (VPAQ_NIN - 1) * (size_t)ctx_stride * sizeof(uint32_t))) != cudaSuccess) return fail("malloc tables", e);
    if ((e = cudaMalloc(&d_w, (size_t)slots * 8 * VPAQ_MIX_SETS * VPAQ_NIN * sizeof(int))) != cudaSuccess) return fail("malloc weights", e);
    if ((e = cudaMalloc(&d_iprob, (size_t)slots * VPAQ_IPROB_N * sizeof(uint16_t))) != cudaSuccess) return fail("malloc iprob", e);
    uint16_t* d_apm = nullptr;
    if ((e = cudaMalloc(&d_apm, (size_t)slots * VPAQ_APM_TOTAL * sizeof(uint16_t))) != cudaSuccess) return fail("malloc apm", e);
    if ((e = cudaMalloc(&d_match, (size_t)slots * (size_t)ctx_stride * sizeof(uint32_t))) != cudaSuccess) return fail("malloc match", e);
    if ((e = cudaMalloc(&d_ext, (size_t)slots * VPAQ_EXT_N * sizeof(uint16_t))) != cudaSuccess) return fail("malloc ext", e);
    VpaqParamsC* d_params = nullptr;
    if ((e = cudaMalloc(&d_params, sizeof(VpaqParamsC) * n_chunks)) != cudaSuccess) return fail("malloc params", e);
    if ((e = cudaMemcpy(d_params, params, sizeof(VpaqParamsC) * n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy params", e);
    vpaq_decode_kernel<<<slots / 32, 32>>>(d_streams, d_off, d_len, d_pal, d_below,
                                           d_cls, d_sec, n_chunks, d_params, d_out,
                                           d_tables, d_w, d_apm, d_iprob, d_match, d_ext,
                                           d_st, d_sq, slots, ctx_stride);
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

// ------------------------------------------------------- light residual model
//
// Dedicated block/sky light-residual PAQ model. This is the CUDA mirror of
// src/lres.rs: the same context hash, mixer, adaptation and universal integer
// code, so the GPU writes byte-identical streams. The range coder is serial
// across the arrays of one light type, but block and sky light use independent
// models and run in parallel (one thread each). Encoding runs twice on the
// device: a count-only pass obtains the exact stream length, then a write pass
// fills the caller's buffer.

#define LR_NCTX 12
#define LR_NIN (LR_NCTX + 1)
#define LR_NFIELDS 48
#define LR_MAX_FIELD_BITS 13
#define LR_TABLE_BITS 16
#define LR_TSIZE (1u << LR_TABLE_BITS)
#define LR_TMASK (LR_TSIZE - 1u)
#define LR_PROB_INIT 32768u
#define LR_COUNT_MAX 15u
#define LR_TAG_MASK 0x0FFFu
#define LR_TAG_SHIFT 20u
#define LR_GOLD 0x9E3779B97F4A7C15ULL
#define LR_MIX_GOLD 0xC2B2AE3D27D4EB4FULL
#define LR_VOXELS 4096

#define LR_F_NRUNS_NBITS 0
#define LR_F_NRUNS_MANT 1
#define LR_F_GAP_NBITS 14
#define LR_F_GAP_MANT 15
#define LR_F_RUN_NBITS 28
#define LR_F_RUN_MANT 29
#define LR_F_DELTA 42
#define LR_DELTA_BITS 5

struct LresArrayC {
    int32_t ty;
    int32_t min_y;
    int32_t section_y;
    int32_t off;
    int32_t emission_len;
    int64_t values_off;
    int64_t emission_off;
    int64_t top_off;
    int64_t diff_off;
};

__device__ __forceinline__ int lr_entry_prob(uint32_t e) {
    return (int)(e & 0xFFFFu);
}

__device__ __forceinline__ uint32_t lr_entry_count(uint32_t e) {
    return (e >> 16) & LR_COUNT_MAX;
}

__device__ __forceinline__ uint32_t lr_entry_tag(uint32_t e) {
    return e >> LR_TAG_SHIFT;
}

__device__ __forceinline__ uint32_t lr_make_entry(int prob, uint32_t count, uint32_t tag) {
    return ((uint32_t)prob & 0xFFFFu) | ((count & LR_COUNT_MAX) << 16)
        | ((tag & LR_TAG_MASK) << LR_TAG_SHIFT);
}

__device__ __forceinline__ int lr_adapt_shift(uint32_t count) {
    int delta = (count <= 5) ? -2 : (count <= 9 ? 1 : 2);
    return dclamp(1 + delta, 1, 12);
}

__device__ __forceinline__ int lr_bucket(int v) {
    v = v < 0 ? 0 : v;
    if (v == 0) return 0;
    if (v == 1) return 1;
    if (v <= 3) return 2;
    if (v <= 7) return 3;
    if (v <= 15) return 4;
    if (v <= 31) return 5;
    if (v <= 63) return 6;
    if (v <= 127) return 7;
    if (v <= 255) return 8;
    return 9;
}

__device__ __forceinline__ uint64_t lr_gold_mul(uint64_t a, uint64_t b) {
    return a * b;
}

__device__ __forceinline__ void lr_tkey(uint64_t ctx, int slot, int field,
                                       uint32_t prefix, uint32_t* idx,
                                       uint32_t* tag) {
    uint64_t key = ctx ^ ((uint64_t)(slot + 1) * LR_GOLD);
    key ^= ((uint64_t)(field + 1) << 1) * LR_MIX_GOLD;
    key ^= (uint64_t)prefix * 0xA24BAED4963EE407ULL;
    key = lr_gold_mul(key, LR_GOLD);
    *idx = (uint32_t)((key >> 24) & LR_TMASK);
    *tag = (uint32_t)((key >> 44) & LR_TAG_MASK);
}

__device__ __forceinline__ int lr_predict(const uint64_t keys[LR_NCTX],
                                          uint32_t* tables, int* w, int field,
                                          int bitpos, uint32_t prefix,
                                          const int16_t* stretch,
                                          const int16_t* squash,
                                          int st[LR_NIN]) {
    long long dot = 0;
    const int* wr = w + (field * LR_MAX_FIELD_BITS + bitpos) * LR_NIN;
    for (int slot = 0; slot < LR_NCTX; slot++) {
        uint32_t idx, tag;
        lr_tkey(keys[slot], slot, field, prefix, &idx, &tag);
        uint32_t e = tables[(uint64_t)slot * LR_TSIZE + idx];
        int prob = (lr_entry_tag(e) == tag) ? lr_entry_prob(e) : (int)LR_PROB_INIT;
        int p = dclamp(prob >> 4, 1, 4095);
        int s = stretch[p];
        st[slot] = s;
        dot += (long long)wr[slot] * (long long)s;
    }
    st[LR_NCTX] = 256;
    dot += (long long)wr[LR_NCTX] * 256LL;
    int x = dclamp((int)(dot >> 16), -2047, 2047);
    return squash[x + 2048];
}

__device__ __forceinline__ void lr_update(const uint64_t keys[LR_NCTX],
                                          uint32_t* tables, int* w, int field,
                                          int bitpos, uint32_t prefix, int bit,
                                          int p_mix, const int st[LR_NIN]) {
    int err = (bit << 12) - p_mix;
    int* wr = w + (field * LR_MAX_FIELD_BITS + bitpos) * LR_NIN;
    for (int i = 0; i < LR_NIN; i++) {
        int nw = wr[i] + ((err * st[i]) >> 13);
        wr[i] = dclamp(nw, -(1 << 22), (1 << 22));
    }
    for (int slot = 0; slot < LR_NCTX; slot++) {
        uint32_t idx, tag;
        lr_tkey(keys[slot], slot, field, prefix, &idx, &tag);
        uint32_t base = (uint64_t)slot * LR_TSIZE + idx;
        uint32_t e = tables[base];
        bool collides = lr_entry_tag(e) != tag;
        int cur = collides ? (int)LR_PROB_INIT : lr_entry_prob(e);
        uint32_t count = collides ? 0 : lr_entry_count(e);
        int shift = lr_adapt_shift(count);
        int target = bit ? 65535 : 0;
        int prob = cur + ((target - cur) >> shift);
        count = count < LR_COUNT_MAX ? count + 1 : LR_COUNT_MAX;
        tables[base] = lr_make_entry(prob, count, tag);
    }
}

__device__ __forceinline__ void lr_code_bit(uint64_t* keys, uint32_t* tables,
                                            int* w, int field, int bitpos,
                                            uint32_t prefix, int bit,
                                            RangeCounter& rc,
                                            const int16_t* stretch,
                                            const int16_t* squash) {
    int st[LR_NIN];
    int pred = lr_predict(keys, tables, w, field, bitpos, prefix, stretch, squash, st);
    rc.encode(bit, 4096 - pred);
    lr_update(keys, tables, w, field, bitpos, prefix, bit, pred, st);
}

__device__ __forceinline__ int lr_decode_bit(uint64_t* keys, uint32_t* tables,
                                             int* w, int field, int bitpos,
                                             uint32_t prefix,
                                             RangeDecoderC& rd,
                                             const int16_t* stretch,
                                             const int16_t* squash) {
    int st[LR_NIN];
    int pred = lr_predict(keys, tables, w, field, bitpos, prefix, stretch, squash, st);
    int bit = rd.decode(4096 - pred);
    lr_update(keys, tables, w, field, bitpos, prefix, bit, pred, st);
    return bit;
}

__device__ void lr_encode_uint(uint64_t* keys, uint32_t* tables, int* w,
                               int nbits_field, int mant_field, uint32_t value,
                               RangeCounter& rc, const int16_t* stretch,
                               const int16_t* squash) {
    uint32_t nbits = 0;
    if (value != 0) {
        uint32_t v = value;
        while (v) { nbits++; v >>= 1; }
    }
    uint32_t prefix = 1;
    for (int bitpos = 0; bitpos < 4; bitpos++) {
        int bit = (int)((nbits >> (3 - bitpos)) & 1u);
        lr_code_bit(keys, tables, w, nbits_field, bitpos, prefix, bit, rc, stretch, squash);
        prefix = (prefix << 1) | (uint32_t)bit;
    }
    if (nbits > 0) {
        int field = mant_field + (int)nbits - 1;
        prefix = 1;
        for (uint32_t i = 0; i < nbits; i++) {
            int bit = (int)((value >> (nbits - 1 - i)) & 1u);
            lr_code_bit(keys, tables, w, field, (int)i, prefix, bit, rc, stretch, squash);
            prefix = (prefix << 1) | (uint32_t)bit;
        }
    }
}

__device__ uint32_t lr_decode_uint(uint64_t* keys, uint32_t* tables, int* w,
                                   int nbits_field, int mant_field,
                                   RangeDecoderC& rd, int* bad,
                                   const int16_t* stretch,
                                   const int16_t* squash) {
    uint32_t nbits = 0;
    uint32_t prefix = 1;
    for (int bitpos = 0; bitpos < 4; bitpos++) {
        int bit = lr_decode_bit(keys, tables, w, nbits_field, bitpos, prefix, rd,
                                stretch, squash);
        nbits = (nbits << 1) | (uint32_t)bit;
        prefix = (prefix << 1) | (uint32_t)bit;
    }
    if (nbits > 13) {
        *bad = 1;
        return 0;
    }
    if (nbits == 0) return 0;
    int field = mant_field + (int)nbits - 1;
    uint32_t value = 1;
    prefix = 1;
    for (uint32_t i = 0; i < nbits; i++) {
        int bit = lr_decode_bit(keys, tables, w, field, (int)i, prefix, rd,
                                stretch, squash);
        value = (value << 1) | (uint32_t)bit;
        prefix = (prefix << 1) | (uint32_t)bit;
    }
    return value & ((1u << nbits) - 1u);
}

__device__ void lr_encode_delta(uint64_t* keys, uint32_t* tables, int* w,
                                int d, RangeCounter& rc, const int16_t* stretch,
                                const int16_t* squash) {
    uint32_t code = (uint32_t)((d << 1) ^ (d >> 31));
    uint32_t prefix = 1;
    for (int bitpos = 0; bitpos < LR_DELTA_BITS; bitpos++) {
        int bit = (int)((code >> (LR_DELTA_BITS - 1 - bitpos)) & 1u);
        lr_code_bit(keys, tables, w, LR_F_DELTA, bitpos, prefix, bit, rc,
                    stretch, squash);
        prefix = (prefix << 1) | (uint32_t)bit;
    }
}

__device__ int lr_decode_delta(uint64_t* keys, uint32_t* tables, int* w,
                               RangeDecoderC& rd, int* bad,
                               const int16_t* stretch, const int16_t* squash) {
    uint32_t code = 0;
    uint32_t prefix = 1;
    for (int bitpos = 0; bitpos < LR_DELTA_BITS; bitpos++) {
        int bit = lr_decode_bit(keys, tables, w, LR_F_DELTA, bitpos, prefix, rd,
                                stretch, squash);
        code = (code << 1) | (uint32_t)bit;
        prefix = (prefix << 1) | (uint32_t)bit;
    }
    if (code == 0 || code > 30) {
        *bad = 1;
        return 0;
    }
    uint32_t mask = (uint32_t)(-((int)(code & 1u)));
    return (int)((code >> 1) ^ mask);
}

__device__ void lr_context_keys(const LresArrayC& a, const uint8_t* values,
                                const uint8_t* emission, const int32_t* top,
                                int local, uint32_t zero_run, int last_delta,
                                uint64_t keys[LR_NCTX]) {
    int g = a.off + local;
    int x = local & 15;
    int z = (local >> 4) & 15;
    int y_local = local >> 8;
    int world_y = a.min_y * 16 + (g >> 8);
    int col = g & 255;

    uint64_t v = values[g];
    uint64_t left = x > 0 ? values[g - 1] : 0;
    uint64_t below = g >= 256 ? values[g - 256] : 0;
    uint64_t back = z > 0 ? values[g - 16] : 0;

    uint64_t edge_a, edge_b;
    if (a.ty == 1) {
        int topv = top[col];
        int surf = world_y - topv;
        int top_bucket = dclamp(topv - a.min_y * 16, 0, 511) / 16;
        edge_a = (uint64_t)(dclamp(surf, -64, 64) + 64);
        edge_b = (uint64_t)top_bucket;
    } else {
        uint64_t e0 = g < a.emission_len ? emission[g] : 0;
        int cy = g >> 8;
        int cx = g & 15;
        int cz = (g >> 4) & 15;
        uint64_t best = 0;
        for (int dy = -1; dy <= 1; dy++) {
            int yy = cy + dy;
            if (yy < 0 || yy * 256 >= a.emission_len) continue;
            for (int dz = -1; dz <= 1; dz++) {
                int zz = cz + dz;
                if (zz < 0 || zz >= 16) continue;
                for (int dx = -1; dx <= 1; dx++) {
                    int xx = cx + dx;
                    if (xx < 0 || xx >= 16) continue;
                    int idx = yy * 256 + zz * 16 + xx;
                    if (idx < a.emission_len) {
                        uint64_t e = emission[idx];
                        if (e > best) best = e;
                    }
                }
            }
        }
        edge_a = e0;
        edge_b = best;
    }

    int y_bucket = (dclamp(a.section_y, -1024, 1024) + 1024) / 16;
    int abs_delta = last_delta < 0 ? -last_delta : last_delta;
    keys[0] = v;
    keys[1] = left;
    keys[2] = below;
    keys[3] = back;
    keys[4] = left | (below << 4) | (back << 8);
    keys[5] = (uint64_t)y_local | ((uint64_t)y_bucket << 4);
    keys[6] = (uint64_t)x | ((uint64_t)z << 4) | ((uint64_t)(local >> 4) << 8);
    keys[7] = (uint64_t)lr_bucket((int)zero_run)
        | ((uint64_t)lr_bucket(abs_delta) << 4);
    keys[8] = edge_a;
    keys[9] = edge_b;
    keys[10] = (uint64_t)(last_delta + 15);
    keys[11] = v | (left << 4) | (below << 8) | (back << 12);
}

__device__ __forceinline__ bool lr_next_run(const int8_t* diff, int& i,
                                            int& last_end, uint32_t& gap,
                                            uint32_t& run, int& d) {
    while (i < LR_VOXELS && diff[i] == 0) i++;
    if (i >= LR_VOXELS) return false;
    gap = (uint32_t)(i - last_end);
    d = (int)diff[i];
    int start = i;
    i++;
    while (i < LR_VOXELS && (int)diff[i] == d) i++;
    run = (uint32_t)(i - start);
    last_end = i;
    return true;
}

__device__ void lr_reset(uint32_t* tables, int* weights) {
    for (int slot = 0; slot < LR_NCTX; slot++) {
        uint32_t* t = tables + (uint64_t)slot * LR_TSIZE;
        for (uint32_t j = 0; j < LR_TSIZE; j++) t[j] = LR_PROB_INIT;
    }
    for (int f = 0; f < LR_NFIELDS * LR_MAX_FIELD_BITS; f++) {
        int* w = weights + f * LR_NIN;
        for (int i = 0; i < LR_NCTX; i++) w[i] = 8192;
        w[LR_NCTX] = 0;
    }
}

__global__ void lres_encode_kernel(
    const LresArrayC* arrays, int n_block, int n_sky,
    const uint8_t* values, const uint8_t* emission, const int32_t* top,
    const int8_t* diffs,
    uint8_t* out_block, uint64_t cap_block,
    uint8_t* out_sky, uint64_t cap_sky,
    uint64_t* out_lens, uint32_t* tables, int* weights,
    const int16_t* stretch, const int16_t* squash, int* overflow) {
    int tid = threadIdx.x;
    if (tid > 1) return;
    int start = tid == 0 ? 0 : n_block;
    int end = tid == 0 ? n_block : n_block + n_sky;
    uint32_t* tbase = tables + (uint64_t)tid * LR_NCTX * LR_TSIZE;
    int* wbase = weights + (uint64_t)tid * LR_NFIELDS * LR_MAX_FIELD_BITS * LR_NIN;
    lr_reset(tbase, wbase);

    uint8_t* out = tid == 0 ? out_block : out_sky;
    uint64_t cap = tid == 0 ? cap_block : cap_sky;
    RangeCounter rc;
    rc.init_capped(out, out ? cap : 0, overflow);

    for (int ai = start; ai < end; ai++) {
        const LresArrayC& a = arrays[ai];
        const uint8_t* val = values + a.values_off;
        const uint8_t* emi = emission + a.emission_off;
        const int32_t* tp = top + a.top_off;
        const int8_t* diff = diffs + a.diff_off;

        int i = 0, last_end = 0;
        uint32_t gap = 0, run = 0;
        int d = 0;
        uint32_t nruns = 0;
        while (lr_next_run(diff, i, last_end, gap, run, d)) nruns++;

        uint64_t keys[LR_NCTX];
        lr_context_keys(a, val, emi, tp, 0, 0, 0, keys);
        lr_encode_uint(keys, tbase, wbase, LR_F_NRUNS_NBITS, LR_F_NRUNS_MANT,
                       nruns, rc, stretch, squash);

        int pos = 0;
        uint32_t prev_gap = 0;
        int last_delta = 0;
        i = 0;
        last_end = 0;
        while (lr_next_run(diff, i, last_end, gap, run, d)) {
            lr_context_keys(a, val, emi, tp, pos, prev_gap, last_delta, keys);
            lr_encode_uint(keys, tbase, wbase, LR_F_GAP_NBITS, LR_F_GAP_MANT,
                           gap, rc, stretch, squash);
            int event = pos + (int)gap;
            lr_context_keys(a, val, emi, tp, event, gap, last_delta, keys);
            lr_encode_uint(keys, tbase, wbase, LR_F_RUN_NBITS, LR_F_RUN_MANT,
                           run - 1, rc, stretch, squash);
            lr_encode_delta(keys, tbase, wbase, d, rc, stretch, squash);
            pos = event + (int)run;
            prev_gap = gap;
            last_delta = d;
        }
    }
    rc.finish();
    out_lens[tid] = rc.bytes;
}

__global__ void lres_decode_kernel(
    const LresArrayC* arrays, int n_block, int n_sky,
    const uint8_t* values, const uint8_t* emission, const int32_t* top,
    const uint8_t* block_stream, uint64_t block_len,
    const uint8_t* sky_stream, uint64_t sky_len,
    int8_t* diffs, uint32_t* tables, int* weights,
    const int16_t* stretch, const int16_t* squash, int* status) {
    int tid = threadIdx.x;
    if (tid > 1) return;
    int start = tid == 0 ? 0 : n_block;
    int end = tid == 0 ? n_block : n_block + n_sky;
    uint32_t* tbase = tables + (uint64_t)tid * LR_NCTX * LR_TSIZE;
    int* wbase = weights + (uint64_t)tid * LR_NFIELDS * LR_MAX_FIELD_BITS * LR_NIN;
    lr_reset(tbase, wbase);

    const uint8_t* stream = tid == 0 ? block_stream : sky_stream;
    uint64_t slen = tid == 0 ? block_len : sky_len;
    RangeDecoderC rd;
    rd.init(stream, slen);

    int bad = 0;
    for (int ai = start; ai < end && !bad; ai++) {
        const LresArrayC& a = arrays[ai];
        const uint8_t* val = values + a.values_off;
        const uint8_t* emi = emission + a.emission_off;
        const int32_t* tp = top + a.top_off;
        int8_t* diff = diffs + a.diff_off;
        for (int i = 0; i < LR_VOXELS; i++) diff[i] = 0;

        uint64_t keys[LR_NCTX];
        lr_context_keys(a, val, emi, tp, 0, 0, 0, keys);
        uint32_t nruns = lr_decode_uint(keys, tbase, wbase, LR_F_NRUNS_NBITS,
                                        LR_F_NRUNS_MANT, rd, &bad, stretch, squash);
        if (bad || nruns > LR_VOXELS) { bad = 1; break; }

        int pos = 0;
        uint32_t prev_gap = 0;
        int last_delta = 0;
        for (uint32_t r = 0; r < nruns; r++) {
            int remaining = LR_VOXELS - pos;
            if (remaining == 0) { bad = 1; break; }
            lr_context_keys(a, val, emi, tp, pos, prev_gap, last_delta, keys);
            uint32_t gap = lr_decode_uint(keys, tbase, wbase, LR_F_GAP_NBITS,
                                          LR_F_GAP_MANT, rd, &bad, stretch, squash);
            if (bad || gap >= (uint32_t)remaining) { bad = 1; break; }
            int event = pos + (int)gap;
            lr_context_keys(a, val, emi, tp, event, gap, last_delta, keys);
            uint32_t run = lr_decode_uint(keys, tbase, wbase, LR_F_RUN_NBITS,
                                          LR_F_RUN_MANT, rd, &bad, stretch, squash);
            run += 1;
            if (bad || event + (int)run > LR_VOXELS) { bad = 1; break; }
            int d = lr_decode_delta(keys, tbase, wbase, rd, &bad, stretch, squash);
            if (bad) break;
            for (int j = event; j < event + (int)run; j++) diff[j] = (int8_t)d;
            pos = event + (int)run;
            prev_gap = gap;
            last_delta = d;
        }
    }
    status[tid] = bad ? 1 : 0;
}

struct LresEncHandle {
    int device;
    int n_block;
    int n_sky;
    LresArrayC* d_arrays = nullptr;
    uint8_t* d_values = nullptr;
    uint8_t* d_emission = nullptr;
    int32_t* d_top = nullptr;
    int8_t* d_diffs = nullptr;
    uint32_t* d_tables = nullptr;
    int* d_weights = nullptr;
    int16_t* d_stretch = nullptr;
    int16_t* d_squash = nullptr;
    uint8_t* d_out_block = nullptr;
    uint8_t* d_out_sky = nullptr;
    uint64_t* d_lens = nullptr;
    int* d_overflow = nullptr;
    uint64_t block_len = 0;
    uint64_t sky_len = 0;
};

static void lres_free_handle(LresEncHandle* h) {
    if (!h) return;
    cudaSetDevice(h->device);
    cudaFree(h->d_arrays);
    cudaFree(h->d_values);
    cudaFree(h->d_emission);
    cudaFree(h->d_top);
    cudaFree(h->d_diffs);
    cudaFree(h->d_tables);
    cudaFree(h->d_weights);
    cudaFree(h->d_stretch);
    cudaFree(h->d_squash);
    cudaFree(h->d_out_block);
    cudaFree(h->d_out_sky);
    cudaFree(h->d_lens);
    cudaFree(h->d_overflow);
    delete h;
}

extern "C" void lres_encode_free_cuda(void* handle) {
    lres_free_handle((LresEncHandle*)handle);
}

extern "C" int lres_encode_prepare_cuda(
    const LresArrayC* arrays, int n_block, int n_sky,
    const uint8_t* values, uint64_t values_bytes,
    const uint8_t* emission, uint64_t emission_bytes,
    const int32_t* top, uint64_t top_entries,
    const int8_t* diffs, uint64_t diff_bytes,
    int device, void** handle_out, uint64_t* block_len, uint64_t* sky_len,
    char* err, int err_len) {
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        return 1;
    };
    if (!handle_out || !block_len || !sky_len || n_block < 0 || n_sky < 0) return 2;
    int n_arrays = n_block + n_sky;
    LresEncHandle* h = new LresEncHandle();
    h->device = device;
    h->n_block = n_block;
    h->n_sky = n_sky;
    cudaError_t e;
    if ((e = cudaSetDevice(device)) != cudaSuccess) { lres_free_handle(h); return fail("lres set device", e); }
    if ((e = cudaMalloc(&h->d_arrays, (size_t)(n_arrays ? n_arrays : 1) * sizeof(LresArrayC))) != cudaSuccess) { lres_free_handle(h); return fail("lres arrays", e); }
    if (n_arrays && (e = cudaMemcpy(h->d_arrays, arrays, (size_t)n_arrays * sizeof(LresArrayC), cudaMemcpyHostToDevice)) != cudaSuccess) { lres_free_handle(h); return fail("lres copy arrays", e); }
    if ((e = cudaMalloc(&h->d_values, values_bytes ? values_bytes : 1)) != cudaSuccess) { lres_free_handle(h); return fail("lres values", e); }
    if (values_bytes && (e = cudaMemcpy(h->d_values, values, values_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) { lres_free_handle(h); return fail("lres copy values", e); }
    if ((e = cudaMalloc(&h->d_emission, emission_bytes ? emission_bytes : 1)) != cudaSuccess) { lres_free_handle(h); return fail("lres emission", e); }
    if (emission_bytes && (e = cudaMemcpy(h->d_emission, emission, emission_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) { lres_free_handle(h); return fail("lres copy emission", e); }
    if ((e = cudaMalloc(&h->d_top, (top_entries ? top_entries : 1) * sizeof(int32_t))) != cudaSuccess) { lres_free_handle(h); return fail("lres top", e); }
    if (top_entries && (e = cudaMemcpy(h->d_top, top, top_entries * sizeof(int32_t), cudaMemcpyHostToDevice)) != cudaSuccess) { lres_free_handle(h); return fail("lres copy top", e); }
    if ((e = cudaMalloc(&h->d_diffs, diff_bytes ? diff_bytes : 1)) != cudaSuccess) { lres_free_handle(h); return fail("lres diffs", e); }
    if (diff_bytes && (e = cudaMemcpy(h->d_diffs, diffs, diff_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) { lres_free_handle(h); return fail("lres copy diffs", e); }
    if ((e = cudaMalloc(&h->d_tables, (size_t)2 * LR_NCTX * LR_TSIZE * sizeof(uint32_t))) != cudaSuccess) { lres_free_handle(h); return fail("lres tables", e); }
    if ((e = cudaMalloc(&h->d_weights, (size_t)2 * LR_NFIELDS * LR_MAX_FIELD_BITS * LR_NIN * sizeof(int))) != cudaSuccess) { lres_free_handle(h); return fail("lres weights", e); }
    if ((e = cudaMalloc(&h->d_lens, sizeof(uint64_t) * 2)) != cudaSuccess) { lres_free_handle(h); return fail("lres lens", e); }
    if ((e = cudaMalloc(&h->d_overflow, sizeof(int))) != cudaSuccess) { lres_free_handle(h); return fail("lres overflow", e); }
    if ((e = cudaMalloc(&h->d_stretch, sizeof(int16_t) * 4096)) != cudaSuccess) { lres_free_handle(h); return fail("lres stretch", e); }
    if ((e = cudaMalloc(&h->d_squash, sizeof(int16_t) * 4096)) != cudaSuccess) { lres_free_handle(h); return fail("lres squash", e); }
    auto stretch = make_stretch();
    auto squash = make_squash();
    if ((e = cudaMemcpy(h->d_stretch, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) { lres_free_handle(h); return fail("lres copy stretch", e); }
    if ((e = cudaMemcpy(h->d_squash, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) { lres_free_handle(h); return fail("lres copy squash", e); }
    if ((e = cudaMemset(h->d_overflow, 0, sizeof(int))) != cudaSuccess) { lres_free_handle(h); return fail("lres reset overflow", e); }

    lres_encode_kernel<<<1, 2>>>(h->d_arrays, n_block, n_sky, h->d_values,
                                 h->d_emission, h->d_top, h->d_diffs,
                                 nullptr, 0, nullptr, 0, h->d_lens, h->d_tables,
                                 h->d_weights, h->d_stretch, h->d_squash,
                                 h->d_overflow);
    if ((e = cudaGetLastError()) != cudaSuccess) { lres_free_handle(h); return fail("lres count launch", e); }
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) { lres_free_handle(h); return fail("lres count sync", e); }
    uint64_t lens[2] = {0, 0};
    if ((e = cudaMemcpy(lens, h->d_lens, sizeof(lens), cudaMemcpyDeviceToHost)) != cudaSuccess) { lres_free_handle(h); return fail("lres copy lens", e); }
    int overflow = 0;
    if ((e = cudaMemcpy(&overflow, h->d_overflow, sizeof(int), cudaMemcpyDeviceToHost)) != cudaSuccess) { lres_free_handle(h); return fail("lres copy overflow", e); }
    if (overflow) { lres_free_handle(h); if (err && err_len) snprintf(err, err_len, "lres count overflow"); return 1; }
    h->block_len = lens[0];
    h->sky_len = lens[1];
    h->d_out_block = nullptr;
    h->d_out_sky = nullptr;
    if ((e = cudaMalloc(&h->d_out_block, h->block_len ? h->block_len : 1)) != cudaSuccess) { lres_free_handle(h); return fail("lres block out", e); }
    if ((e = cudaMalloc(&h->d_out_sky, h->sky_len ? h->sky_len : 1)) != cudaSuccess) { lres_free_handle(h); return fail("lres sky out", e); }
    *handle_out = h;
    *block_len = h->block_len;
    *sky_len = h->sky_len;
    return 0;
}

extern "C" int lres_encode_write_cuda(
    void* handle, uint8_t* out_block, uint64_t cap_block,
    uint8_t* out_sky, uint64_t cap_sky, char* err, int err_len) {
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        return 1;
    };
    LresEncHandle* h = (LresEncHandle*)handle;
    if (!h) return 2;
    if (cap_block < h->block_len || cap_sky < h->sky_len) {
        if (err && err_len) snprintf(err, err_len, "lres output buffer too small");
        return 2;
    }
    cudaError_t e;
    if ((e = cudaSetDevice(h->device)) != cudaSuccess) return fail("lres set device", e);
    if ((e = cudaMemset(h->d_overflow, 0, sizeof(int))) != cudaSuccess) return fail("lres reset overflow", e);
    lres_encode_kernel<<<1, 2>>>(h->d_arrays, h->n_block, h->n_sky, h->d_values,
                                 h->d_emission, h->d_top, h->d_diffs,
                                 h->d_out_block, h->block_len,
                                 h->d_out_sky, h->sky_len, h->d_lens,
                                 h->d_tables, h->d_weights, h->d_stretch,
                                 h->d_squash, h->d_overflow);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail("lres write launch", e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail("lres write sync", e);
    int overflow = 0;
    if ((e = cudaMemcpy(&overflow, h->d_overflow, sizeof(int), cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("lres copy overflow", e);
    if (overflow) {
        if (err && err_len) snprintf(err, err_len, "lres write overflow");
        return 1;
    }
    if (h->block_len && (e = cudaMemcpy(out_block, h->d_out_block, h->block_len, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("lres copy block", e);
    if (h->sky_len && (e = cudaMemcpy(out_sky, h->d_out_sky, h->sky_len, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("lres copy sky", e);
    return 0;
}

extern "C" int lres_decode_cuda(
    const LresArrayC* arrays, int n_block, int n_sky,
    const uint8_t* values, uint64_t values_bytes,
    const uint8_t* emission, uint64_t emission_bytes,
    const int32_t* top, uint64_t top_entries,
    const uint8_t* block_stream, uint64_t block_len,
    const uint8_t* sky_stream, uint64_t sky_len,
    int8_t* diffs, uint64_t diff_bytes,
    int device, char* err, int err_len) {
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        return 1;
    };
    if (n_block < 0 || n_sky < 0) return 2;
    int n_arrays = n_block + n_sky;
    cudaError_t e;
    if ((e = cudaSetDevice(device)) != cudaSuccess) return fail("lres set device", e);
    LresArrayC* d_arrays = nullptr;
    uint8_t* d_values = nullptr;
    uint8_t* d_emission = nullptr;
    int32_t* d_top = nullptr;
    uint8_t* d_block = nullptr;
    uint8_t* d_sky = nullptr;
    int8_t* d_diffs = nullptr;
    uint32_t* d_tables = nullptr;
    int* d_weights = nullptr;
    int16_t* d_stretch = nullptr;
    int16_t* d_squash = nullptr;
    int* d_status = nullptr;
    auto cleanup = [&]() {
        cudaFree(d_arrays); cudaFree(d_values); cudaFree(d_emission);
        cudaFree(d_top); cudaFree(d_block); cudaFree(d_sky); cudaFree(d_diffs);
        cudaFree(d_tables); cudaFree(d_weights); cudaFree(d_stretch);
        cudaFree(d_squash); cudaFree(d_status);
    };
    if ((e = cudaMalloc(&d_arrays, (size_t)(n_arrays ? n_arrays : 1) * sizeof(LresArrayC))) != cudaSuccess) { cleanup(); return fail("lres arrays", e); }
    if (n_arrays && (e = cudaMemcpy(d_arrays, arrays, (size_t)n_arrays * sizeof(LresArrayC), cudaMemcpyHostToDevice)) != cudaSuccess) { cleanup(); return fail("lres copy arrays", e); }
    if ((e = cudaMalloc(&d_values, values_bytes ? values_bytes : 1)) != cudaSuccess) { cleanup(); return fail("lres values", e); }
    if (values_bytes && (e = cudaMemcpy(d_values, values, values_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) { cleanup(); return fail("lres copy values", e); }
    if ((e = cudaMalloc(&d_emission, emission_bytes ? emission_bytes : 1)) != cudaSuccess) { cleanup(); return fail("lres emission", e); }
    if (emission_bytes && (e = cudaMemcpy(d_emission, emission, emission_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) { cleanup(); return fail("lres copy emission", e); }
    if ((e = cudaMalloc(&d_top, (top_entries ? top_entries : 1) * sizeof(int32_t))) != cudaSuccess) { cleanup(); return fail("lres top", e); }
    if (top_entries && (e = cudaMemcpy(d_top, top, top_entries * sizeof(int32_t), cudaMemcpyHostToDevice)) != cudaSuccess) { cleanup(); return fail("lres copy top", e); }
    if ((e = cudaMalloc(&d_block, block_len ? block_len : 1)) != cudaSuccess) { cleanup(); return fail("lres block stream", e); }
    if (block_len && (e = cudaMemcpy(d_block, block_stream, block_len, cudaMemcpyHostToDevice)) != cudaSuccess) { cleanup(); return fail("lres copy block", e); }
    if ((e = cudaMalloc(&d_sky, sky_len ? sky_len : 1)) != cudaSuccess) { cleanup(); return fail("lres sky stream", e); }
    if (sky_len && (e = cudaMemcpy(d_sky, sky_stream, sky_len, cudaMemcpyHostToDevice)) != cudaSuccess) { cleanup(); return fail("lres copy sky", e); }
    if ((e = cudaMalloc(&d_diffs, diff_bytes ? diff_bytes : 1)) != cudaSuccess) { cleanup(); return fail("lres diffs", e); }
    if ((e = cudaMalloc(&d_tables, (size_t)2 * LR_NCTX * LR_TSIZE * sizeof(uint32_t))) != cudaSuccess) { cleanup(); return fail("lres tables", e); }
    if ((e = cudaMalloc(&d_weights, (size_t)2 * LR_NFIELDS * LR_MAX_FIELD_BITS * LR_NIN * sizeof(int))) != cudaSuccess) { cleanup(); return fail("lres weights", e); }
    if ((e = cudaMalloc(&d_stretch, sizeof(int16_t) * 4096)) != cudaSuccess) { cleanup(); return fail("lres stretch", e); }
    if ((e = cudaMalloc(&d_squash, sizeof(int16_t) * 4096)) != cudaSuccess) { cleanup(); return fail("lres squash", e); }
    if ((e = cudaMalloc(&d_status, sizeof(int) * 2)) != cudaSuccess) { cleanup(); return fail("lres status", e); }
    auto stretch = make_stretch();
    auto squash = make_squash();
    if ((e = cudaMemcpy(d_stretch, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) { cleanup(); return fail("lres copy stretch", e); }
    if ((e = cudaMemcpy(d_squash, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) { cleanup(); return fail("lres copy squash", e); }
    if ((e = cudaMemset(d_status, 0, sizeof(int) * 2)) != cudaSuccess) { cleanup(); return fail("lres reset status", e); }
    lres_decode_kernel<<<1, 2>>>(d_arrays, n_block, n_sky, d_values, d_emission,
                                 d_top, d_block, block_len, d_sky, sky_len,
                                 d_diffs, d_tables, d_weights, d_stretch,
                                 d_squash, d_status);
    if ((e = cudaGetLastError()) != cudaSuccess) { cleanup(); return fail("lres decode launch", e); }
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) { cleanup(); return fail("lres decode sync", e); }
    int status[2] = {0, 0};
    if ((e = cudaMemcpy(status, d_status, sizeof(status), cudaMemcpyDeviceToHost)) != cudaSuccess) { cleanup(); return fail("lres copy status", e); }
    if (status[0] || status[1]) {
        cleanup();
        if (err && err_len) snprintf(err, err_len, "lres decode rejected the stream");
        return 1;
    }
    if (diff_bytes && (e = cudaMemcpy(diffs, d_diffs, diff_bytes, cudaMemcpyDeviceToHost)) != cudaSuccess) { cleanup(); return fail("lres copy diffs", e); }
    cleanup();
    return 0;
}

static std::vector<Config> read_configs(const std::string& path) {
    std::vector<Config> out;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ss(line);
        Config c;
        if (!(ss >> c.id >> c.table_bits >> c.orders >> c.cross >> c.block_ctx
                 >> c.lr_shift >> c.rate_shift >> c.weight_init)) {
            std::cerr << "bad config line: " << line << "\n";
            std::exit(2);
        }
        out.push_back(c);
    }
    return out;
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

// ---------------------------------------------------------------- CPU check
struct CpuModel {
    std::vector<uint16_t> tables;
    std::vector<int> weights;
    const int16_t* stretch;
    const int16_t* squash;
    Config c;
    int slot;
};

static void cpu_enc_symbol(CpuModel& m, int field, uint8_t sym, uint16_t block_ctx,
                           uint64_t* hist, uint64_t& last_stream, RangeCounter& rc) {
    uint32_t prefix = 1;
    int nin = m.c.orders + m.c.cross + m.c.block_ctx + 1;
    for (int bitpos = 0; bitpos < 8; bitpos++) {
        int bit = (sym >> (7 - bitpos)) & 1;
        int st[MAX_NIN];
        uint64_t h = hist[field];
        for (int k = 0; k < m.c.orders; k++) {
            uint64_t mask = (k == 0) ? 0 : ((1ULL << (8 * k)) - 1);
            int idx = table_index(k, field, h & mask, prefix, m.c.table_bits);
            int p = (int)(m.tables[((uint64_t)m.slot * MAX_TABLES + k) * MAX_TSIZE + idx] >> 4);
            p = std::max(1, std::min(4095, p));
            st[k] = m.stretch[p];
        }
        for (int j = 0; j < m.c.cross; j++) {
            uint64_t ctx = last_stream >> (8 * j);
            int k = m.c.orders + j;
            int idx = table_index(k, field, ctx, prefix, m.c.table_bits);
            int p = (int)(m.tables[((uint64_t)m.slot * MAX_TABLES + k) * MAX_TSIZE + idx] >> 4);
            p = std::max(1, std::min(4095, p));
            st[k] = m.stretch[p];
        }
        if (m.c.block_ctx) {
            int k = m.c.orders + m.c.cross;
            int idx = table_index(k, field, (uint64_t)block_ctx, prefix, m.c.table_bits);
            int p = (int)(m.tables[((uint64_t)m.slot * MAX_TABLES + k) * MAX_TSIZE + idx] >> 4);
            p = std::max(1, std::min(4095, p));
            st[k] = m.stretch[p];
        }
        st[nin - 1] = 256;
        int* w = m.weights.data() + (field * 8 + bitpos) * MAX_NIN;
        long long dot = 0;
        for (int i = 0; i < nin; i++) dot += (long long)w[i] * st[i];
        int x = std::max(-2047, std::min(2047, (int)(dot >> 16)));
        int p_mix = m.squash[x + 2048];
        rc.encode(bit, 4096 - p_mix);
        int err = (bit << 12) - p_mix;
        for (int i = 0; i < nin; i++) {
            int nw = w[i] + ((err * st[i]) >> m.c.lr_shift);
            w[i] = std::max(-(1 << 22), std::min(1 << 22, nw));
        }
        for (int k = 0; k < m.c.orders; k++) {
            uint64_t mask = (k == 0) ? 0 : ((1ULL << (8 * k)) - 1);
            int idx = table_index(k, field, h & mask, prefix, m.c.table_bits);
            uint16_t& t = m.tables[((uint64_t)m.slot * MAX_TABLES + k) * MAX_TSIZE + idx];
            int cur = t;
            int target = bit ? 65535 : 0;
            t = (uint16_t)(cur + ((target - cur) >> m.c.rate_shift));
        }
        for (int j = 0; j < m.c.cross; j++) {
            uint64_t ctx = last_stream >> (8 * j);
            int k = m.c.orders + j;
            int idx = table_index(k, field, ctx, prefix, m.c.table_bits);
            uint16_t& t = m.tables[((uint64_t)m.slot * MAX_TABLES + k) * MAX_TSIZE + idx];
            int cur = t;
            int target = bit ? 65535 : 0;
            t = (uint16_t)(cur + ((target - cur) >> m.c.rate_shift));
        }
        if (m.c.block_ctx) {
            int k = m.c.orders + m.c.cross;
            int idx = table_index(k, field, (uint64_t)block_ctx, prefix, m.c.table_bits);
            uint16_t& t = m.tables[((uint64_t)m.slot * MAX_TABLES + k) * MAX_TSIZE + idx];
            int cur = t;
            int target = bit ? 65535 : 0;
            t = (uint16_t)(cur + ((target - cur) >> m.c.rate_shift));
        }
        prefix = (prefix << 1) | (uint32_t)bit;
    }
    hist[field] = (hist[field] << 8) | sym;
    last_stream = (last_stream << 8) | sym;
}

static uint64_t cpu_encode_chunk(const Config& c, const std::vector<uint8_t>& data,
                                 uint64_t start, uint64_t n,
                                 const std::vector<int16_t>& stretch,
                                 const std::vector<int16_t>& squash) {
    CpuModel m;
    m.c = c;
    m.slot = 0;
    m.tables.assign((size_t)MAX_TABLES * MAX_TSIZE, 32768);
    m.weights.assign(FIELDS * 8 * MAX_NIN, 0);
    int nin = c.orders + c.cross + c.block_ctx + 1;
    for (int f = 0; f < FIELDS; f++)
        for (int b = 0; b < 8; b++) {
            int* w = m.weights.data() + (f * 8 + b) * MAX_NIN;
            for (int i = 0; i < nin - 1; i++) w[i] = c.weight_init;
        }
    m.stretch = stretch.data();
    m.squash = squash.data();
    static const int ORDER[8] = {6, 7, 0, 1, 2, 3, 4, 5};
    uint64_t hist[FIELDS] = {0};
    uint64_t last_stream = 0;
    uint16_t prev_block = 0;
    RangeCounter rc;
    rc.init(nullptr);
    if (c.mode == 1) {
        for (uint64_t i = 0; i < n; i++) {
            cpu_enc_symbol(m, 0, data[start + i], 0, hist, last_stream, rc);
        }
    } else {
        for (uint64_t i = 0; i < n; i++) {
            const uint8_t* p = data.data() + (start + i) * 8;
            uint8_t s[8];
            for (int k = 0; k < 8; k++) s[k] = p[k];
            uint16_t cur_block = 0;
            for (int oi = 0; oi < 8; oi++) {
                int k = ORDER[oi];
                uint16_t bctx = (k == 6 || k == 7) ? prev_block : cur_block;
                cpu_enc_symbol(m, k, s[k], bctx, hist, last_stream, rc);
                if (k == 6) cur_block = s[6];
                if (k == 7) cur_block |= (uint16_t)s[7] << 8;
            }
            prev_block = cur_block;
        }
    }
    rc.finish();
    return rc.bytes;
}

static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::cerr << what << ": " << cudaGetErrorString(e) << "\n";
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    std::string data_path, config_path, out_path;
    int chunk_boxes = 32768;
    uint64_t max_boxes = 0;
    int slots = 6144;
    int mode = 0;
    int cpu_id = -1, cpu_chunk = -1;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << a << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--data") data_path = next();
        else if (a == "--configs") config_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--chunk-boxes") chunk_boxes = std::stoi(next());
        else if (a == "--max-boxes") max_boxes = std::stoull(next());
        else if (a == "--slots") slots = std::stoi(next());
        else if (a == "--mode") {
            std::string v = next();
            mode = (v == "bytes") ? 1 : 0;
        }
        else if (a == "--cpu") {
            cpu_id = std::stoi(next());
            cpu_chunk = std::stoi(next());
        } else {
            std::cerr << "unknown arg " << a << "\n";
            return 2;
        }
    }
    if (data_path.empty() || config_path.empty()) {
        std::cerr << "need --data and --configs\n";
        return 2;
    }
    auto configs = read_configs(config_path);
    for (auto& c : configs) c.mode = mode;
    auto stretch = make_stretch();
    auto squash = make_squash();

    std::ifstream df(data_path, std::ios::binary | std::ios::ate);
    if (!df) {
        std::cerr << "cannot open " << data_path << "\n";
        return 1;
    }
    uint64_t file_bytes = (uint64_t)df.tellg();
    uint64_t item_size = (mode == 1) ? 1 : 8;
    uint64_t file_boxes = file_bytes / item_size;
    df.seekg(0);
    std::vector<uint8_t> data((size_t)file_bytes);
    df.read((char*)data.data(), file_bytes);
    uint64_t total_boxes = file_boxes;
    if (max_boxes && max_boxes < total_boxes) total_boxes = max_boxes;
    int num_chunks = (int)((total_boxes + chunk_boxes - 1) / chunk_boxes);

    if (cpu_id >= 0) {
        Config* c = nullptr;
        for (auto& x : configs) if (x.id == cpu_id) c = &x;
        if (!c || cpu_chunk < 0 || cpu_chunk >= num_chunks) {
            std::cerr << "cpu config/chunk not found\n";
            return 2;
        }
        uint64_t start = (uint64_t)cpu_chunk * chunk_boxes;
        uint64_t n = std::min<uint64_t>(chunk_boxes, total_boxes - start);
        uint64_t bytes = cpu_encode_chunk(*c, data, start, n, stretch, squash);
        std::cout << c->id << "\t" << cpu_chunk << "\t" << bytes << "\t" << n << "\n";
        return 0;
    }

    int device = 0;
    check(cudaSetDevice(device), "set device");
    uint8_t* d_data = nullptr;
    check(cudaMalloc(&d_data, file_bytes), "malloc data");
    check(cudaMemcpy(d_data, data.data(), file_bytes, cudaMemcpyHostToDevice), "copy data");

    Config* d_configs = nullptr;
    check(cudaMalloc(&d_configs, sizeof(Config) * configs.size()), "malloc configs");
    check(cudaMemcpy(d_configs, configs.data(), sizeof(Config) * configs.size(),
                     cudaMemcpyHostToDevice), "copy configs");

    auto* d_stretch = (int16_t*)nullptr;
    auto* d_squash = (int16_t*)nullptr;
    check(cudaMalloc(&d_stretch, sizeof(int16_t) * 4096), "malloc stretch");
    check(cudaMalloc(&d_squash, sizeof(int16_t) * 4096), "malloc squash");
    check(cudaMemcpy(d_stretch, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice), "copy stretch");
    check(cudaMemcpy(d_squash, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice), "copy squash");

    int blocks = (slots + 255) / 256;
    slots = blocks * 256;
    uint64_t jobs = (uint64_t)configs.size() * num_chunks;
    uint64_t* d_results = nullptr;
    check(cudaMalloc(&d_results, sizeof(uint64_t) * jobs), "malloc results");
    uint16_t* d_tables = nullptr;
    check(cudaMalloc(&d_tables, (size_t)slots * MAX_TABLES * MAX_TSIZE * sizeof(uint16_t)), "malloc tables");
    int* d_weights = nullptr;
    check(cudaMalloc(&d_weights, (size_t)slots * FIELDS * 8 * MAX_NIN * sizeof(int)), "malloc weights");

    std::cerr << "device " << device << " configs " << configs.size()
              << " boxes " << total_boxes << " chunks " << num_chunks
              << " jobs " << jobs << " slots " << slots << "\n";

    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0);
    search_kernel<<<blocks, 256>>>(d_configs, (int)configs.size(), d_data,
                                   total_boxes, chunk_boxes, num_chunks, d_results,
                                   d_tables, d_weights, d_stretch, d_squash, slots);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "sync");
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0;
    cudaEventElapsedTime(&ms, t0, t1);
    std::cerr << "gpu_ms " << ms << "\n";

    std::vector<uint64_t> results((size_t)jobs);
    check(cudaMemcpy(results.data(), d_results, sizeof(uint64_t) * jobs,
                     cudaMemcpyDeviceToHost), "copy results");

    if (!out_path.empty()) {
        std::ofstream out(out_path);
        for (size_t ci = 0; ci < configs.size(); ci++) {
            for (int ch = 0; ch < num_chunks; ch++) {
                uint64_t start = (uint64_t)ch * chunk_boxes;
                uint64_t n = std::min<uint64_t>(chunk_boxes, total_boxes - start);
                out << configs[ci].id << "\t" << ch << "\t"
                    << results[ci * num_chunks + ch] << "\t" << n << "\n";
            }
        }
    } else {
        uint64_t sum = 0;
        for (auto v : results) sum += v;
        std::cout << "bytes\t" << sum << "\nboxes\t" << total_boxes << "\n";
    }
    cudaFree(d_data);
    cudaFree(d_configs);
    cudaFree(d_stretch);
    cudaFree(d_squash);
    cudaFree(d_results);
    cudaFree(d_tables);
    cudaFree(d_weights);
    return 0;
}
