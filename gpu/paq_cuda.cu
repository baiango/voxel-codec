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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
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

    __host__ __device__ void init(uint8_t* sink) {
        low = 0;
        range = 0xFFFFFFFFu;
        cache_size = 1;
        bytes = 0;
        cache = 0;
        out = sink;
    }

    __host__ __device__ void shift_low() {
        if ((uint32_t)low < 0xFF000000u || (low >> 32) != 0) {
            uint8_t carry = (uint8_t)(low >> 32);
            uint8_t temp = cache;
            do {
                if (out) out[bytes] = (uint8_t)(temp + carry);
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
// voxels and the row run length, exactly like src/vpaq.rs. Tables are smaller
// than the CPU model so many chunk slots fit in GPU memory.
#define VPAQ_NIN 7
#define VPAQ_TBITS 17
#define VPAQ_TSIZE (1 << VPAQ_TBITS)

__device__ __forceinline__ int vpaq_tindex(int slot, uint64_t ctx, uint32_t prefix) {
    uint64_t key = ctx ^ ((uint64_t)(slot + 1) * 0x9E3779B97F4A7C15ULL);
    key ^= (uint64_t)prefix * 0xC2B2AE3D27D4EB4FULL;
    key *= 0x9E3779B97F4A7C15ULL;
    return (int)((key >> 24) & (VPAQ_TSIZE - 1));
}

__device__ inline void vpaq_encode_section(const uint8_t* sec, int palette_len,
                                           uint16_t* tables, int* weights,
                                           const int16_t* stretch,
                                           const int16_t* squash,
                                           RangeCounter& rc) {
    uint64_t bucket = (uint64_t)(palette_len < 255 ? palette_len : 255);
    for (int z = 0; z < 16; z++) {
        for (int y = 0; y < 16; y++) {
            uint32_t run = 0;
            for (int x = 0; x < 16; x++) {
                int i = x + 16 * (z + 16 * y);
                int v = sec[i];
                int left = x > 0 ? sec[i - 1] : 0;
                int below = y > 0 ? sec[i - 256] : 0;
                int back = z > 0 ? sec[i - 16] : 0;
                uint64_t ctx[VPAQ_NIN - 1] = {
                    bucket,
                    (uint64_t)left,
                    (uint64_t)below,
                    (uint64_t)back,
                    (uint64_t)left | ((uint64_t)below << 8) | ((uint64_t)back << 16),
                    (uint64_t)left | ((uint64_t)below << 8) | ((uint64_t)run & 0xff),
                };
                uint32_t prefix = 1;
                for (int bitpos = 0; bitpos < 8; bitpos++) {
                    int bit = (v >> (7 - bitpos)) & 1;
                    int st[VPAQ_NIN];
                    for (int k = 0; k < VPAQ_NIN - 1; k++) {
                        int idx = vpaq_tindex(k, ctx[k], prefix);
                        int p = (int)(tables[k * VPAQ_TSIZE + idx] >> 4);
                        p = dclamp(p, 1, 4095);
                        st[k] = stretch[p];
                    }
                    st[VPAQ_NIN - 1] = 256;
                    int* w = weights + bitpos * VPAQ_NIN;
                    long long dot = 0;
                    for (int k = 0; k < VPAQ_NIN; k++) dot += (long long)w[k] * st[k];
                    int xp = dclamp((int)(dot >> 16), -2047, 2047);
                    int pm = squash[xp + 2048];
                    rc.encode(bit, 4096 - pm);
                    int err = (bit << 12) - pm;
                    for (int k = 0; k < VPAQ_NIN; k++) {
                        int nw = w[k] + ((err * st[k]) >> 13);
                        w[k] = dclamp(nw, -(1 << 22), (1 << 22));
                    }
                    for (int k = 0; k < VPAQ_NIN - 1; k++) {
                        int idx = vpaq_tindex(k, ctx[k], prefix);
                        uint16_t* t = &tables[k * VPAQ_TSIZE + idx];
                        int cur = *t;
                        int target = bit ? 65535 : 0;
                        *t = (uint16_t)(cur + ((target - cur) >> 3));
                    }
                    prefix = (prefix << 1) | (uint32_t)bit;
                }
                if (v == left) run++; else run = 0;
            }
        }
    }
}

__device__ uint64_t vpaq_encode_chunk(const uint8_t* idx, uint32_t sec_start,
                                      uint32_t sec_end, const uint16_t* palettes,
                                      uint16_t* tables, int* wslot,
                                      const int16_t* stretch, const int16_t* squash,
                                      uint8_t* out) {
    for (int i = 0; i < VPAQ_NIN - 1; i++)
        for (int j = 0; j < VPAQ_TSIZE; j++) tables[i * VPAQ_TSIZE + j] = 32768;
    for (int b = 0; b < 8; b++) {
        for (int k = 0; k < VPAQ_NIN - 1; k++) wslot[b * VPAQ_NIN + k] = 8192;
        wslot[b * VPAQ_NIN + VPAQ_NIN - 1] = 0;
    }
    RangeCounter rc;
    rc.init(out);
    for (uint32_t sec = sec_start; sec < sec_end; sec++) {
        vpaq_encode_section(idx + (uint64_t)sec * 4096, palettes[sec],
                            tables, wslot, stretch, squash, rc);
    }
    rc.finish();
    return rc.bytes;
}

__global__ void vpaq_kernel(const uint8_t* idx, const uint16_t* palettes,
                            const uint32_t* chunk_sec, int n_chunks,
                            uint8_t* out, const uint64_t* out_offsets,
                            uint64_t* out_lens, uint16_t* tables, int* weights,
                            const int16_t* stretch, const int16_t* squash,
                            int slots_total) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    for (uint64_t wave = 0; wave < (uint64_t)n_chunks; wave += slots_total) {
        uint64_t job = wave + slot;
        bool active = job < (uint64_t)n_chunks;
        uint16_t* tbase = tables + (uint64_t)slot * (VPAQ_NIN - 1) * VPAQ_TSIZE;
        int* wslot = weights + (uint64_t)slot * 8 * VPAQ_NIN;
        if (active) {
            uint32_t a = chunk_sec[job], b = chunk_sec[job + 1];
            out_lens[job] = vpaq_encode_chunk(idx, a, b, palettes, tbase, wslot,
                                             stretch, squash, out + out_offsets[job]);
        }
        __syncthreads();
    }
}

extern "C" int vpaq_encode_chunks_cuda(
    const uint8_t* idx, uint64_t idx_bytes,
    const uint16_t* palettes, const uint32_t* chunk_sec, int n_chunks,
    int device, uint8_t* out, const uint64_t* out_offsets, uint64_t out_bytes,
    uint64_t* out_lens, char* err, int err_len) {
    auto fail = [&](const char* msg, cudaError_t e) {
        if (err && err_len > 0) snprintf(err, err_len, "%s: %s", msg, cudaGetErrorString(e));
        return 1;
    };
    cudaError_t e;
    if ((e = cudaSetDevice(device)) != cudaSuccess) return fail("set device", e);
    uint8_t* d_idx = nullptr;
    uint16_t* d_pal = nullptr;
    uint32_t* d_sec = nullptr;
    uint8_t* d_out = nullptr;
    uint64_t* d_off = nullptr;
    uint64_t* d_lens = nullptr;
    uint16_t* d_tables = nullptr;
    int* d_w = nullptr;
    auto* d_st = (int16_t*)nullptr;
    auto* d_sq = (int16_t*)nullptr;
    if ((e = cudaMalloc(&d_idx, idx_bytes)) != cudaSuccess) return fail("malloc idx", e);
    if ((e = cudaMemcpy(d_idx, idx, idx_bytes, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy idx", e);
    uint64_t n_sections = idx_bytes / 4096;
    if ((e = cudaMalloc(&d_pal, n_sections * sizeof(uint16_t))) != cudaSuccess) return fail("malloc pal", e);
    if ((e = cudaMemcpy(d_pal, palettes, n_sections * sizeof(uint16_t), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy pal", e);
    if ((e = cudaMalloc(&d_sec, sizeof(uint32_t) * (n_chunks + 1))) != cudaSuccess) return fail("malloc sec", e);
    if ((e = cudaMemcpy(d_sec, chunk_sec, sizeof(uint32_t) * (n_chunks + 1), cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy sec", e);
    if ((e = cudaMalloc(&d_off, sizeof(uint64_t) * n_chunks)) != cudaSuccess) return fail("malloc off", e);
    if ((e = cudaMemcpy(d_off, out_offsets, sizeof(uint64_t) * n_chunks, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy off", e);
    if ((e = cudaMalloc(&d_lens, sizeof(uint64_t) * n_chunks)) != cudaSuccess) return fail("malloc lens", e);
    if ((e = cudaMalloc(&d_out, out_bytes ? out_bytes : 1)) != cudaSuccess) return fail("malloc out", e);
    auto stretch = make_stretch();
    auto squash = make_squash();
    if ((e = cudaMalloc(&d_st, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc stretch", e);
    if ((e = cudaMalloc(&d_sq, sizeof(int16_t) * 4096)) != cudaSuccess) return fail("malloc squash", e);
    if ((e = cudaMemcpy(d_st, stretch.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy stretch", e);
    if ((e = cudaMemcpy(d_sq, squash.data(), sizeof(int16_t) * 4096, cudaMemcpyHostToDevice)) != cudaSuccess) return fail("copy squash", e);
    int slots = n_chunks < 2048 ? ((n_chunks + 255) / 256) * 256 : 2048;
    if (slots < 256) slots = 256;
    if ((e = cudaMalloc(&d_tables, (size_t)slots * (VPAQ_NIN - 1) * VPAQ_TSIZE * sizeof(uint16_t))) != cudaSuccess) return fail("malloc tables", e);
    if ((e = cudaMalloc(&d_w, (size_t)slots * 8 * VPAQ_NIN * sizeof(int))) != cudaSuccess) return fail("malloc weights", e);
    vpaq_kernel<<<slots / 256, 256>>>(d_idx, d_pal, d_sec, n_chunks, d_out, d_off,
                                      d_lens, d_tables, d_w, d_st, d_sq, slots);
    if ((e = cudaGetLastError()) != cudaSuccess) return fail("launch", e);
    if ((e = cudaDeviceSynchronize()) != cudaSuccess) return fail("sync", e);
    if ((e = cudaMemcpy(out, d_out, out_bytes ? out_bytes : 1, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("copy out", e);
    if ((e = cudaMemcpy(out_lens, d_lens, sizeof(uint64_t) * n_chunks, cudaMemcpyDeviceToHost)) != cudaSuccess) return fail("copy lens", e);
    cudaFree(d_idx); cudaFree(d_pal); cudaFree(d_sec); cudaFree(d_off); cudaFree(d_lens);
    cudaFree(d_out); cudaFree(d_tables); cudaFree(d_w); cudaFree(d_st); cudaFree(d_sq);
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
