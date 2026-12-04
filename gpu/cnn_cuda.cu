// Deterministic int8 CUDA codec for the 1x32 causal CNN.
//
// One warp decodes one chunk: the range coder is sequential, but chunks are
// independent, so thousands of chunks can run at once. The per-voxel model is
// the same integer math as src/cnn.rs: __dp4a int8 conv, int64 1x1 logits,
// fixed-point softmax, local-palette tree, LZMA-style range decoder.
//
// cnn_score_sections is the teacher-forced encoder side: one warp per
// (section, model), ideal bits only. The final range encode stays on the CPU.
//
// The library also exports a layout hash so the Rust side can reject a stale
// build. It is compiled into the same libpaq_cuda.so as the voxel-PAQ kernels.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define V 71
#define E 32
#define T 13
#define COUT 32
#define NPAD 80
#define VOL 4096
#define SEC 16
#define REC 19985

__device__ __constant__ int TAP[T][3] = {
    {-1,-1,-1},{-1,-1,0},{-1,-1,1},
    {-1, 0,-1},{-1, 0,0},{-1, 0,1},
    {-1, 1,-1},{-1, 1,0},{-1, 1,1},
    { 0,-1,-1},{ 0,-1,0},{ 0,-1,1},
    { 0, 0,-1}
};

struct ModelGpu {
    signed char emb[V * E];
    signed char wpack[T * 8 * COUT * 4];
    int cb[COUT];
    signed char out[COUT * NPAD];
    long long ob[NPAD];
    unsigned int exp2[257];
    long long sm;
    long long inv;
    int shift;
    int dedup;
};

__device__ __forceinline__ int clamp_prob(unsigned long long s0, unsigned long long s1) {
    if (s0 == 0) return 1;
    if (s1 == 0) return 4095;
    unsigned long long p = s0 * 4096ull / (s0 + s1);
    if (p < 1) p = 1;
    if (p > 4095) p = 4095;
    return (int)p;
}

__device__ __forceinline__ int dec_bit_2048(unsigned int &range, unsigned int &code,
                                            unsigned int &pos, const unsigned char *stream,
                                            unsigned int len) {
    unsigned int bound = (range >> 12) * 2048u;
    int bit;
    if (code < bound) { range = bound; bit = 0; }
    else { code -= bound; range -= bound; bit = 1; }
    while (range < (1u << 24)) {
        range <<= 8;
        code = (code << 8) | (pos < len ? stream[pos] : 0);
        pos++;
    }
    return bit;
}

__global__ void cnn_decode_kernel(
    const ModelGpu *models,
    const unsigned char *streams, const unsigned int *soff,
    const unsigned int *slen, const unsigned char *model_ids,
    const unsigned int *chunk_secs,
    const unsigned short *plens, const unsigned char *maps,
    unsigned char *out, unsigned int *bad, int n_chunks)
{
    int wg = blockIdx.x;
    if (wg >= n_chunks) return;
    const ModelGpu *m = &models[model_ids[wg]];
    int lane = threadIdx.x;
    unsigned int s0 = chunk_secs[wg], s1 = chunk_secs[wg + 1];

    extern __shared__ unsigned char sh[];
    unsigned char *tok = sh;                            // 4096
    int *accs = (int *)(tok + 4096);                    // 32
    long long *lg = (long long *)(accs + 32);           // 71
    unsigned long long *ps = (unsigned long long *)(lg + V); // 71
    unsigned long long *pre = ps + V;                   // 129
    unsigned long long *lp = pre + 129;                 // 257
    unsigned char *map = (unsigned char *)(lp + 257);   // 256
    unsigned int *count = (unsigned int *)(map + 256);  // 256
    unsigned int *plen = count + 256;                   // 1
    unsigned short *freq = (unsigned short *)(plen + 1); // 256
    unsigned int *group = (unsigned int *)(freq + 256);  // 256

    const unsigned char *stream = streams + soff[wg];
    unsigned int stream_len = slen[wg];
    unsigned int pos = 0, code = 0, range = 0xffffffffu;
    if (lane == 0) {
        for (int i = 0; i < 5; i++) {
            code = (code << 8) | (pos < stream_len ? stream[pos] : 0);
            pos++;
        }
    }

    for (unsigned int sec = s0; sec < s1; sec++) {
        if (lane == 0) *plen = plens[sec];
        for (int i = lane; i < 256; i += 32) map[i] = maps[sec * 256 + i];
        for (int i = lane; i < 256; i += 32) count[i] = 0;
        for (int i = lane; i < VOL; i += 32) tok[i] = 0;
        __syncwarp();
        if (lane == 0) {
            int p = *plen;
            for (int i = 0; i < p; i++) count[map[i]]++;
            int any = 0;
            for (int i = 0; i < p; i++) if (count[map[i]] > 1) { any = 1; break; }
            for (int i = 0; i < 256; i++) freq[i] = 0;
            if (any) {
                int mode = dec_bit_2048(range, code, pos, stream, stream_len);
                if (mode) {
                    for (int i = 0; i < p; i++)
                        if (count[map[i]] > 1)
                            freq[i] = dec_bit_2048(range, code, pos, stream, stream_len);
                    for (int i = 0; i < p; i++) {
                        if (count[map[i]] > 1 && freq[i]) {
                            unsigned int v = 0;
                            for (int b = 0; b < 12; b++)
                                v = (v << 1) | (unsigned int)dec_bit_2048(range, code, pos, stream, stream_len);
                            unsigned int c = v + 1;
                            freq[i] = (unsigned short)(c > 4096 ? 4096 : c);
                        }
                    }
                    for (int i = 0; i < p; i++)
                        if (count[map[i]] <= 1) freq[i] = 1;
                } else {
                    for (int i = 0; i < p; i++) freq[i] = 1;
                }
            } else {
                for (int i = 0; i < p; i++) freq[i] = 1;
            }
            for (int i = 0; i < 256; i++) group[i] = 0;
            for (int i = 0; i < p; i++) group[map[i]] += freq[i];
        }
        __syncwarp();

        for (int y = 0; y < SEC; y++)
        for (int z = 0; z < SEC; z++)
        for (int x = 0; x < SEC; x++) {
            int acc = m->cb[lane];
            #pragma unroll
            for (int t = 0; t < T; t++) {
                int ny = y + TAP[t][0], nz = z + TAP[t][1], nx = x + TAP[t][2];
                bool pad = ny < 0 || nz < 0 || nx < 0 || ny >= SEC || nz >= SEC || nx >= SEC;
                int tk = pad ? 0 : tok[nx + SEC * (nz + SEC * ny)];
                #pragma unroll
                for (int c4 = 0; c4 < 8; c4++) {
                    int xa = pad ? 0 : *(const int *)(m->emb + tk * E + c4 * 4);
                    int wv = *(const int *)(m->wpack + ((t * 8 + c4) * COUT + lane) * 4);
                    acc = __dp4a(xa, wv, acc);
                }
            }
            if (acc < 0) acc = 0;
            accs[lane] = acc;
            __syncwarp();

            for (int n = lane; n < V; n += 32) {
                long long s = m->ob[n];
                #pragma unroll
                for (int co = 0; co < COUT; co++)
                    s += (long long)accs[co] * (int)m->out[co * NPAD + n];
                lg[n] = s;
            }
            __syncwarp();

            // Fixed-point probabilities: one lane per class, then a cheap
            // serial prefix on lane 0. This was the decode bottleneck.
            long long lmx = -(1LL << 62);
            for (int n = lane; n < V; n += 32) if (lg[n] > lmx) lmx = lg[n];
            for (int off = 16; off > 0; off >>= 1) {
                long long o = __shfl_xor_sync(0xffffffffu, lmx, off);
                if (o > lmx) lmx = o;
            }
            long long mx = lmx;
            for (int n = lane; n < V; n += 32) {
                long long d = mx - lg[n];
                __int128 yq = ((__int128)d * (__int128)m->sm * (__int128)m->inv) >> (24 + m->shift);
                if (yq > (__int128)(1ULL << 56)) yq = (__int128)(1ULL << 56);
                long long k = (long long)(yq >> 16);
                unsigned int frac = (unsigned int)(yq & 0xffff);
                unsigned int f = frac >> 8;
                unsigned int lo = frac & 0xff;
                unsigned long long p = 0;
                if (k <= 30) {
                    unsigned long long base = (1ull << 30) >> (int)k;
                    unsigned long long a0 = m->exp2[f], a1 = m->exp2[f + 1];
                    unsigned long long tv = (a0 * (256 - lo) + a1 * lo) >> 8;
                    p = (base * tv) >> 16;
                }
                if (p == 0) p = 1;
                ps[n] = p;
            }
            __syncwarp();
            if (lane == 0) {
                pre[0] = 0;
                for (int n = 0; n < V; n++) pre[n + 1] = pre[n] + ps[n];
                for (int n = V; n < 128; n++) pre[n + 1] = pre[n];

                int pl = *plen;
                lp[0] = 0;
                for (int i = 0; i < pl; i++) {
                    int g = map[i];
                    unsigned long long p = pre[g + 1] - pre[g];
                    unsigned int w = freq[i];
                    unsigned int gw = group[g];
                    unsigned long long share = (w == 0 || gw == 0)
                        ? 0 : (p * (unsigned long long)w / gw);
                    if (w != 0 && share == 0) share = 1;
                    lp[i + 1] = lp[i] + share;
                }
                for (int i = pl; i < 256; i++) lp[i + 1] = lp[i];

                int lo = 0, hi = 256;
                for (int b = 0; b < 8; b++) {
                    int mid = (lo + hi) >> 1;
                    unsigned long long s0p = lp[mid] - lp[lo];
                    unsigned long long s1p = lp[hi] - lp[mid];
                    int prob = clamp_prob(s0p, s1p);
                    unsigned int bound = (range >> 12) * (unsigned int)prob;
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
                        code = (code << 8) | (pos < stream_len ? stream[pos] : 0);
                        pos++;
                    }
                    if (bit) lo = mid; else hi = mid;
                }
                int sym = lo;
                if (sym >= pl) {
                    if (lane == 0) *bad = 1;
                }
                int idx = x + SEC * (z + SEC * y);
                out[sec * VOL + idx] = (unsigned char)sym;
                tok[idx] = map[sym];
            }
            __syncwarp();
        }
    }
}


// ---------------------------------------------------------------- encode

struct GpuRangeEnc {
    unsigned long long low;
    unsigned int range;
    unsigned int cache;
    unsigned int cache_size;
    unsigned char *out;
    unsigned int cap;
    unsigned int pos;
    int overflow;
};

__device__ __forceinline__ void enc_shift_low(GpuRangeEnc &e) {
    if ((unsigned int)e.low < 0xFF000000u || (e.low >> 32) != 0) {
        unsigned int carry = (unsigned int)(e.low >> 32);
        unsigned int temp = e.cache;
        while (true) {
            unsigned char b = (unsigned char)(temp + carry);
            if (e.pos < e.cap) e.out[e.pos++] = b;
            else e.overflow = 1;
            temp = 0xFF;
            if (--e.cache_size == 0) break;
        }
        e.cache = (unsigned int)((e.low >> 24) & 0xff);
    }
    e.cache_size++;
    e.low = (e.low & 0x00FFFFFFull) << 8;
}

__device__ __forceinline__ void enc_bit(GpuRangeEnc &e, int bit, unsigned int prob0) {
    unsigned int p = prob0 < 1u ? 1u : (prob0 > 4095u ? 4095u : prob0);
    unsigned int bound = (e.range >> 12) * p;
    if (bit == 0) {
        e.range = bound;
    } else {
        e.low += bound;
        e.range -= bound;
    }
    while (e.range < (1u << 24)) {
        e.range <<= 8;
        enc_shift_low(e);
    }
}

__device__ __forceinline__ void enc_bits12(GpuRangeEnc &e, unsigned int v) {
    for (int b = 11; b >= 0; b--) enc_bit(e, (int)((v >> b) & 1u), 2048u);
}

__device__ __forceinline__ void enc_finish(GpuRangeEnc &e) {
    for (int i = 0; i < 5; i++) enc_shift_low(e);
}

__global__ void cnn_encode_kernel(
    const ModelGpu *models,
    const unsigned char *indices, const unsigned short *plens,
    const unsigned char *maps, const unsigned int *chunk_secs,
    const unsigned char *model_ids,
    unsigned char *out, unsigned int *out_lens, unsigned int cap,
    int n_chunks)
{
    int wg = blockIdx.x;
    if (wg >= n_chunks) return;
    const ModelGpu *m = &models[model_ids[wg]];
    int lane = threadIdx.x;
    unsigned int s0 = chunk_secs[wg], s1 = chunk_secs[wg + 1];

    extern __shared__ unsigned char sh[];
    unsigned char *tok = sh;                                  // VOL
    unsigned char *idxbuf = tok + VOL;                        // VOL
    int *accs = (int *)(idxbuf + VOL);                        // 32
    long long *lg = (long long *)(accs + 32);                 // V
    unsigned long long *ps = (unsigned long long *)(lg + V);  // V
    unsigned long long *pre = ps + V;                         // 129
    unsigned long long *lp = pre + 129;                       // 257
    unsigned char *map = (unsigned char *)(lp + 257);         // 256
    unsigned int *count = (unsigned int *)(map + 256);        // 256
    unsigned short *freq = (unsigned short *)(count + 256);   // 256
    unsigned int *group = (unsigned int *)(freq + 256);       // 256
    unsigned short *gsize = (unsigned short *)(group + 256);  // 256
    unsigned short *ecount = gsize + 256;                     // 256

    GpuRangeEnc e;
    e.low = 0; e.range = 0xffffffffu; e.cache = 0; e.cache_size = 1;
    e.out = out + (size_t)wg * cap; e.cap = cap; e.pos = 0; e.overflow = 0;

    for (unsigned int sec = s0; sec < s1; sec++) {
        int pl = (int)plens[sec];
        const unsigned char *sec_idx = indices + (size_t)sec * VOL;
        for (int i = lane; i < 256; i += 32) {
            map[i] = maps[(size_t)sec * 256 + i];
            count[i] = 0;
            freq[i] = 0;
            group[i] = 0;
            gsize[i] = 0;
            ecount[i] = 0;
        }
        for (int i = lane; i < VOL; i += 32) idxbuf[i] = sec_idx[i];
        __syncwarp();
        for (int i = lane; i < VOL; i += 32) tok[i] = map[idxbuf[i]];
        __syncwarp();

        if (lane == 0) {
            for (int i = 0; i < pl; i++) gsize[map[i]]++;
            for (int i = 0; i < VOL; i++) ecount[idxbuf[i]]++;
            for (int i = 0; i < pl; i++) count[map[i]] += ecount[i];

            int any = 0;
            for (int i = 0; i < pl; i++) if (gsize[map[i]] > 1) { any = 1; break; }
            if (any) {
                double uniform = 0.0, adaptive = 0.0;
                int dups = 0, used = 0;
                for (int i = 0; i < pl; i++) {
                    int g = map[i];
                    if (gsize[g] <= 1) continue;
                    dups++;
                    unsigned int c = ecount[i];
                    if (c == 0) continue;
                    used++;
                    uniform += (double)c * log2((double)gsize[g]);
                    adaptive -= (double)c * log2((double)c / (double)count[g]);
                }
                double table = 1.0 + (double)dups + 12.0 * (double)used;
                int use = (adaptive + table < uniform + 1.0);
                enc_bit(e, use, 2048u);
                if (use) {
                    for (int i = 0; i < pl; i++)
                        if (gsize[map[i]] > 1) enc_bit(e, ecount[i] > 0, 2048u);
                    for (int i = 0; i < pl; i++)
                        if (gsize[map[i]] > 1 && ecount[i] > 0)
                            enc_bits12(e, (unsigned int)ecount[i] - 1u);
                    for (int i = 0; i < pl; i++)
                        freq[i] = (gsize[map[i]] > 1) ? ecount[i] : 1;
                } else {
                    for (int i = 0; i < pl; i++) freq[i] = 1;
                }
            } else {
                for (int i = 0; i < pl; i++) freq[i] = 1;
            }
            for (int i = 0; i < 256; i++) group[i] = 0;
            for (int i = 0; i < pl; i++) group[map[i]] += freq[i];
        }
        __syncwarp();

        for (int y = 0; y < SEC; y++)
        for (int z = 0; z < SEC; z++)
        for (int x = 0; x < SEC; x++) {
            int acc = m->cb[lane];
            #pragma unroll
            for (int t = 0; t < T; t++) {
                int ny = y + TAP[t][0], nz = z + TAP[t][1], nx = x + TAP[t][2];
                bool pad = ny < 0 || nz < 0 || nx < 0 || ny >= SEC || nz >= SEC || nx >= SEC;
                int tk = pad ? 0 : tok[nx + SEC * (nz + SEC * ny)];
                #pragma unroll
                for (int c4 = 0; c4 < 8; c4++) {
                    int xa = pad ? 0 : *(const int *)(m->emb + tk * E + c4 * 4);
                    int wv = *(const int *)(m->wpack + ((t * 8 + c4) * COUT + lane) * 4);
                    acc = __dp4a(xa, wv, acc);
                }
            }
            if (acc < 0) acc = 0;
            accs[lane] = acc;
            __syncwarp();

            for (int n = lane; n < V; n += 32) {
                long long s = m->ob[n];
                #pragma unroll
                for (int co = 0; co < COUT; co++)
                    s += (long long)accs[co] * (int)m->out[co * NPAD + n];
                lg[n] = s;
            }
            __syncwarp();

            long long lmx = -(1LL << 62);
            for (int n = lane; n < V; n += 32) if (lg[n] > lmx) lmx = lg[n];
            for (int off = 16; off > 0; off >>= 1) {
                long long o = __shfl_xor_sync(0xffffffffu, lmx, off);
                if (o > lmx) lmx = o;
            }
            long long mx = lmx;
            for (int n = lane; n < V; n += 32) {
                long long d = mx - lg[n];
                __int128 yq = ((__int128)d * (__int128)m->sm * (__int128)m->inv) >> (24 + m->shift);
                if (yq > (__int128)(1ULL << 56)) yq = (__int128)(1ULL << 56);
                long long k = (long long)(yq >> 16);
                unsigned int frac = (unsigned int)(yq & 0xffff);
                unsigned int f = frac >> 8;
                unsigned int lo = frac & 0xff;
                unsigned long long p = 0;
                if (k <= 30) {
                    unsigned long long base = (1ull << 30) >> (int)k;
                    unsigned long long a0 = m->exp2[f], a1 = m->exp2[f + 1];
                    unsigned long long tv = (a0 * (256 - lo) + a1 * lo) >> 8;
                    p = (base * tv) >> 16;
                }
                if (p == 0) p = 1;
                ps[n] = p;
            }
            __syncwarp();

            if (lane == 0) {
                pre[0] = 0;
                for (int n = 0; n < V; n++) pre[n + 1] = pre[n] + ps[n];
                for (int n = V; n < 128; n++) pre[n + 1] = pre[n];

                int pl2 = (int)plens[sec];
                lp[0] = 0;
                for (int i = 0; i < pl2; i++) {
                    int g = map[i];
                    unsigned long long p = pre[g + 1] - pre[g];
                    unsigned int w = freq[i];
                    unsigned int gw = group[g];
                    unsigned long long share = (w == 0 || gw == 0)
                        ? 0 : (p * (unsigned long long)w / gw);
                    if (w != 0 && share == 0) share = 1;
                    lp[i + 1] = lp[i] + share;
                }
                for (int i = pl2; i < 256; i++) lp[i + 1] = lp[i];

                int sym = idxbuf[x + SEC * (z + SEC * y)];
                int lo = 0, hi = 256;
                for (int b = 0; b < 8; b++) {
                    int mid = (lo + hi) >> 1;
                    int bit = (sym >= mid) ? 1 : 0;
                    int prob = clamp_prob(lp[mid] - lp[lo], lp[hi] - lp[mid]);
                    enc_bit(e, bit, (unsigned int)prob);
                    if (bit) lo = mid; else hi = mid;
                }
            }
            __syncwarp();
        }
    }

    if (lane == 0) {
        enc_finish(e);
        out_lens[wg] = e.overflow ? 0xffffffffu : e.pos;
    }
}

static int load_models(const unsigned char *pack, unsigned int pack_len,
                       unsigned int n_models, ModelGpu *dst) {
    if (pack_len < 8) return 2;
    unsigned int pack_models = (pack_len - 8) / REC;
    if ((size_t)8 + (size_t)pack_models * REC != pack_len) return 2;
    if (n_models == 0 || n_models > pack_models || n_models > 256) return 1;
    for (unsigned int id = 0; id < n_models; id++) {
        const unsigned char *a = pack + 8 + (size_t)id * REC;
        if (memcmp(a, "CNNC", 4) != 0) return 3;
        ModelGpu *m = &dst[id];
        unsigned int reserved;
        memcpy(&reserved, a + 25, 4);
        m->shift = (int)(reserved & 0xff);
        m->dedup = (int)((reserved >> 8) & 1);
        memcpy(&m->sm, a + 29, 8);
        memcpy(&m->inv, a + 37, 8);
        memcpy(m->exp2, a + 45, 257 * 4);
        memcpy(m->emb, a + 1073, V * E);
        const signed char *conv = (const signed char *)(a + 3345);
        for (int t = 0; t < T; t++)
            for (int c4 = 0; c4 < 8; c4++)
                for (int co = 0; co < COUT; co++)
                    for (int j = 0; j < 4; j++)
                        m->wpack[((t * 8 + c4) * COUT + co) * 4 + j] =
                            conv[t * E * COUT + (c4 * 4 + j) * COUT + co];
        memcpy(m->cb, a + 16657, COUT * 4);
        memcpy(m->out, a + 16785, COUT * NPAD);
        memcpy(m->ob, a + 19345, NPAD * 8);
    }
    return 0;
}

extern "C" int cnn_encode_chunks(
    const unsigned char *pack, unsigned int pack_len, unsigned int n_models,
    const unsigned char *indices, const unsigned short *plens,
    const unsigned char *maps, const unsigned int *chunk_secs,
    const unsigned char *model_ids,
    unsigned int *out_lens, unsigned char *out, unsigned int cap,
    int n_chunks, int n_sections, int device, char *err, int err_len)
{
    if (n_chunks < 0 || n_sections < 0 || cap == 0 || n_models == 0) return 10;
    for (int i = 0; i < n_chunks; i++) {
        if ((unsigned int)model_ids[i] >= n_models) {
            snprintf(err, err_len, "chunk %d CNN model id %u is outside the %u-model pack",
                     i, (unsigned int)model_ids[i], n_models);
            return 10;
        }
    }
    cudaError_t ce = cudaSetDevice(device);
    if (ce != cudaSuccess) { snprintf(err, err_len, "cudaSetDevice: %s", cudaGetErrorString(ce)); return 11; }
    ModelGpu *h = (ModelGpu *)malloc(sizeof(ModelGpu) * (size_t)n_models);
    if (!h) return 12;
    int rc = load_models(pack, pack_len, n_models, h);
    if (rc) { snprintf(err, err_len, "bad model pack (%d)", rc); free(h); return rc; }

    ModelGpu *d_models = nullptr;
    unsigned char *d_indices = nullptr, *d_maps = nullptr, *d_ids = nullptr, *d_out = nullptr;
    unsigned short *d_plens = nullptr;
    unsigned int *d_secs = nullptr, *d_lens = nullptr;
    size_t out_bytes = (size_t)n_chunks * cap;
    ce = cudaMalloc(&d_models, sizeof(ModelGpu) * (size_t)n_models); if (ce) goto fail;
    if (n_sections) {
        ce = cudaMalloc(&d_indices, (size_t)n_sections * VOL); if (ce) goto fail;
        ce = cudaMalloc(&d_maps, (size_t)n_sections * 256); if (ce) goto fail;
        ce = cudaMalloc(&d_plens, sizeof(unsigned short) * (size_t)n_sections); if (ce) goto fail;
    }
    ce = cudaMalloc(&d_secs, sizeof(unsigned int) * (size_t)(n_chunks + 1)); if (ce) goto fail;
    ce = cudaMalloc(&d_ids, (size_t)n_chunks); if (ce) goto fail;
    ce = cudaMalloc(&d_lens, sizeof(unsigned int) * (size_t)n_chunks); if (ce) goto fail;
    ce = cudaMalloc(&d_out, out_bytes ? out_bytes : 1); if (ce) goto fail;

    ce = cudaMemcpy(d_models, h, sizeof(ModelGpu) * (size_t)n_models, cudaMemcpyHostToDevice); if (ce) goto fail;
    if (n_sections) {
        ce = cudaMemcpy(d_indices, indices, (size_t)n_sections * VOL, cudaMemcpyHostToDevice); if (ce) goto fail;
        ce = cudaMemcpy(d_maps, maps, (size_t)n_sections * 256, cudaMemcpyHostToDevice); if (ce) goto fail;
        ce = cudaMemcpy(d_plens, plens, sizeof(unsigned short) * (size_t)n_sections, cudaMemcpyHostToDevice); if (ce) goto fail;
    }
    ce = cudaMemcpy(d_secs, chunk_secs, sizeof(unsigned int) * (size_t)(n_chunks + 1), cudaMemcpyHostToDevice); if (ce) goto fail;
    ce = cudaMemcpy(d_ids, model_ids, (size_t)n_chunks, cudaMemcpyHostToDevice); if (ce) goto fail;

    {
        size_t shbytes = VOL + VOL + 32 * 4 + V * 8 + V * 8 + 129 * 8 + 257 * 8
                       + 256 + 256 * 4 + 256 * 2 + 256 * 4 + 256 * 2 + 256 * 2;
        cnn_encode_kernel<<<n_chunks, 32, shbytes>>>(
            d_models, d_indices, d_plens, d_maps, d_secs, d_ids,
            d_out, d_lens, cap, n_chunks);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) goto fail;
        ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) goto fail;
    }
    ce = cudaMemcpy(out_lens, d_lens, sizeof(unsigned int) * (size_t)n_chunks, cudaMemcpyDeviceToHost); if (ce) goto fail;
    if (out_bytes) { ce = cudaMemcpy(out, d_out, out_bytes, cudaMemcpyDeviceToHost); if (ce) goto fail; }

    cudaFree(d_models); cudaFree(d_indices); cudaFree(d_maps); cudaFree(d_plens);
    cudaFree(d_secs); cudaFree(d_ids); cudaFree(d_lens); cudaFree(d_out);
    free(h);
    return 0;

fail:
    snprintf(err, err_len, "cuda: %s", cudaGetErrorString(ce));
    cudaFree(d_models); cudaFree(d_indices); cudaFree(d_maps); cudaFree(d_plens);
    cudaFree(d_secs); cudaFree(d_ids); cudaFree(d_lens); cudaFree(d_out);
    free(h);
    return 20;
}

extern "C" int cnn_decode_chunks(
    const unsigned char *pack, unsigned int pack_len, unsigned int n_models,
    const unsigned char *streams, const unsigned int *soff,
    const unsigned int *slen, const unsigned char *model_ids,
    const unsigned int *chunk_secs,
    const unsigned short *plens, const unsigned char *maps,
    unsigned char *out, int n_chunks, int n_sections,
    int device, char *err, int err_len)
{
    if (n_chunks < 0 || n_sections < 0 || n_models == 0) return 10;
    for (int i = 0; i < n_chunks; i++) {
        if ((unsigned int)model_ids[i] >= n_models) {
            snprintf(err, err_len, "chunk %d CNN model id %u is outside the %u-model pack",
                     i, (unsigned int)model_ids[i], n_models);
            return 10;
        }
    }
    cudaError_t ce = cudaSetDevice(device);
    if (ce != cudaSuccess) { snprintf(err, err_len, "cudaSetDevice: %s", cudaGetErrorString(ce)); return 11; }
    ModelGpu *h = (ModelGpu *)malloc(sizeof(ModelGpu) * (size_t)n_models);
    if (!h) return 12;
    int rc = load_models(pack, pack_len, n_models, h);
    if (rc) { snprintf(err, err_len, "bad model pack (%d)", rc); free(h); return rc; }

    ModelGpu *d_models = nullptr;
    unsigned char *d_streams = nullptr, *d_ids = nullptr, *d_maps = nullptr, *d_out = nullptr;
    unsigned int *d_soff = nullptr, *d_slen = nullptr, *d_secs = nullptr, *d_bad = nullptr;
    unsigned short *d_plens = nullptr;
    size_t stream_bytes = 0;
    for (int i = 0; i < n_chunks; i++) {
        size_t end = (size_t)soff[i] + slen[i];
        if (end > stream_bytes) stream_bytes = end;
    }
    ce = cudaMalloc(&d_models, sizeof(ModelGpu) * (size_t)n_models); if (ce) goto fail;
    ce = cudaMalloc(&d_streams, stream_bytes ? stream_bytes : 1); if (ce) goto fail;
    ce = cudaMalloc(&d_soff, sizeof(unsigned int) * (size_t)n_chunks); if (ce) goto fail;
    ce = cudaMalloc(&d_slen, sizeof(unsigned int) * (size_t)n_chunks); if (ce) goto fail;
    ce = cudaMalloc(&d_ids, (size_t)n_chunks); if (ce) goto fail;
    ce = cudaMalloc(&d_secs, sizeof(unsigned int) * (size_t)(n_chunks + 1)); if (ce) goto fail;
    ce = cudaMalloc(&d_plens, sizeof(unsigned short) * (size_t)n_sections); if (ce) goto fail;
    ce = cudaMalloc(&d_maps, (size_t)n_sections * 256); if (ce) goto fail;
    ce = cudaMalloc(&d_out, (size_t)n_sections * VOL); if (ce) goto fail;
    ce = cudaMalloc(&d_bad, sizeof(unsigned int)); if (ce) goto fail;
    ce = cudaMemset(d_bad, 0, sizeof(unsigned int)); if (ce) goto fail;

    ce = cudaMemcpy(d_models, h, sizeof(ModelGpu) * (size_t)n_models, cudaMemcpyHostToDevice); if (ce) goto fail;
    if (stream_bytes) { ce = cudaMemcpy(d_streams, streams, stream_bytes, cudaMemcpyHostToDevice); if (ce) goto fail; }
    ce = cudaMemcpy(d_soff, soff, sizeof(unsigned int) * (size_t)n_chunks, cudaMemcpyHostToDevice); if (ce) goto fail;
    ce = cudaMemcpy(d_slen, slen, sizeof(unsigned int) * (size_t)n_chunks, cudaMemcpyHostToDevice); if (ce) goto fail;
    ce = cudaMemcpy(d_ids, model_ids, (size_t)n_chunks, cudaMemcpyHostToDevice); if (ce) goto fail;
    ce = cudaMemcpy(d_secs, chunk_secs, sizeof(unsigned int) * (size_t)(n_chunks + 1), cudaMemcpyHostToDevice); if (ce) goto fail;
    if (n_sections) {
        ce = cudaMemcpy(d_plens, plens, sizeof(unsigned short) * (size_t)n_sections, cudaMemcpyHostToDevice); if (ce) goto fail;
        ce = cudaMemcpy(d_maps, maps, (size_t)n_sections * 256, cudaMemcpyHostToDevice); if (ce) goto fail;
    }
    ce = cudaMemset(d_out, 0, (size_t)n_sections * VOL); if (ce) goto fail;

    {
        size_t shbytes = 4096 + 32 * 4 + V * 8 + V * 8 + 129 * 8 + 257 * 8 + 256 + 256 * 4 + 4 + 256 * 2 + 256 * 4;
        cnn_decode_kernel<<<n_chunks, 32, shbytes>>>(
            d_models, d_streams, d_soff, d_slen, d_ids, d_secs, d_plens, d_maps,
            d_out, d_bad, n_chunks);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) goto fail;
        ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) goto fail;
    }
    {
        unsigned int h_bad = 0;
        ce = cudaMemcpy(&h_bad, d_bad, sizeof(unsigned int), cudaMemcpyDeviceToHost);
        if (ce) goto fail;
        if (h_bad) {
            snprintf(err, err_len, "decoded CNN symbol is outside its palette");
            cudaFree(d_models); cudaFree(d_streams); cudaFree(d_soff); cudaFree(d_slen);
            cudaFree(d_ids); cudaFree(d_secs); cudaFree(d_plens); cudaFree(d_maps);
            cudaFree(d_out); cudaFree(d_bad);
            free(h);
            return 10;
        }
    }
    ce = cudaMemcpy(out, d_out, (size_t)n_sections * VOL, cudaMemcpyDeviceToHost);
    if (ce) goto fail;

    cudaFree(d_models); cudaFree(d_streams); cudaFree(d_soff); cudaFree(d_slen);
    cudaFree(d_ids); cudaFree(d_secs); cudaFree(d_plens); cudaFree(d_maps);
    cudaFree(d_out); cudaFree(d_bad);
    free(h);
    return 0;

fail:
    snprintf(err, err_len, "cuda: %s", cudaGetErrorString(ce));
    cudaFree(d_models); cudaFree(d_streams); cudaFree(d_soff); cudaFree(d_slen);
    cudaFree(d_ids); cudaFree(d_secs); cudaFree(d_plens); cudaFree(d_maps);
    cudaFree(d_out); cudaFree(d_bad);
    free(h);
    return 20;
}

__global__ void cnn_score_kernel(
    const ModelGpu *models,
    const unsigned char *indices, const unsigned short *plens,
    const unsigned char *maps, double *costs,
    int n_sections, int n_models, int stride)
{
    int gid = blockIdx.x;
    int sec = gid / n_models;
    int mid = gid % n_models;
    if (sec >= n_sections) return;
    const ModelGpu *m = &models[mid];
    int lane = threadIdx.x;

    extern __shared__ unsigned char sh[];
    unsigned char *idxbuf = sh;                        // 4096
    unsigned char *glob = idxbuf + 4096;               // 4096
    int *accs = (int *)(glob + 4096);                  // 32
    long long *lg = (long long *)(accs + 32);          // 71
    unsigned long long *ps = (unsigned long long *)(lg + V); // 71
    unsigned long long *pre = ps + V;                  // 129
    unsigned char *map = (unsigned char *)(pre + 129); // 256
    unsigned int *count = (unsigned int *)(map + 256); // 256
    unsigned int *plen = count + 256;                  // 1
    unsigned char *seen = (unsigned char *)(plen + 1); // 256

    if (lane == 0) *plen = plens[sec];
    for (int i = lane; i < VOL; i += 32) idxbuf[i] = indices[(size_t)sec * VOL + i];
    for (int i = lane; i < 256; i += 32) {
        map[i] = maps[(size_t)sec * 256 + i];
        count[i] = 0;
        seen[i] = 0;
    }
    __syncwarp();
    if (lane == 0) {
        int p = *plen;
        for (int i = 0; i < p; i++) count[map[i]]++;
    }
    for (int i = lane; i < VOL; i += 32) glob[i] = map[idxbuf[i]];
    __syncwarp();

    int wr[104];
    #pragma unroll
    for (int i = 0; i < 104; i++) wr[i] = *(const int *)(m->wpack + (i * 32 + lane) * 4);

    if (stride < 1) stride = 1;
    double cost = 0.0;
    for (int vi = 0; vi < VOL; vi += stride) {
        int y = vi / (SEC * SEC);
        int z = (vi / SEC) % SEC;
        int x = vi % SEC;
        int acc = m->cb[lane];
        #pragma unroll
        for (int t = 0; t < T; t++) {
            int ny = y + TAP[t][0], nz = z + TAP[t][1], nx = x + TAP[t][2];
            bool pad = ny < 0 || nz < 0 || nx < 0 || ny >= SEC || nz >= SEC || nx >= SEC;
            int tk = pad ? 0 : glob[nx + SEC * (nz + SEC * ny)];
            #pragma unroll
            for (int c4 = 0; c4 < 8; c4++) {
                int xa = pad ? 0 : *(const int *)(m->emb + tk * E + c4 * 4);
                acc = __dp4a(xa, wr[t * 8 + c4], acc);
            }
        }
        if (acc < 0) acc = 0;
        accs[lane] = acc;
        __syncwarp();

        for (int n = lane; n < V; n += 32) {
            long long s = m->ob[n];
            #pragma unroll
            for (int co = 0; co < COUT; co++)
                s += (long long)accs[co] * (int)m->out[co * NPAD + n];
            lg[n] = s;
        }
        __syncwarp();

        long long lmx = -(1LL << 62);
        for (int n = lane; n < V; n += 32) if (lg[n] > lmx) lmx = lg[n];
        for (int off = 16; off > 0; off >>= 1) {
            long long o = __shfl_xor_sync(0xffffffffu, lmx, off);
            if (o > lmx) lmx = o;
        }
        long long mx = lmx;
        for (int n = lane; n < V; n += 32) {
            long long d = mx - lg[n];
            __int128 yq = ((__int128)d * (__int128)m->sm * (__int128)m->inv) >> (24 + m->shift);
            if (yq > (__int128)(1ULL << 56)) yq = (__int128)(1ULL << 56);
            long long k = (long long)(yq >> 16);
            unsigned int frac = (unsigned int)(yq & 0xffff);
            unsigned int f = frac >> 8;
            unsigned int lo = frac & 0xff;
            unsigned long long p = 0;
            if (k <= 30) {
                unsigned long long base = (1ull << 30) >> (int)k;
                unsigned long long a0 = m->exp2[f], a1 = m->exp2[f + 1];
                unsigned long long tv = (a0 * (256 - lo) + a1 * lo) >> 8;
                p = (base * tv) >> 16;
            }
            if (p == 0) p = 1;
            ps[n] = p;
        }
        __syncwarp();
        if (lane == 0) {
            pre[0] = 0;
            for (int n = 0; n < V; n++) pre[n + 1] = pre[n] + ps[n];
            for (int n = V; n < 128; n++) pre[n + 1] = pre[n];

            int pl = *plen;
            unsigned long long total = 0;
            for (int i = 0; i < pl; i++) {
                int g = map[i];
                if (!seen[g]) {
                    seen[g] = 1;
                    total += pre[g + 1] - pre[g];
                }
            }
            int idx = x + SEC * (z + SEC * y);
            int sym = idxbuf[idx];
            int g = map[sym];
            unsigned long long p = pre[g + 1] - pre[g];
            if (m->dedup) {
                unsigned int c = count[g];
                p = c ? p / c : p;
                if (p == 0) p = 1;
            }
            cost += (double)__log2f((float)total / (float)p);
            for (int i = 0; i < pl; i++) seen[map[i]] = 0;
        }
        __syncwarp();
    }
    if (lane == 0) costs[(size_t)sec * n_models + mid] = cost;
}

extern "C" int cnn_score_sections(
    const unsigned char *pack, unsigned int pack_len, unsigned int n_models,
    const unsigned char *indices, const unsigned short *plens,
    const unsigned char *maps, double *costs,
    int n_sections, int device, char *err, int err_len, int stride)
{
    if (n_sections < 0 || n_models == 0) return 10;
    cudaError_t ce = cudaSetDevice(device);
    if (ce != cudaSuccess) { snprintf(err, err_len, "cudaSetDevice: %s", cudaGetErrorString(ce)); return 11; }
    ModelGpu *h = (ModelGpu *)malloc(sizeof(ModelGpu) * (size_t)n_models);
    if (!h) return 12;
    int rc = load_models(pack, pack_len, n_models, h);
    if (rc) { snprintf(err, err_len, "bad model pack (%d)", rc); free(h); return rc; }

    ModelGpu *d_models = nullptr;
    unsigned char *d_indices = nullptr, *d_maps = nullptr;
    unsigned short *d_plens = nullptr;
    double *d_costs = nullptr;
    ce = cudaMalloc(&d_models, sizeof(ModelGpu) * (size_t)n_models); if (ce) goto fail;
    ce = cudaMalloc(&d_indices, (size_t)n_sections * VOL); if (ce) goto fail;
    ce = cudaMalloc(&d_maps, (size_t)n_sections * 256); if (ce) goto fail;
    ce = cudaMalloc(&d_plens, sizeof(unsigned short) * (size_t)n_sections); if (ce) goto fail;
    ce = cudaMalloc(&d_costs, sizeof(double) * (size_t)n_sections * n_models); if (ce) goto fail;

    ce = cudaMemcpy(d_models, h, sizeof(ModelGpu) * (size_t)n_models, cudaMemcpyHostToDevice); if (ce) goto fail;
    ce = cudaMemcpy(d_indices, indices, (size_t)n_sections * VOL, cudaMemcpyHostToDevice); if (ce) goto fail;
    ce = cudaMemcpy(d_maps, maps, (size_t)n_sections * 256, cudaMemcpyHostToDevice); if (ce) goto fail;
    ce = cudaMemcpy(d_plens, plens, sizeof(unsigned short) * (size_t)n_sections, cudaMemcpyHostToDevice); if (ce) goto fail;

    {
        size_t shbytes = 4096 + 4096 + 32 * 4 + V * 8 + V * 8 + 129 * 8 + 256 + 256 * 4 + 4 + 256;
        cnn_score_kernel<<<n_sections * n_models, 32, shbytes>>>(
            d_models, d_indices, d_plens, d_maps, d_costs, n_sections, n_models, stride);
        ce = cudaGetLastError();
        if (ce != cudaSuccess) goto fail;
        ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) goto fail;
    }
    ce = cudaMemcpy(costs, d_costs, sizeof(double) * (size_t)n_sections * n_models, cudaMemcpyDeviceToHost);
    if (ce) goto fail;

    cudaFree(d_models); cudaFree(d_indices); cudaFree(d_maps); cudaFree(d_plens); cudaFree(d_costs);
    free(h);
    return 0;

fail:
    snprintf(err, err_len, "cuda: %s", cudaGetErrorString(ce));
    cudaFree(d_models); cudaFree(d_indices); cudaFree(d_maps); cudaFree(d_plens); cudaFree(d_costs);
    free(h);
    return 20;
}

extern "C" unsigned long long cnn_layout_hash_cuda() {
    return 0x434e4e440005ull; // "CNND" v5 (model-id and palette bounds)
}
