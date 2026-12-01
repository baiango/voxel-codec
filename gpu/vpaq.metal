// Minimal Metal port of the voxel-PAQ model in src/vpaq.rs for the default
// flags=60 model (counts, hash tags, indirect bit history, occupancy, sixteen
// voxel contexts, u8 symbols and the carried cross-section below layer).
//
// One GPU thread owns one Minecraft chunk, exactly like the CUDA chunk-scope
// kernel: the model tables for a chunk live in their own slice of a shared
// buffer and are reset before each chunk. The host and the shader use the same
// hash, table-entry packing, count schedule, indirect state machine and range
// coder, so the coded streams are byte-identical to the Rust encoder.

#include <metal_stdlib>
using namespace metal;

constant uint NCTX = 16;
constant uint OCC_IN = NCTX;
constant uint IND_IN = NCTX + 1;
constant uint NIN = 30;
constant uint NTBL = 18;          // ctx 0..15, occupancy, indirect
constant uint IPROB_N = 8 * 256;  // (bit position, state)
constant uint WN = 8 * NIN;       // per-bit mixer rows (mix_set is always 0)
constant uint PROB_INIT = 32768;
constant uint FRESH_STATE = 16u << 3;
constant uint COUNT_MAX = 15;
constant uint TAG_MASK = 0x0FFFu;
constant uint IND_LEVELS = 32;
constant uint IND_SHIFT = 4;
constant uint FLAG_COUNT = 4u;
constant uint FLAG_TAG = 8u;
constant uint FLAG_INDIRECT = 16u;
constant uint FLAG_OCC = 32u;
constant uint SEC = 16;
constant uint LAYER = SEC * SEC;

struct Params {
    uint table_bits;
    uint ctx_mask;
    uint table_shift;
    uint weight_shift;
    int weight_init;
    uint flags;
};

inline uint tbl_size(constant Params &p) { return 1u << p.table_bits; }

inline uint sec_idx(uint x, uint y, uint z) { return x + SEC * (z + SEC * y); }

// src/vpaq.rs tkey: table index from bits 24.. and tag from bits 44..
inline void tkey(constant Params &p, uint slot, ulong ctx, uint prefix,
                 thread uint &index, thread uint &tag) {
    ulong key = ctx ^ ((ulong)(slot + 1u) * 0x9E3779B97F4A7C15ul);
    key ^= ((ulong)prefix) * 0xC2B2AE3D27D4EB4Ful;
    key *= 0x9E3779B97F4A7C15ul;
    ulong tmask = (ulong)tbl_size(p) - 1ul;
    index = (uint)((key >> 24) & tmask);
    tag = (uint)((key >> 44) & (ulong)TAG_MASK);
}

inline int stretch_of(int p, const device int *stretch_t) {
    int i = clamp(p, 1, 4095);
    return stretch_t[i];
}

inline int squash_of(int x, const device int *squash_t) {
    int i = clamp(x, -2047, 2047) + 2047;
    return squash_t[i];
}

inline int adapt_shift(int base, uint count) {
    int delta;
    if (count <= 5u) {
        delta = -2;
    } else if (count <= 9u) {
        delta = 1;
    } else {
        delta = 2;
    }
    return clamp(base + delta, 1, 12);
}

inline uchar ind_next(uchar state, uint bit) {
    int level = (int)(state >> 3);
    int count = (int)(state & 7u);
    int p = (level << 7) + 64;
    int target = bit != 0u ? 4095 : 0;
    int np = p + ((target - p) >> (2 + count));
    int nlevel = clamp((np + 64) >> 7, 0, (int)IND_LEVELS - 1);
    int ncount = min(count + 1, 7);
    return (uchar)((nlevel << 3) | ncount);
}

inline uint entry_prob(uint e) { return e & 0xFFFFu; }
inline uint entry_count(uint e) { return (e >> 16) & COUNT_MAX; }
inline uint entry_tag(uint e) { return e >> 20; }

inline uint make_entry(int prob, uint count, uint tag) {
    return ((uint)prob & 0xFFFFu) | ((count & COUNT_MAX) << 16) |
           ((tag & TAG_MASK) << 20);
}

inline uint make_state_entry(uchar state, uint tag) {
    return (uint)state | ((tag & TAG_MASK) << 20);
}

// Occupancy of the 2x2x2 block {x-1,x} x {y-1,y} x {z-1,z}. The current cell
// is never decoded yet; at y == 0 the cells one layer down come from the
// carried below layer when there is one.
inline ulong occ_mask(const device uchar *s, thread const uchar *below,
                      bool has_below, uint x, uint y, uint z) {
    ulong mask = 0ul;
    for (uint dz = 0; dz < 2u; dz++) {
        for (uint dy = 0; dy < 2u; dy++) {
            for (uint dx = 0; dx < 2u; dx++) {
                if (dx == 0u && dy == 0u && dz == 0u) {
                    continue;
                }
                uint bit = dz * 4u + dy * 2u + dx;
                uint v = 0u;
                if (x >= dx && z >= dz) {
                    uint nx = x - dx;
                    uint nz = z - dz;
                    if (dy == 0u) {
                        v = s[sec_idx(nx, y, nz)];
                    } else if (y > 0u) {
                        v = s[sec_idx(nx, y - 1u, nz)];
                    } else if (has_below) {
                        v = below[nx + SEC * nz];
                    }
                }
                if (v != 0u) {
                    mask |= (ulong)1ul << bit;
                }
            }
        }
    }
    return mask;
}

inline int prob_input(constant Params &p, const device uint *tables,
                      const device int *stretch_t, uint slot, ulong ctx,
                      uint prefix) {
    uint index, tag;
    tkey(p, slot, ctx, prefix, index, tag);
    uint e = tables[slot * tbl_size(p) + index];
    bool tag_on = (p.flags & FLAG_TAG) != 0u;
    uint prob = (tag_on && entry_tag(e) != tag) ? PROB_INIT : entry_prob(e);
    return stretch_of((int)(prob >> 4), stretch_t);
}

inline int indirect_input(constant Params &p, const device uint *tables,
                          const device uint *iprob, const device int *stretch_t,
                          ulong ctx, uint bitpos, uint prefix) {
    uint index, tag;
    tkey(p, IND_IN, ctx, prefix, index, tag);
    uint e = tables[IND_IN * tbl_size(p) + index];
    bool tag_on = (p.flags & FLAG_TAG) != 0u;
    uchar state = (tag_on && entry_tag(e) != tag) ? (uchar)FRESH_STATE : (uchar)(e & 0xFFu);
    uint prob = iprob[(bitpos << 8) | (uint)state];
    return stretch_of((int)(prob >> 4), stretch_t);
}

inline void train_prob(constant Params &p, device uint *tables, uint slot,
                       ulong ctx, uint prefix, uint bit) {
    uint index, tag;
    tkey(p, slot, ctx, prefix, index, tag);
    device uint *tbl = tables + slot * tbl_size(p);
    uint e = tbl[index];
    bool tag_on = (p.flags & FLAG_TAG) != 0u;
    bool count_on = (p.flags & FLAG_COUNT) != 0u;
    bool collides = tag_on && entry_tag(e) != tag;
    int cur = collides ? (int)PROB_INIT : (int)entry_prob(e);
    uint count = (count_on && !collides) ? entry_count(e) : 0u;
    uint shift = count_on ? (uint)adapt_shift((int)p.table_shift, count)
                          : (uint)p.table_shift;
    int target = bit != 0u ? 65535 : 0;
    int prob = cur + ((target - cur) >> shift);
    if (count_on) {
        count = min(count + 1u, COUNT_MAX);
    }
    tbl[index] = make_entry(prob, count, tag_on ? tag : entry_tag(e));
}

// Mixer + all enabled default inputs. The output probability is returned via
// `p_out`; `st` is left holding the trained mixer inputs.
inline void predict(constant Params &p, const device uint *tables,
                    const device uint *iprob, const device int *weights,
                    const device int *stretch_t, const device int *squash_t,
                    uint chunk, thread const ulong *c, uint bitpos, uint prefix,
                    thread int *st, thread int &p_mix) {
    for (uint k = 0; k < NIN; k++) {
        st[k] = 0;
    }
    for (uint k = 0; k < NCTX; k++) {
        if ((p.ctx_mask & (1u << k)) != 0u) {
            st[k] = prob_input(p, tables, stretch_t, k, c[k], prefix);
        }
    }
    if ((p.flags & FLAG_OCC) != 0u) {
        st[OCC_IN] = prob_input(p, tables, stretch_t, OCC_IN, c[OCC_IN], prefix);
    }
    if ((p.flags & FLAG_INDIRECT) != 0u) {
        st[IND_IN] = indirect_input(p, tables, iprob, stretch_t, c[IND_IN], bitpos, prefix);
    }
    st[NIN - 1] = 256;

    const device int *w = weights + (ulong)bitpos * NIN;
    long dot = 0;
    for (uint i = 0; i < NIN; i++) {
        dot += (long)w[i] * (long)st[i];
    }
    p_mix = squash_of((int)(dot >> 16), squash_t);
}

inline void update(constant Params &p, device uint *tables, device uint *iprob,
                   device int *weights, uint chunk, thread const ulong *c,
                   uint bitpos, uint prefix, uint bit, thread const int *st,
                   int p_mix) {
    int err = (int)(bit << 12) - p_mix;
    device int *w = weights + (ulong)bitpos * NIN;
    for (uint i = 0; i < NIN; i++) {
        int delta = (err * st[i]) >> p.weight_shift;
        w[i] = clamp(w[i] + delta, -(1 << 22), 1 << 22);
    }

    if ((p.ctx_mask & 0xFFFFu) != 0u) {
        for (uint k = 0; k < NCTX; k++) {
            if ((p.ctx_mask & (1u << k)) != 0u) {
                train_prob(p, tables, k, c[k], prefix, bit);
            }
        }
    }
    if ((p.flags & FLAG_OCC) != 0u) {
        train_prob(p, tables, OCC_IN, c[OCC_IN], prefix, bit);
    }

    if ((p.flags & FLAG_INDIRECT) == 0u) {
        return;
    }
    // Indirect model: update the shared state map, then advance the state.
    uint index, tag;
    tkey(p, IND_IN, c[IND_IN], prefix, index, tag);
    device uint *tbl = tables + IND_IN * tbl_size(p);
    uint e = tbl[index];
    bool collides = (p.flags & FLAG_TAG) != 0u && entry_tag(e) != tag;
    uchar old_state = collides ? (uchar)FRESH_STATE : (uchar)(e & 0xFFu);
    uchar new_state = ind_next(old_state, bit);
    uint slot = (bitpos << 8) | (uint)old_state;
    int cur = (int)iprob[slot];
    int target = bit != 0u ? 65535 : 0;
    iprob[slot] = (uint)(cur + ((target - cur) >> IND_SHIFT));
    tbl[index] = make_state_entry(new_state, tag);
}

// LZMA-style range encoder, identical to src/paq.rs.
struct REnc {
    device uchar *out;
    uint cap;
    uint len;
    ulong low;
    uint range;
    uchar cache;
    ulong cache_size;
    bool overflow;
};

inline void re_init(thread REnc &e, device uchar *out, uint cap) {
    e.out = out;
    e.cap = cap;
    e.len = 0;
    e.low = 0;
    e.range = 0xFFFFFFFFu;
    e.cache = 0;
    e.cache_size = 1;
    e.overflow = false;
}

inline void re_shift_low(thread REnc &e) {
    if ((uint)e.low < 0xFF000000u || (e.low >> 32) != 0ul) {
        uchar carry = (uchar)(e.low >> 32);
        uchar temp = e.cache;
        while (true) {
            if (e.len < e.cap) {
                e.out[e.len] = (uchar)(temp + carry);
                e.len += 1;
            } else {
                e.overflow = true;
            }
            temp = 0xFF;
            e.cache_size -= 1;
            if (e.cache_size == 0) {
                break;
            }
        }
        e.cache = (uchar)(e.low >> 24);
    }
    e.cache_size += 1;
    e.low = (e.low & 0x00FFFFFFul) << 8;
}

inline void re_encode(thread REnc &e, uint bit, int prob0) {
    uint p = (uint)clamp(prob0, 1, 4095);
    uint bound = (e.range >> 12) * p;
    if (bit == 0u) {
        e.range = bound;
    } else {
        e.low += (ulong)bound;
        e.range -= bound;
    }
    while (e.range < (1u << 24)) {
        e.range <<= 8;
        re_shift_low(e);
    }
}

inline void re_finish(thread REnc &e) {
    for (uint i = 0; i < 5u; i++) {
        re_shift_low(e);
    }
}

// Matching decoder, identical to src/paq.rs.
struct RDec {
    const device uchar *buf;
    uint len;
    uint pos;
    uint code;
    uint range;
};

inline uchar rd_next(thread RDec &d) {
    uchar b = d.pos < d.len ? d.buf[d.pos] : (uchar)0;
    d.pos += 1;
    return b;
}

inline void rd_init(thread RDec &d, const device uchar *buf, uint len) {
    d.buf = buf;
    d.len = len;
    d.pos = 0;
    d.code = 0;
    d.range = 0xFFFFFFFFu;
    for (uint i = 0; i < 5u; i++) {
        d.code = (d.code << 8) | (uint)rd_next(d);
    }
}

inline uint rd_decode(thread RDec &d, int prob0) {
    uint p = (uint)clamp(prob0, 1, 4095);
    uint bound = (d.range >> 12) * p;
    uint bit;
    if (d.code < bound) {
        d.range = bound;
        bit = 0u;
    } else {
        d.code -= bound;
        d.range -= bound;
        bit = 1u;
    }
    while (d.range < (1u << 24)) {
        d.range <<= 8;
        d.code = (d.code << 8) | (uint)rd_next(d);
    }
    return bit;
}

inline void build_contexts(const device uchar *s, thread const uchar *below,
                           bool has_below, uint palette_bucket, uint x,
                           uint y, uint z, uint run, thread ulong *c) {
    uint left = x > 0u ? (uint)s[sec_idx(x - 1u, y, z)] : 0u;
    uint below_v = y > 0u ? (uint)s[sec_idx(x, y - 1u, z)]
                          : (has_below ? (uint)below[x + SEC * z] : 0u);
    uint back = z > 0u ? (uint)s[sec_idx(x, y, z - 1u)] : 0u;
    uint left2 = x > 1u ? (uint)s[sec_idx(x - 2u, y, z)] : 0u;
    uint below2 = y > 1u ? (uint)s[sec_idx(x, y - 2u, z)] : 0u;
    uint back2 = z > 1u ? (uint)s[sec_idx(x, y, z - 2u)] : 0u;
    uint diag = (x > 0u && y > 0u) ? (uint)s[sec_idx(x - 1u, y - 1u, z)] : 0u;

    c[0] = (ulong)palette_bucket;
    c[1] = (ulong)left;
    c[2] = (ulong)below_v;
    c[3] = (ulong)back;
    c[4] = (ulong)left | ((ulong)below_v << 8) | ((ulong)back << 16);
    c[5] = (ulong)left | ((ulong)below_v << 8) | ((ulong)run);
    c[6] = (ulong)left | ((ulong)below_v << 8);
    c[7] = (ulong)below_v | ((ulong)back << 8);
    c[8] = (ulong)left | ((ulong)run << 8);
    c[9] = (ulong)y;
    c[10] = (ulong)y | ((ulong)palette_bucket << 8);
    c[11] = (ulong)left2;
    c[12] = (ulong)below2;
    c[13] = (ulong)back2;
    c[14] = (ulong)diag;
    c[15] = (ulong)left | ((ulong)back << 8);
    c[OCC_IN] = occ_mask(s, below, has_below, x, y, z);
    c[IND_IN] = (ulong)palette_bucket | ((ulong)left << 8) |
                ((ulong)below_v << 16) | ((ulong)back << 24) |
                ((ulong)run << 32) | ((ulong)y << 40);
}

// Reset one chunk's model slice. This fills the same values as VoxelModel::reset
// for the flags=60 model: probability tables at 32768, the indirect table at
// state 128, the shared indirect map at 32768 and the mixer weights at
// weight_init with a zero bias.
kernel void vpaq_reset(constant Params &p [[buffer(0)]],
                       device uint *tables [[buffer(1)]],
                       device uint *iprob [[buffer(2)]],
                       device int *weights [[buffer(3)]],
                       uint tid [[thread_position_in_grid]]) {
    uint t = tbl_size(p);
    uint words = NTBL * t + IPROB_N + WN;
    uint chunk = tid / words;
    uint w = tid - chunk * words;
    uint table_words = NTBL * t;
    if (w < table_words) {
        uint slot = w / t;
        uint value = slot == IND_IN ? FRESH_STATE : PROB_INIT;
        tables[(ulong)chunk * table_words + w] = value;
    } else if (w < table_words + IPROB_N) {
        iprob[(ulong)chunk * IPROB_N + (w - table_words)] = PROB_INIT;
    } else {
        uint i = w - table_words - IPROB_N;
        uint k = i - (i / NIN) * NIN;
        weights[(ulong)chunk * WN + i] = k == NIN - 1 ? 0 : p.weight_init;
    }
}

kernel void vpaq_encode(constant Params &p [[buffer(0)]],
                        const device uchar *indices [[buffer(1)]],
                        const device ushort *palettes [[buffer(2)]],
                        const device uchar *below_flags [[buffer(3)]],
                        const device uint *chunk_sections [[buffer(4)]],
                        device uint *tables [[buffer(5)]],
                        device uint *iprob [[buffer(6)]],
                        device int *weights [[buffer(7)]],
                        const device int *stretch_t [[buffer(8)]],
                        const device int *squash_t [[buffer(9)]],
                        device uchar *out [[buffer(10)]],
                        const device uint *out_offsets [[buffer(11)]],
                        const device uint *out_caps [[buffer(12)]],
                        device uint *lens [[buffer(13)]],
                        device uint *errors [[buffer(14)]],
                        uint chunk [[thread_position_in_grid]]) {
    uint base_sec = chunk_sections[chunk];
    uint end_sec = chunk_sections[chunk + 1u];
    uint t = tbl_size(p);
    uint table_words = NTBL * t;
    device uint *tbl = tables + (ulong)chunk * table_words;
    device uint *ipr = iprob + (ulong)chunk * IPROB_N;
    device int *wgt = weights + (ulong)chunk * WN;

    REnc enc;
    re_init(enc, out + out_offsets[chunk], out_caps[chunk]);
    uchar prev_top[LAYER];
    bool has_prev = false;

    for (uint si = 0; si < end_sec - base_sec; si++) {
        uint secno = base_sec + si;
        const device uchar *s = indices + (ulong)secno * 4096ul;
        bool use_below = below_flags[secno] != 0u && has_prev;
        uint palette_len = (uint)palettes[secno];
        uint palette_bucket = min(palette_len, 255u);

        for (uint z = 0; z < SEC; z++) {
            for (uint y = 0; y < SEC; y++) {
                uint run = 0;
                for (uint x = 0; x < SEC; x++) {
                    uint v = (uint)s[sec_idx(x, y, z)];
                    ulong c[NIN];
                    build_contexts(s, prev_top, use_below, palette_bucket, x, y, z,
                                   run, c);
                    uint prefix = 1u;
                    for (uint bitpos = 0; bitpos < 8u; bitpos++) {
                        uint bit = (v >> (7u - bitpos)) & 1u;
                        int st[NIN];
                        int p_mix;
                        predict(p, tbl, ipr, wgt, stretch_t, squash_t, chunk, c,
                                bitpos, prefix, st, p_mix);
                        re_encode(enc, bit, 4096 - p_mix);
                        update(p, tbl, ipr, wgt, chunk, c, bitpos, prefix, bit,
                               st, p_mix);
                        prefix = (prefix << 1) | bit;
                    }
                    uint left = x > 0u ? (uint)s[sec_idx(x - 1u, y, z)] : 0u;
                    if (v == left) {
                        run = run < 255u ? run + 1u : 255u;
                    } else {
                        run = 0;
                    }
                }
            }
        }
        for (uint z = 0; z < SEC; z++) {
            for (uint x = 0; x < SEC; x++) {
                prev_top[x + SEC * z] = s[sec_idx(x, SEC - 1u, z)];
            }
        }
        has_prev = true;
    }
    re_finish(enc);
    lens[chunk] = enc.len;
    errors[chunk] = enc.overflow ? 1u : 0u;
}

kernel void vpaq_decode(constant Params &p [[buffer(0)]],
                        const device uchar *streams [[buffer(1)]],
                        const device uint *stream_offsets [[buffer(2)]],
                        const device uint *stream_lens [[buffer(3)]],
                        const device ushort *palettes [[buffer(4)]],
                        const device uchar *below_flags [[buffer(5)]],
                        const device uint *chunk_sections [[buffer(6)]],
                        device uint *tables [[buffer(7)]],
                        device uint *iprob [[buffer(8)]],
                        device int *weights [[buffer(9)]],
                        const device int *stretch_t [[buffer(10)]],
                        const device int *squash_t [[buffer(11)]],
                        device uchar *out [[buffer(12)]],
                        device uint *errors [[buffer(13)]],
                        uint chunk [[thread_position_in_grid]]) {
    uint base_sec = chunk_sections[chunk];
    uint end_sec = chunk_sections[chunk + 1u];
    uint t = tbl_size(p);
    uint table_words = NTBL * t;
    device uint *tbl = tables + (ulong)chunk * table_words;
    device uint *ipr = iprob + (ulong)chunk * IPROB_N;
    device int *wgt = weights + (ulong)chunk * WN;

    RDec dec;
    rd_init(dec, streams + stream_offsets[chunk], stream_lens[chunk]);
    uchar prev_top[LAYER];
    bool has_prev = false;

    for (uint si = 0; si < end_sec - base_sec; si++) {
        uint secno = base_sec + si;
        device uchar *s = out + (ulong)secno * 4096ul;
        bool use_below = below_flags[secno] != 0u && has_prev;
        uint palette_len = (uint)palettes[secno];
        uint palette_bucket = min(palette_len, 255u);

        for (uint z = 0; z < SEC; z++) {
            for (uint y = 0; y < SEC; y++) {
                uint run = 0;
                for (uint x = 0; x < SEC; x++) {
                    ulong c[NIN];
                    build_contexts(s, prev_top, use_below, palette_bucket, x, y, z,
                                   run, c);
                    uint prefix = 1u;
                    uint sym = 0;
                    for (uint bitpos = 0; bitpos < 8u; bitpos++) {
                        int st[NIN];
                        int p_mix;
                        predict(p, tbl, ipr, wgt, stretch_t, squash_t, chunk, c,
                                bitpos, prefix, st, p_mix);
                        uint bit = rd_decode(dec, 4096 - p_mix);
                        update(p, tbl, ipr, wgt, chunk, c, bitpos, prefix, bit,
                               st, p_mix);
                        sym = (sym << 1) | bit;
                        prefix = (prefix << 1) | bit;
                    }
                    uint left = x > 0u ? (uint)s[sec_idx(x - 1u, y, z)] : 0u;
                    if (sym >= palette_len) {
                        s[sec_idx(x, y, z)] = 0;
                        run = 0;
                    } else {
                        s[sec_idx(x, y, z)] = (uchar)sym;
                        if (sym == left) {
                            run = run < 255u ? run + 1u : 255u;
                        } else {
                            run = 0;
                        }
                    }
                }
            }
        }
        for (uint z = 0; z < SEC; z++) {
            for (uint x = 0; x < SEC; x++) {
                prev_top[x + SEC * z] = s[sec_idx(x, SEC - 1u, z)];
            }
        }
        has_prev = true;
    }
    errors[chunk] = 0;
}
