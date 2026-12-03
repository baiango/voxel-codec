"""Fast chunk tokenisation for large worlds.

`region_chunks` in mc_region.py materialises a Python string per voxel, which
is fine for a few hundred chunks but far too slow for a whole world. This
module decodes the same sections with numpy and returns one uint8 vector of
24 * 4096 token ids, so the codec's training pipeline can stream chunks from
hundreds of region files.
"""
import struct
import zlib

import numpy as np

from mc_region import fdict, parse, pname

SECV = 4096
NSEC = 24
AIR = 'minecraft:air'


def read_chunk_nbt(region_bytes, slot):
    loc = struct.unpack('>I', region_bytes[4 * slot:4 * slot + 4])[0]
    if not loc:
        return None
    off = (loc >> 8) * 4096
    ln = struct.unpack('>I', region_bytes[off:off + 4])[0]
    if not ln:
        return None
    comp = region_bytes[off + 4]
    payload = region_bytes[off + 5:off + 4 + ln]
    if comp == 1:
        return zlib.decompress(payload, 16 + zlib.MAX_WBITS)
    if comp == 2:
        return zlib.decompress(payload)
    return payload


def chunk_tokens(nbt, ids, air=1):
    """Return (tokens, hist, profile) for one chunk.

    tokens  uint8[24 * 4096] in section-major order
    hist    float32[V] normalised block histogram
    profile float32[24] non-air fraction per section
    """
    root, _ = parse(nbt, 0)
    secs = fdict(root[2]).get('sections', [])
    out = np.full((NSEC, SECV), air, np.uint8)
    profile = np.zeros(NSEC, np.float32)
    counts = np.zeros(256, np.int64)
    for si, s in enumerate(secs[:NSEC]):
        sd = fdict(s)
        bs = sd.get('block_states')
        if not bs:
            continue
        bd = fdict(bs)
        pal = bd.get('palette', [])
        if not pal:
            continue
        pn = [pname(e) for e in pal]
        pal_ids = np.fromiter((ids.get(n, air) for n in pn), np.uint8, len(pn))
        data = bd.get('data')
        if len(pn) <= 1 or not data:
            sec = np.full(SECV, pal_ids[0] if len(pal_ids) else air, np.uint8)
        else:
            bits = max(4, (len(pn) - 1).bit_length())
            per = 64 // bits
            mask = np.uint64((1 << bits) - 1)
            u = np.asarray(data, dtype=np.int64).view(np.uint64)
            v = np.arange(SECV, dtype=np.int64)
            x = (u[v // per] >> ((v % per) * bits).astype(np.uint64)) & mask
            sec = pal_ids[np.minimum(x, len(pn) - 1)]
        out[si] = sec
        profile[si] = np.count_nonzero(sec != air) / SECV
        counts += np.bincount(sec, minlength=256)[:256]
    hist = counts.astype(np.float32)
    hist /= max(hist.sum(), 1.0)
    return out.reshape(-1), hist, profile
