import struct, zlib, os

SECV = 4096

# ---------------------------------------------------------------- NBT parser
def parse(b, p):
    t = b[p]; p += 1
    if t == 0: return None, p
    ln = struct.unpack('>H', b[p:p+2])[0]; p += 2
    name = b[p:p+ln].decode('utf8', 'replace'); p += ln
    v, p = payload(b, p, t)
    return (name, t, v), p

def payload(b, p, t):
    if t == 1: return b[p], p+1
    if t == 2: return struct.unpack('>h', b[p:p+2])[0], p+2
    if t == 3: return struct.unpack('>i', b[p:p+4])[0], p+4
    if t == 4: return struct.unpack('>q', b[p:p+8])[0], p+8
    if t == 5: return struct.unpack('>f', b[p:p+4])[0], p+4
    if t == 6: return struct.unpack('>d', b[p:p+8])[0], p+8
    if t == 7:
        n = struct.unpack('>i', b[p:p+4])[0]; p += 4
        return b[p:p+n], p+n
    if t == 8:
        n = struct.unpack('>H', b[p:p+2])[0]; p += 2
        return b[p:p+n], p+n
    if t == 9:
        et = b[p]; n = struct.unpack('>i', b[p+1:p+5])[0]; p += 5
        out = []
        for _ in range(max(n, 0)):
            v, p = payload(b, p, et); out.append(v)
        return out, p
    if t == 10:
        out = []
        while True:
            if b[p] == 0: p += 1; break
            v, p = parse(b, p); out.append(v)
        return out, p
    if t == 11:
        n = struct.unpack('>i', b[p:p+4])[0]; p += 4
        return list(struct.unpack('>%di' % n, b[p:p+4*n])), p+4*n
    if t == 12:
        n = struct.unpack('>i', b[p:p+4])[0]; p += 4
        return list(struct.unpack('>%dq' % n, b[p:p+8*n])), p+8*n
    raise ValueError(t)

def fdict(fs): return {k: v for k, _, v in fs}
def pname(e):
    if isinstance(e, int): return f'id:{e}'
    if isinstance(e, bytes): return e.decode('utf8', 'replace')
    d = fdict(e)
    if '' in d:  # Sunrise legacy form: the empty key holds the block name
        v = d['']
        return v.decode('utf8', 'replace') if isinstance(v, bytes) else str(v)
    n = d.get('Name', b'')
    return n.decode('utf8', 'replace') if isinstance(n, bytes) else str(n)

def region_chunks(path, names):
    b = open(path, 'rb').read()
    out = []
    for i in range(1024):
        loc = struct.unpack('>I', b[4*i:4*i+4])[0]
        if not loc: continue
        off = (loc >> 8) * 4096
        ln = struct.unpack('>I', b[off:off+4])[0]
        if not ln: continue
        comp = b[off+4]; pl = b[off+5:off+4+ln]
        nbt = zlib.decompress(pl, 16+zlib.MAX_WBITS) if comp == 1 else zlib.decompress(pl) if comp == 2 else pl
        root, _ = parse(nbt, 0)
        seq = []
        for s in fdict(root[2]).get('sections', []):
            sd = fdict(s); bs = sd.get('block_states')
            if not bs:
                seq.extend(['minecraft:air'] * SECV); continue
            bd = fdict(bs); pal = bd.get('palette', []); pn = [pname(e) for e in pal]
            names.update(pn); data = bd.get('data')
            if len(pn) <= 1 or not data:
                seq.extend([pn[0] if pn else 'minecraft:air'] * SECV)
            else:
                bits = max(4, (len(pn)-1).bit_length()); per = 64 // bits; mask = (1 << bits) - 1
                u = [x & ((1 << 64)-1) for x in data]
                for v in range(SECV):
                    x = (u[v // per] >> ((v % per) * bits)) & mask
                    seq.append(pn[x] if x < len(pn) else 'minecraft:air')
        if len(seq) != 24 * SECV:
            seq = (seq + ['minecraft:air'] * (24 * SECV))[:24 * SECV]
        out.append(seq)
    return out

def load_vocab(path):
    raw = open(path, 'r').read().split('\n')
    if raw and raw[-1] == '': raw.pop()
    return raw

def vocab_ids(vocab):
    ids = {n: i for i, n in enumerate(vocab)}
    # Token 0 is the named sentinel in the file; the legacy empty-name form
    # maps to the same token.
    ids[''] = 0
    return ids
