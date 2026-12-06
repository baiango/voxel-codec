#!/usr/bin/env python3
"""Train the shipped 1x32 causal CNN and write assets/cnn_1x32.bin.

Defaults: 512 terrain-dense chunks (chunks with at least 5% non-air voxels),
5 epochs, 64 held-out chunks, random sample seeded at 0.

The artifact format is exactly what src/cnn.rs parses: int8 weights, int32
conv bias, int64 output bias, and the fixed-point softmax constants.

Usage:
  python3 scripts/train_cnn.py --region "worlds/New World (2)/.../region"
  python3 scripts/train_cnn.py --region .../r.0.0.mca --chunks 512 --epochs 5
  python3 scripts/train_cnn.py --region .../r.0.-1.mca --emb 64 --cout 64

`--emb`/`--cout` vary the model width for a capacity sweep; see
`scripts/cnn_size_sweep.sh` and `results/CNN_SIZE_TRADEOFF.md`. `--val-out`
writes the held-out chunk slots for the Rust benchmark (`cnn_size_val_stream`).
"""
import argparse, glob, math, os, struct, sys, zlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SEC = 16
SECV = 4096
E = 32
V = 71
T = 13
COUT = 32
NPAD = 80
DEFAULT_CHUNKS = 512

TAPS = [(dd, dh, dw) for dd in (-1, 0, 1) for dh in (-1, 0, 1) for dw in (-1, 0, 1)
        if dd < 0 or (dd == 0 and dh < 0) or (dd == 0 and dh == 0 and dw < 0)]
assert len(TAPS) == T

from mc_region import region_chunks, load_vocab, vocab_ids

# --------------------------------------------------------------------- model
class CC(nn.Module):
    def __init__(self, e=E, cout=COUT):
        super().__init__()
        self.conv = nn.Conv3d(e, cout, 3, padding=1)
        m = torch.zeros(1, 1, 3, 3, 3)
        for dd in (-1, 0, 1):
            for dh in (-1, 0, 1):
                for dw in (-1, 0, 1):
                    if dd < 0 or (dd == 0 and dh < 0) or (dd == 0 and dh == 0 and dw < 0):
                        m[0, 0, dd+1, dh+1, dw+1] = 1
        self.register_buffer('mask', m)
    def forward(self, x):
        return F.conv3d(x, self.conv.weight * self.mask, self.conv.bias, padding=1)

class Net(nn.Module):
    def __init__(self, e=E, cout=COUT):
        super().__init__()
        self.emb = nn.Embedding(V, e)
        self.c1 = CC(e, cout)
        self.out = nn.Conv3d(cout, V, 1)
    def forward(self, x):
        x = self.emb(x).permute(0, 4, 1, 2, 3)
        x = F.relu(self.c1(x))
        return self.out(x)

def run_epoch(net, opt, lossf, x, y, train, batch=8):
    net.train(train); tot = 0.0; cnt = 0
    for i in range(0, len(x), batch):
        xb = x[i:i+batch]; yb = y[i:i+batch]
        if train: opt.zero_grad()
        out = net(xb).permute(0, 2, 3, 4, 1).reshape(-1, V)
        loss = lossf(out, yb.reshape(-1))
        if train: loss.backward(); opt.step()
        # Keep the sum on the device; a per-batch .item() would sync every step.
        tot += loss.detach() * yb.numel(); cnt += yb.numel()
    return float(tot) / cnt / math.log(2)

def q8(x):
    m = float(np.max(np.abs(x)))
    s = m / 127.0 if m > 0 else 1.0
    return np.clip(np.round(x / s), -127, 127).astype(np.int8), s

def write_artifact(path, net):
    emb = net.emb.weight.detach().cpu().numpy().astype(np.float32)
    e = emb.shape[1]
    cw = (net.c1.conv.weight * net.c1.mask).detach().cpu().numpy()
    cout = cw.shape[0]
    cb = net.c1.conv.bias.detach().cpu().numpy().astype(np.float32)
    ow = net.out.weight.detach().cpu().numpy().reshape(V, e).astype(np.float32)
    ob = net.out.bias.detach().cpu().numpy().astype(np.float32)

    w13 = np.zeros((T, e, cout), np.float32)
    for t, (dd, dh, dw) in enumerate(TAPS):
        w13[t] = cw[:, :, dd+1, dh+1, dw+1].T

    eq, se = q8(emb)
    wq, sw = q8(w13)
    owp = np.zeros((e, NPAD), np.float32); owp[:, :V] = ow.T
    oqp, so = q8(owp)
    cbq = np.round(cb / (se * sw)).astype(np.int32)
    obq = np.round(ob / (se * sw * so)).astype(np.int64)
    sm = se * sw * so * (1 << 24)
    sm_shift = 0
    # Small models have quantisation scales that multiply to well below 2^-24;
    # scaling `sm` up by 2^shift keeps the softmax scale in integer range.
    while sm < (1 << 30) and sm_shift < 48:
        sm *= 2.0
        sm_shift += 1
    sm = int(round(sm))
    if sm < 1: sm = 1
    inv = int(round(65536.0 / math.log(2.0)))
    exp2 = np.array([int(round((2.0 ** (-i / 256.0)) * 65536.0)) for i in range(257)], np.uint32)
    obp = np.zeros(NPAD, np.int64); obp[:V] = obq

    with open(path, 'wb') as f:
        f.write(b'CNNC')
        f.write(struct.pack('<B', 1))
        f.write(struct.pack('<IIIIII', V, e, T, cout, NPAD, sm_shift | (1 << 8)))
        f.write(struct.pack('<qq', sm, inv))
        f.write(exp2.astype('<u4').tobytes())
        f.write(eq.tobytes())
        f.write(wq.tobytes())
        f.write(cbq.astype('<i4').tobytes())
        f.write(oqp.tobytes())
        f.write(obp.astype('<i8').tobytes())
    print(f'wrote {path} ({os.path.getsize(path)} bytes, SM={sm} shift={sm_shift})', flush=True)

def present_slots(path):
    """Chunk slots with data, matching region_chunks' iteration order."""
    b = open(path, 'rb').read()
    out = []
    for i in range(1024):
        loc = struct.unpack('>I', b[4*i:4*i+4])[0]
        if not loc:
            continue
        off = (loc >> 8) * 4096
        if struct.unpack('>I', b[off:off+4])[0]:
            out.append(i)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--region', required=True, help='region file or directory')
    ap.add_argument('--chunks', type=int, default=DEFAULT_CHUNKS,
                    help=f'training chunks (default {DEFAULT_CHUNKS})')
    ap.add_argument('--val', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--emb', type=int, default=E,
                    help=f'embedding width (default {E}, multiple of 16)')
    ap.add_argument('--cout', type=int, default=COUT,
                    help=f'conv output channels (default {COUT}, multiple of 4)')
    ap.add_argument('--min-fill', type=float, default=0.05,
                    help='minimum non-air fraction for a training chunk')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--vocab', default='assets/cnn_vocab.txt')
    ap.add_argument('--out', default='assets/cnn_1x32.bin')
    ap.add_argument('--val-out', default=None,
                    help='write the held-out chunk slots (single region file)')
    args = ap.parse_args()
    if args.emb % 16:
        sys.exit(f'--emb must be a multiple of 16, got {args.emb}')
    if args.cout % 4:
        sys.exit(f'--cout must be a multiple of 4, got {args.cout}')

    files = sorted(glob.glob(os.path.join(args.region, '*.mca'))) if os.path.isdir(args.region) else [args.region]
    names = set(); chunks = []
    for f in files:
        c = region_chunks(f, names)
        chunks.extend(c)
        print(f'{f}: {len(c)} chunks', flush=True)
    print(f'total chunks {len(chunks)}', flush=True)

    vocab = load_vocab(args.vocab) if os.path.exists(args.vocab) else sorted(names)
    if len(vocab) != V:
        sys.exit(f'vocab has {len(vocab)} names, expected {V}; pass --vocab')
    name_id = vocab_ids(vocab)
    air = name_id.get('minecraft:air', 1)

    if args.val_out and len(files) != 1:
        sys.exit('--val-out needs a single region file, not a directory')
    slots = present_slots(files[0]) if len(files) == 1 else []
    if slots and len(slots) != len(chunks):
        sys.exit(f'present slot count {len(slots)} != chunk count {len(chunks)}')

    seqs = []
    seq_slots = []
    for si, s in enumerate(chunks):
        t = np.fromiter((name_id.get(x, air) for x in s), dtype=np.uint8, count=len(s))
        if np.count_nonzero(t != air) / len(t) >= args.min_fill:
            seqs.append(t)
            seq_slots.append(slots[si] if slots else si)
    print(f'terrain-dense chunks {len(seqs)} (min-fill {args.min_fill})', flush=True)
    if len(seqs) < 2:
        sys.exit('not enough terrain-dense chunks')

    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(seqs))
    ntrain = min(args.chunks, len(seqs))
    nval = min(args.val, len(seqs) - ntrain)
    if nval == 0:
        nval = max(1, ntrain // 10); ntrain -= nval
    tr_idx = order[:ntrain]; va_idx = order[ntrain:ntrain+nval]
    X = np.stack(seqs)
    print(f'train {len(tr_idx)} chunks, val {len(va_idx)} chunks', flush=True)
    if args.val_out:
        val_slots = [seq_slots[i] for i in va_idx]
        with open(args.val_out, 'w') as f:
            f.write(','.join(str(s) for s in val_slots))
        print(f'held-out slots {len(val_slots)} -> {args.val_out}', flush=True)

    dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    xtr = torch.from_numpy(X[tr_idx].reshape(-1, SEC, SEC, SEC).astype(np.int64)).to(dev)
    xva = torch.from_numpy(X[va_idx].reshape(-1, SEC, SEC, SEC).astype(np.int64)).to(dev)
    torch.manual_seed(args.seed)
    net = Net(args.emb, args.cout).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    lossf = nn.CrossEntropyLoss()
    for ep in range(args.epochs):
        tr = run_epoch(net, opt, lossf, xtr, xtr, True)
        va = run_epoch(net, opt, lossf, xva, xva, False)
        print(f'epoch {ep} train {tr:.5f} val {va:.5f}', flush=True)
    write_artifact(args.out, net)

if __name__ == '__main__':
    main()
