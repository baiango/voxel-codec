#!/usr/bin/env python3
"""Train one CNN per selected Anvil region, using that region's own chunks.

Run this on the GPU box. The region files live in --region-dir under their
basenames; --selection is the region_selection.json written by
select_region_models.py. Models are written as m###.bin in rank order, and the
final CNNP pack is built from them.

The script is resumable: an existing artifact is skipped, and --delete-region
removes a region file once its model is on disk. That lets a slow link ship the
world in batches.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_chunk import chunk_tokens, read_chunk_nbt
from mc_region import load_vocab, vocab_ids
from train_cnn import Net, run_epoch, write_artifact

SEC = 16
SECV = 4096


def present_slots(b):
    return [s for s in range(1024) if b[4 * s:4 * s + 4] != b'\0\0\0\0']


def build_pack(out_dir, n, path):
    arts = []
    for i in range(n):
        p = os.path.join(out_dir, f'm{i:03d}.bin')
        if not os.path.exists(p):
            sys.exit(f'missing {p}; train rank {i} first')
        b = open(p, 'rb').read()
        if b[:4] != b'CNNC':
            sys.exit(f'{p}: not a CNNC artifact')
        arts.append(b)
    rec = len(arts[0])
    if any(len(b) != rec for b in arts):
        sys.exit('artifact sizes differ')
    with open(path, 'wb') as f:
        f.write(b'CNNP' + len(arts).to_bytes(4, 'little') + b''.join(arts))
    print(f'wrote {path}: {len(arts)} models, {os.path.getsize(path)} bytes', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selection', required=True)
    ap.add_argument('--region-dir', required=True)
    ap.add_argument('--vocab', default='assets/cnn_vocab.txt')
    ap.add_argument('--out-dir', default='region_models')
    ap.add_argument('--pack', default=None)
    ap.add_argument('--pack-only', action='store_true')
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--end', type=int, default=0, help='0 = all selected')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--chunks', type=int, default=0,
                    help='chunks per region (0 = every present chunk)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--delete-region', action='store_true')
    a = ap.parse_args()

    meta = json.load(open(a.selection))
    sel = meta['selected']
    end = a.end or len(sel)
    os.makedirs(a.out_dir, exist_ok=True)
    if a.pack_only:
        build_pack(a.out_dir, len(sel), a.pack)
        return

    vocab = load_vocab(a.vocab)
    ids = vocab_ids(vocab)
    air = ids.get('minecraft:air', 1)

    if torch.cuda.is_available():
        dev = torch.device('cuda')
        torch.backends.cudnn.benchmark = True
    elif torch.backends.mps.is_available():
        dev = torch.device('mps')
    else:
        dev = torch.device('cpu')
    print(f'device {dev}, ranks {a.start}..{end - 1}, {a.epochs} epochs', flush=True)

    lossf = nn.CrossEntropyLoss()
    for s in sel[a.start:end]:
        rank = s['rank']
        out = os.path.join(a.out_dir, f'm{rank:03d}.bin')
        src = os.path.join(a.region_dir, s['name'])
        if os.path.exists(out):
            print(f'rank {rank:3d} {s["name"]} already done', flush=True)
            if a.delete_region and os.path.exists(src):
                os.remove(src)
            continue
        t0 = time.time()
        b = open(src, 'rb').read()
        slots = present_slots(b)
        if a.chunks and len(slots) > a.chunks:
            slots = [slots[int(k * (len(slots) - 1) / (a.chunks - 1))]
                     for k in range(a.chunks)]
        tok = np.empty((len(slots), 24 * SECV), np.uint8)
        for i, slot in enumerate(slots):
            tok[i], _, _ = chunk_tokens(read_chunk_nbt(b, slot), ids, air)
        x = torch.from_numpy(
            tok.reshape(-1, SEC, SEC, SEC).astype(np.int64)
        ).to(dev)
        torch.manual_seed(a.seed + rank)
        net = Net().to(dev)
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        for _ in range(a.epochs):
            run_epoch(net, opt, lossf, x, x, True, batch=a.batch)
        write_artifact(out, net)
        del x, net, opt
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
        if a.delete_region:
            os.remove(src)
        dt = time.time() - t0
        print(f'rank {rank:3d} {s["name"]:14s} {len(slots):4d} chunks '
              f'{dt:6.1f}s', flush=True)

    if a.pack and end == len(sel):
        build_pack(a.out_dir, len(sel), a.pack)
    print(f'DONE {a.start} {end}', flush=True)


if __name__ == '__main__':
    main()
