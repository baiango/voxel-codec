#!/usr/bin/env python3
"""Select the most diverse *regions* of a world, one model per region.

Each Anvil region file is one training unit: it samples a few chunks per region,
averages their appearance features into one region vector, and uses
farthest-point sampling to keep the 256 most spread-out regions out of the
world.

Writes `region_selection.json` and, with `--stage DIR`, hardlinks (or copies)
the chosen `.mca` files into DIR so they can be shipped to the trainer.
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fast_chunk import chunk_tokens, read_chunk_nbt
from mc_region import load_vocab, vocab_ids

SECV = 4096
NSEC = 24


def farthest_point(X, k):
    n = len(X)
    k = min(k, n)
    d0 = np.sum((X - X.mean(0)) ** 2, 1)
    first = int(np.argmax(d0))
    sel = [first]
    picks = [float(np.sqrt(d0[first]))]
    d = np.sum((X - X[first]) ** 2, 1)
    while len(sel) < k:
        j = int(np.argmax(d))
        if d[j] <= 0:
            break
        picks.append(float(np.sqrt(d[j])))
        sel.append(j)
        d = np.minimum(d, np.sum((X - X[j]) ** 2, 1))
    return np.array(sel, int), np.array(picks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--region', required=True, help='region directory or one .mca')
    ap.add_argument('--vocab', default='assets/cnn_vocab.txt')
    ap.add_argument('--per-region', type=int, default=64,
                    help='chunks sampled from each region for its feature')
    ap.add_argument('--select', type=int, default=256)
    ap.add_argument('--min-chunks', type=int, default=0,
                    help='ignore regions with fewer present chunks than this')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stage', default=None,
                    help='hardlink/copy the selected .mca files here')
    ap.add_argument('--out', default='region_selection.json')
    a = ap.parse_args()

    files = (sorted(glob.glob(os.path.join(a.region, '*.mca')))
             if os.path.isdir(a.region) else [a.region])
    if not files:
        sys.exit(f'no region files under {a.region}')
    if a.min_chunks:
        keep = []
        for f in files:
            head = open(f, 'rb').read(4096)
            n = sum(1 for s in range(1024) if head[4 * s:4 * s + 4] != b'\0\0\0\0')
            if n >= a.min_chunks:
                keep.append(f)
        print(f'{len(keep)}/{len(files)} regions have >= {a.min_chunks} chunks', flush=True)
        files = keep
        if len(files) < a.select:
            sys.exit(f'only {len(files)} regions pass --min-chunks, cannot select {a.select}')

    vocab = load_vocab(a.vocab)
    ids = vocab_ids(vocab)
    air = ids.get('minecraft:air', 1)
    V = len(vocab)
    rng = np.random.default_rng(a.seed)

    feats = np.zeros((len(files), V + NSEC), np.float32)
    counts = np.zeros(len(files), np.int32)
    for fi, path in enumerate(files):
        b = open(path, 'rb').read()
        slots = [s for s in range(1024)
                 if int.from_bytes(b[4 * s:4 * s + 4], 'big')]
        counts[fi] = len(slots)
        pick = slots if len(slots) <= a.per_region else [
            slots[int(k * (len(slots) - 1) / (a.per_region - 1))]
            for k in range(a.per_region)]
        acc = np.zeros(V + NSEC, np.float32)
        for s in pick:
            nbt = read_chunk_nbt(b, s)
            if nbt is None:
                continue
            _, hist, prof = chunk_tokens(nbt, ids, air)
            acc[:V] += hist[:V]
            acc[V:] += prof
        feats[fi] = acc / max(len(pick), 1)
        if fi % 64 == 0:
            print(f'  {fi}/{len(files)} regions', flush=True)

    sel, spread = farthest_point(feats, min(a.select, len(files)))
    selected = []
    for rank, fi in enumerate(sel):
        selected.append({
            'rank': int(rank),
            'name': os.path.basename(files[fi]),
            'path': os.path.abspath(files[fi]),
            'chunks': int(counts[fi]),
            'spread': float(spread[rank]),
        })
    out = {'regions': len(files), 'per_region': a.per_region,
           'select': len(selected), 'selected': selected}
    json.dump(out, open(a.out, 'w'))
    print(f'{len(files)} regions, selected {len(selected)} -> {a.out}')
    print(f'chunks in selected regions: min {min(s["chunks"] for s in selected)} '
          f'median {int(np.median([s["chunks"] for s in selected]))} '
          f'max {max(s["chunks"] for s in selected)}')
    print(f'spread {spread.min():.3f} .. {spread.max():.3f}')

    if a.stage:
        os.makedirs(a.stage, exist_ok=True)
        for s in selected:
            dst = os.path.join(a.stage, s['name'])
            if os.path.exists(dst):
                continue
            try:
                os.link(s['path'], dst)
            except OSError:
                shutil.copyfile(s['path'], dst)
        print(f'staged {len(selected)} regions in {a.stage}')


if __name__ == '__main__':
    main()
