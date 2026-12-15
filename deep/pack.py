"""Pack each cached stream into one uncompressed array for fast training I/O.

pack.npy has shape (frames, H, W, 10) uint8: BGR (3), forensic maps (6), mask (1).
It is opened memory-mapped, so a random crop costs one small disk read instead
of decompressing a whole frame.

Usage:  python -m deep.pack            (real cache)
        python -m deep.pack --root cache_syn
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from detection.utils import ROOT
from . import boost


def pack(stream):
    target = stream / 'pack.npy'
    if target.is_file():
        return f'{stream}: packed'
    meta = json.loads((stream / 'meta.json').read_text(encoding='utf-8'))
    w, h = meta['size']
    tmp = stream / 'pack.tmp.npy'
    out = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint8, shape=(len(meta['frames']), h, w, 10))
    for i, f in enumerate(meta['frames']):
        with np.load(stream / f"{f['frame']:05d}.npz") as z:
            out[i, ..., :3] = z['rgb']; out[i, ..., 3:9] = z['feats']; out[i, ..., 9] = z['mask']
    out.flush(); del out
    tmp.rename(target)
    return f'{stream}: {len(meta["frames"])} frames'


def main():
    boost()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT / 'cache')
    args = p.parse_args()
    root = args.root if args.root.is_absolute() else ROOT / args.root
    streams = sorted(m.parent for m in root.glob('*/*/meta.json'))
    with ThreadPoolExecutor(6) as pool:
        for message in pool.map(pack, streams):
            print(message, flush=True)


if __name__ == '__main__':
    main()
