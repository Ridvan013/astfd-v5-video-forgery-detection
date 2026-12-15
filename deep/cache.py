"""Pre-compute network inputs for every sampled frame.

For each video stream (original / manipulated) we run the same blind feature
extractors that ASTFD V5 uses and store, per sampled frame:

  rgb    (H, W, 3) uint8   frame resized so the long side is <= max_side
  feats  (H, W, 6) uint8   ELA, STC, SSIM, Noise, Quietness, ASTFD-V5 score
  mask   (H, W)    uint8   ground truth resized to the same size (soft, 0..255)
  truth.png                native-resolution ground truth (evaluation only)

The ground truth never reaches the feature extractors; it is stored only as
the training target and for native-resolution evaluation.

Usage:  python -m deep.cache --workers 6
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from detection.features import (gray, align, ela, temporal, local_ssim,
                                noise_inconsistency)
from detection.proposed import ASTFD
from detection.quiet import TemporalQuietness
from detection.run_detection import sample_stream
from . import boost
from detection.utils import ROOT, discover_videos, metadata

FEATURES = ('ela', 'stc', 'ssim', 'noise', 'quiet', 'astfd')


class FeatureExtractor:
    """Same computation as detection.engine.Detector, but returns every map."""

    def __init__(self):
        self.prev = None
        self.astfd = ASTFD('none')
        self.quiet = TemporalQuietness()

    def step(self, frame, dt):
        curr = gray(frame)
        aligned, matrix, valid, confidence = align(self.prev, curr)
        maps = {
            'ela': ela(frame),
            'stc': temporal(curr, aligned, valid, dt),
            'ssim': local_ssim(curr, aligned, valid),
            'noise': noise_inconsistency(curr),
            'quiet': self.quiet.step(frame, dt),
        }
        maps['astfd'] = self.astfd.step(curr, maps, matrix, valid, confidence, dt)
        self.prev = curr
        return maps


def to_u8(x):
    return np.round(np.clip(x, 0, 1) * 255).astype(np.uint8)


def cache_stream(job):
    name, source, path, mask_path, out, stride, max_side = job
    out = Path(out)
    if (out / 'meta.json').is_file():
        return f'{name}/{source}: cached'
    cv2.setNumThreads(2)
    out.mkdir(parents=True, exist_ok=True)
    w, h, fps, n = metadata(path)
    scale = min(1, max_side / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    extractor = FeatureExtractor()
    frames = []
    for idx, frame, truth in sample_stream(path, mask_path, stride, 0):
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        maps = extractor.step(small, stride / fps)
        feats = np.stack([to_u8(maps[k]) for k in FEATURES], axis=2)
        if truth is None:
            mask = np.zeros(size[::-1], np.uint8)
        else:
            t = truth.astype(np.uint8) * 255
            mask = cv2.resize(t, size, interpolation=cv2.INTER_AREA) if scale < 1 else t
            cv2.imwrite(str(out / f'{idx:05d}_truth.png'), t)
        np.savez_compressed(out / f'{idx:05d}.npz', rgb=small, feats=feats, mask=mask)
        frames.append(dict(frame=idx, positive=int((mask > 127).sum())))
    meta = dict(video=name, source=source, native_size=[w, h], size=list(size),
                fps=fps, stride=stride, frames=frames, features=list(FEATURES))
    (out / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
    return f'{name}/{source}: {len(frames)} frames'


def main():
    boost()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--out', type=Path, default=ROOT / 'cache')
    p.add_argument('--stride', type=int, default=5)
    p.add_argument('--max-side', type=int, default=720)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--video', nargs='+', default=['all'])
    args = p.parse_args()
    dataset = discover_videos(args.root)
    names = list(dataset) if args.video == ['all'] else args.video
    jobs = []
    for name in names:
        o, m, k = dataset[name]
        jobs.append((name, 'original', o, None, args.out / name / 'original', args.stride, args.max_side))
        jobs.append((name, 'manipulated', m, k, args.out / name / 'manipulated', args.stride, args.max_side))
    with Pool(args.workers, initializer=boost) as pool:
        for message in pool.imap_unordered(cache_stream, jobs):
            print(message, flush=True)


if __name__ == '__main__':
    main()
