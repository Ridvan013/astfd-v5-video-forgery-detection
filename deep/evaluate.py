"""Native-resolution evaluation of held-out probability maps.

Identical protocol to detection.run_detection: the score map is bilinearly
resized to the native frame size, thresholded, and compared pixel-by-pixel with
the ground truth; authentic (original) streams count as all-negative.

Usage:  python -m deep.evaluate --name cv_both
        python -m deep.evaluate --name v5 --from-cache      (ASTFD V5 reference)
"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from detection.evaluate import counts, metrics
from detection.proposed import binary
from detection.utils import ROOT
from . import boost
from .data import CACHE, SPLITS, stream_meta, load_frame


def stream_counts(pred_dir, video, source, threshold, from_cache, refine, smooth):
    meta = stream_meta(video, source)
    w, h = meta['native_size']
    total = np.zeros(4, np.int64)
    rows = []
    state = None
    for f in meta['frames']:
        idx = f['frame']
        if from_cache:
            with np.load(CACHE / video / source / f'{idx:05d}.npz') as z:
                score = z['feats'][..., 5]
        else:
            score = cv2.imread(str(pred_dir / video / source / f'{idx:05d}.png'), cv2.IMREAD_GRAYSCALE)
            if score is None:
                raise FileNotFoundError(f'{pred_dir}/{video}/{source}/{idx:05d}.png')
        score = score.astype(np.float32) / 255
        if smooth:  # causal temporal smoothing of the probability map
            state = score if state is None else smooth * state + (1 - smooth) * score
            score = state
        if score.shape != (h, w):
            score = cv2.resize(score, (w, h), interpolation=cv2.INTER_LINEAR)
        pred = binary(score, threshold, refine)
        truth_path = CACHE / video / source / f'{idx:05d}_truth.png'
        truth = cv2.imread(str(truth_path), cv2.IMREAD_GRAYSCALE) > 127 if truth_path.is_file() else np.zeros((h, w), bool)
        c = counts(pred, truth)
        total += c
        rows.append(dict(video=video, source=source, frame=idx, **metrics(c)))
    return video, source, total, rows


def summarise(per_stream, ids):
    """micro: pooled counts; macro: pool each original+manipulated pair, then average."""
    pooled = np.zeros(4, np.int64)
    pair_metrics = []
    for video in ids:
        c = per_stream[(video, 'original')] + per_stream[(video, 'manipulated')]
        pooled += c
        pair_metrics.append(metrics(c))
    micro = metrics(pooled)
    macro = {k: float(np.mean([(m[k] or 0) for m in pair_metrics])) for k in ('precision', 'recall', 'f1', 'iou', 'fpr')}
    original = metrics(sum(per_stream[(v, 'original')] for v in ids))
    return micro, macro, original['fpr']


def main():
    boost()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--from-cache', action='store_true', help='Evaluate the cached ASTFD V5 score instead of a run')
    p.add_argument('--refine', action='store_true', help='5x5 closing + remove components < 24 px')
    p.add_argument('--smooth', type=float, default=0., help='EMA factor for temporal smoothing (0 = off)')
    p.add_argument('--videos', nargs='+')
    args = p.parse_args()
    run = ROOT / 'runs' / args.name
    run.mkdir(parents=True, exist_ok=True)
    pred_dirs = {}
    if args.from_cache:
        ids = args.videos or sum(SPLITS.values(), [])
        pred_dirs = {v: None for v in ids}
    else:
        for sub in sorted(run.iterdir()):
            if (sub / 'pred').is_dir():
                for v in sorted(x.name for x in (sub / 'pred').iterdir()):
                    pred_dirs[v] = sub / 'pred'
        ids = args.videos or list(pred_dirs)
    jobs = [(pred_dirs[v], v, s, args.threshold, args.from_cache, args.refine, args.smooth)
            for v in ids for s in ('original', 'manipulated')]
    per_stream, frame_rows, video_rows = {}, [], []
    with ThreadPoolExecutor(8) as pool:
        for video, source, total, rows in pool.map(lambda j: stream_counts(*j), jobs):
            per_stream[(video, source)] = total
            frame_rows.extend(rows)
    for video in ids:
        pair = per_stream[(video, 'original')] + per_stream[(video, 'manipulated')]
        video_rows.append(dict(video=video, **metrics(pair)))
    suffix = '' if not args.smooth else f'_smooth{args.smooth}'
    with (run / f'per_video_metrics{suffix}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(video_rows[0])); writer.writeheader(); writer.writerows(video_rows)
    with (run / f'frame_metrics{suffix}.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(frame_rows[0])); writer.writeheader(); writer.writerows(frame_rows)
    summary = {}
    groups = {'test15': [v for v in SPLITS['test'] if v in ids], 'all': ids}
    for label, group in groups.items():
        if not group:
            continue
        micro, macro, original_fpr = summarise(per_stream, group)
        summary[label] = dict(videos=len(group), micro=micro, macro=macro, original_only_fpr=original_fpr)
        print(f"[{label}] n={len(group)}  micro P {100*(micro['precision'] or 0):.2f} R {100*(micro['recall'] or 0):.2f} "
              f"F1 {100*(micro['f1'] or 0):.2f} IoU {100*(micro['iou'] or 0):.2f} FPR {100*(micro['fpr'] or 0):.3f} | "
              f"macro F1 {100*macro['f1']:.2f} IoU {100*macro['iou']:.2f}")
    for row in video_rows:
        print(f"  {row['video']:>16}  F1 {100*(row['f1'] or 0):6.2f}  P {100*(row['precision'] or 0):6.2f}  R {100*(row['recall'] or 0):6.2f}")
    (run / f'summary{suffix}.json').write_text(json.dumps(dict(threshold=args.threshold, refine=args.refine, smooth=args.smooth, **summary), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
