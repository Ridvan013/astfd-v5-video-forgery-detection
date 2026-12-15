"""Video-level detection: is a clip forged or authentic?

Score of a clip = 90th percentile, over its sampled frames, of the fraction of
pixels the detector marks as forged (robust to forgeries active in only part of
the clip). We report the threshold-free ROC-AUC over the 25 forged + 25
authentic clips, and the accuracy when the decision threshold for each clip is
chosen on the other 24 scenes only (leave-one-scene-out), so no clip tunes its
own threshold.

Usage:  python -m deep.video_level --name cv_ens
        python -m deep.video_level --name v5_ref --from-cache
"""
import argparse
import json

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from detection.proposed import binary
from detection.utils import ROOT
from . import boost
from .data import CACHE, SPLITS, stream_meta


def clip_score(video, source, pred_dir, threshold, from_cache):
    fractions = []
    for f in stream_meta(video, source)['frames']:
        if from_cache:
            with np.load(CACHE / video / source / f"{f['frame']:05d}.npz") as z:
                score = z['feats'][..., 5]
        else:
            score = cv2.imread(str(pred_dir / video / source / f"{f['frame']:05d}.png"), cv2.IMREAD_GRAYSCALE)
        mask = binary(score.astype(np.float32) / 255, threshold, from_cache)
        fractions.append(float((mask > 0).mean()))
    return float(np.percentile(fractions, 90))


def main():
    boost()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--threshold', type=float, default=0.5)
    p.add_argument('--from-cache', action='store_true')
    args = p.parse_args()
    run = ROOT / 'runs' / args.name
    run.mkdir(parents=True, exist_ok=True)
    pred = {}
    if not args.from_cache:
        for sub in sorted(run.iterdir()):
            if (sub / 'pred').is_dir():
                for v in (x.name for x in (sub / 'pred').iterdir()):
                    pred[v] = sub / 'pred'
    videos = sum(SPLITS.values(), [])
    forged = np.array([clip_score(v, 'manipulated', pred.get(v), args.threshold, args.from_cache) for v in videos])
    authentic = np.array([clip_score(v, 'original', pred.get(v), args.threshold, args.from_cache) for v in videos])
    scores = np.concatenate([forged, authentic]); labels = np.array([1] * len(videos) + [0] * len(videos))
    auc = roc_auc_score(labels, scores)
    correct = 0
    for i in range(len(videos)):  # leave-one-scene-out threshold
        keep = np.ones(len(videos), bool); keep[i] = False
        s = np.concatenate([forged[keep], authentic[keep]]); y = np.array([1] * keep.sum() + [0] * keep.sum())
        candidates = np.unique(s)
        best = max(candidates, key=lambda t: ((s >= t) == y).mean())
        correct += int(forged[i] >= best) + int(authentic[i] < best)
    accuracy = correct / (2 * len(videos))
    result = dict(auc=auc, accuracy_loso=accuracy, clips=2 * len(videos),
                  scores={v: dict(forged=float(a), authentic=float(b)) for v, a, b in zip(videos, forged, authentic)})
    (run / 'video_level.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'{args.name}: video-level AUC {100 * auc:.1f}%  accuracy (leave-one-scene-out threshold) {100 * accuracy:.1f}%  on {2 * len(videos)} clips')


if __name__ == '__main__':
    main()
