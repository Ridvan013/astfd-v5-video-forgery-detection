"""Render result videos: input, ground truth, ASTFD V5 and ASTFD-Net side by side.

Each output is an H.264 MP4 that plays in real time (sampled frames are written
at fps/stride). Panels:
  1 Original (reference)   2 Manipulated input        3 Ground truth (green)
  4 ASTFD V5 detection     5 ASTFD-Net detection      6 ASTFD-Net probability map

Usage:  python -m deep.make_video --name cv_both --video 24 20
        python -m deep.make_video --name cv_both            (all predicted videos)
"""
import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from detection.evaluate import counts, metrics
from detection.proposed import binary
from detection.utils import ROOT
from . import boost
from .data import CACHE, stream_meta

FONT = cv2.FONT_HERSHEY_SIMPLEX


def tint(image, mask, colour, alpha=0.55):
    out = image.copy()
    out[mask] = (alpha * np.array(colour) + (1 - alpha) * out[mask]).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, colour, 2)
    return out


def label(image, text, sub=''):
    out = cv2.copyMakeBorder(image, 44, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
    cv2.putText(out, text, (10, 29), FONT, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        (tw, _), _ = cv2.getTextSize(sub, FONT, 0.6, 2)
        cv2.putText(out, sub, (out.shape[1] - tw - 10, 29), FONT, 0.6, (120, 220, 255), 2, cv2.LINE_AA)
    return out


def f1_text(pred, truth):
    if not truth.any():
        return 'no forgery in frame' if not pred.any() else 'false alarm'
    f1 = metrics(counts(pred, truth))['f1'] or 0
    return f'frame F1 {100 * f1:.0f}%'


def render(video, source, pred_dir, out_path, threshold_net=0.5, threshold_v5=0.5):
    meta = stream_meta(video, source)
    w, h = meta['size']
    portrait = h > w
    fps = meta['fps'] / meta['stride']
    tmp = out_path.with_suffix('.tmp.mp4')
    writer = None
    for f in meta['frames']:
        idx = f['frame']
        with np.load(CACHE / video / source / f'{idx:05d}.npz') as z:
            rgb, v5, truth = z['rgb'], z['feats'][..., 5], z['mask'] > 127
        prob = cv2.imread(str(pred_dir / video / source / f'{idx:05d}.png'), cv2.IMREAD_GRAYSCALE)
        net_mask = binary(prob.astype(np.float32) / 255, threshold_net) > 0
        v5_mask = binary(v5.astype(np.float32) / 255, threshold_v5, True) > 0
        heat = cv2.addWeighted(rgb, 0.35, cv2.applyColorMap(prob, cv2.COLORMAP_JET), 0.65, 0)
        # The authentic frame is shown for the viewer only; the detector never receives it.
        original_path = CACHE / video / 'original' / f'{idx:05d}.npz'
        if source == 'manipulated' and original_path.is_file():
            with np.load(original_path) as z:
                original = z['rgb']
        else:
            original = rgb
        panels = [
            label(original, 'Original (reference, not given to detector)'),
            label(rgb, 'Detector input: manipulated' if source == 'manipulated' else 'Detector input: authentic',
                  f't = {idx / meta["fps"]:.1f} s'),
            label(tint(rgb, truth, (0, 220, 0)), 'Ground truth (what was changed)'),
            label(tint(rgb, v5_mask, (0, 165, 255)), 'ASTFD V5 (classical)', f1_text(v5_mask, truth)),
            label(tint(rgb, net_mask, (0, 0, 255)), 'ASTFD-Net (ours, deep)', f1_text(net_mask, truth)),
            label(heat, 'ASTFD-Net forgery probability'),
        ]
        if portrait:
            canvas = np.hstack(panels)
        else:
            canvas = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
        canvas = canvas[:canvas.shape[0] // 2 * 2, :canvas.shape[1] // 2 * 2]
        if writer is None:
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*'mp4v'), fps, canvas.shape[1::-1])
            if not writer.isOpened():
                raise RuntimeError('Cannot open video writer')
        writer.write(canvas)
    writer.release()
    # Re-encode to H.264 / yuv420p so the file plays in PowerPoint and browsers.
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(tmp), '-c:v', 'libx264', '-crf', '20',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out_path)], check=True)
    tmp.unlink()
    return out_path


def main():
    boost()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True)
    p.add_argument('--video', nargs='+')
    p.add_argument('--source', choices=['manipulated', 'original', 'both'], default='manipulated')
    args = p.parse_args()
    run = ROOT / 'runs' / args.name
    pred_dirs = {}
    for sub in sorted(run.iterdir()):
        if (sub / 'pred').is_dir():
            for v in (x.name for x in (sub / 'pred').iterdir()):
                pred_dirs[v] = sub / 'pred'
    out = run / 'videos'
    out.mkdir(exist_ok=True)
    sources = ['manipulated', 'original'] if args.source == 'both' else [args.source]
    for video in args.video or sorted(pred_dirs):
        for source in sources:
            print(render(video, source, pred_dirs[video], out / f'{video}_{source}.mp4'), flush=True)


if __name__ == '__main__':
    main()
