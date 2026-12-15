"""Synthetic text-forgery generator (training-set augmentation).

The real dataset has only 25 forged clips, so a network easily memorises them.
Here we manufacture additional forgeries from the AUTHENTIC videos, imitating
how the dataset itself was produced: a text panel is rendered, composited into
every frame (screen-fixed or following the camera motion), and the clip is
re-encoded with H.264. Because we place the panel ourselves, the pixel-accurate
mask is known for free.

Each synthetic clip is immediately converted to the same cache format as real
clips (RGB + forensic maps + mask), so training code treats both identically.
A synthetic clip is only ever used for training when its source video is in
the training split (see deep.train), so no test scene leaks.

Usage:  python -m deep.synth --variants 2 --workers 6
"""
import argparse
import json
import random
import subprocess
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from detection.features import align, gray
from . import boost
from detection.utils import ROOT, discover_videos, metadata, open_video
from .cache import FeatureExtractor, FEATURES, to_u8

FONTS = [f for f in ('arialbd.ttf', 'impact.ttf', 'verdanab.ttf', 'georgiab.ttf', 'tahomabd.ttf',
                     'calibrib.ttf', 'timesbd.ttf', 'trebucbd.ttf', 'arial.ttf', 'consolab.ttf')
         if (Path('C:/Windows/Fonts') / f).is_file()]
WORDS = ('MARKET CAFE HOTEL BANK PHARMACY BAKERY GALLERY LIBRARY METRO PIZZA BURGER OPEN CLOSED SALE EXIT '
         'CINEMA BOOKS COFFEE NOVA CITY CENTRAL STATION PARK GARDEN MUSEUM TAXI BAR GRILL SHOES FASHION '
         'ECZANE BUFE FIRIN KITAP SIMIT DONER KUAFOR OTEL LOKANTA 24 7 50 100 2000 A1 B2 NO ENTRY STOP '
         'GREEN ENERGY URBAN BISTRO GOLD CASH SHOP STORE PLAZA TOWER STREET FOOD FRESH DAILY NEWS').split()


def render_panel(rng, width, height):
    """Return (BGR texture, alpha) of a sign: text on a panel, or text only."""
    style = rng.choice(['panel', 'panel', 'panel_border', 'text_only'])
    text = ' '.join(rng.choice(WORDS) for _ in range(rng.choice([1, 1, 2, 2, 3])))
    bg = tuple(rng.randint(0, 255) for _ in range(3))
    if rng.random() < 0.5:  # signs are often near-white or near-black
        v = rng.choice([rng.randint(225, 255), rng.randint(0, 40)])
        bg = (v, v, v)
    lum = 0.299 * bg[0] + 0.587 * bg[1] + 0.114 * bg[2]
    fg = tuple(rng.randint(0, 90) for _ in range(3)) if lum > 128 else tuple(rng.randint(170, 255) for _ in range(3))
    if style == 'text_only':
        fg = tuple(rng.randint(180, 255) for _ in range(3)) if rng.random() < 0.6 else tuple(rng.randint(0, 80) for _ in range(3))
    image = Image.new('RGB', (width, height), bg)
    alpha = Image.new('L', (width, height), 0 if style == 'text_only' else 255)
    draw, draw_a = ImageDraw.Draw(image), ImageDraw.Draw(alpha)
    font_file = str(Path('C:/Windows/Fonts') / rng.choice(FONTS)) if FONTS else None
    size = int(height * 0.8)
    while size > 6:
        font = ImageFont.truetype(font_file, size) if font_file else ImageFont.load_default()
        box = draw.textbbox((0, 0), text, font=font)
        if box[2] - box[0] <= 0.9 * width and box[3] - box[1] <= 0.8 * height:
            break
        size -= 2
    x = (width - (box[2] - box[0])) // 2 - box[0]
    y = (height - (box[3] - box[1])) // 2 - box[1]
    draw.text((x, y), text, font=font, fill=fg)
    draw_a.text((x, y), text, font=font, fill=255)
    if style == 'panel_border':
        t = max(2, height // 18)
        draw.rectangle([0, 0, width - 1, height - 1], outline=fg, width=t)
    texture = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    return texture, np.array(alpha), style


def random_quad(rng, w, h):
    """A roughly rectangular quadrilateral with mild rotation and perspective."""
    area = rng.uniform(0.004, 0.06) * w * h
    aspect = rng.uniform(1.6, 5.5)
    qw = min(0.7 * w, (area * aspect) ** 0.5)
    qh = min(0.4 * h, qw / aspect)
    cx = rng.uniform(0.1 * w + qw / 2, 0.9 * w - qw / 2) if qw < 0.8 * w else w / 2
    cy = rng.uniform(0.05 * h + qh / 2, 0.95 * h - qh / 2)
    angle = np.deg2rad(rng.uniform(-10, 10))
    c, s = np.cos(angle), np.sin(angle)
    corners = np.array([[-qw / 2, -qh / 2], [qw / 2, -qh / 2], [qw / 2, qh / 2], [-qw / 2, qh / 2]])
    corners += np.array([[rng.uniform(-.08, .08) * qw, rng.uniform(-.12, .12) * qh] for _ in range(4)])
    return (corners @ np.array([[c, s], [-s, c]]) + [cx, cy]).astype(np.float32)


def make_clip(job):
    name, variant, path, out, stride, max_side, seed = job
    out = Path(out)
    if (out / 'manipulated' / 'meta.json').is_file():
        return f'{out.name}: cached'
    cv2.setNumThreads(2)
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    w0, h0, fps, n = metadata(path)
    scale = min(1, 1280 / max(w0, h0))            # edit resolution (<= 1280 long side)
    w, h = int(w0 * scale) // 2 * 2, int(h0 * scale) // 2 * 2
    n = min(n, int(16 * fps))                      # at most 16 s per synthetic clip
    quad = random_quad(rng, w, h)
    tw = 640; th = max(24, int(tw * np.linalg.norm(quad[3] - quad[0]) / max(1., np.linalg.norm(quad[1] - quad[0]))))
    texture, alpha, style = render_panel(rng, tw, th)
    tracked = rng.random() < 0.6                    # follow camera motion, or stay screen-fixed
    start = rng.randint(0, max(0, n - int(6 * fps))) if rng.random() < 0.3 else 0
    blur = rng.choice([0, 0, 0.6, 1.0])             # optional softening of the pasted panel
    noise = rng.choice([0, 0, 2, 4])                # optional synthetic sensor noise on the panel
    opacity = rng.uniform(0.88, 1.0)
    crf = rng.choice([18, 20, 23, 26])
    src = np.array([[0, 0], [tw, 0], [tw, th], [0, th]], np.float32)

    out.mkdir(parents=True, exist_ok=True)
    video_path = out / 'clip.mp4'
    encoder = subprocess.Popen(
        ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}',
         '-r', f'{fps}', '-i', '-', '-c:v', 'libx264', '-crf', str(crf), '-pix_fmt', 'yuv420p', str(video_path)],
        stdin=subprocess.PIPE)
    cap = open_video(path)
    masks = {}
    prev_small = None
    track_scale = min(1, 640 / max(w, h))
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            n = i
            break
        if scale < 1 or frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        if tracked:
            small = gray(cv2.resize(frame, None, fx=track_scale, fy=track_scale, interpolation=cv2.INTER_AREA))
            if prev_small is not None:
                _, m, _, conf = align(prev_small, small)
                if conf > 0.2:
                    m = m.copy(); m[:, 2] /= track_scale
                    quad = (quad @ m[:, :2].T + m[:, 2]).astype(np.float32)
            prev_small = small
        mask = np.zeros((h, w), np.uint8)
        if i >= start:
            H = cv2.getPerspectiveTransform(src, quad)
            warped = cv2.warpPerspective(texture, H, (w, h), flags=cv2.INTER_AREA)
            a = cv2.warpPerspective(alpha, H, (w, h), flags=cv2.INTER_AREA).astype(np.float32) / 255
            if blur:
                warped = cv2.GaussianBlur(warped, (0, 0), blur)
            a = cv2.GaussianBlur(a, (0, 0), 0.8) * opacity
            layer = warped.astype(np.float32)
            if noise:
                layer += nrng.normal(0, noise, layer.shape).astype(np.float32)
            frame = np.clip(a[..., None] * layer + (1 - a[..., None]) * frame, 0, 255).astype(np.uint8)
            cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 255)
        if i % stride == 0:
            masks[i] = mask
        encoder.stdin.write(frame.tobytes())
    cap.release()
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise RuntimeError(f'ffmpeg failed for {out.name}')

    # Decode the re-encoded clip and cache features exactly as for real videos.
    target = out / 'manipulated'
    target.mkdir(exist_ok=True)
    s2 = min(1, max_side / max(w, h))
    size = (max(1, round(w * s2)), max(1, round(h * s2)))
    extractor = FeatureExtractor()
    cap = open_video(video_path)
    frames = []
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride:
            continue
        small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if s2 < 1 else frame
        maps = extractor.step(small, stride / fps)
        feats = np.stack([to_u8(maps[k]) for k in FEATURES], axis=2)
        mask = cv2.resize(masks[i], size, interpolation=cv2.INTER_AREA) if s2 < 1 else masks[i]
        np.savez_compressed(target / f'{i:05d}.npz', rgb=small, feats=feats, mask=mask)
        frames.append(dict(frame=i, positive=int((mask > 127).sum())))
    cap.release()
    video_path.unlink()
    meta = dict(video=out.name, source='manipulated', native_size=[w, h], size=list(size), fps=fps, stride=stride,
                frames=frames, features=list(FEATURES),
                synthetic=dict(style=style, tracked=tracked, start=start, blur=blur, noise=noise, crf=crf, seed=seed))
    (target / 'meta.json').write_text(json.dumps(meta), encoding='utf-8')
    return f'{out.name}: {len(frames)} frames ({style}, tracked={tracked})'


def main():
    boost()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'cache_syn')
    p.add_argument('--variants', type=int, default=2)
    p.add_argument('--stride', type=int, default=5)
    p.add_argument('--max-side', type=int, default=720)
    p.add_argument('--workers', type=int, default=6)
    args = p.parse_args()
    dataset = discover_videos(ROOT)
    jobs = []
    for j, (name, (original, _, _)) in enumerate(sorted(dataset.items())):
        for v in range(args.variants):
            jobs.append((name, v, original, args.out / f'{name}__s{v}', args.stride, args.max_side, 1000 * j + v))
    with Pool(args.workers, initializer=boost) as pool:
        for message in pool.imap_unordered(make_clip, jobs):
            print(message, flush=True)


if __name__ == '__main__':
    main()
