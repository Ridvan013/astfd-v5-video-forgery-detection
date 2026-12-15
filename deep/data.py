"""Dataset over the feature cache, video-level splits and crop sampling."""
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from detection.utils import ROOT

CACHE = ROOT / 'cache'
SPLITS = json.loads((ROOT / 'docs' / 'splits.json').read_text(encoding='utf-8'))
N_FORENSIC = 5  # ELA, STC, SSIM, Noise, Quietness (the ASTFD-V5 score itself is not an input)


def cv_folds(k=5):
    """Video-level folds; every fold holds one development, one validation and
    three test IDs of the original split, so folds are comparable."""
    folds = [[] for _ in range(k)]
    for group in ('development', 'validation', 'test'):
        for i, name in enumerate(SPLITS[group]):
            folds[i % k].append(name)
    return folds


def split_videos(protocol, fold=0):
    """Return (train_ids, held_out_ids)."""
    if protocol == 'official':
        return SPLITS['development'] + SPLITS['validation'], SPLITS['test']
    folds = cv_folds()
    held = folds[fold]
    return [v for i, f in enumerate(folds) if i != fold for v in f], held


def stream_meta(video, source, cache=CACHE):
    return json.loads((cache / video / source / 'meta.json').read_text(encoding='utf-8'))


_PACKS = {}


def open_pack(video, source, cache=CACHE):
    """Locate a stream's (frames, H, W, 10) array on disk: (path, data offset, frame shape, frame->row).

    Frames are read with plain seek+read instead of a memory map, so worker
    processes keep a small, constant memory footprint.
    """
    key = (str(cache), video, source)
    if key not in _PACKS:
        frames = [f['frame'] for f in stream_meta(video, source, cache)['frames']]
        path = cache / video / source / 'pack.npy'
        with open(path, 'rb') as f:
            version = np.lib.format.read_magic(f)
            read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape, _, _ = read_header(f)
            offset = f.tell()
        _PACKS[key] = (path, offset, shape[1:], {f: i for i, f in enumerate(frames)})
    return _PACKS[key]


def read_row(video, source, frame, cache=CACHE):
    """One frame as a writable (H, W, 10) uint8 array: BGR, 6 forensic maps, mask."""
    path, offset, shape, index = open_pack(video, source, cache)
    size = int(np.prod(shape))
    with open(path, 'rb') as f:
        f.seek(offset + index[frame] * size)
        return np.frombuffer(bytearray(f.read(size)), np.uint8).reshape(shape)


def load_frame(video, source, frame, cache=CACHE):
    """Return (bgr, forensic maps, mask) of one cached frame."""
    x = read_row(video, source, frame, cache)
    return x[..., :3], x[..., 3:3 + N_FORENSIC], x[..., 9]


def to_tensors(rgb, feats, mask=None):
    rgb = torch.from_numpy(np.ascontiguousarray(rgb[..., ::-1])).permute(2, 0, 1).float() / 255
    feats = torch.from_numpy(np.ascontiguousarray(feats)).permute(2, 0, 1).float() / 255
    if mask is None:
        return rgb, feats
    return rgb, feats, torch.from_numpy(np.ascontiguousarray(mask)).float().unsqueeze(0) / 255


class CropDataset(Dataset):
    """Random training crops.

    Each item: pick a video uniformly (so long 4K clips do not dominate), then
    with probability `p_pos` a manipulated frame that contains forged pixels
    (crop centred near the forgery), otherwise an authentic/negative frame.
    """

    def __init__(self, videos, crop=352, length=4000, p_pos=0.6, extra=(), cache=CACHE):
        self.crop, self.length, self.p_pos, self.cache = crop, length, p_pos, cache
        self.items, self.synthetic = [], []
        for video in videos:
            pos, neg = [], []
            for source in ('manipulated', 'original'):
                for f in stream_meta(video, source, cache)['frames']:
                    (pos if f['positive'] > 0 else neg).append((cache, video, source, f['frame']))
            if pos:
                self.items.append((pos, neg or pos))
        for root, video in extra:  # synthetic forgeries: (cache_root, name)
            pos, neg = [], []
            for f in stream_meta(video, 'manipulated', root)['frames']:
                (pos if f['positive'] > 0 else neg).append((root, video, 'manipulated', f['frame']))
            if pos:
                self.synthetic.append((pos, neg or pos))

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        # real and synthetic clips are drawn with equal probability when both exist
        pool = self.synthetic if self.synthetic and random.random() < 0.5 else self.items
        pos, neg = random.choice(pool)
        positive = random.random() < self.p_pos
        root, video, source, frame = random.choice(pos if positive else neg)
        row = read_row(video, source, frame, root)
        h, w = row.shape[:2]
        c = self.crop
        # random rescale: forgeries appear at different apparent sizes.
        # Read a (c/s x c/s) window from disk and resize it to (c x c).
        s = random.uniform(0.7, 1.3)
        k = min(int(round(c / s)), h, w)
        if positive:
            ys, xs = np.nonzero(row[..., 9] > 127)
        if positive and len(ys):
            i = random.randrange(len(ys))
            cy = int(ys[i]) + random.randint(-k // 3, k // 3)
            cx = int(xs[i]) + random.randint(-k // 3, k // 3)
            y0 = int(np.clip(cy - k // 2, 0, h - k)); x0 = int(np.clip(cx - k // 2, 0, w - k))
        else:
            y0 = random.randint(0, h - k); x0 = random.randint(0, w - k)
        window = row[y0:y0 + k, x0:x0 + k]
        if k != c:
            window = np.dstack([
                cv2.resize(window[..., :4], (c, c), interpolation=cv2.INTER_AREA if k > c else cv2.INTER_LINEAR),
                cv2.resize(window[..., 4:8], (c, c), interpolation=cv2.INTER_LINEAR),
                cv2.resize(window[..., 8:], (c, c), interpolation=cv2.INTER_LINEAR)])
        if random.random() < 0.5:
            window = window[:, ::-1]
        window = np.ascontiguousarray(window)
        if random.random() < 0.8:  # photometric jitter on appearance only
            gain = random.uniform(0.8, 1.2); bias = random.uniform(-20, 20)
            window[..., :3] = np.clip(window[..., :3].astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        # One uint8 tensor (10, c, c) keeps worker->trainer transfer cheap; split on the GPU.
        return torch.from_numpy(window).permute(2, 0, 1)


def split_batch(batch):
    """uint8 (B, 10, H, W) on the training device -> rgb, forensic, mask in [0, 1]."""
    x = batch.float() / 255
    return x[:, [2, 1, 0]], x[:, 3:3 + N_FORENSIC], x[:, 9:10]
