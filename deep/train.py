"""Train ASTFD-Net and write held-out probability maps.

Protocols
  cv        5-fold video-level cross-validation; --fold selects the held-out fold.
  official  train on development+validation IDs, hold out the 15 test IDs.

Held-out videos (both the manipulated and the authentic stream) are never used
for training, model selection or threshold selection: the schedule is fixed in
advance and the decision threshold is the natural 0.5.

Usage:  python -m deep.train --protocol cv --fold 0 --name cv_both
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from detection.utils import ROOT
from . import boost
from .data import CropDataset, split_batch, split_videos, stream_meta, load_frame, to_tensors, N_FORENSIC, CACHE
from .model import ASTFDNet, predict


def loss_fn(logits, target):
    """Binary cross-entropy + soft Dice (Dice handles the heavy class imbalance)."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1)
    return bce + dice.mean()


def batches(dataset, batch_size, steps, threads):
    """Threaded batch generator.

    File reads and OpenCV/NumPy work release the GIL, so threads scale well and,
    unlike worker processes, do not each load their own copy of PyTorch.
    """
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(threads) as pool:
        pending = deque()
        for _ in range(steps):
            while len(pending) < 4:
                pending.append([pool.submit(dataset.__getitem__, 0) for _ in range(batch_size)])
            yield torch.stack([f.result() for f in pending.popleft()])


@torch.no_grad()
def write_predictions(model, videos, out, device):
    model.eval()
    for video in videos:
        for source in ('original', 'manipulated'):
            target = out / video / source
            target.mkdir(parents=True, exist_ok=True)
            for f in stream_meta(video, source)['frames']:
                rgb, feats, _ = load_frame(video, source, f['frame'])
                rgb, feats = (x.unsqueeze(0).to(device) for x in to_tensors(rgb, feats))
                with torch.autocast('cuda', enabled=device.type == 'cuda'):
                    prob = predict(model, rgb, feats)
                    prob = (prob + predict(model, rgb.flip(-1), feats.flip(-1)).flip(-1)) / 2
                cv2.imwrite(str(target / f"{f['frame']:05d}.png"),
                            (prob[0, 0].float().cpu().numpy() * 255).round().astype(np.uint8))
        print(f'predicted {video}', flush=True)


def main():
    boost()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--protocol', choices=['cv', 'official'], default='cv')
    p.add_argument('--fold', type=int, default=0)
    p.add_argument('--mode', choices=['both', 'rgb', 'forensic'], default='both')
    p.add_argument('--name', required=True)
    p.add_argument('--iters', type=int, default=2000)
    p.add_argument('--batch', type=int, default=24)
    p.add_argument('--crop', type=int, default=352)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--synthetic', type=Path, help='Cache root of synthetic forgeries')
    p.add_argument('--no-pretrained', action='store_true')
    args = p.parse_args()

    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    train_ids, held_ids = split_videos(args.protocol, args.fold)
    tag = f'fold{args.fold}' if args.protocol == 'cv' else 'official'
    out = ROOT / 'runs' / args.name / tag
    out.mkdir(parents=True, exist_ok=True)

    extra = []
    if args.synthetic:  # synthetic clips are built from originals; use only training scenes
        for d in sorted(args.synthetic.iterdir()):
            if d.is_dir() and d.name.split('__')[0] in train_ids:
                extra.append((args.synthetic, d.name))
    dataset = CropDataset(train_ids, args.crop, args.iters * args.batch, extra=extra)
    loader = batches(dataset, args.batch, args.iters, args.workers)

    model = ASTFDNet(N_FORENSIC, args.mode, pretrained=not args.no_pretrained).to(device)
    backbone = [q for n, q in model.named_parameters() if n.startswith(('stem', 'layers'))]
    fresh = [q for n, q in model.named_parameters() if not n.startswith(('stem', 'layers'))]
    optimizer = torch.optim.AdamW([dict(params=backbone, lr=args.lr / 5), dict(params=fresh, lr=args.lr)],
                                  weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=[args.lr / 5, args.lr], total_steps=args.iters, pct_start=0.05)
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')

    config = dict(vars(args), train_ids=train_ids, held_out_ids=held_ids, synthetic_clips=len(extra))
    config['synthetic'] = str(args.synthetic) if args.synthetic else None
    (out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f'train {len(train_ids)} videos (+{len(extra)} synthetic) | held out {held_ids}', flush=True)

    model.train(); start = time.time(); running = 0.; log = []
    for step, batch in enumerate(loader, 1):
        rgb, feats, mask = split_batch(batch.to(device, non_blocking=True))
        # modality dropout: sometimes hide the forensic stream so appearance stays informative
        drop = args.mode == 'both' and random.random() < 0.1
        with torch.autocast('cuda', enabled=device.type == 'cuda'):
            logits = model(rgb, feats, drop_forensic=drop)
        loss = loss_fn(logits.float(), mask)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer); scaler.update(); scheduler.step()
        running += loss.item()
        if step % 100 == 0:
            log.append(dict(step=step, loss=running / 100, minutes=(time.time() - start) / 60))
            print(f"step {step}/{args.iters} loss {running / 100:.4f} {(time.time() - start) / 60:.1f} min", flush=True)
            running = 0.
    torch.save(dict(model=model.state_dict(), mode=args.mode, n_forensic=N_FORENSIC), out / 'model.pt')
    (out / 'train_log.json').write_text(json.dumps(log), encoding='utf-8')
    write_predictions(model, held_ids, out / 'pred', device)


if __name__ == '__main__':
    main()
