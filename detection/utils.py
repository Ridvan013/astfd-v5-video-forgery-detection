from pathlib import Path
import cv2

ROOT=Path(__file__).resolve().parent.parent


def discover_videos(root=ROOT):
    sets={}
    for p in sorted((root/'originals').glob('*.mp4')):
        m=root/'manipulated'/f'{p.stem}_manip.mp4'
        k=root/'masks'/f'{p.stem}_mask.mkv'
        if m.is_file() and k.is_file():
            sets[p.stem]=(p,m,k)
        else:
            print(f'WARNING: incomplete set {p.stem}')
    return sets


def open_video(path):
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release(); raise RuntimeError(f'Cannot open {path}')
    return cap


def metadata(path):
    cap=open_video(path)
    try:
        return (int(cap.get(3)),int(cap.get(4)),float(cap.get(5)),int(cap.get(7)))
    finally:
        cap.release()


def check_set(paths):
    o,m,k=map(metadata,paths)
    if any(a[:2]!=o[:2] or a[3]!=o[3] or abs(a[2]-o[2])>=.01 for a in (m,k)) or min(o)<=0:
        raise ValueError(f'Metadata mismatch: {paths[0].stem}: {o}, {m}, {k}')
    return o
