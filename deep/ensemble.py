"""Average the held-out probability maps of several runs (same folds).

Usage:  python -m deep.ensemble --runs cv_both cv_syn --name cv_ens
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from detection.utils import ROOT
from . import boost


def main():
    boost()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--name', required=True)
    args = p.parse_args()
    first = ROOT / 'runs' / args.runs[0]
    for png in sorted(first.glob('*/pred/*/*/*.png')):
        rel = png.relative_to(first)
        maps = [cv2.imread(str(ROOT / 'runs' / r / rel), cv2.IMREAD_GRAYSCALE).astype(np.float32) for r in args.runs]
        out = ROOT / 'runs' / args.name / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), np.round(np.mean(maps, axis=0)).astype(np.uint8))
    print('written', ROOT / 'runs' / args.name)


if __name__ == '__main__':
    main()
