
"""Stateful inference; inputs are only frames and elapsed time."""

from .features import (
    gray,
    align,
    ela,
    temporal,
    temporal_bidirectional,
    local_ssim,
    noise_inconsistency
)
from .proposed import ASTFD
from .quiet import TemporalQuietness
import numpy as np


METHODS = (
    'ela',
    'stc',
    'noise',
    'ssim',
    'fusion',
    'astfd',
    'stc_bidir'
)

DEFAULTS = {
    'ela': .30,
    'stc': .35,
    'noise': .35,
    'ssim': .20,
    'fusion': .30,
    'astfd': .24,
    'stc_bidir': .30
}


class Detector:
    def __init__(self, methods=METHODS, ablation='none'):
        self.methods = tuple(methods)
        self.prev = None
        self.astfd = ASTFD(ablation)
        self.quiet = TemporalQuietness()

    def step(self, frame, dt):
        curr = gray(frame)

        aligned, matrix, valid, confidence = align(
            self.prev, curr
        )

        e = ela(frame)
        d = temporal(curr, aligned, valid, dt)
        s = local_ssim(curr, aligned, valid)

        maps = {
            'ela': e,
            'stc': d,
            'ssim': s
        }

        if 'stc_bidir' in self.methods:
            maps['stc_bidir'] = temporal_bidirectional(
                curr, aligned, valid, dt
            )

        if 'noise' in self.methods or 'astfd' in self.methods:
            maps['noise'] = noise_inconsistency(curr)

        if 'fusion' in self.methods:
            maps['fusion'] = np.where(
                valid, (e + d + s) / 3, e
            ).astype(np.float32)

        if 'astfd' in self.methods:
            if self.astfd.ablation != 'quiet':
                maps['quiet'] = self.quiet.step(frame, dt)

            maps['astfd'] = self.astfd.step(
                curr, maps, matrix, valid, confidence, dt
            )

        self.prev = curr

        return {k: maps[k] for k in self.methods}
