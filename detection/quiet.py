"""Contextual temporal quietness: complementary blind evidence of screen-fixed overlays."""
import cv2
import numpy as np
from .features import box, gray


class TemporalQuietness:
    """Measure persistent low raw color variation relative to nearby pixels.

    Deliberately uses image coordinates, not motion-aligned coordinates: a
    screen-fixed overlay can remain unnaturally stable as the scene changes.
    It is not a general detector for perfectly motion-tracked forgeries.
    """
    def __init__(self):
        self.prev = self.mean_change = None
        self.elapsed = 0.

    def step(self, frame, dt):
        current = frame.astype(np.float32)
        g = gray(frame).astype(np.float32)
        if self.prev is None or self.prev.shape != current.shape:
            self.prev = current
            self.mean_change = None
            self.elapsed = 0.
            return np.zeros(g.shape, np.float32)
        change = np.mean(np.abs(current-self.prev), axis=2)
        self.prev = current
        alpha = 1-np.exp(-max(dt, 0.)/1.4)
        self.mean_change = change if self.mean_change is None else (1-alpha)*self.mean_change+alpha*change
        self.elapsed += max(dt, 0.)
        quiet = np.exp(-self.mean_change/.45).astype(np.float32)
        inner, outer = 15, 61
        q = box(quiet, inner)
        ring = (outer**2*box(quiet, outer)-inner**2*q)/(outer**2-inner**2)
        contrast = np.maximum(q-ring, 0)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
        edge = box((cv2.magnitude(gx,gy)>50).astype(np.float32),31)
        score = q*contrast*np.clip(edge/.025,0,1)
        if self.elapsed < .5:
            return np.zeros_like(score)
        return np.clip(score,0,1).astype(np.float32)
