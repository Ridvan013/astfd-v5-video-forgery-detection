
import unittest

import numpy as np

from detection.features import temporal_bidirectional
from detection.engine import Detector


class STCBidirectionalTests(unittest.TestCase):

    def test_identical_frames(self):
        curr = np.full((160, 160), 100, dtype=np.uint8)
        aligned = curr.copy()
        valid = np.ones(curr.shape, dtype=bool)

        score = temporal_bidirectional(
            curr, aligned, valid, 1 / 6
        )

        self.assertTrue(np.allclose(score, 0))

    def test_high_temporal_anomaly(self):
        aligned = np.full((160, 160), 100, dtype=np.uint8)
        curr = aligned.copy()
        curr[65:95, 65:95] = 180

        valid = np.ones(curr.shape, dtype=bool)

        score = temporal_bidirectional(
            curr, aligned, valid, 1 / 6
        )

        self.assertGreater(
            score[80, 80], score[40, 40]
        )

    def test_low_temporal_anomaly(self):
        aligned = np.full((160, 160), 100, dtype=np.uint8)
        curr = np.full((160, 160), 180, dtype=np.uint8)
        curr[65:95, 65:95] = 100

        valid = np.ones(curr.shape, dtype=bool)

        score = temporal_bidirectional(
            curr, aligned, valid, 1 / 6
        )

        self.assertGreater(
            score[80, 80], score[40, 40]
        )

    def test_invalid_region(self):
        curr = np.full((160, 160), 100, dtype=np.uint8)
        aligned = np.zeros_like(curr)
        valid = np.zeros(curr.shape, dtype=bool)

        score = temporal_bidirectional(
            curr, aligned, valid, 1 / 6
        )

        self.assertTrue(np.allclose(score, 0))

    def test_astfd_unchanged_with_extra_baseline(self):
        rng = np.random.default_rng(42)

        original = Detector(("astfd",))
        extended = Detector(("astfd", "stc_bidir"))

        for _ in range(4):
            frame = rng.integers(
                0, 256,
                size=(160, 160, 3),
                dtype=np.uint8
            )

            a = original.step(frame, 1 / 6)
            b = extended.step(frame, 1 / 6)

            np.testing.assert_allclose(
                a["astfd"],
                b["astfd"],
                rtol=0,
                atol=1e-6
            )

            self.assertTrue(
                np.isfinite(b["stc_bidir"]).all()
            )

            self.assertTrue(
                np.all(b["stc_bidir"] >= 0)
            )

            self.assertTrue(
                np.all(b["stc_bidir"] <= 1)
            )


if __name__ == "__main__":
    unittest.main()
