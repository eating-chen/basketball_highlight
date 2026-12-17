import unittest
from importlib.util import find_spec

if find_spec("torchvision") is None:
    raise unittest.SkipTest("requires detection extra")
import numpy as np

from training import scan_r2plus1d as scan


class R2ScanTest(unittest.TestCase):
    def test_peaks(self):
        curve = np.zeros(200)
        curve[[1, 5, 20, 120, 199]] = [4, 11, 13, 15, 12]
        self.assertEqual(scan.find_peaks(curve), [20, 120, 199])

    def test_no_local_labels(self):
        labels = [
            dict(start=t, end=t + 2, label=label)
            for t, label in [(2, "miss"), (21, "made"), (27, "made"), (64, "made")]
        ]
        x = np.array([1.0, 0.0])
        # Both the overlapping label and its neighboring label must be excluded.
        train = np.array([x, x, x, [0.0, 1.0]])
        self.assertAlmostEqual(scan.classify(22, x, train, labels), -2.0)

    def test_window_edges(self):
        curve = np.zeros(300)
        curve[0] = curve[-1] = 1
        self.assertEqual(
            scan.windows(curve, [dict(start=0, end=2), dict(start=3, end=5)]), [0, 239]
        )

    def test_motion_batches(self):
        frames = np.zeros((1026, 100, 100, 3), np.uint8)
        frames[512:514] = 255
        scores = scan.motion_curve(frames)
        self.assertEqual(len(scores), len(frames))
        self.assertAlmostEqual(scores.max(), 204)

    def test_model_windows_match_fixed_camera_sampling(self):
        from basketball.r2_common import sample_window, window_start

        for count in (61, 62, 120, 1025):
            for peak in range(count):
                start = max(0, min(peak - 30, count - 61))
                actual = range(count)[sample_window(window_start(peak, count))]
                self.assertEqual(actual, range(start, start + 61, 4))
                self.assertEqual(len(actual), 16)
