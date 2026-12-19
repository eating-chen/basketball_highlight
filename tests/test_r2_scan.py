import unittest
from importlib.util import find_spec

if find_spec("numpy") is None:
    raise unittest.SkipTest("requires detection extra")
import numpy as np

from basketball import features as scan


class R2ScanTest(unittest.TestCase):
    def test_peaks(self):
        curve = np.zeros(200)
        curve[[1, 5, 20, 120, 199]] = [4, 11, 13, 15, 12]
        self.assertEqual(scan.find_peaks(curve), [20, 120, 199])

    def test_motion_batches(self):
        frames = np.zeros((1026, 100, 100, 3), np.uint8)
        frames[512:514] = 255
        scores = scan.motion_curve(frames)
        self.assertEqual(len(scores), len(frames))
        self.assertAlmostEqual(scores.max(), 204)

    def test_model_windows_match_fixed_camera_sampling(self):
        from basketball.features import sample_window, window_start

        for count in (61, 62, 120, 1025):
            for peak in range(count):
                start = max(0, min(peak - 30, count - 61))
                actual = range(count)[sample_window(window_start(peak, count))]
                self.assertEqual(actual, range(start, start + 61, 4))
                self.assertEqual(len(actual), 16)
