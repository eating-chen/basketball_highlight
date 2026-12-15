import unittest
from unittest.mock import MagicMock

from shot_detector import ShotDetector, validate_hoop, validate_crop, crop_around_hoop, center_regions


class ShotDetectorTests(unittest.TestCase):
    def setUp(self):
        # Exercise geometry without downloading YOLO or loading a GPU model.
        self.detector = ShotDetector.__new__(ShotDetector)
        self.detector.max_gap_frames = 4
        self.detector.confirmation_frames = 15
        self.detector.reset()

    def point(self, x, y):
        return self.detector._judge([x - 2, y - 2, x + 2, y + 2], [40, 100, 60, 120])

    def test_downward_crossing_emits_once(self):
        self.assertFalse(self.point(50, 90))
        self.assertFalse(self.point(50, 110))
        self.assertTrue(self.point(50, 130))
        self.assertFalse(self.point(50, 135))

    def test_outside_rim(self):
        self.assertFalse(self.point(80, 90))
        self.assertFalse(self.point(80, 110))
        self.assertFalse(self.point(80, 130))

    def test_upward_motion(self):
        for y in (130, 110, 90):
            self.assertFalse(self.point(50, y))

    def test_occlusion_discards_crossing(self):
        self.point(50, 90)
        self.point(50, 110)
        self.assertFalse(self.detector._judge(None, None))
        self.assertFalse(self.point(50, 130))

    def test_bounce_discards_crossing(self):
        for y in (90, 110, 105, 130):
            self.assertFalse(self.point(50, y))

    def test_small_jitter_does_not_discard_crossing(self):
        for y in (90, 110, 109.5, 115):
            self.assertFalse(self.point(50, y))
        self.assertTrue(self.point(50, 130))

    def test_gradual_upward_bounce_discards_crossing(self):
        for y in (90, 110, 109.5, 109, 108.5, 130):
            self.assertFalse(self.point(50, y))

    def test_small_edge_error_still_requires_exit_inside_hoop(self):
        self.assertFalse(self.point(60.5, 90))
        self.assertFalse(self.point(60.5, 110))
        self.assertTrue(self.point(58, 130))
        self.detector.reset()
        for y in (90, 110, 130):
            self.assertFalse(self.point(60.5, y))

    def test_ball_below_hoop_without_crossing_is_not_a_make(self):
        for y in (110, 115, 130):
            self.assertFalse(self.point(50, y))

    def test_tracking_prefers_nearby_ball_over_confident_background(self):
        self.detector.previous = (50, 90)
        far = [180, 180, 220, 220, .95, 0]
        near = [48, 90, 52, 94, .4, 0]
        self.assertEqual(self.detector._select_ball([far, near], [40, 100, 60, 120]), near)
        self.assertIsNone(self.detector._select_ball([far], [40, 100, 60, 120]))

    def test_slow_net_pass_within_configured_window(self):
        self.detector.confirmation_frames = 60
        self.point(50, 90)
        self.point(50, 110)
        self.assertTrue(self.detector._judge([48, 128, 52, 132], [40, 100, 60, 120], frame_step=40))

    def test_stride_counts_source_frames_for_cooldown(self):
        self.detector.cooldown = 5
        self.assertFalse(self.detector._judge(None, None, frame_step=3))
        self.assertEqual(self.detector.cooldown, 2)
        self.assertFalse(self.detector._judge(None, None, frame_step=3))
        self.assertEqual(self.detector.cooldown, 0)

    def test_stride_expires_old_crossing(self):
        self.point(50, 90)
        self.point(50, 110)
        self.assertFalse(self.detector._judge([48, 128, 52, 132], [40, 100, 60, 120], frame_step=16))

    def test_short_ball_gap_keeps_observed_crossing(self):
        self.point(50, 90)
        self.point(50, 110)
        self.assertFalse(self.detector._judge(None, [40, 100, 60, 120], frame_step=3))
        self.assertTrue(self.point(50, 130))

    def test_long_approach_does_not_expire_before_crossing(self):
        # A ball may remain above the hoop longer than the post-crossing window.
        for _ in range(40):
            self.assertFalse(self.point(50, 90))
        self.assertFalse(self.detector._judge(None, [40, 100, 60, 120], frame_step=3))
        self.assertIsNotNone(self.detector.previous)
        self.assertFalse(self.point(50, 110))
        self.assertTrue(self.point(50, 130))

    def test_missing_ball_still_expires_after_crossing(self):
        self.detector.max_gap_frames = 100
        self.point(50, 90)
        self.point(50, 110)
        self.assertFalse(self.detector._judge(None, [40, 100, 60, 120], frame_step=16))
        self.assertIsNone(self.detector.previous)
        self.assertFalse(self.point(50, 130))

    def test_long_ball_gap_discards_crossing(self):
        self.point(50, 90)
        self.point(50, 110)
        self.assertFalse(self.detector._judge(None, [40, 100, 60, 120], frame_step=5))
        self.assertFalse(self.point(50, 130))

    def test_gap_does_not_score_without_ball(self):
        self.point(50, 90)
        self.point(50, 110)
        for _ in range(20):
            self.assertFalse(self.detector._judge(None, [40, 100, 60, 120]))

    def test_implausible_reappearance_does_not_score(self):
        self.point(50, 90)
        self.point(50, 110)
        self.detector._judge(None, [40, 100, 60, 120])
        self.assertFalse(self.point(50, 200))

if __name__ == "__main__":
    unittest.main()
