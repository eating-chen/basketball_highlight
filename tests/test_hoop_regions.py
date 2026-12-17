import unittest
from functools import partial
from unittest.mock import MagicMock

from shot_detector import (
    center_regions,
    crop_around_hoop,
    validate_crop,
    validate_hoop,
)
from tests.detector_helpers import judge_point, make_detector


class HoopRegionTests(unittest.TestCase):
    def setUp(self):
        self.detector = make_detector()
        self.point = partial(judge_point, self.detector)

    def test_region_file_checks_source_size_and_never_overwrites(self):
        import tempfile
        from pathlib import Path

        from basketball.shot_regions import _load_region, _save_region

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hoop.json"
            box = [1, 2, 3, 4]
            _save_region(path, "hoop", box, "source", [100, 200])
            self.assertEqual(_load_region(path, "hoop", "source", [100, 200]), box)
            with self.assertRaises(ValueError):
                _load_region(path, "hoop", "other", [100, 200])
            with self.assertRaises(ValueError):
                _load_region(path, "hoop", "source", [200, 100])
            with self.assertRaises(FileExistsError):
                _save_region(path, "hoop", box, "source", [100, 200])

    def test_manual_hoop_bounds(self):
        self.assertEqual(
            validate_hoop([40, 100, 60, 120], 1920, 1080), [40, 100, 60, 120]
        )
        for box in ([60, 100, 40, 120], [40, 100, 60, 2000], [-1, 0, 50, 50]):
            with self.assertRaises(ValueError):
                validate_hoop(box, 1920, 1080)

    def test_crop_must_contain_manual_hoop(self):
        with self.assertRaises(ValueError):
            validate_crop([0, 0, 100, 110], 640, 480, [40, 100, 60, 120])

    def test_automatic_crop_contains_hoop_and_approach(self):
        box = crop_around_hoop([878, 530, 900, 555], 1920, 1080)
        self.assertEqual(box, [735, 354, 1043, 662])
        validate_crop(box, 1920, 1080, [878, 530, 900, 555])

    def test_automatic_crop_stays_inside_frame_edges(self):
        for hoop in ([0, 0, 22, 25], [1898, 1055, 1920, 1080]):
            box = crop_around_hoop(hoop, 1920, 1080)
            validate_crop(box, 1920, 1080, hoop)

    def test_automatic_crop_scales_each_axis_and_keeps_the_hoop(self):
        hoop = [985, 473, 1009, 504]
        self.assertEqual(
            crop_around_hoop(hoop, 1920, 1080, scale=(0.67, 1)), [884, 281, 1109, 617]
        )
        for scale in ((0.01, 0.01), (10, 10)):
            validate_crop(
                crop_around_hoop(hoop, 1920, 1080, scale=scale), 1920, 1080, hoop
            )

    def test_class_automatically_crops_with_manual_hoop(self):
        detector = self.detector
        detector.crop = None
        detector.manual_hoop = [878, 530, 900, 555]
        detector.confidence = 0.3
        detector.device = "cpu"
        detector.model = MagicMock()
        result = MagicMock()
        result.boxes.data.cpu.return_value.tolist.return_value = []
        detector.model.predict.return_value = [result]
        frame = MagicMock()
        frame.shape = (1080, 1920, 3)
        self.assertFalse(detector.predict(frame))
        frame.__getitem__.assert_called_with((slice(354, 662), slice(735, 1043)))

    def test_taller_hoop_does_not_expand_crop_height(self):
        a = crop_around_hoop([878, 522, 900, 547], 1920, 1080)
        b = crop_around_hoop([878, 522, 900, 560], 1920, 1080)
        self.assertEqual(a, b)

    def test_confirmation_duration_scales_with_source_fps(self):
        for fps in (30, 60):
            with self.subTest(fps=fps):
                self.detector.reset()
                self.detector.confirmation_frames = round(0.5 * fps)
                self.point(50, 90)
                self.point(50, 110)
                self.assertTrue(
                    self.detector._judge(
                        [48, 128, 52, 132],
                        [40, 100, 60, 120],
                        frame_step=round(0.4 * fps),
                    )
                )
                self.detector.reset()
                self.point(50, 90)
                self.point(50, 110)
                self.assertFalse(
                    self.detector._judge(
                        [48, 128, 52, 132],
                        [40, 100, 60, 120],
                        frame_step=round(0.6 * fps),
                    )
                )

    def test_crop_predictions_use_original_coordinates(self):
        detector = self.detector
        detector.crop = [100, 200, 300, 400]
        detector.manual_hoop = [140, 300, 160, 320]
        detector.confidence = 0.3
        detector.device = "cpu"
        detector.model = MagicMock()
        result = MagicMock()
        detector.model.predict.return_value = [result]
        frame = MagicMock()
        frame.shape = (480, 640, 3)
        outcomes = []
        for y in (90, 110, 130):
            result.boxes.data.cpu.return_value.tolist.return_value = [
                [48, y - 2, 52, y + 2, 0.9, 0]
            ]
            outcomes.append(detector.predict(frame))
        self.assertEqual(outcomes, [False, False, True])
        frame.__getitem__.assert_called_with((slice(200, 400), slice(100, 300)))
        self.assertIs(
            detector.model.predict.call_args.args[0],
            frame.__getitem__.return_value.copy.return_value,
        )
        self.assertEqual(detector.debug_boxes[0][:4], [148, 328, 152, 332])
        self.assertEqual(detector.debug_boxes[1][:4], detector.manual_hoop)

    def search_fixture(self, rows):
        detector = self.detector
        detector.device = "cpu"
        detector.crop = None
        detector.manual_hoop = None
        detector.model = MagicMock()
        results = []
        for boxes in rows:
            result = MagicMock()
            result.boxes.data.cpu.return_value.tolist.return_value = boxes
            results.append([result])
        detector.model.predict.side_effect = results
        frames = [MagicMock() for _ in range(3)]
        for frame in frames:
            frame.shape = (100, 200, 3)
        return frames

    def test_search_stops_before_thirty_percent(self):
        regions = list(center_regions(1920, 1080))
        self.assertEqual(len(regions), 6)
        self.assertGreaterEqual(regions[-1][0], 0.3)
        self.assertLess(regions[-1][0] * 0.8, 0.3)

    def test_search_restores_crop_coordinates(self):
        # First full-image pass fails. 80% crop starts at x=20, y=10.
        frames = self.search_fixture([[], [], []] + [[[70, 30, 90, 50, 0.9, 1]]] * 3)
        self.assertEqual(self.detector.find_hoop(frames), [90, 40, 110, 60])
        self.assertEqual(self.detector.model.predict.call_count, 6)
        self.assertEqual(self.detector.hoop_origin, "AUTO HOOP")

    def test_search_rejects_single_frame_detection(self):
        frames = self.search_fixture([[[70, 30, 90, 50, 0.9, 1]], [], []] * 6)
        self.assertIsNone(self.detector.find_hoop(frames))
        self.assertEqual(self.detector.model.predict.call_count, 18)
        self.assertIsNone(self.detector.manual_hoop)

    def test_search_rejects_inconsistent_positions(self):
        frames = self.search_fixture(
            [
                [[0, 0, 10, 10, 0.9, 1]],
                [[20, 0, 30, 10, 0.9, 1]],
                [[40, 0, 50, 10, 0.9, 1]],
            ]
            * 6
        )
        self.assertIsNone(self.detector.find_hoop(frames))


if __name__ == "__main__":
    unittest.main()
