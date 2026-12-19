import runpy
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from basketball import config
from basketball.modeling.shot_detector import ShotDetector
from basketball.modeling.shot_tools import center_regions, validate_hoop


class HoopRegionTests(unittest.TestCase):
    def test_hoop_weights_in_new_checkout_and_local_models_directory(self):
        bundled = Path("best.pt")
        local = Path("models/yolo_hoop.pt")
        for files, expected in [({bundled}, bundled), ({bundled, local}, local)]:
            with self.subTest(files=files), patch.object(
                Path, "is_file", autospec=True, side_effect=files.__contains__
            ):
                paths = runpy.run_path(config.__file__)
                self.assertEqual(paths["HOOP_WEIGHTS"], expected)

    def setUp(self):
        module = MagicMock()
        module.YOLO.return_value.names = {0: "Basketball", 1: "Basketball Hoop"}
        with patch.dict("sys.modules", {"ultralytics": module}):
            self.detector = ShotDetector(weights=__file__)

    def test_hoop_bounds(self):
        self.assertEqual(
            validate_hoop([40, 100, 60, 120], 1920, 1080), [40, 100, 60, 120]
        )
        for box in ([60, 100, 40, 120], [40, 100, 60, 2000], [-1, 0, 50, 50]):
            with self.assertRaises(ValueError):
                validate_hoop(box, 1920, 1080)

    def search_fixture(self, rows):
        detector = self.detector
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

    def test_search_rejects_single_frame_detection(self):
        frames = self.search_fixture([[[70, 30, 90, 50, 0.9, 1]], [], []] * 6)
        self.assertIsNone(self.detector.find_hoop(frames))
        self.assertEqual(self.detector.model.predict.call_count, 18)

    def test_search_ignores_balls_and_low_confidence_hoops(self):
        rows = [[0, 0, 10, 10, 0.99, 0], [40, 40, 50, 50, 0.49, 1]]
        frames = self.search_fixture([rows] * 18)
        self.assertIsNone(self.detector.find_hoop(frames))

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
