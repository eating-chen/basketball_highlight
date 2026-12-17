"""Lightweight trajectory fixtures that never load YOLO."""

from shot_detector import ShotDetector


def make_detector() -> ShotDetector:
    detector = ShotDetector.__new__(ShotDetector)
    detector.max_gap_frames = 4
    detector.confirmation_frames = 15
    detector.reset()
    return detector


def judge_point(detector: ShotDetector, x: float, y: float) -> bool:
    return detector._judge([x - 2, y - 2, x + 2, y + 2], [40, 100, 60, 120])
