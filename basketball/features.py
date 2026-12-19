"""Shared fixed-camera model timing and motion proposals."""

from fractions import Fraction
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

SOURCE_RATE = Fraction(60000, 1001)
FPS = float(SOURCE_RATE)
CROP_SIZE = 128
FRAME_SHAPE = (CROP_SIZE, CROP_SIZE, 3)
FRAME_BYTES = CROP_SIZE * CROP_SIZE * 3
WINDOW_FRAMES = 61
HALF_WINDOW = WINDOW_FRAMES // 2
SAMPLE_STRIDE = 4
MOTION_GATE = 8
SCORE_THRESHOLD = 0.5


def window_start(peak: int, count: int) -> int:
    return max(0, min(peak - HALF_WINDOW, count - WINDOW_FRAMES))


def sample_window(start: int) -> slice:
    return slice(start, start + WINDOW_FRAMES, SAMPLE_STRIDE)


def motion_curve(frames: "np.ndarray") -> "np.ndarray":
    import numpy as np

    delta = np.zeros(len(frames))
    for i in range(1, len(frames) - 1, 512):
        a = frames[i - 1 : min(i + 513, len(frames)), 52:90, 48:80].astype(np.int16)
        delta[i : i + len(a) - 2] = np.abs(a[2:] - a[:-2]).mean((1, 2, 3))
    return np.convolve(delta, np.ones(5) / 5, "same")


def find_peaks(motion: "np.ndarray", threshold: float = 10.0) -> list[int]:
    # Blind proposal stage. No annotation or YOLO input.
    import numpy as np

    used = np.zeros(len(motion), bool)
    peaks = []
    for i in np.argsort(-motion):
        if motion[i] < threshold:
            break
        if not used[i]:
            peaks.append(int(i))
            used[max(0, i - 60) : i + 61] = True
    return sorted(peaks)
