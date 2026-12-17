"""Model inference, ball tracking, and suspected basketball makes."""

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy import ndarray

from basketball.shot_tools import (
    annotate,
    crop_around_hoop,
    find_hoop,
    validate_crop,
)
from basketball.shot_tools import center_regions as center_regions
from basketball.shot_tools import validate_hoop as validate_hoop


class ShotDetector:
    """Feed ordered BGR frames; True is a suspected make, False is not a miss.

    Assumes one ball/hoop and a fixed camera. Call reset() after seeking.
    Timing counts source frames; frame_step accounts for skipped frames.
    """

    def __init__(
        self,
        weights="best.pt",
        confidence=0.3,
        device="cpu",
        hoop=None,
        max_gap_frames=4,
        crop=None,
        confirmation_frames=30,
    ):
        from ultralytics import YOLO

        if not Path(weights).is_file():
            raise FileNotFoundError(f"Download the basketball best.pt first: {weights}")
        self.model = YOLO(str(weights))
        names = self.model.names
        if [names[i].lower() for i in range(len(names))] != [
            "basketball",
            "basketball hoop",
        ]:
            raise ValueError("Expected avishah3 basketball weights (ball=0, hoop=1)")
        self.confidence, self.device = confidence, device
        self.manual_hoop, self.crop, self.hoop_origin = hoop, crop, "MANUAL HOOP"
        self.max_gap_frames, self.confirmation_frames = (
            max_gap_frames,
            confirmation_frames,
        )
        self.reset()

    def reset(self) -> None:
        self.previous = self.lowest_y = None
        self.crossed = False
        self.age = self.cooldown = self.missing = 0

    def _select_ball(self, boxes, hoop, frame_step=1):
        """Prefer continuity over confidence; a distant person is not the ball."""
        balls = [b for b in boxes if int(b[5]) == 0]
        if self.previous is None or hoop is None:
            return balls[0] if balls else None
        px, py = self.previous
        candidates = []
        for b in balls:
            x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            distance = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
            radius = max(hoop[2] - hoop[0], 2 * max(b[2] - b[0], b[3] - b[1]))
            allowance = radius * min(2, (self.missing + frame_step) ** 0.5)
            if distance <= allowance:
                candidates.append((distance, -b[4], b))
        return min(candidates, key=lambda item: item[:2])[2] if candidates else None

    def predict(self, frame: "ndarray", frame_step: int = 1) -> bool:
        """Analyze a BGR frame. frame_step is the number of source frames elapsed."""
        if frame_step < 1:
            raise ValueError("frame_step must be positive")
        model_frame, offset_x, offset_y = frame, 0, 0
        height, width = frame.shape[:2]
        if self.crop is None and self.manual_hoop is not None:
            self.crop = crop_around_hoop(self.manual_hoop, width, height)
        if self.crop is not None:
            left, top, right, bottom = validate_crop(
                self.crop, width, height, self.manual_hoop
            )
            model_frame, offset_x, offset_y = (
                frame[top:bottom, left:right].copy(),
                left,
                top,
            )
        result = self.model.predict(
            model_frame, conf=self.confidence, device=self.device, verbose=False
        )[0]
        boxes = sorted(
            result.boxes.data.cpu().tolist(), key=lambda row: row[4], reverse=True
        )
        for box in boxes:
            box[0], box[2] = box[0] + offset_x, box[2] + offset_x
            box[1], box[3] = box[1] + offset_y, box[3] + offset_y
        if self.manual_hoop is not None:
            boxes = [b for b in boxes if int(b[5]) != 1]
            boxes.append([*self.manual_hoop, 1.0, 1])
        hoop = next((b[:4] for b in boxes if int(b[5]) == 1), None)
        selected = self._select_ball(boxes, hoop, frame_step)
        ball = self.selected_ball = selected[:4] if selected is not None else None
        made = self._judge(ball, hoop, frame_step)
        self.debug_boxes = boxes
        self.debug_status = (
            "SUSPECTED MAKE"
            if made
            else "Cooldown"
            if self.cooldown
            else "Ball missing: briefly holding trajectory"
            if ball is None and self.previous is not None
            else "Missing ball / hoop: trajectory reset"
            if ball is None or hoop is None
            else "Crossed rim: waiting below hoop"
            if self.crossed
            else "Waiting for downward rim crossing"
        )
        return made

    def _judge(self, ball, hoop, frame_step=1):
        if self.cooldown:
            self.cooldown = max(0, self.cooldown - frame_step)
            return False
        # The timeout starts at crossing, not at the beginning of ball tracking.
        self.age = self.age + frame_step if self.crossed else 0
        if hoop is None:
            self.reset()
            return False
        if ball is None:
            self.missing += frame_step
            if self.missing > self.max_gap_frames or (
                self.crossed and self.age > self.confirmation_frames
            ):
                self.reset()
            return False  # Never score using an extrapolated position.
        x, y = (ball[0] + ball[2]) / 2, (ball[1] + ball[3]) / 2
        left, top, right, bottom = hoop
        width = right - left
        margin = (ball[2] - ball[0]) * 0.25
        if self.missing and self.previous is not None:
            px, py = self.previous
            if abs(x - px) > width or abs(y - py) > 2 * (bottom - top):
                self.previous, self.crossed = None, False
        self.missing = 0
        if self.crossed and (
            self.age > self.confirmation_frames
            or not left - margin <= x <= right + margin
        ):
            self.crossed = False
        if self.previous is not None:
            px, py = self.previous
            if py < top <= y and y > py:
                crossing_x = px + (x - px) * (top - py) / (y - py)
                self.crossed = left - margin <= crossing_x <= right + margin
                self.age = 0
                self.lowest_y = y if self.crossed else None
            # Compare with the lowest observation to reject gradual upward bounces.
            if (
                self.crossed
                and self.lowest_y is not None
                and y < self.lowest_y - max(1, (ball[3] - ball[1]) * 0.25)
            ):
                self.crossed = False
            if self.crossed:
                self.lowest_y = max(
                    y, self.lowest_y if self.lowest_y is not None else y
                )
            if self.crossed and top <= py and y > bottom and left <= x <= right:
                self.reset()
                self.cooldown = self.confirmation_frames
                return True
        self.previous = (x, y)
        return False

    def find_hoop(self, frames):
        return find_hoop(self, frames)

    def annotate(self, frame, seconds):
        return annotate(self, frame, seconds)


if __name__ == "__main__":
    from basketball.shot_cli import main

    main(ShotDetector)
