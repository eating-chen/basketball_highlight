"""Load the basketball YOLO model for automatic hoop localization."""

from pathlib import Path

from basketball.config import HOOP_WEIGHTS
from basketball.modeling.shot_tools import find_hoop


class ShotDetector:
    """Locate the hoop for R(2+1)D inference and training crops."""

    def __init__(self, weights: str | Path = HOOP_WEIGHTS, device: str = "cpu") -> None:
        from ultralytics import YOLO

        if not Path(weights).is_file():
            raise FileNotFoundError(f"Missing basketball hoop weights: {weights}")
        self.model = YOLO(str(weights))
        names = self.model.names
        if [names[i].lower() for i in range(len(names))] != [
            "basketball",
            "basketball hoop",
        ]:
            raise ValueError("Expected avishah3 basketball weights (ball=0, hoop=1)")
        self.device = device

    def find_hoop(self, frames: list) -> list[int] | None:
        return find_hoop(self.model, frames, self.device)
