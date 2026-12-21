"""Project paths relative to the repository root, shared by all CLI entry points."""

from pathlib import Path

RAW = Path("data/raw")
INTERIM = Path("data/interim")
PROCESSED = Path("data/processed")
REPORTS = Path("reports")
MODEL_DIR = Path("models")
HOOP_WEIGHTS = MODEL_DIR / "yolo_hoop.pt"
if not HOOP_WEIGHTS.is_file() and Path("best.pt").is_file():
    HOOP_WEIGHTS = Path("best.pt")
KINETICS_WEIGHTS = MODEL_DIR / "r2plus1d_18-91a641e6.pth"
CLASSIFIERS = {
    "5": MODEL_DIR / "r2plus1d_5.pt",
    "5-extra": MODEL_DIR / "r2plus1d_5_extra.pt",
    "5-tail": MODEL_DIR / "r2plus1d_5_tail.pt",
    "5-extra-tail": MODEL_DIR / "r2plus1d_5_extra_tail.pt",
}


def training_dir(*, extra_negatives: bool = False, extended: bool = False) -> Path:
    folder = "train5_extra" if extra_negatives else "train5"
    return MODEL_DIR / (folder + "_tail" if extended else folder)


def game_source(game: int) -> Path:
    if game in (4, 5):
        return RAW / "20261130" / f"20261130-{game - 3}.MP4"
    if game in (1, 2, 3):
        return RAW / f"20261207-{game}.MP4"
    raise ValueError(f"Unknown game: {game}")
