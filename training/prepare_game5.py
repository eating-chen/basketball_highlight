"""Import G05 ranges, preserve prior splits and audit frozen four-game predictions."""

import csv
import re
from pathlib import Path

from basketball.json_io import read_json
from basketball.json_io import write_json as write
from basketball.r2_common import FPS, FRAME_BYTES
from evaluate_highlights import evaluate
from training.event_split import blocks

SOURCE = Path("data/20261130/20261130-2.MP4")
CACHE = Path("output/full_game5")
COUNT = 84770


def read_ranges(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(
            r"(\d+)\.\s*(\d+):([0-5]\d)\s*[-–]\s*(\d+):([0-5]\d)", line.strip()
        )
        if not m:
            raise ValueError(line)
        i, a, b, c, d = map(int, m.groups())
        start, end = a * 60 + b, c * 60 + d
        previous = events[-1]["end"] if events else 0
        if i != len(events) + 1 or not previous <= start < end <= COUNT / FPS:
            raise ValueError(line)
        events.append(
            dict(id=i, start=start, end=end, range=f"{a:02}:{b:02}–{c:02}:{d:02}")
        )
    if len(events) != 30:
        raise ValueError("Expected 30 G05 ranges")
    return events


def prepare_split(root: Path) -> None:
    events = read_ranges(SOURCE.with_suffix(".txt").read_text())
    spans = blocks(events, COUNT / FPS, 4, 47, test_target=5)
    from basketball.r2_pipeline import crop as prepare_crop

    prepare_crop(SOURCE, CACHE)
    crop = read_json(CACHE / "crop.json")
    if (
        Path(crop["source"]).resolve() != SOURCE.resolve()
        or crop["mtime"] != SOURCE.stat().st_mtime_ns
        or (CACHE / "frames.rgb").stat().st_size != COUNT * FRAME_BYTES
    ):
        raise ValueError("Invalid G05 crop cache")
    truth = dict(
        source=str(SOURCE),
        events=events,
        annotation_basis="30 supplied ranges, assumed complete for negative sampling",
    )

    write(root / (SOURCE.stem + "_made_ranges.json"), truth)
    write(root / "G05_split.json", spans)
    if not (CACHE / "scan.json").exists():
        return
    scan = read_json(CACHE / "scan.json")
    if any(scan[k] != v for k, v in crop.items()):
        raise ValueError("Prediction cache does not match source")
    if "events" not in scan:
        from basketball.r2_render import manifest

        if "4" not in scan["weights"]:
            raise ValueError("G05 evaluation requires frozen G04 predictions")
        scan = manifest(scan, "4")
    report = evaluate(truth, scan)
    write(root / "G05_before_training.json", report)
    print(
        "Frozen G04 model:",
        {k: report[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
    )


def export_splits(root, paths):
    with (root / "five_game_splits.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["game", "source", "id", "range", "split", "block_start_s", "block_end_s"]
        )
        for path in paths:
            key = path.stem.split("_")[0]
            source = read_json(root / f"{key}.json")["truth"]["source"]
            for span in read_json(path):
                role = "dev" if span["role"] == "val" else span["role"]
                for e in span["events"]:
                    writer.writerow(
                        [
                            key,
                            source,
                            e["id"],
                            e["range"],
                            role,
                            span["start"],
                            span["end"],
                        ]
                    )
