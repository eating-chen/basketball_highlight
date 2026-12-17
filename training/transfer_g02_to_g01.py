"""Frozen G02 -> G01 trial. From repository root, run after scan_r2plus1d.py."""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np

from basketball.json_io import write_json
from basketball.r2_common import FRAME_BYTES, FRAME_SHAPE, WINDOW_FRAMES, window_start
from basketball.video_io import rgb_crop_command
from evaluate_highlights import evaluate, write_scan_csv
from training import scan_r2plus1d as base

OUT = Path("output/G01_transfer")
SOURCE = Path("data/20261207-1.MP4")
TRUTH = Path("data/20261207-1_made_ranges.json")
COUNT = 152956
BYTES = FRAME_BYTES
RAW = OUT / "frames.rgb"


def save(name, data):
    write_json(OUT / name, data)


def prototypes():
    _, labels = base.annotations()
    with np.load(base.ROOT / "features.npz") as train:
        x = train["features"][: len(labels)]
        starts = train["starts"][: len(labels)]
        if len(labels) != 27 or any(
            not round(e["start"] * base.FPS)
            <= s
            <= round(e["end"] * base.FPS) - WINDOW_FRAMES
            for e, s in zip(labels, starts, strict=True)
        ):
            raise ValueError("Unexpected G02 training cache. Rerun scan_r2plus1d.py.")
        return {
            k: x[[e["label"] == k for e in labels]].mean(0) for k in ("made", "miss")
        }


def margin(x, means):
    return float(np.sum((x - means["miss"]) ** 2) - np.sum((x - means["made"]) ** 2))


def decode():
    if not RAW.exists():
        cmd = rgb_crop_command(
            SOURCE, "128:128:932:424", RAW, threads=10, filter_threads=1
        )
        subprocess.run(cmd, check=True)


def infer(weights, wait):
    means = prototypes()
    if not wait:
        decode()
    cache = {}
    previous = 0
    last_progress = time.monotonic()
    while True:
        size = RAW.stat().st_size
        n = size // BYTES
        if size > COUNT * BYTES or RAW.stat().st_mtime < SOURCE.stat().st_mtime:
            raise ValueError("Unexpected G01 cache")
        if size != COUNT * BYTES:
            if not wait or time.monotonic() - last_progress > 240:
                raise ValueError("G01 cache incomplete")
            if n - previous < 30000:
                time.sleep(3)
                continue
        frames = np.memmap(RAW, "uint8", "r", shape=(n, *FRAME_SHAPE))
        # Early batches only cache features. Recompute peaks globally at EOF.
        motion = base.motion_curve(frames)
        peaks = base.find_peaks(motion)
        starts = [window_start(i, n) for i in peaks]
        needed = sorted(set(starts) - cache.keys())
        print(f"{n}/{COUNT} frames, {len(peaks)} motion peaks", flush=True)
        if needed:
            cache.update(zip(needed, base.embed(frames, needed, weights), strict=True))
        if n == COUNT:
            break
        previous = n
        last_progress = time.monotonic()
    np.savez(
        OUT / "features.npz",
        peaks=peaks,
        starts=starts,
        features=[cache[s] for s in starts],
        **means,
    )
    scores = ((i, margin(cache[s], means)) for i, s in zip(peaks, starts, strict=True))
    for name, rows in base.prediction_sets(scores, motion, COUNT, "g01").items():
        save(
            name + ".json",
            dict(
                source=str(SOURCE.resolve()),
                events=rows,
                selection="automatic",
                highlight_crop=None,
                protocol="G02 21 made + 6 miss, frozen nearest centroids",
            ),
        )


def report():
    # First access to G01 annotations is after both predictions have been saved.
    truth = base.load(TRUTH)
    if Path(truth["source"]).name != SOURCE.name:
        raise ValueError("Wrong evaluation video")
    truth["source"] = str(SOURCE.resolve())
    reports = []
    for name in ["motion", "r2"]:
        result = evaluate(truth, base.load(OUT / (name + ".json")))
        save(name + "_evaluation.json", result)
        print(
            name,
            {k: result[k] for k in ["tp", "fp", "fn", "precision", "recall", "f1"]},
        )
        reports.append(result)
    write_scan_csv(OUT, truth["events"], reports, transfer=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--wait-for-decoder",
        action="store_true",
        help="Consume a growing G01 frames.rgb",
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    infer(args.weights, args.wait_for_decoder)
    report()
