"""G02 fixed-camera experiment. Run from project root with uv run --extra detection python scan_r2plus1d.py."""

import argparse
import hashlib
import subprocess
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from basketball.json_io import read_json as load
from basketball.json_io import write_json

# Fixed G02 framing and constant frame rate. One sample covers ~1 second.
from basketball.r2_common import (
    FPS,
    FRAME_BYTES,
    FRAME_SHAPE,
    HALF_WINDOW,
    WINDOW_FRAMES,
    find_peaks,
    motion_curve,
    sample_window,
    window_start,
)
from basketball.video_io import rgb_crop_command
from evaluate_highlights import evaluate, write_scan_summary

FRAME_COUNT = 47656
ROOT = Path("output/G02_scan")
SOURCE = Path("data/20261207-2.MP4")
MISSES = Path("data/20261207-2_confirmed_misses.json")
TRUTH = Path("data/20261207-2_made_ranges.json")


def save(name, value):
    write_json(ROOT / name, value)


def annotations():
    truth, misses = load(TRUTH), load(MISSES)
    for doc in (truth, misses):
        if Path(doc["source"]).name != SOURCE.name:
            raise ValueError("Wrong annotation source")
    truth["source"] = str(SOURCE.resolve())
    labels = [dict(e, label="made") for e in truth["events"]]
    for e in misses["events"]:
        # Match the reviewed dataset, keeping a buffer before the next make.
        end = min(
            [e["review_end"]]
            + [r["start"] - 0.25 for r in truth["events"] if r["start"] > e["time"]]
        )
        labels.append(dict(e, start=e["review_start"], end=end))
    return truth, labels


def decode():
    ROOT.mkdir(parents=True, exist_ok=True)
    raw = ROOT / "frames.rgb"
    if not raw.exists():
        cmd = rgb_crop_command(SOURCE, "128:128:932:424", raw, threads=7)
        subprocess.run(cmd, check=True)
    if (
        raw.stat().st_size != FRAME_COUNT * FRAME_BYTES
        or raw.stat().st_mtime < SOURCE.stat().st_mtime
    ):
        raise ValueError(
            "Incomplete or stale G02 crop cache. Move frames.rgb aside and retry."
        )
    return np.memmap(raw, "uint8", "r", shape=(FRAME_COUNT, *FRAME_SHAPE))


def windows(motion, labels):
    starts = []
    for e in labels:
        a, b = round(e["start"] * FPS), round(e["end"] * FPS)
        if not 0 <= a <= b - WINDOW_FRAMES or b > len(motion):
            raise ValueError(e)
        peak = a + motion[a:b].argmax()
        starts.append(int(np.clip(peak - HALF_WINDOW, a, b - WINDOW_FRAMES)))
    return starts


@torch.inference_mode()
def embed(frames, starts, checkpoint):
    torch.set_num_threads(4)
    weights = R2Plus1D_18_Weights.KINETICS400_V1
    if checkpoint:
        if (
            not hashlib.sha256(checkpoint.read_bytes())
            .hexdigest()
            .startswith("91a641e6")
        ):
            raise ValueError("Expected official R(2+1)D-18 Kinetics-400 weights")
        model = r2plus1d_18()
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
    else:
        model = r2plus1d_18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    transform = weights.transforms()
    output = []
    for i in range(0, len(starts), 4):
        batch = np.stack([frames[sample_window(j)] for j in starts[i : i + 4]])
        x = transform(torch.from_numpy(batch).permute(0, 1, 4, 2, 3))
        output.append(torch.nn.functional.normalize(model(x)).numpy())
        if i % 40 == 0:
            print(f"Embedding {i + len(batch)}/{len(starts)}", flush=True)
    return np.concatenate(output)


def classify(t, x, train, labels):
    # Exclude labels within five seconds of the query window, including
    # neighboring attempts connected by gaps <=5 s.
    left, right = t - 0.51, t + 0.51
    while True:
        previous = left, right
        for e in labels:
            if e["end"] >= left - 5 and e["start"] <= right + 5:
                left, right = min(left, e["start"]), max(right, e["end"])
        if previous == (left, right):
            break
    distances = {}
    for name in ["made", "miss"]:
        keep = [
            i
            for i, e in enumerate(labels)
            if e["label"] == name and (e["end"] < left - 5 or e["start"] > right + 5)
        ]
        if not keep:
            raise ValueError("Insufficient labels outside excluded time block")
        distances[name] = float(np.sum((train[keep].mean(0) - x) ** 2))
    return distances["miss"] - distances["made"]


def prediction_sets(
    scores: Iterable[tuple[int, float]],
    motion: np.ndarray,
    frame_count: int,
    prefix: str,
) -> dict[str, list[dict]]:
    """Keep all motion peaks for comparison and positive margins for R2."""
    events = []
    for peak, margin in scores:
        t = peak / FPS
        start = max(0, min(t - 8, frame_count / FPS - 10))
        events.append(
            dict(
                id=f"{prefix}_{peak}",
                time=t,
                start=start,
                end=start + 10,
                label="candidate",
                motion=float(motion[peak]),
                margin=margin,
            )
        )
    return {"motion": events, "r2": [e for e in events if e["margin"] > 0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", type=Path, help="Optional official 91a641e6 checkpoint"
    )
    args = parser.parse_args()
    frames = decode()
    motion = motion_curve(frames)
    peaks = find_peaks(motion)
    print(len(frames), "frames,", len(peaks), "motion candidates", flush=True)
    truth, labels = annotations()
    starts = windows(motion, labels) + [window_start(i, len(frames)) for i in peaks]
    features = embed(frames, starts, args.weights)
    np.savez(ROOT / "features.npz", features=features, starts=starts, peaks=peaks)
    train = features[: len(labels)]
    scores = (
        (i, classify(i / FPS, x, train, labels))
        for i, x in zip(peaks, features[len(labels) :])
    )
    for name, rows in prediction_sets(scores, motion, len(frames), "r2").items():
        predictions = dict(
            source=str(SOURCE.resolve()),
            events=rows,
            highlight_crop=None,
            selection="automatic",
            protocol="G02 local temporal exclusion, no background class",
        )
        save(name + ".json", predictions)
        report = evaluate(truth, predictions)
        save(name + "_evaluation.json", report)
        print(
            name,
            {k: report[k] for k in ["tp", "fp", "fn", "precision", "recall", "f1"]},
            flush=True,
        )

    write_scan_summary(ROOT, TRUTH)


if __name__ == "__main__":
    main()
