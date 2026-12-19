"""Prepare five-game training and validation clips from fixed-camera crops."""

import argparse
import json
from pathlib import Path

import numpy as np

from basketball import prepare_game5 as fifth
from basketball.config import INTERIM, PROCESSED, game_source
from basketball.event_split import blocks, train_windows
from basketball.features import (
    CROP_SIZE,
    FPS,
    FRAME_BYTES,
    FRAME_SHAPE,
    WINDOW_FRAMES,
    find_peaks,
    motion_curve,
    window_start,
)
from basketball.game2_annotations import reviewed_misses
from basketball.json_io import read_json
from basketball.json_io import write_json as write
from basketball.modeling.evaluate import evaluate
from basketball.video_io import decode_crop

COUNTS = [152956, 47656, 152954, 152958, fifth.COUNT]
FOLDERS = [INTERIM / f"G0{i}" for i in range(1, 6)]
ROOT = PROCESSED


def decode(i: int) -> None:
    source = game_source(i)
    path = FOLDERS[i - 1] / "frames.rgb"
    x, y = (824, 472) if i == 4 else (932, 424)
    path.parent.mkdir(exist_ok=True, parents=True)
    config = path.with_name("crop.json")
    meta = dict(
        source=str(source),
        mtime=source.stat().st_mtime_ns,
        frames=COUNTS[i - 1],
        roi=[CROP_SIZE, CROP_SIZE, x, y],
    )
    if (
        path.exists()
        and path.stat().st_size == meta["frames"] * FRAME_BYTES
        and path.stat().st_mtime_ns >= meta["mtime"]
        and (not config.exists() or json.loads(config.read_text()) == meta)
    ):
        return
    decode_crop(source, path, config, meta, exact=False, threads=5)
    print("completed", i, flush=True)


def split_path(g: int) -> Path:
    return ROOT / f"G0{g}_split.json"


def extra_negatives(
    g: int, doc: dict, spans: list[dict], motion: np.ndarray
) -> list[list[int]]:
    """Select weaker motion peaks without touching existing samples or dev/test."""
    blocks_train = [s for s in spans if s["role"] == "train"]
    labels = [event for span in blocks_train for event in span["events"]]
    quota = sum(row[2] for row in doc["train"])
    if quota != len(labels):
        raise ValueError("Training samples do not match the split")
    if g == 2:
        labels.extend(reviewed_misses())
    starts = [r[1] for r in doc["train"] + doc["val"]]
    gate = doc["gate"]
    peaks = find_peaks(motion, gate / 2)
    added = []
    for peak in sorted(peaks, key=lambda p: (-motion[p], p)):
        if len(added) == quota:
            break
        if motion[peak] >= gate:
            continue
        start = window_start(peak, len(motion))
        a, b = start / FPS, (start + WINDOW_FRAMES) / FPS
        if not any(s["start"] + 5 <= a and b <= s["end"] - 5 for s in blocks_train):
            continue
        if any(b > e["start"] - 5 and a < e["end"] + 5 for e in labels):
            continue
        if any(abs(start - other) < WINDOW_FRAMES for other in starts):
            continue
        starts.append(start)
        added.append([g, start, 0])
    return added


def _training_proposals(g, count, motion, group, source, positives):
    for gate in range(10, 0, -1):
        candidates = [(g, window_start(i, count), i) for i in find_peaks(motion, gate)]
        proposals = [
            dict(time=p / FPS) for _, a, p in candidates if group(a) == "train"
        ]
        evaluation = evaluate(
            dict(source=source, events=positives),
            dict(source=source, events=proposals),
        )
        if evaluation["recall"] >= 0.90:
            break
    return gate, candidates, evaluation["recall"]


def prepare(g):
    if g == 5:
        fifth.prepare_split(ROOT)
    else:
        decode(g)
        if not split_path(g).exists():
            source = game_source(g)
            truth = read_json(source.with_name(source.stem + "_made_ranges.json"))
            split_path(g).parent.mkdir(exist_ok=True, parents=True)
            write(
                split_path(g),
                blocks(
                    truth["events"], COUNTS[g - 1] / FPS, [12, 3, 8, 8][g - 1], 42 + g
                ),
            )
    key = f"G0{g}"
    spans = read_json(split_path(g))
    roles = {
        role: [e for b in spans if b["role"] == role for e in b["events"]]
        for role in ["train", "val"]
    }
    source = str(game_source(g))
    count = COUNTS[g - 1]
    raw = np.memmap(
        FOLDERS[g - 1] / "frames.rgb",
        "uint8",
        "r",
        shape=(count, *FRAME_SHAPE),
    )
    motion = motion_curve(raw)

    def group(i):
        a, b = i / FPS, (i + WINDOW_FRAMES) / FPS
        for s in spans:
            if s["start"] <= a and b <= s["end"]:
                if s["role"] == "train" and (
                    (s["start"] and a < s["start"] + 5)
                    or (s["end"] < count / FPS and b > s["end"] - 5)
                ):
                    return None
                return s["role"]
        return None

    gate, candidates, coverage = _training_proposals(
        g, count, motion, group, source, roles["train"]
    )
    if g == 5:
        test = [row for row in candidates if group(row[1]) == "test"]
        test_events = [e for b in spans if b["role"] == "test" for e in b["events"]]
        write(
            ROOT / "G05_test.json",
            dict(gate=gate, test=test, truth=dict(source=source, events=test_events)),
        )
    positives = roles["train"]
    misses = []
    if g == 2:
        misses = [
            e
            for e in reviewed_misses()
            if any(
                s["role"] == "train"
                and s["start"] + 5 <= e["start"]
                and e["end"] <= s["end"] - 5
                for s in spans
            )
        ]
    labels = positives + misses
    train = [
        (g, i, int(j < len(positives)))
        for j, i in enumerate(train_windows(raw, labels))
    ]
    queries = []
    for _, a, p in candidates:
        if group(a) == "val":
            queries.append((g, a, p))
        elif group(a) == "train" and all(
            (a + WINDOW_FRAMES) / FPS <= e["start"] - 5 or a / FPS >= e["end"] + 5
            for e in labels
        ):
            train.append((g, a, 0))
    if not all(group(a) == "train" for _, a, _ in train):
        raise ValueError("Training window outside training split")
    if not all(group(a) == "val" for _, a, _ in queries):
        raise ValueError("Validation window outside validation split")
    doc = dict(
        gate=gate,
        train_coverage=coverage,
        train=train,
        val=queries,
        truth=dict(source=source, events=roles["val"]),
    )
    doc["extra_negatives"] = extra_negatives(g, doc, spans, motion)
    print(
        key,
        "gate",
        gate,
        "training",
        len(train),
        "extra",
        len(doc["extra_negatives"]),
        "val",
        len(queries),
        flush=True,
    )
    write(ROOT / (key + ".json"), doc)


def prepare_games(game: int | None = None) -> None:
    ROOT.mkdir(exist_ok=True, parents=True)
    for g in [game] if game else range(1, 6):
        prepare(g)
    if game in (None, 5):
        fifth.export_splits(ROOT, [split_path(i) for i in range(1, 6)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the fixed-camera datasets")
    parser.add_argument("--game", type=int, choices=range(1, 6))
    prepare_games(parser.parse_args().game)
