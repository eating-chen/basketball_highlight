"""Rebuild 10-bit fixed-camera crops at even chroma coordinates, separately from old caches."""

import json
from pathlib import Path

import numpy as np

from basketball.json_io import write_json as write
from basketball.r2_common import (
    CROP_SIZE,
    FPS,
    FRAME_BYTES,
    FRAME_SHAPE,
    WINDOW_FRAMES,
    find_peaks,
    motion_curve,
    window_start,
)
from basketball.video_io import decode_crop
from evaluate_highlights import evaluate
from training import prepare_game5 as fifth
from training import video_tuning as vt
from training.event_split import blocks, train_windows

COUNTS = [152956, 47656, 152954, 152958, fifth.COUNT]
FOLDERS = [f"even_crops/G0{i}" for i in (1, 2, 3)] + ["G04_scan", fifth.CACHE.name]


def decode(i):
    source = (
        Path("data/20261130/20261130-1.MP4")
        if i == 4
        else Path(f"data/20261207-{i}.MP4")
    )
    path = Path("output") / FOLDERS[i - 1] / "frames.rgb"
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


FOUR = Path("output/game4_paired")
SOURCE = Path("data/20261130/20261130-1.MP4")
ROOT = Path("output/even_training")


def split_path(g):
    return {4: FOUR, 5: ROOT}.get(g, vt.BASE) / f"G0{g}_split.json"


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
            source = SOURCE if g == 4 else Path(f"data/20261207-{g}.MP4")
            truth = vt.read(source.with_name(source.stem + "_made_ranges.json"))
            split_path(g).parent.mkdir(exist_ok=True, parents=True)
            write(
                split_path(g),
                blocks(
                    truth["events"], COUNTS[g - 1] / FPS, [12, 3, 8, 8][g - 1], 42 + g
                ),
            )
    key = f"G0{g}"
    spans = vt.read(split_path(g))
    roles = {
        role: [e for b in spans if b["role"] == role for e in b["events"]]
        for role in ["train", "val"]
    }
    source = str({4: SOURCE, 5: fifth.SOURCE}.get(g, f"data/20261207-{g}.MP4"))
    count = COUNTS[g - 1]
    raw = np.memmap(
        Path("output") / FOLDERS[g - 1] / "frames.rgb",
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
        from training.scan_r2plus1d import annotations

        misses = [
            e
            for e in annotations()[1]
            if e["label"] == "miss"
            and any(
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
    print(key, "gate", gate, "training", len(train), "val", len(queries), flush=True)
    write(
        ROOT / (key + ".json"),
        dict(
            gate=gate,
            train_coverage=coverage,
            train=train,
            val=queries,
            truth=dict(source=source, events=roles["val"]),
        ),
    )


if __name__ == "__main__":
    for i in (2, 1, 3):
        decode(i)
