"""Prepare five-game training and validation clips from fixed-camera crops."""

import argparse
import csv
import json
import random
from math import isclose
from pathlib import Path

import numpy as np

from basketball import prepare_game5 as fifth
from basketball.config import INTERIM, PROCESSED, game_source
from basketball.event_split import MADE_TAIL_SECONDS, blocks, train_windows
from basketball.features import (
    CROP_SIZE,
    FPS,
    FRAME_BYTES,
    FRAME_SHAPE,
    SCORE_THRESHOLD,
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


def _withdrawn(game: int) -> list[dict]:
    if game == 5:
        return []
    source = game_source(game)
    labels = read_json(source.with_name(source.stem + "_made_ranges.json"))
    return labels.get("excluded_training_ranges", [])


def uniform_clips(game: int, role: str) -> list[tuple[int, float, float, int]]:
    """Pair each annotated make with an equally long background clip in its split."""
    if role not in {"train", "val"}:
        raise ValueError("Only train and val clips are used for the probe")
    spans = [s for s in read_json(split_path(game)) if s["role"] == role]
    excluded = _withdrawn(game)
    positives = []
    for span in spans:
        for event in span["events"]:
            if any(e["id"] == event["id"] for e in excluded):
                continue
            start, end = event["start"], event["end"] + MADE_TAIL_SECONDS
            if not span["start"] <= start < end <= span["end"]:
                raise ValueError("Extended annotation outside split")
            positives.append((game, start, end, 1))

    # Use disjoint slots so even the longest possible pairs cannot overlap.
    width = max(end - start for _, start, end, _ in positives)
    slots = []
    for span in spans:
        start = span["start"]
        while start + width <= span["end"]:
            if all(
                start + width <= e["start"] - 5 or start >= e["end"] + 5
                for e in span["events"] + excluded
            ):
                slots.append(start)
            start += width
    starts = random.Random(42 + game).sample(slots, len(positives))
    negatives = [
        (game, t, t + end - start, 0)
        for t, (_, start, end, _) in zip(starts, positives, strict=True)
    ]
    return sorted(positives + negatives)


def mining_windows(game: int, *, step: int = 4) -> list[tuple[int, float, float, None]]:
    """Unlabeled training windows, including room for the review-only tail."""
    if step not in (2, 4):
        raise ValueError("Mining step must be 2 or 4 seconds")
    used = [(a, b) for _, a, b, label in uniform_clips(game, "train") if not label]
    if game == 2:
        used.extend((e["start"], e["end"]) for e in reviewed_misses())
    withdrawn = _withdrawn(game)
    windows = []
    for span in read_json(split_path(game)):
        if span["role"] != "train":
            continue
        start = span["start"]
        while start + 4 + MADE_TAIL_SECONDS <= span["end"]:
            stop = start + 4 + MADE_TAIL_SECONDS
            if all(stop <= a or start >= b for a, b in used) and all(
                stop <= e["start"] - 5 or start >= e["end"] + 5
                for e in span["events"] + withdrawn
            ):
                windows.append((game, start, start + 4, None))
            start += step
    return windows


def uniform_indices(start: float, end: float, frames: int) -> np.ndarray:
    """Sample distinct source frames in [start, end) at the original frame rate."""
    first, stop = round(start * FPS), round(end * FPS)
    if frames < 2 or stop - first < frames:
        raise ValueError("Not enough distinct frames in the time window")
    return np.linspace(first, stop - 1, frames).round().astype(np.int64)


def read_review_rows(
    path: Path, *, dense: bool = False
) -> dict[tuple[int, float, float], tuple[float, str, int | None]]:
    """Validate training review exports before restoring or using decisions."""
    eligible = {
        (f"G{g:02}", a, b): (g, a, b)
        for game in range(1, 6)
        for g, a, b, _ in mining_windows(game, step=2 if dense else 4)
    }
    decisions = {
        "4 秒內有進": 1,
        "沒進 · 彈框": 0,
        "沒進 · 麵包球": 0,
        "沒進 · 傳球或遮擋": 0,
        "沒進 · 其他": 0,
        "只有後 1 秒進": None,
        "看不清楚": None,
        "待確認": None,
    }
    reviewed = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {
            "場次",
            "切分",
            "原片起點秒",
            "原片終點秒",
            "進球分數",
            "人工判斷",
            "48幀編號",
        }
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Expected a train48-review.tsv export")
        for row in reader:
            if None in row or any(row[name] is None for name in required):
                raise ValueError(f"Malformed training review on line {reader.line_num}")
            a, b = float(row["原片起點秒"]), float(row["原片終點秒"])
            key = eligible.get((row["場次"], a, b))
            verdict = row["人工判斷"]
            score = float(row["進球分數"])
            if (
                row["切分"] != "train"
                or key is None
                or key in reviewed
                or verdict not in decisions
                or not 0 <= score <= 1
                or (not dense and score <= SCORE_THRESHOLD)
                or row["48幀編號"] != ",".join(map(str, uniform_indices(a, b, 48)))
            ):
                raise ValueError(
                    f"Invalid or duplicate training review on line {reader.line_num}"
                )
            reviewed[key] = score, verdict, decisions[verdict]
    return reviewed


def read_training_review(
    path: Path,
) -> dict[tuple[int, float, float], tuple[float, int]]:
    """Accept explicit decisions only for the original train-only 48-frame windows."""
    reviewed = {
        key: (score, label)
        for key, (score, _, label) in read_review_rows(path).items()
        if label is not None
    }
    if not reviewed:
        raise ValueError("No confirmed training clips in the review")
    return reviewed


def reviewed_training_ids(
    paired: list, candidates: list, scores: list[float], reviewed: dict
) -> tuple[list[int], list[int], list[int]]:
    """Index the concatenated paired and candidate features for dense review trials."""
    index = {}
    for i, (game, start, end, _) in enumerate(candidates, len(paired)):
        key = game, start, end
        if key in index:
            raise ValueError(f"Duplicate candidate {key}")
        index[key] = i
    if len(candidates) != len(scores):
        raise ValueError("Expected one score per candidate")

    def overlaps(clip, other, margin=0):
        return (
            clip[0] == other[0]
            and clip[1] < other[2] + margin
            and other[1] < clip[2] + margin
        )

    # Keep all reviewed regions out of random draws, including discarded duplicates.
    blocked = []
    made = []
    for key, (score, verdict, label) in reviewed.items():
        if key not in index or not isclose(
            score, scores[index[key] - len(paired)], abs_tol=1e-5
        ):
            raise ValueError(f"Review score or interval no longer matches {key}")
        blocked.append((key, 5 if label == 1 else 0))
        if label == 1:
            made.append(key)
        elif verdict == "只有後 1 秒進":
            game, _, end = key
            tail = (game, end, end + MADE_TAIL_SECONDS)
            blocked.append((tail, 5))
            made.append(tail)

    def safe_background(clip):
        return not any(overlaps(clip, other, margin) for other, margin in blocked)

    positives = [i for i, row in enumerate(paired) if row[3] == 1]
    pool = [i for i, row in enumerate(paired) if row[3] == 0 and safe_background(row)]
    # Prefer the strongest original prediction when two reviewed clips overlap.
    selected, negatives = [], []
    for key in sorted(reviewed, key=lambda k: (-reviewed[k][0], k)):
        label = reviewed[key][2]
        if label is None or any(overlaps(key, other) for other in selected):
            continue
        if label == 0 and any(overlaps(key, other) for other in made):
            continue
        selected.append(key)
        (positives if label else negatives).append(index[key])
    if not negatives:
        raise ValueError("Expected confirmed negatives in the dense training review")

    pool.extend(
        i
        for key, i in index.items()
        if scores[i - len(paired)] <= SCORE_THRESHOLD and safe_background(key)
    )
    return positives, negatives, pool


def validation_windows(game: int) -> tuple[list, dict]:
    return _evaluation_windows(game, "val")


def holdout_windows(game: int) -> tuple[list, dict]:
    return _evaluation_windows(game, "test")


def _evaluation_windows(game: int, role: str) -> tuple[list, dict]:
    """Slide four-second windows at two-second intervals, ignoring event locations."""
    windows, events = [], []
    for span in read_json(split_path(game)):
        if span["role"] != role:
            continue
        events.extend(span["events"])
        start = span["start"]
        while start + 4 <= span["end"]:
            windows.append((game, start, start + 4, None))
            start += 2
    return windows, dict(source=str(game_source(game)), events=events)


def extra_negatives(
    g: int, doc: dict, spans: list[dict], motion: np.ndarray, *, excluded=()
) -> list[list[int]]:
    """Select weaker motion peaks without touching existing samples or dev/test."""
    blocks_train = [s for s in spans if s["role"] == "train"]
    labels = [event for span in blocks_train for event in span["events"]]
    quota = sum(row[2] for row in doc["train"])
    if quota != len(labels):
        raise ValueError("Training samples do not match the split")
    # Keep the original negative quota and never mine a withdrawn annotation.
    quota += len(excluded)
    labels.extend(excluded)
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


def _training_splits(g: int, truth: dict) -> list[dict]:
    """Keep the original grouping and seed when a training label is withdrawn."""
    path = split_path(g)
    excluded = {e["id"] for e in truth.get("excluded_training_ranges", [])}
    if path.exists():
        spans = read_json(path)
        if not excluded:
            return spans
    else:
        events = sorted(
            truth["events"] + truth.get("excluded_training_ranges", []),
            key=lambda e: e["start"],
        )
        spans = blocks(events, COUNTS[g - 1] / FPS, [12, 3, 8, 8][g - 1], 42 + g)
    for span in spans:
        if span["role"] == "train":
            span["events"] = [e for e in span["events"] if e["id"] not in excluded]
    if [e for s in spans for e in s["events"]] != truth["events"]:
        raise ValueError(f"G{g:02}: annotations and split disagree")
    write(path, spans)
    return spans


def prepare(g):
    excluded = []
    if g == 5:
        fifth.prepare_split(ROOT)
        spans = read_json(split_path(g))
    else:
        decode(g)
        source = game_source(g)
        truth = read_json(source.with_name(source.stem + "_made_ranges.json"))
        excluded = truth.get("excluded_training_ranges", [])
        spans = _training_splits(g, truth)
    key = f"G0{g}"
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
    labels = positives + misses + excluded
    # Only the search for made-shot training frames gets an extra second.
    # The split, proposal gates, annotations and negatives keep their original times.
    starts = train_windows(raw, positives, tail_seconds=MADE_TAIL_SECONDS)
    train = [(g, i, 1) for i in starts]
    train.extend((g, i, 0) for i in train_windows(raw, misses))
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
    doc["extra_negatives"] = extra_negatives(g, doc, spans, motion, excluded=excluded)
    doc["made_tail_seconds"] = MADE_TAIL_SECONDS
    original = sorted(positives + excluded, key=lambda e: e["start"])
    doc["original_positive_starts"] = train_windows(raw, original)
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
    paths = [split_path(i) for i in range(1, 6)]
    if all(
        path.is_file() and (ROOT / f"G0{i}.json").is_file()
        for i, path in enumerate(paths, 1)
    ):
        fifth.export_splits(ROOT, paths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the fixed-camera datasets")
    parser.add_argument("--game", type=int, choices=range(1, 6))
    prepare_games(parser.parse_args().game)
