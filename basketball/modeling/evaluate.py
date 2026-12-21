"""Compare detected source timestamps with manually annotated scoring ranges."""

import argparse
import csv
import json
import math
from pathlib import Path

from basketball.features import SCORE_THRESHOLD


def evaluate_windows(truth: dict, windows: list, scores: list[float]) -> dict:
    """Report the center of each high-scoring window, suppressing overlapping hits."""
    ranked = sorted(zip(windows, scores, strict=True), key=lambda pair: -pair[1])
    events = []
    for (game, start, end, _), score in ranked:
        if not math.isfinite(score):
            raise ValueError("Non-finite window score")
        center = (start + end) / 2
        if score > SCORE_THRESHOLD and all(
            abs(center - e["time"]) >= end - start for e in events
        ):
            events.append(
                dict(time=center, game=game, start=start, end=end, score=score)
            )
    result = evaluate(truth, dict(source=truth["source"], events=events))
    for row, event in zip(result["rows"][: len(events)], events, strict=True):
        row.update({k: event[k] for k in ("game", "start", "end", "score")})
    return result


def distance(time: float, event: dict) -> float:
    return max(event["start"] - time, 0, time - event["end"])


def evaluate(truth: dict, predictions: dict, tolerance: float = 0) -> dict:
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    if Path(truth["source"]).resolve() != Path(predictions["source"]).resolve():
        raise ValueError(
            "Annotations and predictions must reference the same source video"
        )
    ranges, events = truth["events"], predictions["events"]
    for r in ranges:
        if (
            not all(math.isfinite(r[k]) for k in ("start", "end"))
            or not 0 <= r["start"] <= r["end"]
        ):
            raise ValueError("Invalid ground-truth range")
    if any(not math.isfinite(e["time"]) or e["time"] < 0 for e in events):
        raise ValueError("Invalid prediction time")
    edges = {
        i: sorted(
            (j for j, r in enumerate(ranges) if distance(e["time"], r) <= tolerance),
            key=lambda j: (distance(e["time"], ranges[j]), j),
        )
        for i, e in enumerate(events)
    }
    owners = {}

    def assign(i, seen):
        # Augmenting paths avoid undercounting when annotation ranges overlap.
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in owners or assign(owners[j], seen):
                owners[j] = i
                return True
        return False

    order = sorted(
        range(len(events)),
        key=lambda i: min(
            (distance(events[i]["time"], ranges[j]) for j in edges[i]),
            default=float("inf"),
        ),
    )
    for i in order:
        assign(i, set())
    paired = {i: j for j, i in owners.items()}
    rows = []
    for i, e in enumerate(events):
        nearest = (
            min(range(len(ranges)), key=lambda j: distance(e["time"], ranges[j]))
            if ranges
            else None
        )
        j = paired.get(i, nearest)
        r = ranges[j] if j is not None else None
        rows.append(
            dict(
                status="TP" if i in paired else "FP",
                highlight_number=e.get("highlight_number", i + 1),
                event_id=e.get("id"),
                prediction_time=e["time"],
                truth_id=r["id"] if r else None,
                truth_range=r.get("range", f"{r['start']}-{r['end']}") if r else None,
                distance_to_range=distance(e["time"], r) if r else None,
            )
        )
    for j, r in enumerate(ranges):
        if j not in owners:
            rows.append(
                dict(
                    status="FN",
                    highlight_number=None,
                    event_id=None,
                    prediction_time=None,
                    truth_id=r["id"],
                    truth_range=r.get("range", f"{r['start']}-{r['end']}"),
                    distance_to_range=None,
                )
            )
    tp, fp, fn = len(owners), len(events) - len(owners), len(ranges) - len(owners)
    return dict(
        source=truth["source"],
        tolerance_seconds=tolerance,
        matching="One-to-one maximum-cardinality matching; inclusive range boundaries; source event time only",
        note="FP/FN are timestamp-based provisional classifications, not visual verification. FP truth_id is the nearest range, not a match.",
        ground_truth_count=len(ranges),
        prediction_count=len(events),
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / len(events) if events else None,
        recall=tp / len(ranges) if ranges else None,
        f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        rows=rows,
    )


def validation_metrics(reports: list[dict]) -> dict:
    """Aggregate nonempty validation sets, using zero precision for no predictions."""
    tp, fp, fn = (sum(report[key] for report in reports) for key in ("tp", "fp", "fn"))
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / max(1, tp + fp),
        recall=tp / (tp + fn),
        f1=2 * tp / (2 * tp + fp + fn),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="JSON report; also writes a CSV beside it",
    )
    args = parser.parse_args()
    csv_path = args.out.with_suffix(".csv")
    if args.out.suffix != ".json" or args.out.exists() or csv_path.exists():
        parser.error("Use a new .json output filename (JSON and CSV must not exist)")
    result = evaluate(
        json.loads(args.truth.read_text()),
        json.loads(args.predictions.read_text()),
        args.tolerance,
    )
    result["truth_file"], result["prediction_file"] = (
        str(args.truth),
        str(args.predictions),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "status",
                "highlight_number",
                "event_id",
                "prediction_time",
                "truth_id",
                "truth_range",
                "distance_to_range",
            ],
        )
        writer.writeheader()
        writer.writerows(result["rows"])
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "rows"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
