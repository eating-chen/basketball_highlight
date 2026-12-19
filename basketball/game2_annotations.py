"""Reviewed G02 misses for classifier training."""

from pathlib import Path

from basketball.config import game_source
from basketball.json_io import read_json

SOURCE = game_source(2)
MISSES = SOURCE.with_name(SOURCE.stem + "_confirmed_misses.json")
TRUTH = SOURCE.with_name(SOURCE.stem + "_made_ranges.json")


def reviewed_misses() -> list[dict]:
    """Load G02 labels, clipping each reviewed miss before the next make."""
    truth, misses = read_json(TRUTH), read_json(MISSES)
    for doc in (truth, misses):
        if Path(doc["source"]).name != SOURCE.name:
            raise ValueError("Wrong annotation source")
    labels = []
    for e in misses["events"]:
        if e["label"] != "miss":
            continue
        end = min(
            [e["review_end"]]
            + [r["start"] - 0.25 for r in truth["events"] if r["start"] > e["time"]]
        )
        labels.append(dict(e, start=e["review_start"], end=end))
    return labels
