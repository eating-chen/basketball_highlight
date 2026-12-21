"""Compare model5 with the extra-negative classifier on the same validation clips."""

import argparse
import hashlib
from collections.abc import Callable
from pathlib import Path

import torch

from basketball.config import CLASSIFIERS, REPORTS, training_dir
from basketball.dataset import FOLDERS
from basketball.json_io import read_json, write_json
from basketball.modeling import video_tuning as vt
from basketball.modeling.train import dataset


@torch.inference_mode()
def replay(
    val: list, truth: dict, batch: Callable, *, out: Path, extra_negatives: bool
) -> None:
    folder = training_dir(extra_negatives=extra_negatives)
    path = CLASSIFIERS["5-extra" if extra_negatives else "5"]
    name = "retrained" if extra_negatives else "baseline"
    best = read_json(folder / "summary.json")["best"]
    model = vt.r2plus1d_18(num_classes=2).eval().to(memory_format=vt.LAYOUT)
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    logits = vt.validation_logits(model, batch, 0, len(val))
    vt.score(name, best["epoch"], logits, val, truth, out=out)
    result = read_json(out / f"{name}_{best['epoch']}.json")
    original = read_json(folder / f"{best['model']}_{best['epoch']}.json")
    if result["details"] != original["details"]:
        raise ValueError(f"Replay differs from training for {name}")
    probs = logits.softmax(dim=1)[:, 1].tolist()
    write_json(
        out / f"{name}_scores.json",
        dict(
            weights=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            summary=result["summary"],
            rows=[[*r, p] for r, p in zip(val, probs, strict=True)],
        ),
    )


def main() -> None:
    torch.set_num_threads(6)
    _, val, truth = dataset(5, original_windows=True)
    if len(val) != 232:
        raise ValueError("Unexpected five-game validation size")
    batch = vt.video_inputs(val, FOLDERS)
    out = REPORTS / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    for extra in (False, True):
        replay(val, truth, batch, out=out, extra_negatives=extra)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    # Existing five-game comparison commands may still specify this flag.
    parser.add_argument("--extra-negatives", action="store_true", help=argparse.SUPPRESS)
    parser.parse_args()
    main()
