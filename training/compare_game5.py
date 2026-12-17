"""Replay each selected checkpoint against the same five-game dev candidates."""

import argparse
import csv

import torch

from evaluate_highlights import validation_metrics
from train_even import FOLDERS, ROOT, dataset, vt


@torch.inference_mode()
def replay(n, val, truth, batch, *, out=vt.OUT):
    folder = ROOT / f"train{n}"
    best = vt.read(folder / "summary.json")["best"]
    model = vt.r2plus1d_18(num_classes=2).eval().to(memory_format=vt.LAYOUT)
    model.load_state_dict(
        torch.load(folder / "best.pt", weights_only=True, map_location="cpu")
    )
    logits = vt.validation_logits(model, batch, 0, len(val))
    vt.score(f"train{n}", best["epoch"], logits, val, truth, out=out)
    result = vt.read(out / f"train{n}_{best['epoch']}.json")
    original = vt.read(folder / f"{best['model']}_{best['epoch']}.json")
    for game, report in original["details"].items():
        if result["details"][game] != report:
            raise ValueError(f"Replay differs for {game}")
    return result


def main(baseline_only):
    torch.set_num_threads(6)
    out = ROOT / "five_game_dev"
    out.mkdir(exist_ok=True)
    _, val, truth = dataset(5)
    if len(val) != 232:
        raise ValueError("Unexpected five-game validation size")
    batch = vt.video_inputs(val, FOLDERS)
    rows = []
    for n in [4] if baseline_only else [4, 5]:
        result = replay(n, val, truth, batch, out=out)
        details = result["details"]
        for label, games in [
            ("all", list(details)),
            ("G01-G04", list(details)[:4]),
            *((k, [k]) for k in details),
        ]:
            rows.append(
                dict(
                    train_games=n,
                    epoch=result["summary"]["epoch"],
                    dev=label,
                    **validation_metrics([details[game] for game in games]),
                )
            )
    if not baseline_only:
        with (out / "comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-only", action="store_true")
    main(parser.parse_args().baseline_only)
