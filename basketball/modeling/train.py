"""Prepare each game in order with --prepare, then train with --train 5.
Existing time splits are reused. Missing splits use the original per-game seeds.
"""

import argparse
from pathlib import Path

import torch

from basketball.config import CLASSIFIERS, KINETICS_WEIGHTS, training_dir
from basketball.dataset import FOLDERS, ROOT, prepare_games
from basketball.json_io import read_json
from basketball.modeling import train_augmented as aug
from basketball.modeling import video_tuning as vt


def dataset(n: int, *, extra_negatives: bool = False) -> tuple[list, list, dict]:
    if n != 5:
        raise ValueError("Training requires all five games")
    train, val, truth = [], [], {}
    for g in range(1, n + 1):
        key = f"G0{g}"
        doc = read_json(ROOT / (key + ".json"))
        train.extend(doc["train"])
        if extra_negatives:
            extra = doc.get("extra_negatives")
            if extra is None or any(
                game != g or label != 0 for game, _, label in extra
            ):
                raise ValueError(f"{key}: re-run python -m basketball.dataset")
            train.extend(extra)
        val.extend(doc["val"])
        truth[key] = doc["truth"]
    if sum(row[2] for row in train) != 169:
        raise ValueError("Unexpected count of training positives")
    if sum(len(game["events"]) for game in truth.values()) != 35:
        raise ValueError("Unexpected validation event count")
    return train, val, truth


@torch.no_grad()
def pool(net, batch, n):
    net.fc = torch.nn.Identity()
    return torch.cat([net(batch(range(i, min(i + 4, n)))) for i in range(0, n, 4)])


def run(n: int, weights: Path | None, *, extra_negatives: bool = False) -> None:
    train, val, truth = dataset(n, extra_negatives=extra_negatives)
    folder = training_dir(extra_negatives=extra_negatives)
    best_path = CLASSIFIERS["5-extra" if extra_negatives else "5"]
    if best_path.exists() and not any(
        (folder / name).exists() for name in ("summary.json", "resume.pt")
    ):
        raise FileExistsError(f"Back up the existing classifier first: {best_path}")
    folder.mkdir(parents=True, exist_ok=True)
    data = train, val, truth
    initial = folder / "initial.pt"
    folders = FOLDERS
    batch = vt.video_inputs(train + val, folders)
    if not initial.exists():
        if weights is None and KINETICS_WEIGHTS.is_file():
            weights = KINETICS_WEIGHTS
        net = vt.model_for(weights)
        features = pool(net, batch, len(train) + len(val))
        net.fc = torch.nn.Linear(512, 2)
        torch.nn.init.zeros_(net.fc.weight)
        torch.nn.init.zeros_(net.fc.bias)
        vt.probe(net, features[: len(train)], torch.tensor([r[2] for r in train]))
        vt.score(
            "linear", 2, net.fc(features[len(train) :]).detach(), val, truth, out=folder
        )
        aug.save(net.state_dict(), initial)
        del net
    baseline = read_json(folder / "linear_2.json")["summary"]
    if not (folder / "summary.json").exists():
        aug.main(
            folder,
            4,
            3,
            (folder / "resume.pt").exists(),
            data=data,
            folders=folders,
            baseline=baseline,
            initial=initial,
            best_path=best_path,
        )
    net = vt.r2plus1d_18(num_classes=2).eval().to(memory_format=vt.LAYOUT)
    net.load_state_dict(
        torch.load(folder / "pair_1.pt", map_location="cpu", weights_only=True)
    )
    logits = vt.validation_logits(net, batch, len(train), len(val))
    vt.score("replay", 4, logits, val, truth, out=folder)
    if (
        read_json(folder / "replay_4.json")["details"]
        != read_json(folder / "paired_4.json")["details"]
    ):
        raise ValueError("Replayed predictions differ from paired epoch 4")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument(
        "--extra-negatives",
        action="store_true",
        help="Use the extra training negatives with --train 5",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=int, choices=range(1, 6))
    action.add_argument("--train", type=int, choices=(5,))
    args = parser.parse_args()
    if args.extra_negatives and args.train != 5:
        parser.error("--extra-negatives requires --train 5")
    torch.set_num_threads(6)
    if args.prepare:
        prepare_games(args.prepare)
    else:
        run(args.train, args.weights, extra_negatives=args.extra_negatives)


if __name__ == "__main__":
    main()
