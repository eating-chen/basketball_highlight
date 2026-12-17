"""Direct two-class R(2+1)D training using the existing G01-G03 split."""

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from basketball.json_io import read_json as read
from basketball.r2_common import (
    FPS,
    FRAME_SHAPE,
    SCORE_THRESHOLD,
    WINDOW_FRAMES,
    sample_window,
)
from evaluate_highlights import evaluate, validation_metrics

BASE = Path("output/game3_experiment")
OUT = Path("output/video_tuning")

FOLDERS = ["G01_transfer", "G02_scan", "G03_scan"]
WEIGHTS = R2Plus1D_18_Weights.KINETICS400_V1
LAYOUT = torch.channels_last_3d


def dataset():
    train, val, truth = [], [], {}
    for i, folder in enumerate(FOLDERS, 1):
        game = f"G0{i}"
        spans = read(BASE / f"{game}_split.json")
        truth[game] = dict(
            source=f"data/20261207-{i}.MP4",
            events=[e for s in spans if s["role"] == "val" for e in s["events"]],
        )

        def within(start, role):
            return any(
                s["role"] == role
                and s["start"] <= start / FPS
                and (start + WINDOW_FRAMES) / FPS <= s["end"]
                for s in spans
            )

        for e in read(BASE / f"{game}_training.json"):
            if not (within(e["frame"], "train")):
                raise ValueError("Training window outside training split")
            train.append((i, e["frame"], int(e["label"] == "made")))
        with np.load(Path("output") / folder / "features.npz") as z:
            peaks = z["peaks"]
            for p, a in zip(peaks, z["starts"][-len(peaks) :], strict=True):
                if within(int(a), "val"):
                    val.append((i, int(a), int(p)))
    if not (len(train) == 317 and sum((r[2] for r in train)) == 108):
        raise ValueError("Unexpected training split")
    if not (len(val) == 103 and sum((len(t["events"]) for t in truth.values())) == 23):
        raise ValueError("Unexpected validation split")
    return train, val, truth


def model_for(path):
    torch.manual_seed(42)
    if path:
        if not hashlib.sha256(path.read_bytes()).hexdigest().startswith("91a641e6"):
            raise ValueError("Unexpected Kinetics checkpoint")
        model = r2plus1d_18()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    else:
        model = r2plus1d_18(weights=WEIGHTS)
    model.fc = nn.Linear(512, 2)
    nn.init.zeros_(model.fc.weight)
    nn.init.zeros_(model.fc.bias)
    return model.eval().to(memory_format=LAYOUT)


def video_inputs(rows, folders=None):
    files = [
        np.memmap(Path("output") / folder / "frames.rgb", "uint8", "r").reshape(
            -1, *FRAME_SHAPE
        )
        for folder in (folders or FOLDERS)
    ]
    transform = WEIGHTS.transforms()

    def batch(ids):
        clips = [files[g - 1][sample_window(a)] for g, a, _ in (rows[j] for j in ids)]
        return transform(
            torch.from_numpy(np.stack(clips)).permute(0, 1, 4, 2, 3)
        ).contiguous(memory_format=LAYOUT)

    return batch


@torch.no_grad()
def cache_features(model, rows):
    batch = video_inputs(rows)
    prefix = nn.Sequential(model.stem, model.layer1, model.layer2, model.layer3)
    start = time.time()
    parts, vecs = [], []
    for i in range(0, len(rows), 4):
        x = batch(range(i, min(i + 4, len(rows))))
        z = prefix(x)
        parts.append(z)
        vecs.append(model.avgpool(model.layer4(z)).flatten(1))
        if i % 60 == 0:
            print(
                "feature cache", i, len(rows), round(time.time() - start, 1), flush=True
            )
    torch.save(
        dict(rows=rows, layer3=torch.cat(parts), pooled=torch.cat(vecs)),
        OUT / "features.pt",
    )
    print("cached", round(time.time() - start, 1), flush=True)


@torch.inference_mode()
def validation_logits(
    model: nn.Module, batch: Callable, start: int, count: int
) -> torch.Tensor:
    """Evaluate the contiguous validation rows, including the last partial batch."""
    stop = start + count
    return torch.cat(
        [model(batch(range(i, min(i + 4, stop)))) for i in range(start, stop, 4)]
    )


def score(
    name: str,
    epoch: int,
    logits: torch.Tensor,
    val: list,
    truth: dict,
    *,
    out: Path = OUT,
) -> dict:
    if not (torch.isfinite(logits).all()):
        raise ValueError("Non-finite validation logits")
    probs = logits.softmax(dim=1)[:, 1].tolist()
    details = {}
    for game, t in truth.items():
        events = [
            dict(id=f"{game}_{p}", time=p / FPS, score=prob)
            for (g, a, p), prob in zip(val, probs, strict=True)
            if game == f"G0{g}" and prob > SCORE_THRESHOLD
        ]
        details[game] = evaluate(t, dict(source=t["source"], events=events))
    row = dict(
        model=name,
        epoch=epoch,
        **validation_metrics(list(details.values())),
    )
    (out / f"{name}_{epoch}.json").write_text(
        json.dumps(dict(summary=row, details=details), indent=2)
    )
    print(row, flush=True)
    return row


def probe(model, features, y):
    # Fit a single affine head with L2 regularization, then fold scaling into fc.
    mean = features.mean(0)
    std = features.std(0, unbiased=False).clamp_min(1e-5)
    x = (features - mean) / std
    head = model.fc
    opt = torch.optim.LBFGS(
        head.parameters(), max_iter=100, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(
            head(x), y
        ) + 0.5 * head.weight.square().sum() / len(y)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        raw = head(x)
        head.weight.div_(std)
        head.bias.sub_(head.weight @ mean)
        torch.testing.assert_close(head(features), raw, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    from training.finetune import main

    main()
