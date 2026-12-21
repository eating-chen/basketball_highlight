"""Video inputs, linear probe and event scoring for R(2+1)D-18."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from basketball.features import (
    FPS,
    FRAME_SHAPE,
    SCORE_THRESHOLD,
    sample_window,
)
from basketball.modeling.evaluate import evaluate, validation_metrics

WEIGHTS = R2Plus1D_18_Weights.KINETICS400_V1
LAYOUT = torch.channels_last_3d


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


def video_inputs(rows, folders, *, sample=sample_window):
    files = [
        np.memmap(folder / "frames.rgb", "uint8", "r").reshape(-1, *FRAME_SHAPE)
        for folder in folders
    ]
    transform = WEIGHTS.transforms()

    def batch(ids):
        clips = [files[g - 1][sample(a)] for g, a, _ in (rows[j] for j in ids)]
        return transform(
            torch.from_numpy(np.stack(clips)).permute(0, 1, 4, 2, 3)
        ).contiguous(memory_format=LAYOUT)

    return batch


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
    out: Path,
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
