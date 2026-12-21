"""Fine-tune the video classifier with clip-consistent augmentation and event F1."""

import csv
import json
import time
from collections.abc import Callable
from copy import deepcopy

import torch
from torch import nn
from torchvision.models.video import r2plus1d_18

from basketball.modeling import video_tuning as vt


def augment(x, generator, flipped=None):
    # Same parameters for all 16 frames to preserve motion and avoid flicker.
    def draw():
        return torch.rand((len(x), 1, 1, 1, 1), generator=generator)

    # Preserve the RNG sequence used by existing checkpoints, even for paired flips.
    mask = draw() < 0.5
    if flipped is not None:
        mask = flipped.reshape(-1, 1, 1, 1, 1)
    x = torch.where(mask, x.flip(-1), x)
    # Contrast around the pretrained mean and a small brightness shift.
    x = x * (0.90 + 0.20 * draw()) + (draw() - 0.5) * 0.30
    return x.contiguous(memory_format=vt.LAYOUT)


def save(state, dest):
    tmp = dest.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(dest)


def paired_mask(idx, epoch):
    # Two consecutive shuffled passes form one complete original + mirror set.
    return (idx + epoch) % 2 == 0


def _restore_checkpoint(state_path, model, opt, gen):
    checkpoint = torch.load(state_path, weights_only=True, map_location="cpu")
    if not checkpoint.get("paired", False):
        raise ValueError("Cannot change flip strategy while resuming")
    model.load_state_dict(checkpoint["model"])
    opt.load_state_dict(checkpoint["opt"])
    gen.set_state(checkpoint["rng"])
    history, best = checkpoint["history"], checkpoint["best"]
    return history, best


def _train_epoch(model, opt, batch, labels, gen, epoch, start):
    model.train()
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm3d):
            layer.eval()
    total = 0.0
    for i, idx in enumerate(torch.randperm(len(labels), generator=gen).split(4)):
        opt.zero_grad(set_to_none=True)
        flips = paired_mask(idx, epoch)
        loss = nn.functional.cross_entropy(
            model(augment(batch(idx.tolist()), gen, flips)), labels[idx]
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        total += float(loss.detach()) * len(idx)
        if i % 20 == 0:
            print(
                "epoch",
                epoch,
                "batch",
                i + 1,
                "/",
                (len(labels) + 3) // 4,
                round(time.monotonic() - start),
                "s",
                flush=True,
            )
    return total / len(labels)


def _save_training_state(out, model, opt, gen, history, best):
    save(
        dict(
            model=model.state_dict(),
            opt=opt.state_dict(),
            rng=gen.get_state(),
            paired=True,
            history=history,
            best=best,
        ),
        out / "resume.pt",
    )
    with (out / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[-1]))
        writer.writeheader()
        writer.writerows(history)


def main(
    out,
    last,
    patience,
    resume,
    *,
    data,
    folders,
    baseline,
    initial,
    best_path,
):
    torch.set_num_threads(6)
    torch.manual_seed(43)
    out.mkdir(parents=True, exist_ok=True)
    train, val, truth = data
    batch = vt.video_inputs(train + val, folders)
    labels = torch.tensor([e[2] for e in train])
    model = r2plus1d_18(num_classes=2).to(memory_format=vt.LAYOUT)
    model.load_state_dict(torch.load(initial, weights_only=True, map_location="cpu"))
    # Reset AdamW moments (the earlier checkpoint contains only model weights).
    opt = torch.optim.AdamW(
        [
            dict(
                params=[
                    p for k, p in model.named_parameters() if not k.startswith("fc.")
                ],
                lr=2e-6,
            ),
            dict(params=model.fc.parameters(), lr=5e-5),
        ],
        weight_decay=0.01,
    )
    gen = torch.Generator().manual_seed(43)
    history = [baseline]
    best = baseline
    state_path = out / "resume.pt"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    if resume:
        if not best_path.is_file():
            raise FileNotFoundError(f"Missing best classifier for resume: {best_path}")
        history, best = _restore_checkpoint(state_path, model, opt, gen)
    else:
        if state_path.exists() or best_path.exists():
            raise FileExistsError(
                "Found existing training outputs without a usable resume checkpoint"
            )
        save(model.state_dict(), best_path)
    start = time.monotonic()
    for epoch in range(history[-1]["epoch"] + 1, last + 1):
        if epoch - 1 - best["epoch"] >= patience and epoch % 2 == 1:
            break
        loss = _train_epoch(model, opt, batch, labels, gen, epoch, start)
        model.eval()
        logits = vt.validation_logits(model, batch, len(train), len(val))
        row = vt.score("paired", epoch, logits, val, truth, out=out)
        row["loss"] = loss
        history.append(row)
        if row["f1"] > best["f1"]:
            best = row
            save(model.state_dict(), best_path)
        if epoch % 2 == 0:
            save(model.state_dict(), out / f"pair_{(epoch - 2) // 2}.pt")
        _save_training_state(out, model, opt, gen, history, best)
        print("best epoch", best["epoch"], "stale", epoch - best["epoch"], flush=True)
    reason = (
        "early_stopping"
        if history[-1]["epoch"] - best["epoch"] >= patience
        else "max_epoch"
    )
    summary = dict(
        best=best,
        last_epoch=history[-1]["epoch"],
        patience=patience,
        max_epoch=last,
        stop=reason,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


class TemporalTail(nn.Module):
    """Replay only the trainable end of R(2+1)D-18 from frozen activations."""

    def __init__(self, net: nn.Module, head: nn.Module) -> None:
        super().__init__()
        final = net.layer4[1].conv2
        self.temporal = deepcopy(final[0][3]).float()
        self.norm = deepcopy(final[1]).requires_grad_(False)
        self.fc = deepcopy(head)
        self.eval()  # Keep the original BatchNorm statistics throughout training.

    def forward(self, features: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            x = self.temporal(features)
        x = (self.norm(x) + residual).relu()
        return self.fc(nn.functional.adaptive_avg_pool3d(x, 1).flatten(1).float())


def focal_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Two-class softmax focal loss with gamma=2 and no class weighting."""
    ce = nn.functional.cross_entropy(logits, labels, reduction="none")
    # exp(-ce) is the probability of the true class. Keep its gradient.
    one_minus_pt = -torch.expm1(-ce)
    return (one_minus_pt.square() * ce).mean()


def fit_temporal(
    net: nn.Module,
    head: nn.Module,
    batch: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    train_ids: torch.Tensor,
    labels: torch.Tensor,
    seed: int,
    *,
    epochs: int,
    focal: bool = False,
    should_stop: Callable[[nn.Module, int, float], bool] | None = None,
) -> TemporalTail:
    """Train for a fixed number of epochs unless validation requests early stopping."""
    tail = TemporalTail(net, head)
    criterion = focal_loss if focal else nn.functional.cross_entropy
    optimizer = torch.optim.AdamW(
        [
            dict(params=tail.temporal.parameters(), lr=2e-6),
            dict(params=tail.fc.parameters(), lr=5e-5),
        ],
        weight_decay=0.01,
    )
    generator = torch.Generator().manual_seed(seed)
    for epoch in range(epochs + 1):
        loss_sum = 0.0
        if epoch:
            for idx in torch.randperm(len(labels), generator=generator).split(8):
                optimizer.zero_grad(set_to_none=True)
                logits = tail(*batch(train_ids[idx]))
                loss = criterion(logits, labels[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(
                    tail.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                loss_sum += loss.item() * len(idx)
        if should_stop and should_stop(tail, epoch, loss_sum / len(labels)):
            break
    return tail


def tune_temporal(
    net: nn.Module,
    head: nn.Module,
    batch: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    train_ids: torch.Tensor,
    labels: torch.Tensor,
    seed: int,
    evaluate: Callable[[nn.Module], dict],
    *,
    focal: bool = False,
) -> list[dict]:
    """Keep epoch zero as the control and stop after two stale validation rounds."""
    history = []
    best = 0

    @torch.no_grad()
    def should_stop(tail, epoch, loss):
        nonlocal best
        row = dict(
            seed=seed,
            epoch=epoch,
            objective="focal_gamma2" if focal else "cross_entropy",
            **evaluate(tail),
        )
        if epoch:
            row["loss"] = loss
        history.append(row)
        print(row, flush=True)
        if row["f1"] > history[best]["f1"]:
            best = epoch
        return epoch - best >= 2

    fit_temporal(
        net,
        head,
        batch,
        train_ids,
        labels,
        seed,
        epochs=5,
        focal=focal,
        should_stop=should_stop,
    )
    return history
