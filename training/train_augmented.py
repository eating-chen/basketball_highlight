"""Continue full.pt with clip-consistent augmentation and event F1 early stopping."""

import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch import nn
from torchvision.models.video import r2plus1d_18

from training import video_tuning as vt

SOURCE = Path("output/video_tuning")


def augment(x, generator, flipped=None):
    # Same parameters for all 16 frames to preserve motion and avoid flicker.
    def draw():
        return torch.rand((len(x), 1, 1, 1, 1), generator=generator)

    # Consume the same random numbers in both experiments so order and
    # photometric transforms stay matched. Paired orientation is deterministic.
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


def _restore_checkpoint(state_path, paired, model, opt, gen):
    checkpoint = torch.load(state_path, weights_only=True, map_location="cpu")
    if checkpoint.get("paired", False) != paired:
        raise ValueError("Cannot change flip strategy while resuming")
    model.load_state_dict(checkpoint["model"])
    opt.load_state_dict(checkpoint["opt"])
    gen.set_state(checkpoint["rng"])
    history, best = checkpoint["history"], checkpoint["best"]
    return history, best


def _train_epoch(model, opt, batch, labels, gen, epoch, paired, start):
    model.train()
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm3d):
            layer.eval()
    total = 0.0
    for i, idx in enumerate(torch.randperm(len(labels), generator=gen).split(4)):
        opt.zero_grad(set_to_none=True)
        flips = paired_mask(idx, epoch) if paired else None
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


def _save_training_state(out, model, opt, gen, paired, history, best):
    save(
        dict(
            model=model.state_dict(),
            opt=opt.state_dict(),
            rng=gen.get_state(),
            paired=paired,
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
    paired=False,
    *,
    data=None,
    folders=None,
    baseline=None,
    initial=None,
):
    torch.set_num_threads(6)
    torch.manual_seed(43)
    out.mkdir(parents=True, exist_ok=True)
    train, val, truth = vt.dataset() if data is None else data
    batch = vt.video_inputs(train + val, folders)
    labels = torch.tensor([e[2] for e in train])
    model = r2plus1d_18(num_classes=2).to(memory_format=vt.LAYOUT)
    model.load_state_dict(
        torch.load(initial or SOURCE / "full.pt", weights_only=True, map_location="cpu")
    )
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
    baseline = baseline or vt.read(SOURCE / "full_2.json")["summary"]
    history = [baseline]
    best = baseline
    state_path = out / "resume.pt"
    if resume:
        history, best = _restore_checkpoint(state_path, paired, model, opt, gen)
    else:
        if state_path.exists() or (out / "best.pt").exists():
            raise FileExistsError("Use --resume or a fresh --out directory")
        save(model.state_dict(), out / "best.pt")
    start = time.monotonic()
    for epoch in range(history[-1]["epoch"] + 1, last + 1):
        if epoch - 1 - best["epoch"] >= patience and (not paired or epoch % 2 == 1):
            break
        loss = _train_epoch(model, opt, batch, labels, gen, epoch, paired, start)
        model.eval()
        logits = vt.validation_logits(model, batch, len(train), len(val))
        row = vt.score(
            "paired" if paired else "augmented", epoch, logits, val, truth, out=out
        )
        row["loss"] = loss
        history.append(row)
        if row["f1"] > best["f1"]:
            best = row
            save(model.state_dict(), out / "best.pt")
        if paired and epoch % 2 == 0:
            save(model.state_dict(), out / f"pair_{(epoch - 2) // 2}.pt")
        _save_training_state(out, model, opt, gen, paired, history, best)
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--paired",
        action="store_true",
        help="Use each clip once per orientation every two passes",
    )
    p.add_argument("--last-epoch", type=int, default=10)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.last_epoch <= 2 or args.patience < 1:
        p.error("Require last epoch > 2 and patience >= 1")
    if args.paired and args.last_epoch % 2:
        p.error("Paired training requires an even final epoch")
    main(
        args.out
        or Path("output/video_paired" if args.paired else "output/video_augmented"),
        args.last_epoch,
        args.patience,
        args.resume,
        args.paired,
    )
