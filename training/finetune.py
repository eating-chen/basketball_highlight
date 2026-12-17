"""Fine-tuning loop for the original G01–G03 classifier comparison."""

import argparse
import csv
import time
from pathlib import Path

import torch
from torch import nn

from training.video_tuning import (
    OUT,
    cache_features,
    dataset,
    model_for,
    probe,
    score,
    video_inputs,
)


def tune(model, mode, cache, train, val, y, truth, epochs):
    # Keep running BN statistics fixed for batches of four. In full mode
    # all parameters (including BN affine weights) receive gradients.
    partial = mode == "partial"
    model.requires_grad_(not partial)
    model.layer4.requires_grad_(True)
    model.fc.requires_grad_(True)
    if partial:
        network = nn.Sequential(model.layer4, model.avgpool, nn.Flatten(), model.fc)

        def batch(ids):
            return cache["layer3"][ids].contiguous(memory_format=torch.channels_last_3d)
    else:
        network = model
        batch = video_inputs(train + val)
    print(
        mode,
        "trainable",
        sum(p.numel() for p in network.parameters() if p.requires_grad),
        flush=True,
    )
    opt = torch.optim.AdamW(
        [
            dict(
                params=[
                    p
                    for n, p in model.named_parameters()
                    if p.requires_grad and not n.startswith("fc.")
                ],
                lr=1e-5 if partial else 3e-6,
            ),
            dict(params=model.fc.parameters(), lr=1e-4),
        ],
        weight_decay=0.01,
    )
    gen = torch.Generator().manual_seed(42)
    results = []
    start = time.time()
    for epoch in range(1, epochs + 1):
        for i, idx in enumerate(torch.randperm(len(train), generator=gen).split(4)):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(network(batch(idx.tolist())), y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                network.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if i % 20 == 0:
                print(
                    mode,
                    epoch,
                    i,
                    "/80",
                    round(time.time() - start, 1),
                    "s",
                    flush=True,
                )
        with torch.no_grad():
            logits = torch.cat(
                [
                    network(batch(list(range(a, min(a + 4, len(train) + len(val))))))
                    for a in range(len(train), len(train) + len(val), 4)
                ]
            )
        row = score(mode, epoch, logits, val, truth)
        if not results or row["f1"] > max(r["f1"] for r in results):
            torch.save(model.state_dict(), OUT / f"{mode}.pt")
        results.append(row)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument(
        "--mode", choices=["all", "probe", "partial", "full"], default="all"
    )
    args = parser.parse_args()
    torch.set_num_threads(6)
    OUT.mkdir(exist_ok=True, parents=True)
    train, val, truth = dataset()
    y = torch.tensor([e[2] for e in train])
    model = model_for(args.weights)
    if not (OUT / "features.pt").exists():
        cache_features(model, train + val)
    cache = torch.load(
        OUT / "features.pt", weights_only=True, map_location="cpu", mmap=True
    )
    if cache["rows"] != train + val:
        raise ValueError("Feature cache does not match training and validation rows")
    probe(model, cache["pooled"][: len(train)], y)
    results = [
        score("probe", 0, model.fc(cache["pooled"][len(train) :]).detach(), val, truth)
    ]
    torch.save(model.fc.state_dict(), OUT / "probe_head.pt")
    for mode in ("partial", "full"):
        if args.mode in ("all", mode):
            net = model_for(args.weights)
            net.fc.load_state_dict(model.fc.state_dict())
            results.extend(tune(net, mode, cache, train, val, y, truth, args.epochs))
            del net
    with (OUT / f"{args.mode}_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
