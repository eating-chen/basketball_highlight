"""Read-only walkthrough of the first fine-tuning batch. Run as a module."""

import torch
from torch import nn

from basketball.config import training_dir
from basketball.features import sample_window
from basketball.modeling import train as te
from basketball.modeling import train_augmented as aug
from basketball.modeling import video_tuning as vt


def main() -> None:
    torch.set_num_threads(6)
    torch.manual_seed(43)
    directory = training_dir(extra_negatives=True)
    train, val, truth = te.dataset(5, extra_negatives=True, original_windows=True)
    print(
        "訓練段數、驗證候選、標註進球",
        len(train),
        len(val),
        sum(len(t["events"]) for t in truth.values()),
    )
    batch = vt.video_inputs(train + val, te.FOLDERS)
    labels = torch.tensor([row[2] for row in train])

    # Recreate the model at the end of the linear probe, before epoch 3.
    model = vt.r2plus1d_18(num_classes=2).to(memory_format=vt.LAYOUT)
    path = directory / "initial.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm3d):
            module.eval()

    # Same shuffle and augmentation as basketball/modeling/train_augmented.py.
    gen = torch.Generator().manual_seed(43)
    idx = torch.randperm(len(labels), generator=gen)[:4]
    print("epoch 3, batch 1", idx.tolist())
    for i in idx.tolist():
        g, start, label = train[i]
        frames = sample_window(start)
        print(i, train[i], list(range(frames.start, frames.stop, frames.step)))
    flips = aug.paired_mask(idx, epoch=3)
    x = batch(idx.tolist())
    y = labels[idx]
    inputs = aug.augment(x, gen, flips)
    print("輸入、答案、水平翻轉", list(inputs.shape), y.tolist(), flips.tolist())

    # Expand the nested expression in _train_epoch for VS Code stepping.
    logits = model(inputs)
    probabilities = logits.detach().softmax(dim=1)
    loss = nn.functional.cross_entropy(logits, y)
    print("兩類原始分數", logits.detach().tolist())
    print("進球分數", probabilities[:, 1].tolist())
    print(
        "每段的 loss",
        nn.functional.cross_entropy(logits.detach(), y, reduction="none").tolist(),
    )
    print("平均 loss", loss.item())
    loss.backward()
    print("分類層偏差的梯度", model.fc.bias.grad.tolist())
    # Stop before opt.step(). No weights are changed or saved.


if __name__ == "__main__":
    main()
