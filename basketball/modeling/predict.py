"""Shared YOLO localization and R(2+1)D inference for 59.94 fps fixed cameras."""

import json
import subprocess
from pathlib import Path

from basketball.config import CLASSIFIERS
from basketball.features import (
    CROP_SIZE,
    FPS,
    FRAME_BYTES,
    FRAME_SHAPE,
    MOTION_GATE,
    SCORE_THRESHOLD,
    SOURCE_RATE,
    find_peaks,
    motion_curve,
    sample_window,
    window_start,
)
from basketball.json_io import write_json
from basketball.video_io import decode_crop


def save(file: Path, d: object) -> None:
    write_json(file, d, ensure_ascii=True)


def detect_hoop(source, times):
    import cv2

    from basketball.modeling.shot_detector import ShotDetector

    cap = cv2.VideoCapture(str(source))
    frames = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, f = cap.read()
            if not ok:
                raise ValueError("Could not read hoop reference frame")
            frames.append(f)
    finally:
        cap.release()
    box = ShotDetector().find_hoop(frames)
    if box is None:
        raise ValueError("No stable hoop")
    return box, frames[0].shape[:2]


def crop(source: Path, dest: Path) -> None:
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate,nb_frames",
                "-of",
                "json",
                str(source),
            ]
        )
    )["streams"][0]
    if stream["avg_frame_rate"] != str(SOURCE_RATE):
        raise ValueError("目前 R(2+1)D 使用 60000/1001 fps 影片")
    count = int(stream["nb_frames"])
    dest.mkdir(parents=True, exist_ok=True)
    raw = dest / "frames.rgb"
    cfg = dest / "crop.json"
    if cfg.exists() and raw.exists() and not (dest / "partial.rgb").exists():
        meta = json.loads(cfg.read_text())
        if (
            Path(meta["source"]).resolve() == source.resolve()
            and meta["mtime"] == source.stat().st_mtime_ns
            and meta.get("frames") == count
            and raw.stat().st_size == count * FRAME_BYTES
        ):
            return
    for t in [1, 10, 30, 60, 120]:
        try:
            box = list(map(int, detect_hoop(source, (t, t + 2, t + 4))[0]))
            break
        except ValueError as exc:
            if str(exc) != "No stable hoop":
                raise
    else:
        raise ValueError("No stable hoop")

    x, y, r, _ = box
    roi = [
        CROP_SIZE,
        CROP_SIZE,
        round((x + r) / 2) - CROP_SIZE // 2,
        y + round((r - x) * 0.64) - CROP_SIZE // 2,
    ]
    roi = [a - a % 2 for a in roi]
    if not (
        0 <= roi[2] <= stream["width"] - CROP_SIZE
        and 0 <= roi[3] <= stream["height"] - CROP_SIZE
    ):
        raise ValueError("籃框過於接近邊界")
    meta = dict(
        source=str(source),
        mtime=source.stat().st_mtime_ns,
        frames=count,
        box=box,
        roi=roi,
        sample_times=[t, t + 2, t + 4],
    )
    print(meta, flush=True)
    decode_crop(source, raw, cfg, meta, exact=True, threads=6)
    print("Ready", source, flush=True)


def predict(dest: Path, models: tuple[str, ...] = ("5",)) -> dict:
    import numpy as np
    import torch
    from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

    game_id = dest.name
    meta = json.loads((dest / "crop.json").read_text())
    if Path(meta["source"]).stat().st_mtime_ns != meta["mtime"]:
        raise ValueError("Source changed after decoding")
    raw = np.memmap(
        dest / "frames.rgb", "uint8", "r", shape=(meta["frames"], *FRAME_SHAPE)
    )
    torch.set_num_threads(5)
    peaks = find_peaks(motion_curve(raw), MOTION_GATE)
    print(game_id, "candidates", len(peaks), flush=True)
    rows = [dict(frame=p, time=p / FPS) for p in peaks]
    net = r2plus1d_18(num_classes=2).eval().to(memory_format=torch.channels_last_3d)
    tf = R2Plus1D_18_Weights.KINETICS400_V1.transforms()
    weights = {}
    for model in models:
        path = CLASSIFIERS[model]
        weights[model] = str(path)
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        with torch.inference_mode():
            for i in range(0, len(rows), 4):
                starts = [window_start(p, len(raw)) for p in peaks[i : i + 4]]
                inputs = torch.from_numpy(
                    np.stack([raw[sample_window(a)] for a in starts])
                ).permute(0, 1, 4, 2, 3)
                scores = (
                    net(tf(inputs).contiguous(memory_format=torch.channels_last_3d))
                    .softmax(1)[:, 1]
                    .tolist()
                )
                for row, score in zip(rows[i : i + 4], scores, strict=True):
                    if not (0 <= score <= 1):
                        raise ValueError("Invalid classification score")
                    row[model] = score
        print(game_id, model, sum(e[model] > SCORE_THRESHOLD for e in rows), flush=True)
    for e in rows:
        e["models"] = [m for m in models if e[m] > SCORE_THRESHOLD]
    scan = dict(
        **meta,
        weights=weights,
        gate=MOTION_GATE,
        threshold=SCORE_THRESHOLD,
        candidates=rows,
    )
    save(dest / "scan.json", scan)
    return scan
