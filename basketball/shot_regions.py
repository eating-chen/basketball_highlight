"""Configure saved, interactive or automatically located hoop and crop regions."""

import json
from pathlib import Path

from basketball.json_io import read_json
from basketball.shot_tools import crop_around_hoop, validate_crop, validate_hoop


def _load_region(path: Path, kind: str, source: str, size: list[int]) -> list[int]:
    config = read_json(path)
    if config["source"] != source or config["size"] != size:
        raise ValueError(
            f"{kind.title()} JSON belongs to a different source or resolution; select again"
        )
    return config[kind]


def _save_region(
    path: Path, kind: str, box: list[int], source: str, size: list[int]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump({"source": source, "size": size, kind: box}, stream, indent=2)


def _select_region(cap, kind, width, height, hoop):
    import os
    import sys

    import cv2

    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        raise ValueError(
            "Mouse selection needs a desktop display (WSLg on Windows). No DISPLAY/WAYLAND_DISPLAY found."
        )
    ok, preview = cap.read()
    if not ok:
        raise ValueError("Cannot read selection frame")
    # Fit large videos on screen and convert the selection to source pixels.
    scale = min(1, 1280 / width, 800 / height)
    shown = cv2.resize(preview, (round(width * scale), round(height * scale)))
    if kind == "hoop":
        title = "Select rim + net; ENTER confirms, C cancels"
        print(
            "Drag a box from rim height down to net bottom. Do NOT include the backboard. Press ENTER.",
            flush=True,
        )
    else:
        title = "Select MODEL INPUT region; include ball approach, hoop and below net; ENTER confirms"
        print(
            "Select a larger area around the hoop: include incoming ball above and its exit below the net. Press ENTER.",
            flush=True,
        )
        if hoop is not None:
            cv2.rectangle(
                shown,
                (round(hoop[0] * scale), round(hoop[1] * scale)),
                (round(hoop[2] * scale), round(hoop[3] * scale)),
                (0, 200, 255),
                2,
            )
    try:
        x, y, w, h = cv2.selectROI(title, shown, showCrosshair=True, fromCenter=False)
    except cv2.error as exc:
        raise ValueError(
            "Cannot open selection window; use a desktop session with OpenCV GUI support"
        ) from exc
    finally:
        cv2.destroyAllWindows()
    if w == 0 or h == 0:
        raise ValueError("Selection cancelled; no settings saved")
    sx, sy = width / shown.shape[1], height / shown.shape[0]
    box = [round(x * sx), round(y * sy), round((x + w) * sx), round((y + h) * sy)]
    return box


def _sample_frames(cap, start_frame, fps, total, seconds):
    import cv2

    samples = []
    # Sample within the requested segment, over at most one second.
    span = min(1.0, max(0, (total - start_frame - 1) / fps)) if total > 0 else 1.0
    if seconds is not None:
        span = min(span, max(0, seconds - 1 / fps))
    sample_indices = [
        start_frame + round(span * fps * fraction) for fraction in (0, 0.5, 1)
    ]
    if len(set(sample_indices)) < 3:
        raise ValueError(
            "Automatic hoop search needs at least three distinct video frames"
        )
    for sample_index in sample_indices:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, sample_index):
            raise ValueError("Cannot seek for automatic hoop search")
        ok, frame = cap.read()
        if not ok:
            raise ValueError("Cannot read automatic hoop search frame")
        samples.append(frame)
    return samples


def configure_detector(
    args,
    detector_class,
    cap,
    start_frame,
    fps,
    total,
    width,
    height,
    auto_hoop,
    crop_scale,
):
    import cv2

    source = str(Path(args.video).resolve())
    size = [width, height]
    hoop = None
    crop = None
    if args.hoop is not None:
        hoop = validate_hoop(
            _load_region(args.hoop, "hoop", source, size), width, height
        )
    if args.crop is not None:
        crop = validate_crop(
            _load_region(args.crop, "crop", source, size), width, height, hoop
        )
    for kind, destination in (("hoop", args.select_hoop), ("crop", args.select_crop)):
        if destination is None:
            continue
        box = _select_region(cap, kind, width, height, hoop)
        if kind == "hoop":
            hoop = validate_hoop(box, width, height)
            if crop is not None:
                validate_crop(crop, width, height, hoop)
        else:
            crop = validate_crop(box, width, height, hoop)
        _save_region(destination, kind, box, source, size)
        print(f"Saved {kind}: {destination}", flush=True)
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
            raise ValueError("Cannot seek back after selection")
    if crop is None and hoop is not None:
        crop = crop_around_hoop(hoop, width, height, scale=crop_scale)
        print(f"Automatic detection crop: {crop} (from saved hoop)", flush=True)
    detector = detector_class(
        args.weights,
        confidence=args.confidence,
        device=args.device,
        hoop=hoop,
        max_gap_frames=round(args.max_gap * fps),
        crop=crop,
        confirmation_frames=max(1, round(args.confirmation_seconds * fps)),
    )
    if auto_hoop:
        samples = _sample_frames(cap, start_frame, fps, total, args.seconds)
        hoop = detector.find_hoop(samples)
        if hoop is None:
            raise ValueError(
                "警告：中心裁切已測到 32.8%，下一步 26.2% 低於 30%；未找到穩定籃框。請用 --select-hoop 人工設定。"
            )
        if detector.crop is None:
            detector.crop = crop_around_hoop(hoop, width, height, scale=crop_scale)
        print(f"Automatic hoop: {hoop}; detection crop: {detector.crop}", flush=True)
        if args.save_hoop is not None:
            _save_region(args.save_hoop, "hoop", hoop, source, size)
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
            raise ValueError("Cannot restore start after automatic hoop search")
    return detector
