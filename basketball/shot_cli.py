"""Video analysis command line, saved regions, and interactive selection."""

from pathlib import Path

from basketball.shot_regions import configure_detector


def add_detector_arguments(parser, timing=True):
    parser.add_argument("--weights", default="best.pt")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Inference device: cpu (default), 0 (CUDA GPU), or mps",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.3,
        help="YOLO detection confidence per frame (default: .3)",
    )
    parser.add_argument(
        "--stride", type=int, default=1, help="Analyze every Nth frame (default: 1)"
    )
    if timing:
        parser.add_argument(
            "--start",
            type=float,
            default=0,
            help="Start at this source time in seconds",
        )
        parser.add_argument(
            "--seconds", type=float, help="Process N seconds from --start"
        )
    parser.add_argument(
        "--debug-out", type=Path, help="Write annotated silent MP4 (no overwrite)"
    )
    manual = parser.add_mutually_exclusive_group()
    manual.add_argument(
        "--select-hoop", type=Path, help="Select hoop with mouse and save its JSON here"
    )
    manual.add_argument("--hoop", type=Path, help="Reuse manual hoop JSON")
    manual.add_argument(
        "--auto-hoop",
        action="store_true",
        help="Find hoop using progressively smaller central crops",
    )
    parser.add_argument(
        "--save-hoop",
        type=Path,
        help="Save automatically found hoop for later --hoop reuse",
    )
    region = parser.add_mutually_exclusive_group()
    region.add_argument(
        "--select-crop",
        type=Path,
        help="Select model input region with mouse and save JSON",
    )
    region.add_argument("--crop", type=Path, help="Reuse model input region JSON")
    region.add_argument(
        "--crop-scale",
        type=float,
        nargs=2,
        metavar=("WIDTH", "HEIGHT"),
        help="Scale the automatic crop, e.g. 0.67 1 to narrow it horizontally",
    )
    parser.add_argument(
        "--max-gap",
        type=float,
        default=0.15,
        help="Tolerate this many seconds of missing ball (default: .15)",
    )
    parser.add_argument(
        "--confirmation-seconds",
        type=float,
        default=1.0,
        help="Maximum time from rim crossing to below net (default: 1)",
    )


def _validate_options(args):
    import math

    if args.stride < 1 or (
        args.seconds is not None
        and (not math.isfinite(args.seconds) or args.seconds <= 0)
    ):
        raise ValueError("stride and seconds must be positive")
    if not math.isfinite(args.start) or args.start < 0:
        raise ValueError("start must be finite and nonnegative")
    if args.debug_out is not None and args.debug_out.exists():
        raise ValueError("debug output already exists; choose a new filename")
    if not 0 <= args.confidence <= 1:
        raise ValueError("confidence must be between 0 and 1")
    if not math.isfinite(args.max_gap) or args.max_gap < 0:
        raise ValueError("max-gap must be finite and nonnegative")
    if not math.isfinite(args.confirmation_seconds) or args.confirmation_seconds <= 0:
        raise ValueError("confirmation-seconds must be finite and positive")
    requested_scale = getattr(args, "crop_scale", None)
    crop_scale = requested_scale or (1.0, 1.0)
    if any(not math.isfinite(ratio) or ratio <= 0 for ratio in crop_scale):
        raise ValueError("crop-scale ratios must be finite and positive")
    auto_hoop = args.auto_hoop or (
        requested_scale is not None and args.hoop is None and args.select_hoop is None
    )
    if args.select_hoop is not None and args.select_hoop.exists():
        raise ValueError(
            "hoop JSON already exists; use --hoop to reuse or choose a new filename"
        )
    if args.select_crop is not None and args.select_crop.exists():
        raise ValueError(
            "crop JSON already exists; use --crop to reuse or choose a new filename"
        )
    if args.save_hoop is not None:
        if not auto_hoop:
            raise ValueError("--save-hoop requires --auto-hoop")
        if args.save_hoop.exists():
            raise ValueError("saved hoop output already exists; choose a new filename")
    return auto_hoop, crop_scale


def _video_info(cap, args):
    import math

    import cv2

    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Cannot determine video FPS")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total / fps if total > 0 else None
    start_frame = round(args.start * fps)
    if total > 0 and start_frame >= total:
        raise ValueError("Start is beyond the end of the video")
    if start_frame and not cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame):
        raise ValueError("Cannot seek to requested start")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return fps, total, duration, start_frame, width, height


def _debug_writer(path, frame, rate):
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frame.shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        rate,
        (width, height),
    )
    if not writer.isOpened():
        writer.release()
        raise ValueError("Cannot open debug video writer")
    return writer


def _report_progress(index, total, fps, elapsed):

    progress = f"{100 * index / total:.1f}%" if total > 0 else "unknown total"
    eta = (
        f", ETA {max(0, total - index) * elapsed / index / 60:.1f} min"
        if total > 0
        else ""
    )
    print(
        f"{index / fps:.1f}s processed ({progress}), speed {index / fps / elapsed:.2f}x{eta}",
        flush=True,
    )


def run_video(args, detector_class):
    """Analyze a video and return absolute event times and regions; no project writes."""
    import math
    import time

    import cv2

    auto_hoop, crop_scale = _validate_options(args)
    cap = cv2.VideoCapture(args.video)
    writer = None
    events = []
    try:
        fps, total, duration, start_frame, width, height = _video_info(cap, args)
        detector = configure_detector(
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
        )
        total = max(0, total - start_frame)
        limit = math.ceil(args.seconds * fps) if args.seconds is not None else None
        if limit is not None:
            total = min(total or limit, limit)
        started = last_report = time.monotonic()
        index = analyzed = 0
        print(
            f"Processing at stride={args.stride}, approximately {fps / args.stride:.1f} analyzed frames/video second",
            flush=True,
        )
        while limit is None or index < limit:
            # Decode sequentially, but only retrieve and infer selected frames.
            if not cap.grab():
                break
            index += 1
            if (index - 1) % args.stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"Cannot retrieve frame {index}")
                analyzed += 1
                source_seconds = (start_frame + index - 1) / fps
                if detector.predict(frame, frame_step=args.stride):
                    events.append(source_seconds)
                    print(f"Suspected make at {source_seconds:.2f}s", flush=True)
                if args.debug_out is not None:
                    if writer is None:
                        writer = _debug_writer(args.debug_out, frame, fps / args.stride)
                    writer.write(detector.annotate(frame, source_seconds))
            now = time.monotonic()
            if now - last_report >= 5:
                _report_progress(index, total, fps, now - started)
                last_report = now
        print(
            f"Done: {index / fps:.1f}s of video, {analyzed} model calls, {time.monotonic() - started:.1f}s elapsed",
            flush=True,
        )
        return {
            "times": events,
            "hoop": detector.manual_hoop,
            "crop": detector.crop,
            "duration": duration,
        }
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def main(detector_class):
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video")
    add_detector_arguments(parser)
    try:
        return run_video(parser.parse_args(), detector_class)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
