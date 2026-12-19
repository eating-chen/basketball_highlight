"""Render numbered highlights and merge overlapping clips."""

import hashlib
import math
import tempfile
from collections.abc import Iterator
from pathlib import Path

from basketball.config import CLASSIFIERS
from basketball.features import FPS, SOURCE_RATE
from basketball.video_io import check_outputs, preview_path, run_ffmpeg

# Existing review manifests and players use half-rate frame indices.
OUTPUT_RATE = SOURCE_RATE / 2
OUTPUT_FPS = float(OUTPUT_RATE)
LEAD_SECONDS = 5
TAIL_SECONDS = 2
AV_STREAMS = ("-map", "0:v:0", "-map", "0:a:0")
FASTSTART = ("-movflags", "+faststart")


def stamp(t: float) -> str:
    ds = round(t * 10)
    return f"{ds // 600:02}:{(ds // 10) % 60:02}.{ds % 10}"


def _selected_events(scan: dict, mode: str) -> Iterator[dict]:
    if mode not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier: {mode}")
    for event in scan["candidates"]:
        models = event["models"]
        if isinstance(models, str):
            # Older reviewed cuts stored one digit per selected classifier.
            models = list(models) if models.isdecimal() else [models]
        if mode in models:
            yield event


def plan(scan: dict, mode: str) -> tuple[list[dict], int]:
    clips = []
    for e in _selected_events(scan, mode):
        start_frame = max(0, math.floor((e["time"] - LEAD_SECONDS) * OUTPUT_FPS))
        end_frame = min(
            scan["frames"] // 2, math.ceil((e["time"] + TAIL_SECONDS) * OUTPUT_FPS)
        )
        if not clips or clips[-1]["end"] < start_frame:
            clips.append(dict(start=start_frame, end=end_frame, events=[]))
        clips[-1]["end"] = end_frame
        clips[-1]["events"].append(e)
    frames = 0
    for c in clips:
        c["offset"] = frames / OUTPUT_FPS
        frames += c["end"] - c["start"]
    return clips, frames


def run(cmd: list) -> None:
    run_ffmpeg(["-y", *cmd])


def number_overlay(number: int) -> str:
    """One legible upper-left number, also used when exporting a reviewed cut."""
    return (
        f"drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf:"
        f"text='highlight/{int(number)}':fontsize=34:fontcolor=0xFFDC43:"
        "box=1:boxcolor=0x071624@0.86:boxborderw=15:x=47:y=47"
    )


def render(source, parts, c):
    events = c["events"]
    video = Path(source)
    identity = (
        str(video.resolve()),
        video.stat().st_mtime_ns,
        str(OUTPUT_RATE),
        c["start"],
        c["end"],
        [(e["frame"], e["number"], e["first"], e["stop"]) for e in events],
    )
    key = hashlib.sha256(repr(identity).encode()).hexdigest()[:24]
    name = f"yellow_v2_{key}.mov"
    path = parts / name
    if not path.exists():
        temp = path.with_suffix(".temp.mov")
        length = (c["end"] - c["start"]) / OUTPUT_FPS
        vf = [
            f"fps={OUTPUT_RATE}",
            f"trim=end_frame={c['end'] - c['start']}",
            "format=yuv420p",
        ]
        for e in events:
            vf.append(
                number_overlay(e["number"])
                + f":enable='gte(n,{e['first']})*lt(n,{e['stop']})'"
            )
        af = (
            f"atrim=duration={length:.9f},afade=t=in:d=0.025,"
            f"afade=t=out:st={length - 0.045}:d=0.04"
        )
        args = ["-threads", "3", "-ss", str(c["start"] / OUTPUT_FPS)]
        args += ["-t", str(length + 0.15), "-i", source, *AV_STREAMS]
        args += ["-filter_threads", "1", "-vf", ",".join(vf), "-af", af]
        args += ["-c:v", "libx264", "-threads", "3"]
        args += ["-preset", "veryfast", "-crf", "20"]
        run([*args, "-c:a", "pcm_s16le", str(temp)])
        temp.replace(path)
    return "parts/" + name


def manifest(scan: dict, mode: str, game: int | None = None) -> dict:
    events = []
    for e in _selected_events(scan, mode):
        t = e["time"]
        events.append(
            dict(
                id=f"r2_{e['frame']}",
                time=t,
                start=max(0, t - LEAD_SECONDS),
                end=min(scan["frames"] / FPS, t + TAIL_SECONDS),
                label="candidate",
                detector="r2",
                frame=e["frame"],
                models=e["models"],
                scores={m: e[m] for m in scan["weights"]},
            )
        )
    return dict(
        source=str(Path(scan["source"]).resolve()),
        highlight_crop=None,
        rim_crop=scan["roi"],
        events=events,
        selection="r2",
        mode=mode,
        game=game,
        frames=scan["frames"],
        weights=scan["weights"],
        gate=scan["gate"],
        threshold=scan["threshold"],
    )


def vscode_preview(source: Path, destination: Path) -> None:
    """Retain the H.264 stream and provide MP3 stereo for VS Code."""
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"預覽檔已存在：{destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        preview = Path(tmp) / "preview.mp4"
        args = ["-i", str(source), *AV_STREAMS, "-c:v", "copy"]
        args += ["-c:a", "libmp3lame", "-b:a", "192k", "-ar", "48000"]
        run([*args, *FASTSTART, str(preview)])
        preview.replace(destination)


def _number_events(clips: list[dict]) -> list[dict]:
    """Split shared footage at event midpoints for the overlay and JSON timeline."""
    numbered = []
    for clip in clips:
        predictions = clip["events"]
        origin = clip["start"] / OUTPUT_FPS
        start = origin
        for index, event in enumerate(predictions):
            if index + 1 == len(predictions):
                end = clip["end"] / OUTPUT_FPS
            else:
                end = (predictions[index + 1]["time"] + event["time"]) / 2
            number = len(numbered) + 1
            numbered.append(
                dict(
                    event,
                    highlight_number=number,
                    highlight_title=f"highlight/{number}",
                    display_start=clip["offset"] + start - origin,
                    display_end=clip["offset"] + end - origin,
                )
            )
            predictions[index] = dict(
                event,
                number=number,
                first=round(start * OUTPUT_FPS) - clip["start"],
                stop=round(end * OUTPUT_FPS) - clip["start"],
            )
            start = end
    return numbered


def export(
    project: dict, events: list[dict], out: Path, parts: Path | None = None
) -> None:
    """Merge overlapping footage, but give every prediction its own removable number."""
    import json

    if not events:
        raise ValueError("沒有可剪輯的進球預測")
    check_outputs(out, preview=True)
    candidates = sorted(events, key=lambda e: e["time"])
    scan = dict(frames=project["frames"], candidates=candidates)
    clips, frames = plan(scan, project["mode"])
    if sum(len(c["events"]) for c in clips) != len(events):
        raise ValueError("預測與所選模型不符")
    out.parent.mkdir(parents=True, exist_ok=True)
    numbered = _number_events(clips)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        parts = parts or work / "parts"
        parts.mkdir(exist_ok=True)
        files = []
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as pool:
            for name in pool.map(lambda c: render(project["source"], parts, c), clips):
                path = parts.parent / name
                files.append(
                    "file '" + str(path.resolve()).replace("'", "'\\''") + "'\n"
                )
        playlist = work / "clips.txt"
        playlist.write_text("".join(files))
        mp4 = work / "review.mp4"
        args = ["-threads", "2", "-f", "concat", "-safe", "0", "-i", str(playlist)]
        args += [*AV_STREAMS, "-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]
        run([*args, *FASTSTART, str(mp4)])
        data = dict(project, events=numbered, nominal_duration=frames / OUTPUT_FPS)
        doc = work / "review.json"
        doc.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        mp4.replace(out)
        doc.replace(out.with_suffix(".json"))
    vscode_preview(out, preview_path(out))
    print("Numbered:", out, len(numbered), flush=True)
