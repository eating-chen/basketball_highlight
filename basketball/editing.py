#!/usr/bin/env python3
"""Local basketball review and highlight pipeline. Python 3.12+, FFmpeg."""

import json
import math
import subprocess
import tempfile
from pathlib import Path

from basketball.highlight_detection import merge_motion_events, motion_scores
from basketball.json_io import write_json as save
from basketball.video_io import check_outputs
from basketball.video_io import ffmpeg as ffmpeg
from basketball.video_io import run_ffmpeg as run

ROOT = Path(__file__).resolve().parents[1]
LEGACY_CLIP_FPS = 30
LABELS = ("candidate", "made", "miss", "uncertain")


def validate(p: dict) -> None:
    if not Path(p["source"]).is_file():
        raise ValueError("原片不存在：" + p["source"])
    regions = [(name, p[name]) for name in ("rim_crop", "highlight_crop")]
    regions += [
        (e["id"] + ".rim_crop", e["rim_crop"]) for e in p["events"] if "rim_crop" in e
    ]
    for name, c in regions:
        if name == "highlight_crop" and c is None:
            continue
        if (
            len(c) != 4
            or any(not isinstance(n, int) for n in c)
            or min(c[:2]) <= 0
            or min(c[2:]) < 0
        ):
            raise ValueError(name + " 必須是 [寬, 高, x, y] 的非負整數，寬高大於零")
    ids = set()
    for e in p["events"]:
        if e["id"] in ids or e["label"] not in LABELS:
            raise ValueError("重複 ID 或不合法標籤")
        ids.add(e["id"])
        start, end = e["start"], e["end"]
        if p.get("selection") == "r2":
            if not 0 <= start <= e["time"] < end <= p["frames"] * 1001 / 60000 + 1e-6:
                raise ValueError("影片分類事件時間不合法")
            continue
        if not (0 <= start <= e["time"] < end and start + 10 <= end <= start + 15.001):
            raise ValueError(f"{e['id']} 的時間不合法；片段需為 10–15 秒並包含事件時間")


def crop(c: list[int]) -> str:
    return "crop=" + ":".join(map(str, c))


def clip(
    p: dict,
    start: float,
    duration: float,
    dest: Path,
    region: list[int] | None,
    audio: bool = True,
    highlight_number: int | None = None,
) -> None:
    if Path(dest).exists() and Path(dest).samefile(p["source"]):
        raise ValueError("不能覆寫原片")
    vf = (
        crop(region) if region is not None else "pad=ceil(iw/2)*2:ceil(ih/2)*2"
    ) + f",fps={LEGACY_CLIP_FPS},setsar=1,format=yuv420p,setpts=PTS-STARTPTS"
    if highlight_number is not None:
        from basketball.r2_render import number_overlay

        vf += "," + number_overlay(highlight_number)
    args = ["-y", "-ss", start, "-i", p["source"], "-t", duration]
    args += ["-map", "0:v:0", "-vf", vf]
    if audio:
        args += ["-map", "0:a:0?", "-af", "aresample=48000,asetpts=PTS-STARTPTS"]
        args += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    else:
        args.append("-an")
    args += ["-c:v", "libx264", "-preset", "fast", "-crf", "19"]
    args += ["-map_metadata", "-1", "-map_chapters", "-1"]
    args += ["-movflags", "+faststart", dest]
    run(args)


def _event_clip(p: dict, event: dict, dest: Path, number: int | None = None) -> None:
    start = event["start"]
    clip(
        p,
        start,
        event["end"] - start,
        dest,
        p["highlight_crop"],
        highlight_number=number,
    )


def selected(p: dict) -> list[dict]:
    return sorted(
        (e for e in p["events"] if e["label"] == "made"), key=lambda e: e["start"]
    )


def review(p: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for i, e in enumerate(p["events"]):
        name = f"event_{i:04d}"
        print(f"檢查素材 {i + 1}/{len(p['events'])}: {e['id']}", flush=True)
        region = e.get("rim_crop", p["rim_crop"])
        clip(p, max(0, e["time"] - 2), 4, out / (name + "_rim.mp4"), region, False)
        _event_clip(p, e, out / f"{name}.mp4")
        start = max(0, e["time"] - 0.5)
        tiles = f"fps=20,{crop(region)},scale=280:280,tile=5x4"
        args = ["-y", "-ss", start, "-i", p["source"]]
        run([*args, "-vf", tiles, "-frames:v", 1, out / f"{name}.jpg"])
    data = json.dumps(p, ensure_ascii=False).replace("<", "\\u003c")
    (out / "index.html").write_text(
        (ROOT / "review.html").read_text().replace("__PROJECT_JSON__", data)
    )
    print("開啟：", out / "index.html")


def scan(
    p: dict, begin: float, seconds: float | None, threshold: float, gap: float
) -> None:
    if (
        not all(math.isfinite(v) for v in (begin, threshold, gap))
        or begin < 0
        or threshold <= 0
        or gap <= 0
        or (seconds is not None and (not math.isfinite(seconds) or seconds <= 0))
    ):
        raise ValueError("掃描參數必須為有限正數（start 可為零）")
    rate, size = 8, 64 * 64
    vf = f"fps={rate},{crop(p['rim_crop'])},scale=64:64,format=gray"
    cmd = [ffmpeg(), "-v", "error", "-nostdin", "-ss", str(begin), "-i", p["source"]]
    if seconds is not None:
        cmd += ["-t", str(seconds)]
    cmd += ["-an", "-vf", vf, "-f", "rawvideo", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        try:
            frames = iter(lambda: proc.stdout.read(size), b"")
            scores = motion_scores(frames, size, begin, rate, threshold)
            if proc.wait():
                raise ValueError("影片解碼失敗")
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
    merge_motion_events(p, scores, gap)


def render(p: dict, out: Path, events: list[dict] | None = None) -> None:
    automatic = events is not None
    events = sorted(events, key=lambda e: e["start"]) if automatic else selected(p)
    if not events:
        raise ValueError(
            "沒有偵測到可輸出的事件。"
            if automatic
            else "沒有 made 標籤，不會輸出猜測中的進球。"
        )
    if p.get("selection") == "r2":
        from basketball.r2_render import export

        export(p, events, out)
        return
    check_outputs(out)
    events = [
        dict(e, highlight_number=n, highlight_title=f"highlight/{n}")
        for n, e in enumerate(events, 1)
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="basketball_") as temp:
        temp = Path(temp)
        for i, e in enumerate(events):
            print(f"輸出 {i + 1}/{len(events)}：{e['id']}", flush=True)
            _event_clip(p, e, temp / f"{i}.mp4", e["highlight_number"])
        playlist = temp / "list.txt"
        playlist.write_text("".join(f"file '{i}.mp4'\n" for i in range(len(events))))
        args = ["-n", "-f", "concat", "-safe", 1, "-i", playlist]
        run(
            [*args, "-c", "copy", "-map_metadata", "-1", "-movflags", "+faststart", out]
        )
    run(["-i", out, "-f", "null", "-"])
    save(
        out.with_suffix(".json"),
        dict(
            source=p["source"],
            highlight_crop=p["highlight_crop"],
            events=events,
            selection=p.get("selection", "automatic") if automatic else "confirmed",
            nominal_duration=sum(e["end"] - e["start"] for e in events),
        ),
    )
    print("完成並通過完整解碼檢查：", out)


def dataset(p: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, e in enumerate(p["events"]):
        if e["label"] not in ("made", "miss"):
            continue
        dest = out / e["label"] / f"event_{i:04d}.mp4"
        dest.parent.mkdir(exist_ok=True)
        start = max(0, e["time"] - 2)
        clip(p, start, 4, dest, e.get("rim_crop", p["rim_crop"]), False)
        manifest.append(
            dict(
                file=str(dest.relative_to(out)),
                label=e["label"],
                source=p["source"],
                session_id=p["session_id"],
                event_id=e["id"],
                start=start,
                duration=4,
            )
        )
    save(out / "manifest.json", manifest)
    print("訓練素材已匯出；請按 session_id 分組切分資料，避免同場影片洩漏到測試集。")
