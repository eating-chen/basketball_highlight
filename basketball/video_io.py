"""Video file handling shared by both highlight pipelines."""

import os
import shutil
import subprocess
from pathlib import Path

from basketball.json_io import read_json, write_json
from basketball.r2_common import FPS, FRAME_BYTES


def ffmpeg() -> str:
    binary = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if binary:
        return binary
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def run_ffmpeg(args: list) -> None:
    subprocess.run(
        [ffmpeg(), "-hide_banner", "-loglevel", "error", "-nostdin", *map(str, args)],
        check=True,
    )


def preview_path(out: Path) -> Path:
    return out.parent / "preview" / out.name


def check_outputs(out: Path, *, preview: bool = False) -> None:
    paths = [out, out.with_suffix(".json")]
    if preview:
        paths.append(preview_path(out))
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("輸出影片與 JSON 必須使用不同檔名")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise ValueError(f"輸出已存在，請換檔名：{path}")


def rgb_crop_command(
    source: Path,
    roi: str,
    dest: str | Path,
    threads: int,
    *,
    seek: float | None = None,
    filter_threads: int | None = None,
) -> list[str]:
    """Decode an RGB crop without frame duplication or file replacement."""
    cmd = [ffmpeg(), "-nostdin", "-v", "error"]
    if dest != "pipe:1":
        cmd.append("-n")
    cmd += ["-threads", str(threads)]
    if seek is not None:
        cmd += ["-ss", str(seek)]
    cmd += ["-i", str(source), "-map", "0:v:0"]
    if filter_threads is not None:
        cmd += ["-filter_threads", str(filter_threads)]
    cmd += ["-vf", f"crop={roi}", "-pix_fmt", "rgb24", "-vsync", "0"]
    return [*cmd, "-f", "rawvideo", str(dest)]


def decode_crop(
    source: Path, raw: Path, config: Path, meta: dict, *, exact: bool, threads: int
) -> None:
    """Resume only matching partial frames. Publish metadata after the RGB file."""
    partial = raw.with_name("partial.rgb")
    pending = partial.with_suffix(".json")
    count = meta["frames"]
    start = 0
    if partial.exists() and pending.exists() and read_json(pending) == meta:
        start = partial.stat().st_size // FRAME_BYTES
    if start >= count:
        start = 0
    with partial.open("r+b" if partial.exists() else "wb") as stream:
        stream.seek(start * FRAME_BYTES)
        stream.truncate()
        write_json(pending, meta, ensure_ascii=True)
        roi = ":".join(map(str, meta["roi"]))
        if exact:
            roi += ":exact=1"
        seek = max(0, (start - 0.2) / FPS)
        cmd = rgb_crop_command(
            source, roi, "pipe:1", threads, seek=seek, filter_threads=1
        )
        subprocess.run(cmd, stdout=stream, check=True)
    if (
        partial.stat().st_size != count * FRAME_BYTES
        or source.stat().st_mtime_ns != meta["mtime"]
    ):
        raise ValueError("Invalid decoded frame count or changed source")
    config.unlink(missing_ok=True)
    partial.replace(raw)
    pending.replace(config)
