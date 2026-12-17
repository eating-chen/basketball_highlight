#!/usr/bin/env python3
"""Local basketball review and highlight pipeline. Python 3.12+, FFmpeg."""

import argparse
import subprocess
import tempfile
from pathlib import Path

from basketball.editing import (
    LABELS,
    ROOT,
    dataset,
    ffmpeg,
    render,
    review,
    save,
    scan,
    selected,
    validate,
)
from basketball.editing import clip as clip
from basketball.editing import crop as crop
from basketball.editing import run as run
from basketball.highlight_detection import add_scan_options, candidate_event, scan_yolo
from basketball.json_io import read_json
from basketball.video_io import check_outputs


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT / "data/current_game.json")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    predict = sub.add_parser("predict", help="YOLO 自動找框，R(2+1)D 判斷進球並剪輯")
    predict.add_argument("source", type=Path)
    predict.add_argument(
        "--model", choices=("4", "5"), default="5", help="預設使用五部模型"
    )
    predict.add_argument("--out", type=Path, required=True)
    rim_crop = [140, 140, 810, 450]
    init = sub.add_parser("init")
    init.add_argument("source", type=Path)
    init.set_defaults(rim_crop=rim_crop, highlight_crop=[1280, 720, 320, 250])
    add = sub.add_parser("add")
    add.add_argument("time", type=float)
    label = sub.add_parser("label")
    label.add_argument("id")
    label.add_argument("value", choices=LABELS)
    for name in ("scan", "auto"):
        scan_parser = sub.add_parser(name)
        scan_parser.add_argument("--start", type=float, default=0)
        scan_parser.add_argument(
            "--seconds",
            type=float,
            default=None if name == "auto" else 60,
            help="分析長度；auto 省略時處理到影片結尾，scan 預設 60 秒",
        )
        scan_parser.add_argument("--threshold", type=float, default=3)
        scan_parser.add_argument("--gap", type=float, default=3)
        scan_parser.add_argument(
            "--out",
            type=Path,
            required=name == "auto",
            help="直接輸出自動挑選的精華 MP4",
        )
        add_scan_options(scan_parser)
        if name == "auto":
            scan_parser.add_argument("source", type=Path)
            scan_parser.add_argument(
                "--rim-crop",
                nargs=4,
                type=int,
                default=rim_crop,
                metavar=("W", "H", "X", "Y"),
            )
            scan_parser.add_argument(
                "--highlight-crop",
                nargs=4,
                type=int,
                metavar=("W", "H", "X", "Y"),
                help="省略時保留完整畫面",
            )
    for name in ("review", "render", "dataset"):
        command_parser = sub.add_parser(name)
        command_parser.add_argument("--out", type=Path, required=name != "render")
        if name == "render":
            command_parser.add_argument(
                "--from-json", type=Path, help="依既有精華 JSON 重剪並編號，不重新偵測"
            )
            command_parser.add_argument(
                "--exclude-highlights",
                nargs="+",
                type=int,
                metavar="N",
                help="依 --from-json 的片段編號排除，例如 5 7 9。輸出從 1 重新編號",
            )
    return parser


def _predict(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    from basketball.r2_pipeline import crop as prepare_crop
    from basketball.r2_pipeline import predict as classify
    from basketball.r2_render import manifest

    out = args.out.resolve()
    try:
        check_outputs(out, preview=args.model == "5")
    except ValueError as exc:
        parser.error(str(exc))
    with tempfile.TemporaryDirectory(prefix="r2_") as folder:
        prepare_crop(args.source.resolve(), Path(folder))
        result = classify(Path(folder), (args.model,))
        project = manifest(result, args.model)
        render(project, out, events=project["events"])


def _render_from_json(args: argparse.Namespace) -> None:
    project = read_json(args.from_json)
    if "highlight_crop" not in project:
        print("舊版 JSON 未保存精華裁切設定，這次使用完整畫面。")
    project.setdefault("highlight_crop", None)
    project.setdefault("rim_crop", [1, 1, 0, 0])
    validate(project)
    events = project["events"]
    if args.exclude_highlights is not None:
        numbers = [e.get("highlight_number") for e in events]
        if any(type(n) is not int or n <= 0 for n in numbers) or len(
            set(numbers)
        ) != len(numbers):
            raise ValueError(
                "來源 JSON 需要有效且不重複的精華編號，請先重剪成有編號的版本。"
            )
        excluded = set(args.exclude_highlights)
        unknown = excluded.difference(numbers)
        if unknown:
            raise ValueError("找不到精華編號：" + ", ".join(map(str, sorted(unknown))))
        events = [e for e in events if e["highlight_number"] not in excluded]
        if not events:
            raise ValueError("所有片段都被排除了，至少要保留一段。")
    render(project, args.out.resolve(), events=events)


def _scan(args: argparse.Namespace, project: dict) -> None:
    if args.out is not None:
        args.out = args.out.resolve()
        check_outputs(args.out)
        if args.debug_out is not None and args.debug_out.resolve() in (
            args.out,
            args.out.with_suffix(".json"),
        ):
            raise ValueError("--out 與 --debug-out 必須使用不同檔名")
    if args.method == "hardcode":
        scan(project, args.start, args.seconds, args.threshold, args.gap)
    else:
        scan_yolo(project, args)
    validate(project)
    if args.command == "scan":
        save(args.project, project)
    if args.out is not None:
        events = [
            e
            for e in project["events"]
            if args.start <= e["time"]
            and (args.seconds is None or e["time"] < args.start + args.seconds)
            and (
                e["label"] == "made"
                or (
                    e["label"] == "candidate"
                    and e.get("detector", "hardcode") == args.method
                )
            )
        ]
        render(project, args.out, events=events)


def _project_command(args: argparse.Namespace) -> None:
    if args.command == "init" and args.project.exists():
        raise ValueError("project 已存在，請指定新的 --project 路徑")
    if args.command in ("init", "auto"):
        project = dict(
            source=str(args.source.expanduser().resolve()),
            session_id=args.source.stem,
            rim_crop=args.rim_crop,
            highlight_crop=args.highlight_crop,
            events=[],
        )
    else:
        project = read_json(args.project)
    validate(project)
    if args.command == "init":
        save(args.project, project)
        print("已建立。請先調整 JSON 的籃框／精華裁切座標，再開始掃描。")
    elif args.command == "check":
        print("FFmpeg:", ffmpeg())
        print(
            "資料有效；",
            len(project["events"]),
            "事件，",
            len(selected(project)),
            "確認進球",
        )
    elif args.command == "add":
        event_id = f"event_{round(args.time * 1000)}"
        project["events"].append(candidate_event(event_id, args.time))
        validate(project)
        save(args.project, project)
    elif args.command == "label":
        matches = [e for e in project["events"] if e["id"] == args.id]
        if not matches:
            raise ValueError("找不到事件 ID")
        matches[0]["label"] = args.value
        save(args.project, project)
    elif args.command in ("scan", "auto"):
        _scan(args, project)
    else:
        {"review": review, "render": render, "dataset": dataset}[args.command](
            project, args.out.resolve()
        )


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.command == "predict":
        _predict(args, parser)
        return
    if args.command == "render":
        if args.from_json is not None:
            if args.out is None:
                args.out = args.from_json.with_name(
                    args.from_json.stem + "_reviewed.mp4"
                )
            _render_from_json(args)
            return
        if args.out is None:
            parser.error("需要 --out 或 --from-json")
        if args.exclude_highlights is not None:
            parser.error("--exclude-highlights 需要搭配 --from-json")
    if args.command in ("scan", "auto"):
        if args.crop_scale is not None and args.method != "yolo":
            parser.error("--crop-scale 需要搭配 --method yolo")
    _project_command(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as e:
        raise SystemExit(f"錯誤：{e}")
