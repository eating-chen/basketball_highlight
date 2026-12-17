"""Reproduce or review both models on the three December 14 games."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

from basketball.r2_common import FRAME_BYTES
from basketball.r2_pipeline import crop, predict, save
from basketball.r2_render import OUTPUT_FPS, export, manifest, plan, stamp
from basketball.video_io import ffmpeg

ROOT = Path("output/20261214")


def make(g):
    folder = ROOT / str(g)
    scan = json.loads((folder / "scan.json").read_text())
    report = {}
    for mode in ["diff", "4", "5"]:
        clips, frames = plan(scan, mode)
        if not clips:
            continue
        filename = (
            f"20261214-{g}_" + ("diff" if mode == "diff" else "model" + mode) + ".mp4"
        )
        report[mode] = dict(file=filename, clips=clips, frames=frames)
        path = ROOT / filename
        if path.exists() and path.with_suffix(".json").exists():
            continue
        project = manifest(scan, mode, g)
        export(project, project["events"], path, folder / "parts")
    save(folder / "reels.json", report)


def verify(g):
    scan = json.loads((ROOT / g / "scan.json").read_text())
    reels = json.loads((ROOT / g / "reels.json").read_text())
    assert (ROOT / g / "frames.rgb").stat().st_size == scan["frames"] * FRAME_BYTES
    for row in scan["candidates"]:
        assert row["models"] == "".join(m for m in "45" if row[m] > 0.5)
    for k in ["diff", "4", "5"]:
        clips, expected = plan(scan, k)
        if not clips:
            assert k not in reels
            continue
        assert clips == reels[k]["clips"]
        path = ROOT / reels[k]["file"]
        doc = json.loads(path.with_suffix(".json").read_text())
        events = doc["events"]
        assert [e["frame"] for e in events] == [
            e["frame"] for c in clips for e in c["events"]
        ]
        assert [e["highlight_number"] for e in events] == list(
            range(1, len(events) + 1)
        )
        assert all(
            e["highlight_title"] == f"highlight/{e['highlight_number']}" for e in events
        )
        assert all(
            abs(a["display_end"] - b["display_start"]) < 1e-5
            for a, b in zip(events, events[1:])
        )
        streams = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]
            )
        )["streams"]
        video, audio = streams[:2]
        print(
            path,
            video["nb_frames"],
            expected,
            video["duration"],
            audio["duration"],
            flush=True,
        )
        assert int(video["nb_frames"]) == expected and (
            video["width"],
            video["height"],
        ) == (1920, 1080)
        assert abs(float(video["duration"]) - expected / OUTPUT_FPS) < 0.1
        assert (
            audio["codec_name"] == "aac"
            and abs(float(audio["duration"]) - float(video["duration"])) < 0.1
        )
        subprocess.run(
            [
                ffmpeg(),
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-threads",
                "3",
                "-i",
                str(path),
                "-f",
                "null",
                "-",
            ],
            check=True,
        )


def review():
    games = []
    rows = []
    for n in [1, 2, 3]:
        d = ROOT / str(n)
        if not (d / "reels.json").exists():
            continue
        scan = json.loads((d / "scan.json").read_text())
        reels = json.loads((d / "reels.json").read_text())
        counts = {
            m: sum(e["models"] == m for e in scan["candidates"])
            for m in ["4", "5", "45", ""]
        }
        print(n, counts)
        games.append(dict(id=n, counts=counts, reels=reels, output_fps=OUTPUT_FPS))
        numbers = {
            m: {
                event["frame"]: j
                for j, event in enumerate(
                    (e for c in reel["clips"] for e in c["events"]), 1
                )
            }
            for m, reel in reels.items()
        }
        for e in scan["candidates"]:
            rows.append(
                [
                    f"20261214-{n}.MP4",
                    stamp(e["time"]),
                    e["frame"],
                    round(e["time"], 5),
                    e["4"],
                    e["5"],
                    int(e["4"] > 0.5),
                    int(e["5"] > 0.5),
                    {"45": "both", "4": "only4", "5": "only5", "": "neither"}[
                        e["models"]
                    ],
                    *(
                        numbers.get(m, {}).get(e["frame"], "")
                        for m in ["4", "5", "diff"]
                    ),
                ]
            )
    with (ROOT / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "source",
                "time",
                "frame",
                "seconds",
                "score4",
                "score5",
                "model4",
                "model5",
                "result",
                "highlight4",
                "highlight5",
                "highlight_diff",
            ]
        )
        writer.writerows(rows)
    with (ROOT / "differences.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["source", "time", "highlight4", "highlight5", "highlight_diff", "review"]
        )
        writer.writerows([r[0], r[1], *r[-3:], ""] for r in rows if r[-1])

    (ROOT / "index.html").write_text(PAGE.replace("DATA", json.dumps(games)))


PAGE = Path(__file__).with_suffix(".html").read_text()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["predict", "render", "review", "verify"])
    parser.add_argument("games", nargs="*")
    args = parser.parse_args()
    if args.command == "review":
        review()
    else:
        for g in args.games or ["1", "2", "3"]:
            if g not in ("1", "2", "3"):
                parser.error("Choose 1, 2 or 3")
            if args.command == "predict":
                dest = ROOT / g
                crop(Path(f"data/20261214/20261214-{g}.MP4"), dest)
                predict(dest)
            elif args.command == "render":
                make(int(g))
            else:
                verify(g)
