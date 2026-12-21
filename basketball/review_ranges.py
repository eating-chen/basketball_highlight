"""Create silent H.264 review reels with one second after each labeled range."""

import argparse
import base64
import json
from concurrent.futures import ThreadPoolExecutor
from math import isclose
from pathlib import Path
from subprocess import PIPE, run
from tempfile import TemporaryDirectory

from basketball.config import INTERIM, PROCESSED, REPORTS, game_source
from basketball.event_split import MADE_TAIL_SECONDS, labeled_window
from basketball.features import (
    FPS,
    FRAME_SHAPE,
    HALF_WINDOW,
    MOTION_GATE,
    SCORE_THRESHOLD,
    sample_window,
)
from basketball.json_io import read_json

OUT = REPORTS / "review"
TAIL_SECONDS = MADE_TAIL_SECONDS


def _clip_command(game: int, e: dict, *, fp: bool = False) -> list[str]:
    cx, cy = {4: (888, 532), 5: (890, 538)}.get(game, (998, 484))
    start = e["start"]
    length = e["end"] - start + TAIL_SECONDS
    font = "fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
    active = f"enable='lt(t,{e['end'] - start})'"
    timing = f"fps=30,trim=end_frame={30 * length},setpts=N/(30*TB)"
    badge = "IN RANGE"
    if fp:
        first = round(start * FPS)
        stop = round((start + length) * FPS)
        timing = f"trim=end_frame={stop - first},setpts=PTS-STARTPTS"
        active = f"enable='lt(n,{round(e['end'] * FPS) - first})'"
        # Seek just before the first sampled frame to avoid rounding past its PTS.
        start = max(0, (first - 0.1) / FPS)
        tag = "TRAIN" if e.get("role") == "train" else "FP"
        title = f"{tag} #{e['id']:02}   G{game:02}    48 FRAMES"
        badge = "MODEL 4s"
    else:
        title = f"G{game:02}   #{e['id']:02}     {e['range'].replace('–', ' - ').replace(':', chr(92) + ':')}"
    graph = (
        f"[0:v:0]{timing},split=2[a][b];"
        f"[a]crop=800:480:{cx - 400}:{cy - 274}[left];[b]crop=200:240:{cx - 100}:{cy - 120},scale=400:480[right];"
        "[left][right]hstack,pad=1200:552:0:72:color=0x122231,"
        "drawbox=x=798:y=72:w=4:h=480:c=0x122231:t=fill,"
        f"drawtext={font}:text='{title}':x=22:y=20:fontsize=29:fontcolor=white,"
        f"drawtext={font}:text='SRC  %{{pts\\:gmtime\\:{start}\\:%M\\\\\\:%S}}':x=565:y=21:fontsize=28:fontcolor=white,"
        f"drawbox=x=917:y=10:w=262:h=46:c=0x374B61:t=fill,"
        f"drawtext={font}:text='CONTEXT':x=991:y=21:fontsize=25:fontcolor=white,"
        f"drawbox=x=917:y=10:w=262:h=46:c=0x49e2b2:t=fill:{active},"
        f"drawtext={font}:text='{badge}':x=985:y=21:fontsize=25:fontcolor=0x122231:{active},"
        f"drawbox=x=0:y=64:w=1200:h=8:c=0x49e2b2:t=fill:{active},format=yuv420p[v]"
    )
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "3"]
    cmd += ["-ss", str(start), "-t", str(length + 0.08), "-i", str(game_source(game))]
    cmd += ["-filter_complex_threads", "1", "-filter_complex", graph]
    return cmd + ["-map", "[v]", "-an", "-c:v", "libx264", "-threads", "2"]


def make_clip(job: tuple) -> Path:
    game, e, folder = job
    file = folder / f"{e['id']:03}.mp4"
    tmp = file.with_suffix(".partial.mp4")
    cmd = _clip_command(game, e)
    cmd += ["-preset", "ultrafast", "-crf", "18", "-movflags", "+faststart", str(tmp)]
    run(cmd, check=True)
    tmp.replace(file)
    return file


def review_events(game: int) -> list[dict]:
    source = game_source(game)
    if game == 5:
        from basketball.prepare_game5 import read_ranges

        return read_ranges(source.with_suffix(".txt").read_text())
    return json.loads(source.with_name(source.stem + "_made_ranges.json").read_text())[
        "events"
    ]


def build_reel(game: int) -> list[dict]:
    events = review_events(game)
    cuts = []
    offset = 0
    for e in events:
        duration = e["end"] - e["start"] + TAIL_SECONDS
        cuts.append(dict(**e, offset=offset, duration=duration))
        offset += duration
    movie = OUT / f"G{game:02}.mp4"
    metadata = movie.with_suffix(".json")
    # Keep manual sample checks with the same annotation across reel rebuilds.
    previous = read_json(metadata) if metadata.is_file() else []
    reviews = {
        (c["id"], c["start"], c["end"]): c["sample_review"]
        for c in previous
        if "sample_review" in c
    }
    for cut in cuts:
        key = cut["id"], cut["start"], cut["end"]
        if key in reviews:
            cut["sample_review"] = reviews[key]
    if movie.exists() and previous == cuts:
        return cuts
    with TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        with ThreadPoolExecutor(2) as pool:
            clips = list(pool.map(make_clip, [(game, e, folder) for e in events]))
        playlist = folder / "clips.txt"
        playlist.write_text("".join(f"file '{clip.name}'\n" for clip in clips))
        dest = folder / movie.name
        run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-f",
                "concat",
                "-i",
                str(playlist),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(dest),
            ],
            check=True,
        )
        dest.replace(movie)
        metadata.write_text(json.dumps(cuts, ensure_ascii=False, indent=2))
    return cuts


def _frame_sheet(images) -> str:
    """Pack RGB crops into rows of eight for offline inspection."""
    import cv2
    import numpy as np

    sheet = np.vstack([np.hstack(row) for row in np.split(images, len(images) // 8)])
    ok, encoded = cv2.imencode(
        ".jpg", sheet[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90]
    )
    if not ok:
        raise ValueError("Failed to encode sample frames")
    return base64.b64encode(encoded).decode("ascii")


def _preview(frames, start: int) -> dict:
    window = sample_window(start)
    return dict(
        frames=list(range(window.start, window.stop, window.step)),
        sheet=_frame_sheet(frames[window]),
    )


def review_data(game: int, cuts: list[dict]) -> list[dict]:
    """Attach motion and verified training frames to the page, not the video cache."""
    key = f"G{game:02}"
    split = PROCESSED / f"{key}_split.json"
    samples = PROCESSED / f"{key}.json"
    cache = INTERIM / key / "frames.rgb"
    if not all(path.is_file() for path in (split, samples, cache)):
        return cuts

    import numpy as np

    labels = [(s["role"], e) for s in read_json(split) for e in s["events"]]
    doc = read_json(samples)
    if doc.get("made_tail_seconds") != MADE_TAIL_SECONDS:
        print(f"{key}: run make data to review the extended samples")
        return cuts
    positives = [a for g, a, label in doc["train"] if g == game and label == 1]
    if len(labels) != len(cuts) or len(positives) != sum(
        r == "train" for r, _ in labels
    ):
        print(f"{key}: labels changed, run make data to review training samples")
        return cuts
    frames = np.memmap(cache, "uint8", "r").reshape(-1, *FRAME_SHAPE)
    starts = iter(positives)
    rows = []
    for cut, (role, label) in zip(cuts, labels, strict=True):
        if any(cut[k] != label[k] for k in ("id", "start", "end")):
            print(f"{key}: split and review labels differ, skipping sample preview")
            return cuts
        start, peak, score = labeled_window(
            frames, label, tail_seconds=MADE_TAIL_SECONDS
        )
        row = dict(
            cut, role=role, peak=peak, score=score, in_tail=peak / FPS >= label["end"]
        )
        if role == "train":
            if start != next(starts):
                print(
                    f"{key} #{cut['id']}: training start mismatch, skipping sample preview"
                )
                return cuts
            row.update(_preview(frames, start), shifted=start != peak - HALF_WINDOW)
            review = cut.get("sample_review", {})
            center = review.get("rim_frame")
            if center is not None and review.get("start") == start:
                # A visual reference for the reviewer only, never a training override.
                first = center - HALF_WINDOW
                last = center + HALF_WINDOW
                if first >= round(label["start"] * FPS) and last < round(
                    (label["end"] + MADE_TAIL_SECONDS) * FPS
                ):
                    row["rim"] = dict(_preview(frames, first), center=center)
            old, old_peak, old_score = labeled_window(frames, label)
            if old != start:
                row["original"] = dict(
                    _preview(frames, old), peak=old_peak, score=old_score
                )
                if review and review["start"] == old:
                    row["original"]["quality"] = review["quality"]
        rows.append(row)
    return rows


def select_candidates(rows: list[dict], limit: int = 20) -> list[dict]:
    """Alternate games by score rank and avoid adjacent windows."""
    per_game: dict[int, list[float]] = {}
    ranked = []
    for row in sorted(rows, key=lambda r: -r["score"]):
        starts = per_game.setdefault(row["game"], [])
        if all(abs(row["start"] - t) >= 8 for t in starts):
            ranked.append((len(starts), row))
            starts.append(row["start"])
    return [row for _, row in sorted(ranked, key=lambda pair: pair[0])[:limit]]


def expanded_candidates(
    rows: list[dict], prior_review: Path | None = None
) -> list[dict]:
    """Keep the initial shortlist IDs, then add the rest and shifted windows."""
    from basketball.dataset import mining_windows, read_review_rows

    original = {
        (g, a, b) for game in range(1, 6) for g, a, b, _ in mining_windows(game)
    }
    prior = read_review_rows(prior_review, dense=True) if prior_review else {}
    regular, shifted, supplemental = [], [], []
    for row in sorted(rows, key=lambda r: (-r["score"], r["game"], r["start"])):
        key = row["game"], row["start"], row["end"]
        candidate = dict(row, dense=True)
        if key in prior:
            score, verdict, _ = prior.pop(key)
            if not isclose(row["score"], score, abs_tol=1e-5):
                raise ValueError(f"Review score no longer matches {key}")
            if verdict != "待確認":
                candidate["review"] = verdict
        if row["score"] <= SCORE_THRESHOLD:
            candidate["supplemental"] = True
            supplemental.append(candidate)
        elif key in original:
            regular.append(candidate)
        else:
            shifted.append(candidate)
    if prior:
        raise ValueError("Review contains unmatched training windows")
    shortlist = select_candidates(regular)
    remaining = [row for row in regular if row not in shortlist]
    return shortlist + remaining + shifted + supplemental


def fp_review(
    rows: list[dict], *, training: bool = False, first_id: int = 1
) -> list[dict]:
    """Render 48-frame reviews without mixing validation and training labels."""
    import numpy as np

    from basketball.dataset import uniform_indices

    clips = []
    if not training:
        rows = sorted(rows, key=lambda r: (r["game"], r["start"]))
    for index, row in enumerate(rows, first_id):
        game = row["game"]
        key = f"G{game:02}"
        start, end = row["start"], row["end"]
        frames = uniform_indices(start, end, 48)
        cache = np.memmap(INTERIM / key / "frames.rgb", "uint8", "r")
        images = cache.reshape(-1, *FRAME_SHAPE)[frames]
        clip = dict(
            id=index,
            game=key,
            start=start,
            end=end,
            center=(start + end) / 2,
            score=row["score"],
            frames=frames.tolist(),
            sheet=_frame_sheet(images),
        )
        if training:
            clip["role"] = "train"
            for field in ("dense", "review", "supplemental"):
                if field in row:
                    clip[field] = row[field]
        else:
            clip.update(
                nearest=row["truth_id"],
                annot=row["truth_range"],
                distance=row["distance_to_range"],
            )
        cmd = _clip_command(game, clip, fp=True)
        cmd += [
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-bf",
            "0",
            "-g",
            "30",
            "-map_metadata",
            "-1",
            "-write_tmcd",
            "0",
            "-movflags",
            "+frag_keyframe+empty_moov+default_base_moof",
            "-f",
            "mp4",
            "pipe:1",
        ]
        video = run(cmd, stdout=PIPE, check=True).stdout
        clip["video"] = base64.b64encode(video).decode("ascii")
        clips.append(clip)
        total = first_id + len(rows) - 1
        print(f"Review {index}/{total} {key} {start}–{end}", flush=True)
    return clips


def publish_page(
    data: dict | None = None,
    *,
    fp_clips: list[dict] | None = None,
    candidates: list[dict] | None = None,
) -> None:
    """Update one review without replacing the other review's embedded data."""
    path = OUT / "index.html"
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    previous = path.read_text(encoding="utf-8") if path.is_file() else ""
    page = page.replace("__FPS__", str(FPS)).replace("__GATE__", str(MOTION_GATE))
    for name, token, payload in (
        ("games", "__DATA__", data),
        ("fp48", "__FP48__", fp_clips),
        ("train48", "__TRAIN48__", candidates),
    ):
        if payload is None:
            saved = previous.partition(f"const {name} = ")[2].partition(";\n")[0]
            payload = json.loads(saved) if saved else ({} if name == "games" else [])
        page = page.replace(
            token, json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
        )
    path.write_text(page, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--game", type=int, choices=range(1, 6))
    action.add_argument(
        "--fp48",
        action="store_true",
        help="Review the 48-frame validation false positives",
    )
    action.add_argument(
        "--mine48",
        action="store_true",
        help="Review high-scoring unlabeled training windows",
    )
    action.add_argument(
        "--mine48-all",
        action="store_true",
        help="Review all high-scoring training windows at two-second intervals",
    )
    parser.add_argument(
        "--prior-review", type=Path, help="Restore a training review TSV"
    )
    args = parser.parse_args()
    if args.prior_review and not args.mine48_all:
        parser.error("--prior-review requires --mine48-all")
    chosen = args.game
    OUT.mkdir(exist_ok=True, parents=True)
    if args.fp48 or args.mine48 or args.mine48_all:
        import torch

        from basketball.config import KINETICS_WEIGHTS
        from basketball.modeling.train import mine_training_candidates, uniform_probe

        torch.set_num_threads(6)
        if args.mine48 or args.mine48_all:
            if args.mine48_all:
                candidates = expanded_candidates(
                    mine_training_candidates(dense=True), args.prior_review
                )
            else:
                candidates = select_candidates(mine_training_candidates())
            publish_page(candidates=fp_review(candidates, training=True))
            return
        reports = uniform_probe(48, KINETICS_WEIGHTS)
        rows = [r for report in reports for r in report["rows"] if r["status"] == "FP"]
        publish_page(fp_clips=fp_review(rows))
        return
    for game in [chosen] if chosen else range(1, 6):
        cuts = build_reel(game)
        print(f"G{game:02}", len(cuts), "events", flush=True)
    data = {}
    for g in range(1, 6):
        movie = OUT / f"G{g:02}.mp4"
        metadata = movie.with_suffix(".json")
        if movie.is_file() and metadata.is_file():
            cuts = read_json(metadata)
            if cuts and all(
                c["duration"] == c["end"] - c["start"] + TAIL_SECONDS for c in cuts
            ):
                data[movie.stem] = review_data(g, cuts)
    publish_page(data)


if __name__ == "__main__":
    main()
