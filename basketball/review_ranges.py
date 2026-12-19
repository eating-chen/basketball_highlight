"""Create silent H.264 review reels with source time, shot ID and ±2 s context."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

from basketball.config import REPORTS, game_source

OUT = REPORTS / "review"


def make_clip(job: tuple) -> Path:
    game, e, folder = job
    cx, cy = {4: (888, 532), 5: (890, 538)}.get(game, (998, 484))
    file = folder / f"{e['id']:03}.mp4"
    start = e["start"] - 2
    length = e["end"] - start + 2
    title = f"G{game:02}   #{e['id']:02}     {e['range'].replace('–', ' - ').replace(':', chr(92) + ':')}"
    font = "fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
    active = f"enable='gte(t,2)*lt(t,{length - 2})'"
    graph = (
        f"[0:v:0]fps=30,trim=end_frame={30 * length},setpts=N/(30*TB),split=2[a][b];"
        f"[a]crop=800:480:{cx - 400}:{cy - 274}[left];[b]crop=200:240:{cx - 100}:{cy - 120},scale=400:480[right];"
        "[left][right]hstack,pad=1200:552:0:72:color=0x122231,"
        "drawbox=x=798:y=72:w=4:h=480:c=0x122231:t=fill,"
        f"drawtext={font}:text='{title}':x=22:y=20:fontsize=29:fontcolor=white,"
        f"drawtext={font}:text='SRC  %{{pts\\:gmtime\\:{start}\\:%M\\\\\\:%S}}':x=565:y=21:fontsize=28:fontcolor=white,"
        f"drawbox=x=917:y=10:w=262:h=46:c=0x374B61:t=fill,"
        f"drawtext={font}:text='CONTEXT':x=991:y=21:fontsize=25:fontcolor=white,"
        f"drawbox=x=917:y=10:w=262:h=46:c=0x49e2b2:t=fill:{active},"
        f"drawtext={font}:text='IN RANGE':x=985:y=21:fontsize=25:fontcolor=0x122231:{active},"
        f"drawbox=x=0:y=64:w=1200:h=8:c=0x49e2b2:t=fill:{active},format=yuv420p[v]"
    )
    tmp = file.with_suffix(".partial.mp4")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "3"]
    cmd += ["-ss", str(start), "-t", str(length + 0.08), "-i", str(game_source(game))]
    cmd += ["-filter_complex_threads", "1", "-filter_complex", graph]
    cmd += ["-map", "[v]", "-an", "-c:v", "libx264", "-preset", "ultrafast"]
    cmd += ["-threads", "2", "-crf", "18", "-movflags", "+faststart", str(tmp)]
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
        duration = e["end"] - e["start"] + 4
        cuts.append(dict(**e, offset=offset, duration=duration))
        offset += duration
    movie = OUT / f"G{game:02}.mp4"
    metadata = movie.with_suffix(".json")
    if (
        movie.exists()
        and metadata.exists()
        and json.loads(metadata.read_text()) == cuts
    ):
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", type=int, choices=range(1, 6))
    chosen = parser.parse_args().game
    OUT.mkdir(exist_ok=True, parents=True)
    for game in [chosen] if chosen else range(1, 6):
        cuts = build_reel(game)
        print(f"G{game:02}", len(cuts), "events", flush=True)
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = {
        f"G0{g}": json.loads((OUT / f"G0{g}.json").read_text())
        for g in range(1, 6)
        if (OUT / f"G0{g}.json").exists() and (OUT / f"G0{g}.mp4").exists()
    }
    (OUT / "index.html").write_text(
        page.replace(
            "__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
        )
    )


if __name__ == "__main__":
    main()
