"""Create silent H.264 review reels with source time, shot ID and ±2 s context."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import run

OUT = Path("output/range_review")


def stem(game):
    return "data/20261130/20261130-1" if game == 4 else f"data/20261207-{game}"


def make_clip(job):
    game, e = job
    cx, cy = (888, 532) if game == 4 else (998, 484)
    folder = OUT / f"G{game:02}"
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{e['id']:03}.mp4"
    start = e["start"] - 2
    length = e["end"] - start + 2
    if file.exists():
        return file, length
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
    cmd += ["-ss", str(start), "-t", str(length + 0.08), "-i", f"{stem(game)}.MP4"]
    cmd += ["-filter_complex_threads", "1", "-filter_complex", graph]
    cmd += ["-map", "[v]", "-an", "-c:v", "libx264", "-preset", "ultrafast"]
    cmd += ["-threads", "2", "-crf", "18", "-movflags", "+faststart", str(tmp)]
    run(cmd, check=True)
    tmp.replace(file)
    return file, length


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", type=int, choices=range(1, 5))
    chosen = parser.parse_args().game
    OUT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(2) as pool:
        for game in [chosen] if chosen else [2, 1, 3]:
            events = json.loads(Path(f"{stem(game)}_made_ranges.json").read_text())[
                "events"
            ]
            cuts = []
            offset = 0
            for e, (file, length) in zip(
                events, pool.map(make_clip, [(game, e) for e in events])
            ):
                cuts.append(
                    dict(
                        **e,
                        offset=offset,
                        duration=length,
                        file=str(file.relative_to(OUT)),
                    )
                )
                offset += length
                if e["id"] % 10 == 0:
                    print(game, e["id"], flush=True)
            prefix = OUT / f"G{game:02}"
            playlist = prefix.with_suffix(".txt")
            playlist.write_text("".join("file '" + e["file"] + "'\n" for e in cuts))
            prefix.with_suffix(".json").write_text(
                json.dumps(cuts, ensure_ascii=False, indent=2)
            )
            cmd = ["ffmpeg", "-v", "error", "-n", "-f", "concat", "-safe", "0"]
            cmd += ["-i", str(playlist), "-c", "copy", "-movflags", "+faststart"]
            run([*cmd, str(prefix.with_suffix(".mp4"))], check=True)
            print(game, offset, flush=True)

    page = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = {
        f"G0{g}": json.loads((OUT / f"G0{g}.json").read_text())
        for g in range(1, 6)
        if (OUT / f"G0{g}.json").exists()
    }
    (OUT / "index.html").write_text(
        page.replace(
            "__DATA__", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
        )
    )
