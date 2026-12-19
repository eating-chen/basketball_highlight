import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from basketball import prepare_game5 as fifth
from basketball import review_ranges
from basketball.event_split import blocks
from basketball.prepare_game5 import COUNT, FPS, SOURCE, read_ranges


class ReviewRangesTests(unittest.TestCase):
    def test_review_includes_all_five_annotations_in_order(self):
        for game, count in enumerate((79, 21, 54, 56, 30), 1):
            with self.subTest(game=game):
                events = review_ranges.review_events(game)
                self.assertEqual([e["id"] for e in events], list(range(1, count + 1)))
                self.assertTrue(all(e["start"] >= 2 for e in events))

    def test_review_reuses_the_reel_and_only_publishes_matching_pairs(self):
        events = [
            dict(id=1, start=4, end=8, range="00:04–00:08"),
            dict(id=2, start=43, end=46, range="00:43–00:46"),
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(review_ranges, "OUT", Path(tmp)),
            patch.object(review_ranges, "review_events", return_value=events),
            patch.object(
                review_ranges, "make_clip", return_value=Path("clip.mp4")
            ) as clip,
            patch.object(
                review_ranges,
                "run",
                side_effect=lambda cmd, check: Path(cmd[-1]).touch(),
            ),
            patch("sys.argv", ["review_ranges", "--game", "5"]),
        ):
            (Path(tmp) / "G01.json").write_text("[]")
            review_ranges.main()
            review_ranges.main()
            self.assertEqual(clip.call_count, 2)
            cuts = json.loads((Path(tmp) / "G05.json").read_text())
            self.assertEqual(
                [(c["offset"], c["duration"]) for c in cuts], [(0, 8), (8, 7)]
            )
            page = (Path(tmp) / "index.html").read_text()
            self.assertIn('"G05":', page)
            self.assertNotIn('"G01":', page)
            self.assertNotIn("__DATA__", page)
            self.assertEqual(list(Path(tmp).glob("*.mp4")), [Path(tmp) / "G05.mp4"])


class Game5Split(unittest.TestCase):
    def test_distinct_targets_and_time_groups(self):
        events = read_ranges(SOURCE.with_suffix(".txt").read_text())
        spans = blocks(events, COUNT / FPS, 4, 47, test_target=5)
        by_id = {e["id"]: s["role"] for s in spans for e in s["events"]}
        self.assertEqual(Counter(by_id.values()), {"train": 21, "val": 4, "test": 5})
        self.assertEqual([e for s in spans for e in s["events"]], events)
        for a, b in zip(events, events[1:], strict=False):
            if b["start"] - a["end"] <= 12:
                self.assertEqual(by_id[a["id"]], by_id[b["id"]])
        for a, b in zip(spans, spans[1:], strict=False):
            self.assertEqual(a["end"], b["start"])

    def test_invalid_ranges_rejected(self):
        text = SOURCE.with_suffix(".txt").read_text()
        for bad in ("00:04-00:03", "00:43-00:47", "00:04-00:65"):
            with self.assertRaises(ValueError):
                read_ranges(text.replace("00:04-00:08", bad))


class Game5Preparation(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.video = self.root / "game.MP4"
        self.video.touch()
        self.video.with_suffix(".txt").write_text(
            SOURCE.with_suffix(".txt").read_text()
        )
        self.enterContext(patch.multiple(fifth, SOURCE=self.video, CACHE=self.root))
        self.enterContext(patch("basketball.modeling.predict.crop"))
        self.meta = dict(
            source=str(self.video),
            mtime=self.video.stat().st_mtime_ns,
            frames=COUNT,
            roi=[128, 128, 0, 0],
        )
        (self.root / "crop.json").write_text(json.dumps(self.meta))
        from types import SimpleNamespace

        size = COUNT * 128 * 128 * 3
        real_stat = Path.stat

        def stat(path, **kwargs):
            if path == self.root / "frames.rgb":
                return SimpleNamespace(st_size=size)
            return real_stat(path, **kwargs)

        self.enterContext(patch.object(Path, "stat", stat))

    def test_split_uses_annotations_without_prediction_cache(self):
        (self.root / "scan.json").write_text("unrelated predictions")
        fifth.prepare_split(self.root)
        spans = json.loads((self.root / "G05_split.json").read_text())
        events = [event for span in spans for event in span["events"]]
        self.assertEqual(events, read_ranges(self.video.with_suffix(".txt").read_text()))

    def test_rejects_crop_from_another_video(self):
        crop = dict(self.meta, source="other.mp4")
        (self.root / "crop.json").write_text(json.dumps(crop))
        with self.assertRaisesRegex(ValueError, "Invalid G05 crop"):
            fifth.prepare_split(self.root)

    def test_generated_annotations_do_not_replace_source_labels(self):
        original = self.root / "game_made_ranges.json"
        original.write_text("manual")
        output = self.root / "output"
        output.mkdir()
        fifth.prepare_split(output)
        self.assertEqual(original.read_text(), "manual")
        labels = json.loads((output / original.name).read_text())
        self.assertEqual(len(labels["events"]), 30)
