import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from training import prepare_game5 as fifth
from training.event_split import blocks
from training.prepare_game5 import COUNT, FPS, SOURCE, read_ranges


class Game5Split(unittest.TestCase):
    def test_distinct_targets_and_time_groups(self):
        events = read_ranges(SOURCE.with_suffix(".txt").read_text())
        spans = blocks(events, COUNT / FPS, 4, 47, test_target=5)
        by_id = {e["id"]: s["role"] for s in spans for e in s["events"]}
        self.assertEqual(Counter(by_id.values()), {"train": 21, "val": 4, "test": 5})
        self.assertEqual([e for s in spans for e in s["events"]], events)
        for a, b in zip(events, events[1:]):
            if b["start"] - a["end"] <= 12:
                self.assertEqual(by_id[a["id"]], by_id[b["id"]])
        for a, b in zip(spans, spans[1:]):
            self.assertEqual(a["end"], b["start"])

    def test_invalid_ranges_rejected(self):
        text = SOURCE.with_suffix(".txt").read_text()
        for bad in ("00:04-00:03", "00:43-00:47", "00:04-00:65"):
            with self.assertRaises(ValueError):
                read_ranges(text.replace("00:04-00:08", bad))


class Game5Evaluation(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.video = self.root / "game.MP4"
        self.video.touch()
        self.video.with_suffix(".txt").write_text(
            SOURCE.with_suffix(".txt").read_text()
        )
        self.enterContext(patch.multiple(fifth, SOURCE=self.video, CACHE=self.root))
        self.enterContext(patch("basketball.r2_pipeline.crop"))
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

    def evaluate_scan(self, **values):
        (self.root / "scan.json").write_text(json.dumps(dict(self.meta, **values)))
        fifth.prepare_split(self.root)
        return json.loads((self.root / "G05_before_training.json").read_text())

    def test_only_frozen_model_predictions_are_counted(self):
        rows = [
            dict(frame=300 + i, time=5 + i, models=m, **{"4": 0.8, "5": 0.9})
            for i, m in enumerate(("4", "5", ""))
        ]
        result = self.evaluate_scan(
            weights={"4": "a", "5": "b"}, gate=8, threshold=0.5, candidates=rows
        )
        self.assertEqual((result["tp"], result["fp"]), (1, 0))

    def test_legacy_events_are_accepted(self):
        self.assertEqual(self.evaluate_scan(events=[{"time": 5}])["tp"], 1)

    def test_generated_annotations_do_not_replace_source_labels(self):
        original = self.root / "game_made_ranges.json"
        original.write_text("manual")
        output = self.root / "output"
        output.mkdir()
        fifth.prepare_split(output)
        self.assertEqual(original.read_text(), "manual")
        labels = json.loads((output / original.name).read_text())
        self.assertEqual(len(labels["events"]), 30)

    def test_wrong_model_rejected(self):
        with self.assertRaisesRegex(ValueError, "G04"):
            self.evaluate_scan(weights={"5": "b"}, candidates=[])
