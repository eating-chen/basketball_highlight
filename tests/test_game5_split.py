import base64
import json
import tempfile
import unittest
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from basketball import prepare_game5 as fifth
from basketball import review_ranges
from basketball.event_split import blocks
from basketball.prepare_game5 import COUNT, FPS, SOURCE, read_ranges


class ReviewRangesTests(unittest.TestCase):
    def test_expansion_keeps_existing_ids_and_all_overlapping_windows(self):
        rows = [
            dict(game=g, start=t, end=t + 4, score=s)
            for g, t, s in [(1, 2, 0.99), (1, 0, 0.95), (1, 4, 0.8), (2, 8, 0.3)]
        ]
        prior = {(1, 0, 4): (0.95, "沒進 · 彈框", 0)}
        with (
            patch(
                "basketball.dataset.mining_windows",
                side_effect=lambda g: [(g, t, t + 4, None) for t in (0, 4, 8)],
            ),
            patch("basketball.dataset.read_review_rows", return_value=prior.copy()),
        ):
            clips = review_ranges.expanded_candidates(rows, Path("prior.tsv"))
        self.assertEqual([r["start"] for r in clips], [0, 4, 2, 8])
        self.assertEqual(clips[0]["review"], "沒進 · 彈框")
        self.assertTrue(all("review" not in r for r in clips[1:]))
        self.assertTrue(clips[-1]["supplemental"])
        self.assertTrue(all(r["dense"] for r in clips))
        with (
            patch("basketball.dataset.mining_windows", return_value=[]),
            patch("basketball.dataset.read_review_rows", return_value=prior),
            self.assertRaisesRegex(ValueError, "score"),
        ):
            review_ranges.expanded_candidates(
                [dict(rows[1], score=0.6)], Path("prior.tsv")
            )

    def test_selection_spreads_review_across_games_and_skips_neighbors(self):
        rows = [
            dict(game=g, start=a, score=s)
            for g, a, s in [
                (1, 0, 0.8),
                (1, 4, 0.9),
                (1, 12, 0.85),
                (2, 4, 0.6),
                (3, 0, 0.55),
            ]
        ]
        result = review_ranges.select_candidates(rows, limit=4)
        self.assertEqual(result, [rows[1], rows[3], rows[4], rows[2]])

    def test_review_tabs_survive_independent_rebuilds(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(review_ranges, "OUT", Path(tmp)),
        ):
            labels = {"G01": [{"id": 2}]}
            clips = [{"id": 1, "video": "base64"}]
            review_ranges.publish_page(labels)
            review_ranges.publish_page(fp_clips=clips)
            candidates = [{"id": 1, "role": "train", "video": "different"}]
            review_ranges.publish_page(candidates=candidates)
            page = (Path(tmp) / "index.html").read_text()
            self.assertIn(f"const games = {json.dumps(labels)};", page)
            self.assertIn(f"const fp48 = {json.dumps(clips)};", page)
            self.assertIn(f"const train48 = {json.dumps(candidates)};", page)
            review_ranges.publish_page(labels)
            self.assertEqual((Path(tmp) / "index.html").read_text(), page)

    @unittest.skipUnless(find_spec("cv2"), "requires detection extra")
    def test_fp_reel_preserves_source_rate_and_shows_all_48_frames(self):
        import cv2
        import numpy as np

        from basketball.dataset import uniform_indices

        row = dict(
            game=1,
            start=1.5,
            end=5.5,
            prediction_time=3.5,
            score=0.75,
            truth_id=11,
            truth_range="00:08–00:11",
            distance_to_range=4.5,
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(review_ranges, "INTERIM", Path(tmp)),
            patch.object(review_ranges, "run") as run,
        ):
            folder = Path(tmp) / "G01"
            folder.mkdir()
            np.zeros((360, 128, 128, 3), dtype=np.uint8).tofile(folder / "frames.rgb")
            run.return_value.stdout = b"review"
            (clip,) = review_ranges.fp_review([row])
            cmd = run.call_args.args[0]
            training_row = dict(game=1, start=1.5, end=5.5, score=0.75)
            (candidate,) = review_ranges.fp_review([training_row], training=True)
            self.assertEqual(candidate["role"], "train")
            self.assertNotIn("nearest", candidate)
            self.assertIn("TRAIN #01", " ".join(run.call_args.args[0]))
        graph = cmd[cmd.index("-filter_complex") + 1]
        self.assertNotIn("fps=30", graph)
        self.assertIn("MODEL 4s", graph)
        self.assertIn("CONTEXT", graph)
        self.assertIn(f"trim=end_frame={round(6.5 * FPS) - round(1.5 * FPS)},", graph)
        self.assertEqual(clip["frames"], uniform_indices(1.5, 5.5, 48).tolist())
        data = np.frombuffer(base64.b64decode(clip["sheet"]), np.uint8)
        self.assertEqual(cv2.imdecode(data, cv2.IMREAD_COLOR).shape, (768, 1024, 3))
        self.assertEqual(base64.b64decode(clip["video"]), b"review")
        self.assertEqual(clip["center"], 3.5)

    def test_review_includes_all_five_annotations_in_order(self):
        for game, count in enumerate((78, 21, 54, 56, 30), 1):
            with self.subTest(game=game):
                events = review_ranges.review_events(game)
                expected = list(range(1, count + 1))
                if game == 1:
                    expected = [i for i in range(1, 80) if i != 17]
                self.assertEqual([e["id"] for e in events], expected)
                self.assertTrue(all(0 <= e["start"] < e["end"] for e in events))

    def test_clip_starts_at_label_and_only_adds_one_second_at_end(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(
                review_ranges,
                "run",
                side_effect=lambda cmd, check: Path(cmd[-1]).touch(),
            ) as run,
        ):
            event = dict(id=1, start=4, end=8, range="00:04–00:08")
            review_ranges.make_clip((5, event, Path(tmp)))
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[cmd.index("-ss") + 1], "4")
            graph = cmd[cmd.index("-filter_complex") + 1]
            self.assertIn("trim=end_frame=150,", graph)
            self.assertIn("enable='lt(t,4)'", graph)

    @unittest.skipUnless(find_spec("cv2"), "requires detection extra")
    def test_review_only_shows_verified_training_samples(self):
        import cv2
        import numpy as np

        cuts = [dict(id=1, start=0, end=2), dict(id=2, start=4, end=6)]
        spans = [dict(role="train", events=cuts[:1]), dict(role="val", events=cuts[1:])]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.multiple(review_ranges, PROCESSED=Path(tmp), INTERIM=Path(tmp)),
        ):
            root = Path(tmp)
            self.assertEqual(review_ranges.review_data(1, cuts), cuts)
            (root / "G01").mkdir()
            raw = np.zeros((420, 128, 128, 3), dtype=np.uint8)
            raw[10:] = 200
            raw[142:144] = 0  # Stronger motion only after the original range.
            raw.tofile(root / "G01/frames.rgb")
            (root / "G01_split.json").write_text(json.dumps(spans))
            samples = root / "G01.json"
            cuts[0]["sample_review"] = dict(start=0, quality="沒拍到")
            doc = dict(made_tail_seconds=1, train=[[1, 112, 1], [1, 0, 0]])
            samples.write_text(json.dumps(doc))
            train, val = review_ranges.review_data(1, cuts)
            self.assertEqual(train["frames"], list(range(112, 173, 4)))
            self.assertTrue(train["in_tail"])
            self.assertFalse(train["shifted"])
            self.assertEqual(train["peak"], 142)
            original = train["original"]
            self.assertEqual(original["quality"], "沒拍到")
            self.assertEqual(original["peak"], 8)
            self.assertAlmostEqual(original["score"], 80)
            self.assertGreater(train["score"], original["score"])
            self.assertEqual(original["frames"], list(range(0, 61, 4)))
            data = np.frombuffer(base64.b64decode(original["sheet"]), np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
            self.assertEqual(image.shape, (256, 1024, 3))
            self.assertEqual((image[60, 60, 0], image[-60, -60, 0]), (0, 200))
            self.assertEqual(val["role"], "val")
            self.assertNotIn("frames", val)
            self.assertNotIn("sheet", val)
            self.assertNotIn("original", val)
            cuts[0]["sample_review"]["rim_frame"] = 48
            self.assertNotIn("rim", review_ranges.review_data(1, cuts)[0])
            cuts[0]["sample_review"]["start"] = 112
            checked = review_ranges.review_data(1, cuts)[0]
            self.assertEqual(checked["rim"]["frames"], list(range(18, 79, 4)))
            self.assertEqual(checked["frames"], train["frames"])
            self.assertNotIn("quality", checked["original"])
            doc["train"][0][1] = 1
            samples.write_text(json.dumps(doc))
            self.assertEqual(review_ranges.review_data(1, cuts), cuts)

    def test_review_reuses_the_reel_and_only_publishes_matching_pairs(self):
        events = [
            dict(id=1, start=4, end=8, range="00:04–00:08"),
            dict(id=2, start=43, end=46, range="00:43–00:46"),
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(review_ranges, "OUT", Path(tmp)),
            patch.object(review_ranges, "PROCESSED", Path(tmp)),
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
            path = Path(tmp) / "G05.json"
            cuts = json.loads(path.read_text())
            review = dict(start=240, quality="沒拍到")
            cuts[0]["sample_review"] = review
            path.write_text(json.dumps(cuts))
            review_ranges.main()
            self.assertEqual(clip.call_count, 2)
            cuts = json.loads((Path(tmp) / "G05.json").read_text())
            self.assertEqual(cuts[0]["sample_review"], review)
            self.assertEqual(
                [(c["offset"], c["duration"]) for c in cuts], [(0, 5), (5, 4)]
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
        self.assertEqual(
            events, read_ranges(self.video.with_suffix(".txt").read_text())
        )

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
