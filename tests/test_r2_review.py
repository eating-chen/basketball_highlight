import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import highlights
from basketball.r2_render import export, manifest, plan


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.scan = dict(
            frames=3000,
            source=__file__,
            weights={"5": "baseline", "5-extra": "retrained"},
            roi=[128, 128, 888, 412],
            gate=8,
            threshold=0.5,
            candidates=[
                {
                    "frame": frame,
                    "time": frame * 1001 / 60000,
                    "models": ["5", "5-extra"] if extra > 0.5 else ["5"],
                    "5": score,
                    "5-extra": extra,
                }
                for frame, score, extra in (
                    (600, 0.8, 0.7), (720, 0.9, 0.1), (1800, 0.95, 0.99)
                )
            ],
        )

    def test_shared_clip_can_drop_one_prediction(self):
        self.assertEqual(len(plan(self.scan, "5")[0]), 2)
        project = manifest(self.scan, "5", 1)
        highlights.validate(project)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "game.mp4"
            with (
                patch("basketball.r2_render.render", return_value="parts/mock.mov"),
                patch(
                    "basketball.r2_render.run",
                    side_effect=lambda args: Path(args[-1]).touch(),
                ),
            ):
                export(project, project["events"], out)
                doc = json.loads(out.with_suffix(".json").read_text())
                self.assertEqual(
                    [e["highlight_number"] for e in doc["events"]], [1, 2, 3]
                )
                self.assertAlmostEqual(
                    doc["events"][0]["display_end"], doc["events"][1]["display_start"]
                )
                with patch(
                    "sys.argv",
                    [
                        "highlights.py",
                        "render",
                        "--from-json",
                        str(out.with_suffix(".json")),
                        "--exclude-highlights",
                        "2",
                    ],
                ):
                    highlights.main()
                updated = json.loads((Path(tmp) / "game_reviewed.json").read_text())
                self.assertEqual(
                    [(e["frame"], e["highlight_title"]) for e in updated["events"]],
                    [(600, "highlight/1"), (1800, "highlight/2")],
                )
                self.assertEqual(json.loads(out.with_suffix(".json").read_text()), doc)

    def test_preview_collision_stops_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "game.mp4"
            source = out.parent / "preview" / out.name
            source.parent.mkdir()
            source.write_bytes(b"original")
            argv = ["highlights.py", "predict", str(source), "--out", str(out)]
            with patch("sys.argv", argv), patch("basketball.modeling.predict.crop") as crop:
                with self.assertRaises(SystemExit):
                    highlights.main()
                crop.assert_not_called()
            self.assertEqual(source.read_bytes(), b"original")
            self.assertFalse(out.exists())

    def test_clip_rejects_source_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "game.mp4"
            source.touch()
            alias = source.with_name("alias.mp4")
            alias.hardlink_to(source)
            with patch("basketball.editing.run") as run:
                with self.assertRaises(ValueError):
                    highlights.clip({"source": str(source)}, 0, 2, alias, None)
                run.assert_not_called()

    def test_render_uses_original_filter_and_reuses_matching_parts(self):
        from basketball.r2_render import render

        event = dict(frame=300, number=1, first=0, stop=210)
        clip = dict(events=[event], start=0, end=210)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "basketball.r2_render.run",
                side_effect=lambda args: Path(args[-1]).touch(),
            ) as run,
        ):
            render(__file__, Path(tmp), clip)
            render(__file__, Path(tmp), clip)
            run.assert_called_once()
            args = run.call_args.args[0]
            self.assertTrue(
                args[args.index("-vf") + 1].startswith(
                    "fps=30000/1001,trim=end_frame=210,"
                )
            )
            render(__file__, Path(tmp), dict(clip, end=212))
            self.assertEqual(run.call_count, 2)

    def test_fractional_rate_and_odd_frame_limit(self):
        self.scan["frames"] = 1803
        clips, count = plan(self.scan, "5")
        self.assertEqual(clips[-1]["end"], 901)
        self.assertEqual(clips[0]["start"], 150)
        self.assertAlmostEqual(
            clips[1]["offset"], (clips[0]["end"] - 150) * 1001 / 30000
        )
        self.assertEqual(count, sum(c["end"] - c["start"] for c in clips))

    def test_saved_reviewed_cuts_keep_their_numbered_events(self):
        for event, codes in zip(self.scan["candidates"], ("45", "5", "45"), strict=True):
            event["models"] = codes
        self.assertEqual(
            [e["frame"] for e in manifest(self.scan, "5")["events"]], [600, 720, 1800]
        )
        with self.assertRaisesRegex(ValueError, "Unknown classifier"):
            manifest(self.scan, "4")

    def test_each_classifier_uses_its_own_selection(self):
        self.assertEqual(
            [e["frame"] for e in manifest(self.scan, "5-extra")["events"]],
            [600, 1800],
        )
        self.scan["candidates"][0]["models"] = "5-extra"
        self.scan["candidates"][1]["models"] = "5"
        self.assertEqual(
            [e["frame"] for e in manifest(self.scan, "5")["events"]], [720, 1800]
        )
