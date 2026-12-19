import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import highlights


class EditingTests(unittest.TestCase):
    def setUp(self):
        self.project = dict(
            source=__file__,
            session_id="test",
            rim_crop=[20, 20, 10, 10],
            highlight_crop=[100, 100, 0, 0],
            events=[],
        )

    def test_automatic_export_does_not_relabel_as_confirmed(self):
        event = dict(
            id="yolo_10000",
            time=10,
            start=2,
            end=12,
            label="candidate",
            detector="yolo",
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("basketball.editing.clip"),
            patch("basketball.editing.run"),
        ):
            out = Path(tmp) / "auto.mp4"
            highlights.render(self.project, out, events=[event])
            result = json.loads(out.with_suffix(".json").read_text())
            self.assertEqual(result["selection"], "automatic")
            self.assertEqual(result["events"][0]["label"], "candidate")

    def test_numbered_highlights_follow_output_order_without_mutating_events(self):
        events = [
            dict(id="later", time=25, start=17, end=27, label="candidate"),
            dict(id="first", time=10, start=2, end=12, label="candidate"),
        ]
        original = copy.deepcopy(events)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("basketball.editing.clip") as clip,
            patch("basketball.editing.run"),
        ):
            out = Path(tmp) / "numbered.mp4"
            highlights.render(self.project, out, events=events)
            result = json.loads(out.with_suffix(".json").read_text())
            self.assertEqual(
                [
                    (e["id"], e["highlight_number"], e["highlight_title"])
                    for e in result["events"]
                ],
                [("first", 1, "highlight/1"), ("later", 2, "highlight/2")],
            )
            self.assertEqual(
                [c.kwargs["highlight_number"] for c in clip.call_args_list], [1, 2]
            )
            self.assertEqual(events, original)

    def test_rerender_manifest_does_not_require_detection_or_confirmed_labels(self):
        manifest = dict(
            source=__file__,
            selection="automatic",
            events=[dict(id="a", time=10, start=2, end=12, label="candidate")],
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.json"
            path.write_text(json.dumps(manifest))
            args = [
                "highlights.py",
                "render",
                "--from-json",
                str(path),
                "--out",
                str(Path(tmp) / "new.mp4"),
            ]
            with (
                patch("sys.argv", args),
                patch("highlights.render") as render,
                patch("basketball.modeling.predict.predict") as predict,
            ):
                highlights.main()
            predict.assert_not_called()
            self.assertEqual(render.call_args.kwargs["events"], manifest["events"])
            self.assertIsNone(render.call_args.args[0]["highlight_crop"])

    def test_reviewed_export_excludes_saved_numbers_and_renumbers_the_rest(self):
        manifest = dict(
            source=__file__,
            highlight_crop=None,
            events=[
                dict(
                    id=f"clip_{n}",
                    time=t,
                    start=t - 8,
                    end=t + 2,
                    label="candidate",
                    highlight_number=n,
                )
                for n, t in [(7, 24), (1, 8), (3, 16)]
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "candidates.json"
            out = Path(tmp) / "reviewed.mp4"
            source.write_text(json.dumps(manifest))
            args = [
                "highlights.py",
                "render",
                "--from-json",
                str(source),
                "--exclude-highlights",
                "3",
                "--out",
                str(out),
            ]
            with (
                patch("sys.argv", args),
                patch("basketball.editing.clip") as clip,
                patch("basketball.editing.run"),
            ):
                highlights.main()
            result = json.loads(out.with_suffix(".json").read_text())
            self.assertEqual(
                [
                    (e["id"], e["highlight_number"], e["highlight_title"])
                    for e in result["events"]
                ],
                [("clip_1", 1, "highlight/1"), ("clip_7", 2, "highlight/2")],
            )
            self.assertEqual(
                [c.kwargs["highlight_number"] for c in clip.call_args_list], [1, 2]
            )
            self.assertEqual(json.loads(source.read_text()), manifest)

    def test_review_and_dataset_use_event_region(self):
        region = [40, 40, 30, 30]
        self.project["events"] = [
            dict(id="goal", time=10, start=2, end=12, label="made", rim_crop=region)
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("basketball.editing.clip") as clip,
            patch("basketball.editing.run"),
        ):
            highlights.review(self.project, Path(tmp) / "review")
            self.assertEqual(clip.call_args_list[0].args[4], region)
            highlights.dataset(self.project, Path(tmp) / "dataset")
            self.assertEqual(clip.call_args.args[4], region)


if __name__ == "__main__":
    unittest.main()
