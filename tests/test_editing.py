import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import highlights
from basketball.highlight_detection import merge_yolo_events


class EditingTests(unittest.TestCase):
    def setUp(self):
        self.project = dict(
            source=__file__,
            session_id="test",
            rim_crop=[20, 20, 10, 10],
            highlight_crop=[100, 100, 0, 0],
            events=[],
        )

    def test_motion_scores_use_source_time_and_strongest_in_gap(self):
        from basketball.highlight_detection import merge_motion_events, motion_scores

        scores = motion_scores([bytes([v]) for v in (0, 4, 10)], 1, 10, 8, 4)
        self.assertEqual(scores, [(4, 10.125), (6, 10.25)])
        merge_motion_events(self.project, scores, 3)
        self.assertEqual([e["time"] for e in self.project["events"]], [10.25])
        with self.assertRaises(ValueError):
            motion_scores([b"x"], 2, 0, 8, 1)

    def test_hardcode_without_seconds_reads_until_eof(self):
        proc = MagicMock()
        proc.stdout = io.BytesIO(bytes(4096) + bytes([255]) * 4096)
        proc.wait.return_value = 0
        with (
            patch("basketball.editing.subprocess.Popen") as popen,
            patch("basketball.editing.ffmpeg", return_value="ffmpeg"),
        ):
            popen.return_value.__enter__.return_value = proc
            highlights.scan(self.project, 0, None, 3, 3)
        self.assertNotIn("-t", popen.call_args.args[0])
        self.assertEqual(len(self.project["events"]), 1)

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
                patch("highlights.scan_yolo") as scan,
            ):
                highlights.main()
            scan.assert_not_called()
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

    def test_duplicate_scans_preserve_labels_and_bound_clips(self):
        old = dict(id="reviewed", time=20, start=12, end=22, label="miss")
        self.project["events"] = [copy.deepcopy(old)]
        result = dict(times=[1, 20.1, 39.8], duration=40, crop=[0, 0, 100, 100])
        merge_yolo_events(self.project, result, gap=3)
        before = copy.deepcopy(self.project)
        merge_yolo_events(self.project, result, gap=3)
        self.assertEqual(self.project, before)
        self.assertEqual(self.project["events"][0], old)
        highlights.validate(self.project)
        self.assertEqual(
            [(e["start"], e["end"]) for e in self.project["events"][1:]],
            [(0, 10), (30, 40)],
        )

    def test_invalid_result_does_not_partially_append(self):
        result = dict(times=[5, 100], duration=40, crop=[0, 0, 100, 100])
        with self.assertRaises(ValueError):
            merge_yolo_events(self.project, result, gap=3)
        self.assertEqual(self.project["events"], [])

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
