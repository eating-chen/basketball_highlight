import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import highlights
from basketball.shot_cli import add_detector_arguments, run_video


class DetectionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.project = dict(
            source=__file__,
            session_id="test",
            rim_crop=[20, 20, 10, 10],
            highlight_crop=[100, 100, 0, 0],
            events=[],
        )

    def test_init_and_add_preserve_manual_clip_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "game.json"
            cli = ["highlights.py", "--project", str(project)]
            with patch("sys.argv", [*cli, "init", __file__]):
                highlights.main()
                with self.assertRaisesRegex(ValueError, "project 已存在"):
                    highlights.main()
            with patch("sys.argv", [*cli, "add", "2.5"]):
                highlights.main()
            data = json.loads(project.read_text())
            self.assertEqual(data["rim_crop"], [140, 140, 810, 450])
            self.assertEqual(data["highlight_crop"], [1280, 720, 320, 250])
            self.assertEqual(
                data["events"],
                [dict(id="event_2500", time=2.5, start=0, end=10, label="candidate")],
            )

    def test_cli_yolo_writes_candidates_and_defaults_to_auto_hoop(self):
        result = dict(
            times=[58.46],
            duration=180,
            crop=[735, 346, 1043, 654],
            hoop=[878, 522, 900, 564],
        )
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "game.json"
            project.write_text(json.dumps(self.project))
            argv = [
                "highlights.py",
                "--project",
                str(project),
                "scan",
                "--method",
                "yolo",
                "--start",
                "50",
                "--seconds",
                "15",
            ]
            with (
                patch("sys.argv", argv),
                patch(
                    "basketball.highlight_detection.run_video", return_value=result
                ) as run,
            ):
                highlights.main()
            args = run.call_args.args[0]
            self.assertTrue(args.auto_hoop)
            self.assertEqual(args.video, __file__)
            self.assertEqual((args.start, args.seconds), (50, 15))
            updated = json.loads(project.read_text())
            highlights.validate(updated)
            self.assertEqual(updated["events"][0]["detector"], "yolo")
            self.assertEqual(updated["events"][0]["label"], "candidate")
            self.assertEqual(updated["events"][0]["rim_crop"], [308, 308, 735, 346])
            self.assertEqual(highlights.selected(updated), [])

    def test_original_scan_command_still_uses_hardcode(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "game.json"
            project.write_text(json.dumps(self.project))
            with (
                patch("sys.argv", ["highlights.py", "--project", str(project), "scan"]),
                patch("highlights.scan") as scan,
                patch("highlights.scan_yolo") as yolo,
            ):
                highlights.main()
            scan.assert_called_once()
            yolo.assert_not_called()

    def test_auto_accepts_video_and_renders_without_project_or_label_step(self):
        result = dict(times=[35.6], duration=180, crop=[735, 346, 1043, 654])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "highlights.mp4"
            argv = [
                "highlights.py",
                "auto",
                __file__,
                "--method",
                "yolo",
                "--start",
                "33",
                "--seconds",
                "4",
                "--out",
                str(out),
            ]
            with (
                patch("sys.argv", argv),
                patch("basketball.highlight_detection.run_video", return_value=result),
                patch("highlights.render") as render,
            ):
                highlights.main()
            render.assert_called_once()
            project = render.call_args.args[0]
            self.assertIsNone(project["highlight_crop"])
            self.assertEqual(render.call_args.kwargs["events"][0]["label"], "candidate")

    def test_auto_without_seconds_includes_events_through_video_end(self):
        result = dict(times=[35.6, 179.5], duration=180, crop=[735, 346, 1043, 654])
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "highlights.py",
                "auto",
                __file__,
                "--method",
                "yolo",
                "--out",
                str(Path(tmp) / "full.mp4"),
            ]
            with (
                patch("sys.argv", argv),
                patch(
                    "basketball.highlight_detection.run_video", return_value=result
                ) as run,
                patch("highlights.render") as render,
            ):
                highlights.main()
            self.assertIsNone(run.call_args.args[0].seconds)
            self.assertEqual(
                [e["time"] for e in render.call_args.kwargs["events"]], [35.6, 179.5]
            )

    def test_auto_accepts_ten_second_clip_at_fractional_frame_time(self):
        timestamp = 906 / (60_000 / 1001)
        result = dict(times=[timestamp], duration=180, crop=[735, 346, 1043, 654])
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "highlights.py",
                "auto",
                __file__,
                "--method",
                "yolo",
                "--out",
                str(Path(tmp) / "auto.mp4"),
            ]
            with (
                patch("sys.argv", argv),
                patch("basketball.highlight_detection.run_video", return_value=result),
                patch("highlights.render") as render,
            ):
                highlights.main()
            self.assertEqual(render.call_args.kwargs["events"][0]["id"], "yolo_15115")

    def test_scan_export_excludes_manual_misses_and_other_time_ranges(self):
        self.project["events"] = [
            dict(
                id=str(i), time=t, start=t - 8, end=t + 2, label=label, detector="yolo"
            )
            for i, (t, label) in enumerate(
                [(20, "miss"), (30, "uncertain"), (40, "candidate"), (80, "candidate")]
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "game.json"
            project.write_text(json.dumps(self.project))
            argv = [
                "highlights.py",
                "--project",
                str(project),
                "scan",
                "--method",
                "yolo",
                "--seconds",
                "60",
                "--out",
                str(Path(tmp) / "out.mp4"),
            ]
            with (
                patch("sys.argv", argv),
                patch("highlights.scan_yolo"),
                patch("highlights.render") as render,
            ):
                highlights.main()
            self.assertEqual(
                [e["time"] for e in render.call_args.kwargs["events"]], [40]
            )

    def test_auto_rejects_existing_output_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.mp4"
            out.write_bytes(b"keep")
            with (
                patch(
                    "sys.argv",
                    [
                        "highlights.py",
                        "auto",
                        __file__,
                        "--method",
                        "yolo",
                        "--out",
                        str(out),
                    ],
                ),
                patch("highlights.scan_yolo") as scan,
            ):
                with self.assertRaises(ValueError):
                    highlights.main()
            scan.assert_not_called()
            self.assertEqual(out.read_bytes(), b"keep")

    def test_failed_scan_leaves_project_file_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "game.json"
            original = json.dumps(self.project)
            project.write_text(original)
            with (
                patch(
                    "sys.argv",
                    [
                        "highlights.py",
                        "--project",
                        str(project),
                        "scan",
                        "--method",
                        "yolo",
                    ],
                ),
                patch(
                    "basketball.highlight_detection.run_video",
                    side_effect=ValueError("no stable hoop"),
                ),
            ):
                with self.assertRaises(ValueError):
                    highlights.main()
            self.assertEqual(project.read_text(), original)

    @unittest.skipUnless(
        importlib.util.find_spec("cv2"), "OpenCV optional dependency not installed"
    )
    def test_video_runner_returns_absolute_times_with_stride(self):
        import cv2
        import numpy as np

        class Detector:
            def __init__(self, weights, **options):
                options_seen.update(options)
                self.manual_hoop, self.crop = options["hoop"], options["crop"]

            def predict(self, frame, frame_step):
                return True

        options_seen = {}
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "sample.mp4"
            writer = cv2.VideoWriter(
                str(source), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120)
            )
            self.assertTrue(writer.isOpened())
            for _ in range(120):
                writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            writer.release()
            hoop = Path(tmp) / "hoop.json"
            hoop.write_text(
                json.dumps(
                    dict(
                        source=str(source.resolve()),
                        size=[160, 120],
                        hoop=[40, 50, 60, 70],
                    )
                )
            )
            parser = argparse.ArgumentParser()
            parser.add_argument("video")
            add_detector_arguments(parser)
            args = parser.parse_args(
                [
                    str(source),
                    "--hoop",
                    str(hoop),
                    "--start",
                    "3.2",
                    "--seconds",
                    "2",
                    "--stride",
                    "3",
                    "--confidence",
                    "0.05",
                    "--crop-scale",
                    "0.25",
                    "1",
                ]
            )
            result = run_video(args, Detector)
            self.assertEqual(options_seen["confidence"], 0.05)
            self.assertEqual(result["crop"], [15, 0, 85, 120])
            self.assertEqual(result["times"], [3.2, 3.5, 3.8, 4.1, 4.4, 4.7, 5.0])
            self.assertEqual(result["duration"], 12)


if __name__ == "__main__":
    unittest.main()
