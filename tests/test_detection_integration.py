import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import highlights


class DetectionIntegrationTests(unittest.TestCase):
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

    def test_removed_commands_are_rejected(self):
        for command in ("auto", "scan"):
            with (
                self.subTest(command=command),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
                self.assertRaises(SystemExit) as error,
            ):
                highlights._build_parser().parse_args([command])
            self.assertEqual(error.exception.code, 2)
            self.assertIn("invalid choice", stderr.getvalue())

    def test_predict_rejects_retired_classifier(self):
        with patch("sys.stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            highlights._build_parser().parse_args(
                ["predict", __file__, "--model", "4", "--out", "unused.mp4"]
            )

    def test_predict_selects_one_classifier_and_renders_candidates(self):
        for options, model in [
            ([], "5"),
            (["--model", "5"], "5"),
            (["--model", "5-extra"], "5-extra"),
        ]:
            with self.subTest(model=model), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "game.mp4"
                argv = [
                    "highlights.py",
                    "predict",
                    __file__,
                    *options,
                    "--out",
                    str(out),
                ]
                result = dict(
                    source=__file__,
                    frames=1200,
                    weights={model: "checkpoint"},
                    roi=[128, 128, 932, 424],
                    gate=8,
                    threshold=0.5,
                    candidates=[
                        {
                            "frame": 600,
                            "time": 10.01,
                            "models": [model] if model == "5-extra" else model,
                            model: 0.9,
                        }
                    ],
                )
                with (
                    patch("sys.argv", argv),
                    patch("basketball.modeling.predict.crop") as crop,
                    patch(
                        "basketball.modeling.predict.predict", return_value=result
                    ) as predict,
                    patch("highlights.render") as render,
                ):
                    highlights.main()
                self.assertEqual(crop.call_args.args[0], Path(__file__).resolve())
                predict.assert_called_once_with(crop.call_args.args[1], (model,))
                project, destination = render.call_args.args
                self.assertEqual(destination, out.resolve())
                self.assertEqual(project["mode"], model)
                self.assertEqual(project["selection"], "r2")
                self.assertEqual(render.call_args.kwargs["events"][0]["frame"], 600)
