import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from basketball.modeling.predict import crop


class CropCacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = self.root / "source.mp4"
        self.source.touch()
        self.raw = self.root / "frames.rgb"
        self.cfg = self.root / "crop.json"
        self.frame = bytes(128 * 128 * 3)
        stream = dict(width=1920, height=1080, avg_frame_rate="60000/1001", nb_frames=2)
        self.enterContext(
            patch(
                "subprocess.check_output",
                return_value=json.dumps({"streams": [stream]}),
            )
        )
        self.enterContext(
            patch(
                "basketball.modeling.predict.detect_hoop",
                return_value=([200, 200, 230, 245], None),
            )
        )
        self.run = self.enterContext(patch("subprocess.run"))

    def test_interrupted_decode_resumes_without_relabeling_old_frames(self):
        self.raw.write_bytes(self.frame * 2)
        old = dict(source="old.mp4", frames=2, mtime=0)
        self.cfg.write_text(json.dumps(old))

        def interrupt(cmd, stdout, check):
            stdout.write(self.frame + b"unfinished")
            raise subprocess.CalledProcessError(1, cmd)

        self.run.side_effect = interrupt
        with self.assertRaises(subprocess.CalledProcessError):
            crop(self.source, self.root)
        self.assertEqual(json.loads(self.cfg.read_text()), old)

        def resume(cmd, stdout, check):
            self.assertEqual(stdout.tell(), len(self.frame))
            stdout.write(self.frame)

        self.run.side_effect = resume
        crop(self.source, self.root)
        crop(self.source, self.root)
        self.assertEqual(self.run.call_count, 2)
        self.assertEqual(json.loads(self.cfg.read_text())["source"], str(self.source))

    def test_invalid_size_is_not_published(self):
        with self.assertRaises(ValueError):
            crop(self.source, self.root)
        self.assertFalse(self.cfg.exists())
        self.assertFalse(self.raw.exists())

    def test_unrelated_partial_is_discarded(self):
        (self.root / "partial.rgb").write_bytes(self.frame)
        (self.root / "partial.json").write_text("{}")

        def decode(cmd, stdout, check):
            self.assertEqual(stdout.tell(), 0)
            stdout.write(self.frame * 2)

        self.run.side_effect = decode
        crop(self.source, self.root)
        self.assertEqual(self.raw.stat().st_size, 2 * len(self.frame))

    def test_changed_source_rejected_before_model_load(self):
        from importlib.util import find_spec

        from basketball.modeling.predict import predict

        if find_spec("torchvision") is None:
            self.skipTest("requires detection extra")
        self.cfg.write_text(json.dumps(dict(source=str(self.source), mtime=-1)))
        with self.assertRaisesRegex(ValueError, "Source changed"):
            predict(self.root)
