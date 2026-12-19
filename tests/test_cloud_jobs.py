import subprocess
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import call, patch

from basketball import cloud_jobs as jobs


class CloudJobTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = Namespace(work_dir=root, drive="mock:games", email=None)
        self.entry = {"ID": "job", "Name": "game.mp4"}
        self.job = root / "job"
        self.job.mkdir()
        (self.job / "source.mp4").touch()
        self.render = self.enterContext(patch.object(jobs, "render_to"))
        self.upload = self.enterContext(patch.object(jobs, "rclone"))
        self.notify = self.enterContext(patch.object(jobs, "notify"))
        self.enterContext(patch.object(jobs, "drive_link"))
        self.review = self.enterContext(patch.object(jobs, "review_numbers"))

    def test_wait_for_review_then_recrop_once(self):
        self.review.side_effect = [None, [3, 5]]
        jobs.process_video(self.args, self.entry)
        self.assertFalse((self.job / "finished").exists())
        (self.job / "draft.mp4").touch()
        (self.job / "draft.json").touch()
        jobs.process_video(self.args, self.entry)
        self.assertEqual(
            self.render.call_args_list,
            [
                call(
                    self.job / "draft.mp4",
                    "predict",
                    self.job / "source.mp4",
                    "--model",
                    "5",
                ),
                call(
                    self.upload.call_args.args[1],
                    "render",
                    "--from-json",
                    self.job / "draft.json",
                    "--exclude-highlights",
                    3,
                    5,
                ),
            ],
        )
        self.assertTrue((self.job / "finished").exists())
        jobs.process_video(self.args, self.entry)
        self.assertEqual(self.upload.call_count, 2)
        self.assertEqual(self.notify.call_count, 2)

    def test_missing_sent_manifest_cannot_change_review_numbers(self):
        (self.job / "review_sent").touch()
        (self.job / "draft.mp4").touch()
        with self.assertRaisesRegex(ValueError, "draft.json"):
            jobs.process_video(self.args, self.entry)
        self.render.assert_not_called()
        self.upload.assert_not_called()

    def test_existing_review_can_finish_without_new_detection(self):
        for name in ("review_sent", "draft.mp4", "draft.json"):
            (self.job / name).touch()
        self.review.return_value = []
        jobs.process_video(self.args, self.entry)
        self.render.assert_not_called()
        self.upload.assert_called_once_with(
            "copyto", self.job / "draft.mp4", "mock:games/final/job/highlights.mp4"
        )

    def test_keep_uploads_draft(self):
        self.review.return_value = []
        jobs.process_video(self.args, self.entry)
        self.render.assert_called_once()
        self.assertEqual(self.upload.call_args.args[1], self.job / "draft.mp4")

    def test_failed_scan_is_not_retried_or_uploaded(self):
        self.render.side_effect = subprocess.CalledProcessError(1, "highlights")
        with self.assertRaises(subprocess.CalledProcessError):
            jobs.process_video(self.args, self.entry)
        jobs.process_video(self.args, self.entry)
        self.render.assert_called_once()
        self.upload.assert_not_called()
        self.notify.assert_not_called()
