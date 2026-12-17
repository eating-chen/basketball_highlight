import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cloud_highlights as cloud


class UploadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        home = patch.object(Path, "home", return_value=Path(temp.name))
        home.start()
        self.addCleanup(home.stop)
        self.video = Path(temp.name) / "reviewed.mp4"
        self.video.write_bytes(b"test")
        self.entry = dict(
            Name=self.video.name,
            Size=4,
            Hashes={"md5": hashlib.md5(b"test").hexdigest()},
        )
        self.settings = self.video.with_suffix(".json")
        self.settings.write_text(
            json.dumps(dict(remote="gdrive", folder_id="folder", share=True))
        )
        context = patch.object(cloud, "SETTINGS", self.settings)
        context.start()
        self.addCleanup(context.stop)

    def test_setup_existing_remote_does_not_replace_login(self):
        with patch.object(cloud, "rclone", side_effect=["gdrive:\n", ""]) as call:
            cloud.drive_command("setup", [])
            self.assertEqual(
                [c.args[0] for c in call.call_args_list], ["listremotes", "lsf"]
            )

    def test_setup_reconnects_after_incomplete_login(self):
        error = subprocess.CalledProcessError(
            1, "lsf", stderr="oauth: empty token found"
        )
        with patch.object(
            cloud, "rclone", side_effect=["gdrive:", error, "", ""]
        ) as call:
            cloud.drive_command("setup", [])
            self.assertEqual(
                call.call_args_list[2].args,
                ("config", "reconnect", "gdrive:", "--auto-confirm"),
            )
            self.assertEqual(call.call_args_list[3].args, call.call_args_list[1].args)

    def test_setup_does_not_reconnect_for_folder_error(self):
        error = subprocess.CalledProcessError(1, "lsf", stderr="folder missing")
        with patch.object(cloud, "rclone", side_effect=["gdrive:", error]) as call:
            with self.assertRaises(SystemExit):
                cloud.drive_command("setup", [])
            self.assertEqual(call.call_count, 2)

    def test_resume_after_empty_token(self):
        directory = json.dumps([dict(Name="20261214", IsDir=True, ID="date")])
        upload = ["[]", None, json.dumps([self.entry]), "https://example.org/video"]
        for command, args, replies in [
            ("mkdir", ["20261214"], [directory]),
            ("upload", ["--dir", "20261214", str(self.video)], [directory, *upload]),
            ("upload", [str(self.video)], upload),
        ]:
            error = subprocess.CalledProcessError(
                1, "lsjson", stderr="empty token found"
            )
            with (
                self.subTest(args=args),
                patch.object(
                    cloud, "rclone", side_effect=["gdrive:", error, "", *replies]
                ) as call,
            ):
                self.assertEqual(cloud.drive_command(command, args), 0)
                calls = call.call_args_list
                self.assertEqual(
                    calls[2].args, ("config", "reconnect", "gdrive:", "--auto-confirm")
                )
                self.assertEqual(calls[1].args, calls[3].args)
                self.assertEqual(
                    sum(c.args[0] == "copyto" for c in calls), int(command == "upload")
                )
                self.assertEqual(
                    calls[-1].args[0], "link" if command == "upload" else "lsjson"
                )

    def test_upload_then_share_only_the_file(self):
        with patch.object(
            cloud,
            "rclone",
            side_effect=[
                "gdrive:\n",
                "[]",
                None,
                json.dumps([self.entry]),
                "https://example.org/link",
            ],
        ) as call:
            cloud.drive_command("upload", [str(self.video)])
            self.assertEqual(
                [c.args[0] for c in call.call_args_list],
                ["listremotes", "lsjson", "copyto", "lsjson", "link"],
            )
            self.assertEqual(call.call_args.args[1], "gdrive:reviewed.mp4")

    def test_existing_reused_and_share_not_inherited_for_different_folder(self):
        with patch.object(
            cloud, "rclone", side_effect=["gdrive:\n", json.dumps([self.entry])]
        ) as call:
            cloud.drive_command("upload", [str(self.video), "--folder-id", "other"])
            self.assertEqual(call.call_count, 2)

    def test_conflict_does_not_upload_or_share(self):
        for entries in [
            [dict(self.entry, Size=1)],
            [self.entry, self.entry],
            [dict(self.entry, Hashes={})],
        ]:
            with patch.object(
                cloud, "rclone", return_value=json.dumps(entries)
            ) as call:
                with self.assertRaises(ValueError):
                    cloud.upload_video(self.video, "gdrive", "folder", True)
                self.assertEqual(call.call_count, 1)

    def test_mkdir_reuses_parent_and_creates_child(self):
        parent = json.dumps([dict(Name="20261214", IsDir=True, ID="date")])
        child = json.dumps([dict(Name="精華", IsDir=True, ID="clips")])
        with patch.object(
            cloud, "rclone", side_effect=["gdrive:\n", parent, "[]", None, child]
        ) as call:
            cloud.drive_command("mkdir", ["20261214/精華"])
            self.assertEqual(
                call.call_args_list[3].args,
                ("mkdir", "gdrive:精華", "--drive-root-folder-id", "date"),
            )
            self.assertEqual(
                [c.args[0] for c in call.call_args_list],
                ["listremotes", "lsjson", "lsjson", "mkdir", "lsjson"],
            )

    def test_upload_uses_created_folder_and_only_shares_video(self):
        child = json.dumps([dict(Name="精華", IsDir=True, ID="clips")])
        replies = [
            "gdrive:\n",
            "[]",
            None,
            child,
            "[]",
            None,
            json.dumps([self.entry]),
            "https://example.org/video",
        ]
        with patch.object(cloud, "rclone", side_effect=replies) as call:
            cloud.drive_command("upload", ["--dir", "精華", str(self.video)])
            for c in call.call_args_list[4:]:
                self.assertEqual(c.args[-2:], ("--drive-root-folder-id", "clips"))
            self.assertEqual(call.call_args.args[:2], ("link", "gdrive:reviewed.mp4"))

    def test_directory_rejects_ambiguous_or_invalid_paths(self):
        with patch.object(cloud, "rclone") as call:
            for path in ["", "/outside", "a/../b", "a//b", "other:dir", "."]:
                with self.assertRaises(ValueError):
                    cloud.ensure_directory("gdrive", "folder", path)
            call.assert_not_called()
            for items in [
                [dict(Name="x", IsDir=False)],
                [dict(Name="x", IsDir=True, ID="x")] * 2,
            ]:
                call.return_value = json.dumps(items)
                with self.assertRaises(ValueError):
                    cloud.ensure_directory("gdrive", "folder", "x")
                self.assertEqual(call.call_args.args[0], "lsjson")

    def test_custom_client_is_private_and_reused(self):
        source = self.video.with_suffix(".client.json")
        source.write_text(
            json.dumps(
                {
                    "installed": {
                        "client_id": "test.apps.googleusercontent.com",
                        "client_secret": "fake-secret",
                    }
                }
            )
        )
        original = os.getenv("RCLONE_CONFIG")
        with patch.object(cloud, "rclone", side_effect=["gdrive:", ""]):
            cloud.drive_command("setup", ["--client-json", str(source)])
        self.assertEqual(os.getenv("RCLONE_CONFIG"), original)
        with cloud.drive_config("gdrive"):
            config = Path(os.environ["RCLONE_CONFIG"])
            self.assertEqual(config.stat().st_mode & 0o777, 0o600)
            self.assertIn("client_secret = fake-secret", config.read_text())
        self.assertNotIn("fake-secret", self.settings.read_text())

    def test_invalid_oauth_file_never_starts_login(self):
        source = self.video.with_suffix(".client.json")
        with patch.object(cloud, "rclone") as call:
            for data in [
                {"web": {}},
                {
                    "installed": {
                        "client_id": "test.apps.googleusercontent.com",
                        "client_secret": "bad\nendpoint = bad",
                    }
                },
            ]:
                source.write_text(json.dumps(data))
                with self.assertRaises(SystemExit):
                    cloud.drive_command("setup", ["--client-json", str(source)])
            call.assert_not_called()
