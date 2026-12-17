import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from basketball import editing, r2_render
from basketball.video_io import ffmpeg, run_ffmpeg


class VideoCommandTests(unittest.TestCase):
    @patch.dict("os.environ", {"FFMPEG": "/custom/ffmpeg"})
    @patch("subprocess.run")
    def test_shared_binary_respects_overwrite_policy(self, run):
        editing.run(["-n", "out.mp4"])
        r2_render.run(["out.mov"])
        first, second = [call.args[0] for call in run.call_args_list]
        self.assertEqual(first[0], "/custom/ffmpeg")
        self.assertEqual(second[0], first[0])
        self.assertIn("-n", first)
        self.assertNotIn("-y", first)
        self.assertIn("-y", second)


class AudioTimingTests(unittest.TestCase):
    def test_fractional_video_duration_matches_source_audio_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parts = root / "parts"
            parts.mkdir()
            for rate in (44100, 48000, 96000):
                with self.subTest(rate=rate):
                    source = root / f"{rate}.mov"
                    run_ffmpeg(
                        [
                            "-n",
                            "-f",
                            "lavfi",
                            "-i",
                            "color=s=160x120:r=60000/1001:d=1.4",
                            "-f",
                            "lavfi",
                            "-i",
                            f"sine=sample_rate={rate}:duration=1.4",
                            "-c:v",
                            "libx264",
                            "-c:a",
                            "pcm_s16le",
                            source,
                        ]
                    )
                    clip = dict(
                        start=0,
                        end=30,
                        events=[dict(number=1, frame=30, first=0, stop=30)],
                    )
                    # Keep the test independent of the host system's fonts.
                    with patch.object(
                        r2_render,
                        "number_overlay",
                        return_value="drawbox=x=2:y=2:w=10:h=10",
                    ):
                        part = root / r2_render.render(source, parts, clip)
                    command = [ffmpeg(), "-v", "error", "-i", str(part)]
                    pcm = subprocess.check_output([*command, "-vn", "-f", "s16le", "-"])
                    frames = subprocess.check_output(
                        [*command, "-an", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
                    )
                    self.assertEqual(len(frames), 30 * 160 * 120)
                    self.assertAlmostEqual(len(pcm) / 2 / rate, 1.001, delta=1 / rate)

    def test_legacy_clips_keep_export_fps_for_multiple_input_rates(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rate in ("25", "30000/1001", "60000/1001"):
                with self.subTest(rate=rate):
                    source = Path(tmp) / (rate.replace("/", "_") + ".mp4")
                    clip = Path(tmp) / "clip.mp4"
                    run_ffmpeg(
                        [
                            "-n",
                            "-f",
                            "lavfi",
                            "-i",
                            f"color=s=64x64:r={rate}:d=1.25",
                            "-c:v",
                            "libx264",
                            source,
                        ]
                    )
                    editing.clip({"source": str(source)}, 0, 1, clip, None, audio=False)
                    data = subprocess.check_output(
                        [
                            ffmpeg(),
                            "-v",
                            "error",
                            "-i",
                            str(clip),
                            "-pix_fmt",
                            "gray",
                            "-f",
                            "rawvideo",
                            "-",
                        ]
                    )
                    self.assertEqual(len(data), 30 * 64 * 64)
