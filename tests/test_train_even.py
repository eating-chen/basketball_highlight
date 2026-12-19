import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if find_spec("torchvision") is None:
    raise unittest.SkipTest("requires detection extra")

import torch
from torch import nn

from basketball import dataset as prepare_even
from basketball.json_io import read_json, write_json
from basketball.modeling import train as train_even


class TrainingTests(unittest.TestCase):
    def test_all_splits_use_the_same_root(self):
        with patch.object(prepare_even, "ROOT", Path("samples")):
            for game in range(1, 6):
                self.assertEqual(
                    prepare_even.split_path(game), Path(f"samples/G0{game}_split.json")
                )

    def test_extra_negatives_only_use_nonoverlapping_train_peaks(self):
        import numpy as np

        doc = dict(gate=8, train=[[1, 870, 1], [1, 2000, 0]], val=[[1, 3000, 3030]])
        spans = [
            dict(role="train", start=0, end=45, events=[dict(start=14, end=16)]),
            dict(role="val", start=45, end=55, events=[]),
            dict(role="test", start=55, end=70, events=[]),
        ]
        motion = np.zeros(4200)
        # Boundary, near a make, overlapping a training clip, dev and test.
        motion[[300, 1150, 2031, 2900, 3600]] = 7.9
        motion[1700] = 8  # Already covered by the original gate.
        motion[1500], motion[1400] = 6, 5
        self.assertEqual(
            prepare_even.extra_negatives(1, doc, spans, motion), [[1, 1470, 0]]
        )

    def test_variant_preserves_validation_and_original_training_order(self):
        with TemporaryDirectory() as tmp, patch.object(train_even, "ROOT", Path(tmp)):
            for g in range(1, 6):
                doc = dict(
                    train=[[g, i, 1] for i in range(33 if g == 5 else 34)],
                    val=[[g, 600, 630]],
                    truth=dict(events=[{}] * 7),
                )
                doc["extra_negatives"] = [[g, 300, 0]]
                write_json(Path(tmp) / f"G0{g}.json", doc)
            original, val, truth = train_even.dataset(5)
            train, dev, answers = train_even.dataset(5, extra_negatives=True)
            self.assertEqual((val, truth), (dev, answers))
            self.assertEqual([r for r in train if r[2]], original)
            self.assertEqual(train[34:36], [[1, 300, 0], [2, 0, 1]])
            for extra in (False, True):
                with self.assertRaisesRegex(ValueError, "five games"):
                    train_even.dataset(4, extra_negatives=extra)
            doc["extra_negatives"] = [[5, 300, 1]]
            write_json(Path(tmp) / "G05.json", doc)
            with self.assertRaises(ValueError):
                train_even.dataset(5, extra_negatives=True)

    def test_linear_probe_paired_epochs_and_replay(self):
        # Flatten a synthetic clip into the same 512 features as the video backbone.
        def tiny_model(**kwargs):
            model = nn.Sequential(nn.Flatten())
            model.fc = nn.Linear(512, 2)
            return model

        train = [(1, 0, 0), (1, 61, 1)]
        val = [(1, 122, 152)]
        truth = {"G01": dict(source="test.mp4", events=[dict(id=1, start=2, end=3)])}
        clips = (
            torch.tensor([-1.0, 1.0, 1.0]).view(3, 1, 1, 1, 1).expand(3, 1, 16, 4, 8)
        )
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with (
            TemporaryDirectory() as tmp,
            patch.object(train_even, "ROOT", Path(tmp)),
            patch("basketball.config.MODEL_DIR", Path(tmp)),
            patch.dict(
                train_even.CLASSIFIERS,
                {
                    "5": Path(tmp) / "models/original.pt",
                    "5-extra": Path(tmp) / "models/extra.pt",
                },
            ),
            patch.object(train_even, "dataset", return_value=(train, val, truth)),
            patch.object(train_even.vt, "model_for", return_value=tiny_model()),
            patch.object(train_even.vt, "r2plus1d_18", tiny_model),
            patch.object(train_even.aug, "r2plus1d_18", tiny_model),
            patch.object(train_even.vt, "video_inputs", return_value=clips.__getitem__),
        ):
            train_even.run(5, None)
            folder = Path(tmp) / "train5"
            self.assertEqual(read_json(folder / "summary.json")["last_epoch"], 4)
            self.assertTrue(train_even.CLASSIFIERS["5"].exists())
            self.assertFalse((folder / "best.pt").exists())
            self.assertEqual(
                read_json(folder / "replay_4.json")["details"],
                read_json(folder / "paired_4.json")["details"],
            )
            original = train_even.CLASSIFIERS["5"].read_bytes()
            train_even.run(5, None, extra_negatives=True)
            self.assertTrue(train_even.CLASSIFIERS["5-extra"].exists())
            self.assertTrue((Path(tmp) / "train5_extra/summary.json").exists())
            self.assertEqual(train_even.CLASSIFIERS["5"].read_bytes(), original)
            with (
                patch("basketball.config.MODEL_DIR", Path(tmp) / "other"),
                self.assertRaises(FileExistsError),
            ):
                train_even.run(5, None, extra_negatives=True)
