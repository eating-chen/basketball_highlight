import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if find_spec("torchvision") is None:
    raise unittest.SkipTest("requires detection extra")
import numpy as np

from evaluate_highlights import evaluate
from training import transfer_g02_to_g01 as trial


class TransferTest(unittest.TestCase):
    def test_direction(self):
        means = {"made": np.array([1.0, 0.0]), "miss": np.array([0.0, 1.0])}
        self.assertGreater(trial.margin(means["made"], means), 0)
        self.assertLess(trial.margin(means["miss"], means), 0)

    def test_shared_boundary(self):
        truth = dict(
            source="x",
            events=[
                dict(id=48, start=1687, end=1688),
                dict(id=49, start=1688, end=1690),
            ],
        )
        pred = dict(source="x", events=[dict(time=1688.0)])
        self.assertEqual(evaluate(truth, pred)["tp"], 1)
        pred["events"].append(dict(time=1687.5))
        self.assertEqual(evaluate(truth, pred)["tp"], 2)

    def test_blind_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            raw = out / "frames.rgb"
            raw.write_bytes(bytes(650 * trial.BYTES))
            with (
                patch.multiple(
                    trial,
                    OUT=out,
                    RAW=raw,
                    COUNT=650,
                    SOURCE=raw,
                    TRUTH=out / "no_annotations.json",
                ),
                patch.object(
                    trial,
                    "prototypes",
                    return_value={"made": np.ones(1), "miss": np.zeros(1)},
                ),
                patch.object(trial.base, "find_peaks", return_value=[42, 342]),
                patch.object(
                    trial.base, "embed", return_value=np.array([[1.0], [0.0]])
                ),
            ):
                trial.infer(None, False)
                self.assertEqual(len(trial.base.load(out / "motion.json")["events"]), 2)
                self.assertEqual(
                    trial.base.load(out / "r2.json")["events"][0]["id"], "g01_42"
                )
