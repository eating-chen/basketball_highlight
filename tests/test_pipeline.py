import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from highlights import selected, validate


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.p = json.loads(
            (Path(__file__).resolve().parent / "fixtures/seed_v4.json").read_text()
        )
        self.p["source"] = (
            __file__  # Validation does not depend on Lucas's media location.
        )

    def test_only_confirmed_and_chronological(self):
        self.p["events"].reverse()
        self.p["events"][0]["label"] = "uncertain"
        self.p["events"][1]["label"] = "candidate"
        es = selected(self.p)
        self.assertEqual(len(es), 10)
        self.assertEqual([e["time"] for e in es], sorted(e["time"] for e in es))
        self.assertTrue(all(e["label"] == "made" for e in es))

    def test_duplicate_ids_rejected(self):
        self.p["events"].append(copy.deepcopy(self.p["events"][0]))
        with self.assertRaises(ValueError):
            validate(self.p)

    def test_goal_outside_clip_rejected(self):
        self.p["events"][0]["time"] = self.p["events"][0]["end"] + 1
        with self.assertRaises(ValueError):
            validate(self.p)

    def test_too_short_rejected(self):
        self.p["events"][0]["end"] = self.p["events"][0]["start"] + 9
        with self.assertRaises(ValueError):
            validate(self.p)

    def test_seed_valid(self):
        validate(self.p)


if __name__ == "__main__":
    unittest.main()
