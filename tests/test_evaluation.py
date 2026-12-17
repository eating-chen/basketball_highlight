import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate_highlights import (
    evaluate,
    format_seconds,
    shot_row,
    validation_metrics,
    write_scan_csv,
)


class EvaluationTests(unittest.TestCase):
    def run_case(self, ranges, times, tolerance=0):
        truth = dict(
            source="video.mp4",
            events=[dict(id=i + 1, start=a, end=b) for i, (a, b) in enumerate(ranges)],
        )
        predictions = dict(
            source="video.mp4",
            events=[dict(id=str(i), time=t) for i, t in enumerate(times)],
        )
        return evaluate(truth, predictions, tolerance)

    def test_aggregate_validation_and_reporting(self):
        metrics = validation_metrics([dict(tp=1, fp=1, fn=0), dict(tp=1, fp=0, fn=2)])
        self.assertEqual(metrics["f1"], 4 / 7)
        self.assertEqual(validation_metrics([dict(tp=0, fp=0, fn=1)])["precision"], 0)
        self.assertEqual(format_seconds(125.5), "02:05.50")
        self.assertEqual(
            shot_row({"id": 1, "range": "a"}, [{1: 3.5}, {}], "missing"),
            [1, "a", 3.5, "", "分類漏掉"],
        )

    def test_scan_and_transfer_keep_distinct_csv_formats(self):
        events = [dict(id=1, range="10-12")]
        report = self.run_case([(10, 12)], [14.5])
        for transfer, missing, detail in [
            (False, "未找到動作", ["14.5", "區間外或重複"]),
            (True, "無匹配動作", ["10-12", "2.5"]),
        ]:
            with self.subTest(transfer=transfer), TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_scan_csv(root, events, [report, report], transfer=transfer)
                with (root / "shots.csv").open(encoding="utf-8-sig") as shots:
                    self.assertEqual(list(csv.reader(shots))[1][-1], missing)
                with (root / "unmatched.csv").open(encoding="utf-8-sig") as unmatched:
                    self.assertEqual(list(csv.reader(unmatched))[1][2:], detail)

    def test_duplicates_are_false_positives(self):
        r = self.run_case([(10, 12)], [10.5, 11])
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (1, 1, 0))

    def test_overlapping_ranges_do_not_lose_valid_matches(self):
        r = self.run_case([(0, 4), (2, 3)], [2.5, 4])
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (2, 0, 0))

    def test_inclusive_boundaries_and_explicit_tolerance(self):
        self.assertEqual(self.run_case([(10, 12), (20, 22)], [10, 22])["tp"], 2)
        self.assertEqual(self.run_case([(10, 12)], [12.1])["tp"], 0)
        self.assertEqual(self.run_case([(10, 12)], [12.1], 1)["tp"], 1)

    def test_empty_predictions_and_truth_are_not_divided_by_zero(self):
        r = self.run_case([(10, 12)], [])
        self.assertIsNone(r["precision"])
        self.assertEqual(r["recall"], 0)
        self.assertIsNone(self.run_case([], [10])["recall"])

    def test_different_sources_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(dict(source="a.mp4", events=[]), dict(source="b.mp4", events=[]))


if __name__ == "__main__":
    unittest.main()
