import unittest

from basketball.modeling.evaluate import evaluate, evaluate_windows, validation_metrics


class EvaluationTests(unittest.TestCase):
    def test_window_centers_suppress_weaker_overlaps_before_matching(self):
        truth = dict(source="x", events=[dict(id=1, start=3, end=4)])
        windows = [(1, t, t + 4, None) for t in range(0, 10, 2)]
        result = evaluate_windows(truth, windows, [0.6, 0.9, 0.7, 0.8, 0.5])
        self.assertEqual([e["prediction_time"] for e in result["rows"]], [4, 8])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))
        fp = result["rows"][1]
        self.assertEqual(
            (fp["game"], fp["start"], fp["end"], fp["score"]), (1, 6, 10, 0.8)
        )
        with self.assertRaises(ValueError):
            evaluate_windows(truth, windows, [float("nan")] * 5)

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

    def test_duplicates_are_false_positives(self):
        r = self.run_case([(10, 12)], [10.5, 11])
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (1, 1, 0))

    def test_overlapping_ranges_do_not_lose_valid_matches(self):
        r = self.run_case([(0, 4), (2, 3)], [2.5, 4])
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (2, 0, 0))

    def test_shared_boundary_counts_each_prediction_once(self):
        ranges = [(1687, 1688), (1688, 1690)]
        self.assertEqual(self.run_case(ranges, [1688])["tp"], 1)
        self.assertEqual(self.run_case(ranges, [1688, 1687.5])["tp"], 2)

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
