import unittest
from evaluate_highlights import evaluate


class EvaluationTests(unittest.TestCase):
    def run_case(self, ranges, times, tolerance=0):
        truth = dict(source='video.mp4', events=[dict(id=i + 1, start=a, end=b) for i, (a, b) in enumerate(ranges)])
        predictions = dict(source='video.mp4', events=[dict(id=str(i), time=t) for i, t in enumerate(times)])
        return evaluate(truth, predictions, tolerance)

    def test_duplicates_are_false_positives(self):
        r = self.run_case([(10, 12)], [10.5, 11])
        self.assertEqual((r['tp'], r['fp'], r['fn']), (1, 1, 0))

    def test_overlapping_ranges_do_not_lose_valid_matches(self):
        r = self.run_case([(0, 4), (2, 3)], [2.5, 4])
        self.assertEqual((r['tp'], r['fp'], r['fn']), (2, 0, 0))

    def test_inclusive_boundaries_and_explicit_tolerance(self):
        self.assertEqual(self.run_case([(10, 12), (20, 22)], [10, 22])['tp'], 2)
        self.assertEqual(self.run_case([(10, 12)], [12.1])['tp'], 0)
        self.assertEqual(self.run_case([(10, 12)], [12.1], 1)['tp'], 1)

    def test_empty_predictions_and_truth_are_not_divided_by_zero(self):
        r = self.run_case([(10, 12)], [])
        self.assertIsNone(r['precision'])
        self.assertEqual(r['recall'], 0)
        self.assertIsNone(self.run_case([], [10])['recall'])

    def test_different_sources_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(dict(source='a.mp4', events=[]), dict(source='b.mp4', events=[]))


if __name__ == '__main__':
    unittest.main()
