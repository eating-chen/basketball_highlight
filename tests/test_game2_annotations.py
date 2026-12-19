import unittest
from unittest.mock import patch

from basketball.game2_annotations import SOURCE, reviewed_misses


class Game2AnnotationTests(unittest.TestCase):
    def test_reviewed_misses_stop_before_next_make(self):
        truth = dict(source=SOURCE.name, events=[dict(start=10, end=12)])
        misses = dict(
            source=SOURCE.name,
            events=[
                dict(label="miss", time=9, review_start=7, review_end=11),
                dict(label="miss", time=15, review_start=13, review_end=17),
            ],
        )
        with patch("basketball.game2_annotations.read_json", side_effect=[truth, misses]):
            labels = reviewed_misses()
        self.assertEqual(
            [(e["label"], e["start"], e["end"]) for e in labels],
            [("miss", 7, 9.75), ("miss", 13, 17)],
        )

    def test_rejects_mismatched_source(self):
        truth = dict(source=SOURCE.name, events=[])
        misses = dict(source="another.MP4", events=[])
        with (
            patch("basketball.game2_annotations.read_json", side_effect=[truth, misses]),
            self.assertRaisesRegex(ValueError, "Wrong annotation source"),
        ):
            reviewed_misses()
