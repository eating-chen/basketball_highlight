import unittest
from collections import Counter

from training.event_split import blocks
from training.prepare_game5 import COUNT, FPS, SOURCE, read_ranges


class Game5Split(unittest.TestCase):
    def test_distinct_targets_and_time_groups(self):
        events = read_ranges(SOURCE.with_suffix('.txt').read_text())
        spans = blocks(events, COUNT/FPS, 4, 47, test_target=5)
        by_id = {e['id']: s['role'] for s in spans for e in s['events']}
        self.assertEqual(Counter(by_id.values()), {'train':21, 'val':4, 'test':5})
        self.assertEqual([e for s in spans for e in s['events']], events)
        for a,b in zip(events,events[1:]):
            if b['start']-a['end'] <= 12:
                self.assertEqual(by_id[a['id']],by_id[b['id']])
        for a,b in zip(spans,spans[1:]):
            self.assertEqual(a['end'],b['start'])

    def test_invalid_ranges_rejected(self):
        text = SOURCE.with_suffix('.txt').read_text()
        for bad in ('00:04-00:03','00:43-00:47','00:04-00:65'):
            with self.assertRaises(ValueError):
                read_ranges(text.replace('00:04-00:08',bad))
