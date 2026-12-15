import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import highlights
from basketball.r2_render import manifest, plan, export


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.scan=dict(frames=3000,source=__file__,weights={'4':'a','5':'b'},
                       roi=[128,128,888,412],gate=8,threshold=.5,candidates=[
            {'frame':600,'time':10.01,'models':'45','4':.7,'5':.8},
            {'frame':720,'time':12.012,'models':'5','4':.1,'5':.9},
            {'frame':1800,'time':30.03,'models':'45','4':.99,'5':.95}])

    def test_shared_clip_can_drop_one_prediction(self):
        self.assertEqual(len(plan(self.scan,'5')[0]),2)
        project=manifest(self.scan,'5',1)
        highlights.validate(project)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'game.mp4'
            with patch('basketball.r2_render.render',return_value='parts/mock.mov'), patch('basketball.r2_render.run',side_effect=lambda args:Path(args[-1]).touch()):
                export(project,project['events'],out)
                doc=json.loads(out.with_suffix('.json').read_text())
                self.assertEqual([e['highlight_number'] for e in doc['events']],[1,2,3])
                self.assertAlmostEqual(doc['events'][0]['display_end'],doc['events'][1]['display_start'])
                with patch('sys.argv',['highlights.py','render','--from-json',str(out.with_suffix('.json')),'--exclude-highlights','2']):
                    highlights.main()
                updated=json.loads((Path(tmp)/'game_reviewed.json').read_text())
                self.assertEqual([(e['frame'],e['highlight_title']) for e in updated['events']],[(600,'highlight/1'),(1800,'highlight/2')])
                self.assertEqual(json.loads(out.with_suffix('.json').read_text()),doc)

    def test_disagreement_is_its_own_list(self):
        self.assertEqual([e['frame'] for e in manifest(self.scan,'diff')['events']],[720])
        self.assertEqual([e['frame'] for e in manifest(self.scan,'4')['events']],[600,1800])
