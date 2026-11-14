import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'dino35_memory_runtime'))
from AVDN.agent.io import read_jsonl
from AVDN.history_agent import HistoryAgent
from AVDN.tools.llm import model_context
from AVDN.tools.sam3 import SAM3
from AVDN.tools.views import Environment


class FakeModel:
    def __init__(self):
        self.cursor = 0
        self.successful_views = set()
        self.inputs = []
        self.reviews = 0

    def request(self, context, views):
        safe = model_context(copy.deepcopy(context))
        if context['mode'] == 'review':
            safe['memory'] = {'confirmed_auxiliary': safe['memory']['confirmed_auxiliary']}
        self.inputs.append((safe, [hashlib.sha256(Path(v['image_path']).read_bytes()).hexdigest() for v in views]))
        self.successful_views.update(v['view_id'] for v in views)
        if self.cursor == 0:
            action = dict(action='explore', mode='offset', turn_deg=0, step_scale=.05, reason='Move')
        elif context['mode'] == 'review' and self.reviews == 0:
            self.reviews += 1
            action = dict(action='review', verdict='reject', reason='Wrong object')
        else:
            action = dict(view_id=views[0]['view_id'], bbox=[400,400,600,600], reason='Test')
            action.update(dict(action='locate', target='final') if context['mode']=='decision'
                          else dict(action='review', verdict='confirm'))
        self.cursor += 1
        return dict(status='ok', response=dict(text=json.dumps(action)))


class HistoryTests(unittest.TestCase):
    def test_real_raster_reading_and_review_isolation(self):
        entry = read_jsonl('out/21_avdn213_decision35/20261103/avdn/episodes.jsonl')[0]
        captured = {}
        for mode in ('off','map','review_map'):
            with tempfile.TemporaryDirectory() as directory:
                env = Environment(entry['environment'], Path(directory)/'views')
                try:
                    model = FakeModel()
                    agent = HistoryAgent(entry, env, model, SAM3(), directory, history_mode=mode)
                    self.assertEqual(agent.run()['termination'], 'confirmed_final')
                    self.assertFalse(agent.allowed & agent.history_views)
                    captured[mode] = model.inputs
                finally:
                    env.close()
        self.assertEqual(captured['off'][:3], captured['review_map'][:3])
        self.assertIn('visual_memory_contract', captured['map'][1][0])
        self.assertIn('visual_memory_contract', captured['review_map'][3][0])
        for mode in ('map','review_map'):
            self.assertEqual(captured['off'][4], captured[mode][4])


if __name__ == '__main__':
    unittest.main()
