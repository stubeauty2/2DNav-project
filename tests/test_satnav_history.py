"""Real-raster regression for SatNav history and physical stopping isolation."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'satnav_history_runtime'))
from AVDN.agent.io import read_jsonl
from AVDN.tools.llm import model_context
from AVDN.tools.sam3 import SAM3
from SatNav.environment import Environment
from SatNav.history_navigation import HistoryAgent
from SatNav.prior_navigation import PriorSearchAgent


class ScriptedModel:
    def __init__(self):
        self.cursor = 0
        self.successful_views = set()
        self.inputs = []
        self.reviews = 0

    def request(self, context, views):
        self.inputs.append((model_context(copy.deepcopy(context)), [
            hashlib.sha256(Path(view['image_path']).read_bytes()).hexdigest() for view in views]))
        self.successful_views.update(view['view_id'] for view in views)
        if self.cursor == 0:
            action = dict(action='explore', mode='offset', turn_deg=0, step_scale=.1, reason='Move')
        elif context['mode'] == 'review':
            self.reviews += 1
            action = dict(action='review', verdict='reject' if self.reviews == 1 else 'confirm',
                          view_id=views[0]['view_id'], bbox=[400,400,600,600], reason='Visual judgment')
        elif self.reviews == 2:
            action = dict(action='explore', mode='point', view_id=views[0]['view_id'],
                          point=[600,500], reason='Stopping pose')
        else:
            action = dict(action='locate', target='final', view_id=views[0]['view_id'],
                          bbox=[400,400,600,600], reason='Candidate')
        self.cursor += 1
        return dict(status='ok', response=dict(text=json.dumps(action)))


class HistoryTests(unittest.TestCase):
    def test_route_phase_selection(self):
        agent = HistoryAgent.__new__(HistoryAgent)
        agent.language_route = {'endpoint_xy_m': [0, 10]}
        self.assertEqual(agent.history_phase(), 'numeric_route')
        agent.language_route = None
        agent.ray = {'heading_deg': 0}
        agent.ray_ready = False
        self.assertEqual(agent.history_phase(), 'prefix_approach')
        agent.ray_ready = True
        self.assertEqual(agent.history_phase(), 'final_ray')
        agent.ray = None
        agent.search_prior = {'search_center_xy_m': [0, 10]}
        agent.prior_area_reached = False
        self.assertEqual(agent.history_phase(), 'prior_approach')
        agent.prior_area_reached = True
        self.assertEqual(agent.history_phase(), 'local_search')
        agent.search_prior = None
        self.assertEqual(agent.history_phase(), 'unstructured_search')

    def test_decision_history_preserves_review_and_stop(self):
        source = Path('out/satnav_decision35_vs37_20261115/shard_0/shared/episodes.jsonl')
        entry = dict(read_jsonl(source)[0], initialization=dict(direction=0., final_target='test', auxiliary=[]))
        captured = {}
        results = {}
        for mode in ('off', 'direct_map', 'route_map', 'candidate_images'):
            with tempfile.TemporaryDirectory() as directory:
                env = Environment(entry['environment'], Path(directory) / 'views')
                try:
                    model = ScriptedModel()
                    kind = PriorSearchAgent if mode == 'off' else HistoryAgent
                    options = {} if mode == 'off' else dict(history_mode=mode)
                    agent = kind(entry, env, model, SAM3(), directory, **options)
                    results[mode] = agent.run()
                    self.assertEqual(results[mode]['termination'], 'confirmed_final')
                    captured[mode] = model.inputs
                    if mode != 'off':
                        self.assertFalse(agent.allowed & agent.history_map_ids)
                finally:
                    env.close()
        for mode in ('direct_map', 'route_map', 'candidate_images'):
            self.assertEqual(captured['off'][:3], captured[mode][:3])
            self.assertIn('history_context', captured[mode][3][0])
            self.assertEqual(captured['off'][4], captured[mode][4])
            self.assertEqual(results['off']['actual_stop_xy_m'], results[mode]['actual_stop_xy_m'])
        for mode in ('route_map', 'candidate_images'):
            self.assertNotIn('history_context', captured[mode][-1][0])


if __name__ == '__main__':
    unittest.main()
