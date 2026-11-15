"""Verify transferred history behavior and the historical model-role routing."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / 'dino37_memory_runtime'))
from AVDN.agent.io import read_jsonl, save_json
from AVDN.candidate_history import CandidateHistoryAgent
from AVDN.history_agent import HistoryAgent
from AVDN.tools.llm import Model, AgentBudget, model_context
from AVDN.tools.sam3 import SAM3
from AVDN.tools.views import Environment


class ScriptedModel:
    def __init__(self):
        self.cursor = 0
        self.successful_views = set()
        self.inputs = []
        self.reviews = 0

    def request(self, context, views):
        self.inputs.append(model_context(copy.deepcopy(context)))
        self.successful_views.update(view['view_id'] for view in views)
        if self.cursor == 0:
            action = dict(action='explore', mode='offset', turn_deg=0, step_scale=.05, reason='Move')
        elif context['mode'] == 'review':
            self.reviews += 1
            action = dict(action='review', verdict='reject' if self.reviews == 1 else 'confirm',
                          view_id=views[0]['view_id'], bbox=[400,400,600,600], reason='Visual judgment')
        else:
            action = dict(action='locate', target='final', view_id=views[0]['view_id'],
                          bbox=[400,400,600,600], reason='Candidate')
        self.cursor += 1
        return dict(status='ok', response=dict(text=json.dumps(action)))


class HistoryTests(unittest.TestCase):
    def test_historical_error_replay_preserves_feedback_and_view_delivery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'view.png'
            Image.new('RGB', (2, 2)).save(path)
            view = dict(view_id='v0', source='main', image_path=str(path), image_up_heading_deg=0)
            context = dict(mode='decision', memory=dict(confirmed_auxiliary=[]))
            source = Model(root / 'source', AgentBudget(root / 'original_budget.json', None, save_json),
                           'qwen3.8-flash', 'test-key', enable_thinking=False)
            with patch('AVDN.tools.llm.call_model', side_effect=[dict(status=503, text='unavailable'),
                    dict(status=200, text='{}', usage=dict(input_tokens=1, output_tokens=1))]):
                source.request(context, [view])
                source.request(context, [view])
            replay = Model(root / 'replay', AgentBudget(root / 'replay_budget.json', None, save_json),
                           'qwen3.8-flash', 'test-key', enable_thinking=False,
                           prefix_directory=root / 'source', replay_historical_errors=True)
            with patch('AVDN.tools.llm.call_model') as call:
                first = replay.request(context, [view])
                self.assertEqual(first['status'], 'api_error')
                self.assertTrue(first['prefix_replayed'])
                self.assertEqual(replay.successful_views, set())
                second = replay.request(context, [view])
                self.assertEqual(second['status'], 'ok')
                self.assertEqual(replay.successful_views, {'v0'})
                self.assertEqual(replay.cursor, 2)
                call.assert_not_called()

    def test_historical_model_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'view.png'
            Image.new('RGB', (2, 2)).save(path)
            view = dict(view_id='v0', source='main', image_path=str(path), image_up_heading_deg=0)
            model = Model(root / 'requests', AgentBudget(root / 'budget.json', None, save_json),
                          'qwen3.8-flash', 'test-key', enable_thinking=False)
            with patch('AVDN.tools.llm.call_model', return_value=dict(
                    status=200, text='{}', usage=dict(input_tokens=1, output_tokens=1))) as call:
                for mode, expected in [('decision', 'qwen3.7-plus'), ('review', 'qwen3.8-flash')]:
                    result = model.request(dict(mode=mode, memory=dict(confirmed_auxiliary=[])), [view])
                    self.assertEqual(result['model'], expected)
                    self.assertEqual(call.call_args.args[1], expected)

    def test_normal_entry_and_review_isolation(self):
        entry = read_jsonl('out/22_avdn213_decision37/20261103/avdn/episodes.jsonl')[0]
        captured = {}
        for name, kind in [('baseline', HistoryAgent), ('history', CandidateHistoryAgent)]:
            with tempfile.TemporaryDirectory() as directory:
                env = Environment(entry['environment'], Path(directory) / 'views')
                try:
                    model = ScriptedModel()
                    agent = kind(entry, env, model, SAM3(), directory, history_mode='off')
                    self.assertEqual(agent.run()['termination'], 'confirmed_final')
                    captured[name] = model.inputs
                finally:
                    env.close()
        self.assertEqual(captured['baseline'][:3], captured['history'][:3])
        self.assertIn('candidate_history', captured['history'][3])
        self.assertEqual(captured['baseline'][4], captured['history'][4])


if __name__ == '__main__':
    unittest.main()
