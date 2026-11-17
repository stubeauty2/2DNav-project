"""Verify delayed memory activation and reset of action-loop detection."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent / 'unified37_runtime'))
from AVDN.agent.io import read_jsonl
from AVDN.tools.sam3 import SAM3
from AVDN.tools.views import Environment
from test_dino37_history import ScriptedModel

spec = importlib.util.spec_from_file_location('AVDN.unified_history', Path(__file__).with_name('unified_history.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class LoopHistoryTests(unittest.TestCase):
    def test_repeated_candidate_activates_history(self):
        class TwiceRejectedModel(ScriptedModel):
            def request(self, context, views):
                response = super().request(context, views)
                if context['mode'] == 'review' and self.reviews == 2:
                    action = json.loads(response['response']['text'])
                    action['verdict'] = 'reject'
                    response['response']['text'] = json.dumps(action)
                return response

        entry = read_jsonl('out/22_avdn213_decision37/20261103/avdn/episodes.jsonl')[0]
        with tempfile.TemporaryDirectory() as directory:
            env = Environment(entry['environment'], Path(directory) / 'views')
            try:
                model = TwiceRejectedModel()
                agent = module.UnifiedHistoryAgent(entry, env, model, SAM3(), directory, history_mode='off')
                self.assertEqual(agent.run()['termination'], 'confirmed_final')
                self.assertNotIn('grounded_history', model.inputs[3])
                self.assertIn('grounded_history', model.inputs[5])
                self.assertIn('visual_memory_contract', model.inputs[5])
                self.assertIn('evidence_reference', model.inputs[5]['visual_memory_contract'])
                self.assertNotIn('visual_memory_contract', model.inputs[6])
                self.assertNotIn('grounded_history', model.inputs[6])
            finally:
                env.close()

    def test_single_rejection_preserves_normal_context(self):
        entry = read_jsonl('out/22_avdn213_decision37/20261103/avdn/episodes.jsonl')[0]
        with tempfile.TemporaryDirectory() as directory:
            env = Environment(entry['environment'], Path(directory) / 'views')
            try:
                model = ScriptedModel()
                agent = module.UnifiedHistoryAgent(entry, env, model, SAM3(), directory, history_mode='off')
                self.assertEqual(agent.run()['termination'], 'confirmed_final')
                self.assertTrue(all('grounded_history' not in context for context in model.inputs))
                action = dict(action='explore', mode='offset', turn_deg=0, step_scale=2, reason='first')
                agent.event('invalid_action', action=action, error='outside map')
                self.assertFalse(agent.loop_detected)
                agent.event('move', xy_m=agent.position, heading_deg=agent.heading, source='test')
                agent.event('invalid_action', action=action, error='outside map')
                self.assertFalse(agent.loop_detected)
                action['reason'] = 'second'
                agent.event('invalid_action', action=action, error='outside map')
                self.assertTrue(agent.loop_detected)
            finally:
                env.close()


if __name__ == '__main__':
    unittest.main()
