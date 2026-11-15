"""Exercise memory through real raster navigation and action-error callbacks."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent / 'grounded37_runtime'))
from AVDN.grounded_history import GroundedHistoryAgent
from AVDN.history_agent import HistoryAgent
from AVDN.agent.io import read_jsonl
from AVDN.tools.sam3 import SAM3
from AVDN.tools.views import Environment
from test_dino37_history import ScriptedModel


class GroundedHistoryTests(unittest.TestCase):
    def test_review_provenance_and_isolation(self):
        entry = read_jsonl('out/22_avdn213_decision37/20261103/avdn/episodes.jsonl')[0]
        captured = {}
        for name, kind in [('baseline', HistoryAgent), ('history', GroundedHistoryAgent)]:
            with tempfile.TemporaryDirectory() as directory:
                env = Environment(entry['environment'], Path(directory) / 'views')
                try:
                    model = ScriptedModel()
                    agent = kind(entry, env, model, SAM3(), directory, history_mode='off')
                    self.assertEqual(agent.run()['termination'], 'confirmed_final')
                    captured[name] = copy.deepcopy(model.inputs)
                    if name == 'history':
                        history = model.inputs[3]['grounded_history']
                        self.assertEqual(len(history['reviewed_candidates'][0]['observation_view_ids']), 2)
                        view = next(v for v in env.views.values() if v['source'] == 'main')
                        failure = dict(action='explore', mode='offset', turn_deg=0, step_scale=2)
                        agent.event('invalid_action', action=failure, error='outside map')
                        agent.event('invalid_action', action=failure, error='outside map')
                        self.assertEqual(len(agent.summarize(view)['failed_actions_at_current_pose']), 1)
                        agent.position[0] += 10
                        self.assertFalse(agent.summarize(view)['failed_actions_at_current_pose'])
                finally:
                    env.close()
        self.assertEqual(captured['baseline'][:3], captured['history'][:3])
        self.assertEqual(captured['baseline'][4], captured['history'][4])


if __name__ == '__main__':
    unittest.main()
