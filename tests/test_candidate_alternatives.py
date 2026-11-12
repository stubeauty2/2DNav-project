"""Unverified review alternatives must retain geometry and require later review."""
import json
from pathlib import Path
import tempfile
import unittest

from AVDN.agent.contracts import validate_action
from AVDN.agent.io import read_jsonl
from AVDN.navigation import Agent
from AVDN.tools.sam3 import SAM3
from SatNav.environment import Environment


class AlternativeTests(unittest.TestCase):
    def test_contract_is_opt_in_and_bounded(self):
        alternative = dict(view_id='v', bbox=[600, 400, 800, 600], reason='East of proposal')
        action = dict(action='review', verdict='reject', reason='Wrong roof', alternatives=[alternative])
        self.assertEqual(validate_action(action, review=True, alternatives=True), action)
        with self.assertRaises(ValueError):
            validate_action(action, review=True)
        with self.assertRaises(ValueError):
            validate_action(dict(action, alternatives=[alternative] * 3), review=True, alternatives=True)

    def test_alternative_reaches_decision_without_confirmation_support(self):
        source = Path('out/satnav/pilot_20261109/inputs.jsonl')
        if not source.exists():
            self.skipTest('Frozen pilot raster is required')
        entry = dict(read_jsonl(source)[0], initialization=dict(
            direction=0., final_target='test object', auxiliary=[]))
        test = self

        class Model:
            cursor = 0

            def __init__(self):
                self.successful_views = set()

            def request(self, context, views):
                self.successful_views.update(v['view_id'] for v in views)
                view_id = views[0]['view_id']
                if self.cursor == 0:
                    action = dict(action='locate', target='final', view_id=view_id,
                                  bbox=[300, 400, 450, 600], reason='First candidate')
                elif self.cursor == 1:
                    test.assertTrue(context['alternative_candidate_contract'])
                    action = dict(action='review', verdict='reject', reason='Wrong roof', alternatives=[
                        dict(view_id=view_id, bbox=[600, 400, 750, 600], reason='Gray roof to the east'),
                        dict(view_id=views[-1]['view_id'], bbox=[100, 100, 200, 200], reason='Invalid map source')])
                elif self.cursor == 2:
                    rows = context['visual_memory_contract']['evidence']['entities']
                    test.assertEqual(len(rows), 2)
                    test.assertEqual(rows[1]['state'], 'unverified')
                    test.assertEqual(rows[1]['supporting_observation_groups'], 0)
                    test.assertEqual(len(context['candidate_alternatives']['edges']), 1)
                    action = dict(action='locate', target='final', view_id=view_id,
                                  bbox=[600, 400, 750, 600], reason='Check alternative')
                else:
                    if variant == 'visual_independent':
                        test.assertNotIn('evidence', context['visual_memory_contract'])
                        test.assertNotIn('candidate_alternatives', context)
                    else:
                        test.assertIn('evidence', context['visual_memory_contract'])
                    action = dict(action='review', verdict='confirm', view_id=view_id,
                                  bbox=[600, 400, 750, 600], reason='Visible match', alternatives=[])
                self.cursor += 1
                return dict(status='ok', response=dict(text=json.dumps(action)))

        for variant in ('visual_alternatives', 'visual_independent'):
            with tempfile.TemporaryDirectory() as directory:
                env = Environment(entry['environment'], Path(directory) / 'views')
                try:
                    agent = Agent(entry, env, Model(), SAM3(), directory, evidence_memory=variant)
                    result = agent.run()
                    self.assertEqual(result['termination'], 'confirmed_final')
                    self.assertEqual(result['model_requests'], 4)
                    self.assertEqual(len(agent.alternative_edges), 1)
                    self.assertTrue(any(e['kind'] == 'invalid_alternative' for e in agent.events))
                finally:
                    env.close()


if __name__ == '__main__':
    unittest.main()
