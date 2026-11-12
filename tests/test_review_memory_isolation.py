"""Candidate-judgment isolation preserves navigation state and observation geometry."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from AVDN.agent.io import read_jsonl
from AVDN.navigation import Agent
from AVDN.tools.sam3 import SAM3


class ReviewIsolationTests(unittest.TestCase):
    def test_review_receives_observations_and_preserves_decision_memory(self):
        fixture = Path('out/satnav/pilot_20261109/inputs.jsonl')
        if not fixture.exists():
            self.skipTest('Frozen public fixture required')
        episode = dict(read_jsonl(fixture)[0], initialization=dict(
            direction=0., final_target='building', auxiliary=[]))
        candidate = dict(view_id='r00-main', bbox=[100, 100, 200, 200],
                         center_xy_m=[1, 2], reason='Earlier model believed this was correct')
        with tempfile.TemporaryDirectory() as directory:
            for variant in ('instruction_isolated', 'visual_isolated', 'off', 'independent_no_write'):
                with self.subTest(variant=variant):
                    agent = Agent(episode, object(), SimpleNamespace(), SAM3(),
                                  Path(directory) / variant, evidence_memory=variant)
                    agent.memory.update(
                        visits=[dict(view_id='r00-main', xy_m=[0, 0], heading_deg=0)],
                        candidates=[dict(candidate, status='rejected')],
                        confirmed_auxiliary=[candidate],
                        recent_decisions=[dict(action='locate', reason='Prior hypothesis')])
                    original = copy.deepcopy(agent.memory)
                    review = agent.context('review', [], 0, candidate)
                    decision = agent.context('decision', [], 0, candidate)
                    self.assertEqual(decision['memory'], original)
                    self.assertEqual(agent.memory, original)
                    self.assertEqual(decision['candidate'], candidate)
                    if variant in ('instruction_isolated', 'visual_isolated'):
                        self.assertEqual(review['memory'], dict(visits=original['visits']))
                        self.assertEqual(review['candidate'], {key: value for key, value in candidate.items()
                                                               if key != 'reason'})
                        self.assertTrue(agent.independent_review)
                        self.assertFalse(agent.retain_alternatives)
                        if variant == 'instruction_isolated':
                            self.assertFalse(agent.temporal_instruction)
                    else:
                        self.assertEqual(review['memory'], original)
                        self.assertEqual(review['candidate'], candidate)


if __name__ == '__main__':
    unittest.main()
