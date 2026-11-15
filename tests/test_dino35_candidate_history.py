"""Check candidate-history activation and reviewer isolation on a real raster."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'dino35_memory_runtime'))
from AVDN.agent.io import read_jsonl
from AVDN.candidate_history import CandidateHistoryAgent
from AVDN.history_agent import HistoryAgent
from AVDN.tools.sam3 import SAM3
from AVDN.tools.views import Environment
from test_dino35_history import FakeModel


class CandidateHistoryTests(unittest.TestCase):
    def test_normal_entry_and_decision_only_retrieval(self):
        entry = read_jsonl('out/21_avdn213_decision35/20261103/avdn/episodes.jsonl')[0]
        captured = {}
        for variant in ('baseline', 'entities', 'images'):
            with tempfile.TemporaryDirectory() as directory:
                env = Environment(entry['environment'], Path(directory) / 'views')
                try:
                    model = FakeModel()
                    agent_type = HistoryAgent if variant == 'baseline' else CandidateHistoryAgent
                    options = {} if variant == 'baseline' else dict(retrieve_images=variant == 'images')
                    agent = agent_type(entry, env, model, SAM3(), directory, **options)
                    self.assertEqual(agent.run()['termination'], 'confirmed_final')
                    captured[variant] = model.inputs
                finally:
                    env.close()
        for variant in ('entities', 'images'):
            self.assertEqual(captured['baseline'][:3], captured[variant][:3])
            history = captured[variant][3][0]['candidate_history']
            self.assertEqual(len(history['entities']), 1)
            self.assertEqual(history['entities'][0]['evidence'][0]['verdict'], 'reject')
            self.assertEqual(captured['baseline'][4], captured[variant][4])


if __name__ == '__main__':
    unittest.main()
