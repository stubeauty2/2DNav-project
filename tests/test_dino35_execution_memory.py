"""Regression coverage for pose-conditioned execution outcome retrieval."""
from pathlib import Path
import sys
import json
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'dino35_memory_runtime'))
from AVDN.execution_memory import ExecutionMemoryAgent
from AVDN.history_agent import HistoryAgent
from AVDN.agent.io import read_jsonl
from AVDN.tools.views import Environment
from AVDN.tools.sam3 import SAM3
from test_dino35_history import FakeModel


class FailedActionModel(FakeModel):
    def request(self, context, views):
        first = self.cursor == 0
        response = super().request(context, views)
        if first:
            response['response']['text'] = json.dumps(dict(
                action='explore', mode='landmark', landmark_id='missing-landmark', reason='Test failure'))
        return response


class ExecutionMemoryTest(unittest.TestCase):
    def test_normal_entry_point_and_review_isolation(self):
        entry = read_jsonl('out/21_avdn213_decision35/20261103/avdn/episodes.jsonl')[0]
        captured = {}
        for enabled in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                env = Environment(entry['environment'], Path(directory) / 'views')
                try:
                    model = FailedActionModel()
                    agent = ExecutionMemoryAgent(entry, env, model, SAM3(), directory,
                                                 execution_memory=enabled)
                    self.assertEqual(agent.run()['termination'], 'confirmed_final')
                    captured[enabled] = model.inputs
                finally:
                    env.close()
        self.assertEqual(captured[False][0], captured[True][0])
        memory = captured[True][1][0]['execution_memory']['failed_actions']
        self.assertEqual(memory[0]['outcome'], 'Unknown public landmark_id')
        self.assertEqual(memory[0]['attempts'], 1)
        self.assertNotIn('execution_memory', captured[False][1][0])
        for before, after in zip(captured[False], captured[True]):
            if before[0]['mode'] == 'review':
                self.assertEqual(before, after)

    def test_retrieval_counts_and_pose_scope(self):
        agent = object.__new__(ExecutionMemoryAgent)
        agent.execution_memory_enabled = True
        agent.failed_executions = {}
        agent.position = [10., 20.]
        agent.heading = 359.8
        agent.round = 1
        agent.model = type('Model', (), {'cursor': 3})()
        action = dict(action='explore', mode='offset', turn_deg=15, step_scale=.7, reason='first')
        with patch.object(HistoryAgent, 'event'), patch.object(HistoryAgent, 'context', side_effect=lambda *args: {}):
            agent.event('invalid_action', action=action, error='outside map')
            action['reason'] = 'second'
            agent.model.cursor = 4
            agent.event('invalid_action', action=action, error='outside map')
            agent.heading = .2
            context = agent.context('decision', [], 0)
            record = context['execution_memory']['failed_actions'][0]
            self.assertEqual(record['attempts'], 2)
            self.assertNotIn('reason', record['action'])
            record['attempts'] = 100
            self.assertEqual(next(iter(agent.failed_executions.values()))['attempts'], 2)
            self.assertNotIn('execution_memory', agent.context('review', [], 0))
            agent.position = [20., 20.]
            self.assertNotIn('execution_memory', agent.context('decision', [], 0))
            agent.position = [10., 20.]
            agent.execution_memory_enabled = False
            self.assertNotIn('execution_memory', agent.context('decision', [], 0))


if __name__ == '__main__':
    unittest.main()
