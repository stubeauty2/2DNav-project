"""Regression coverage for pose-conditioned execution outcome retrieval."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'dino35_memory_runtime'))
from AVDN.execution_memory import ExecutionMemoryAgent
from AVDN.history_agent import HistoryAgent


class ExecutionMemoryTest(unittest.TestCase):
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
