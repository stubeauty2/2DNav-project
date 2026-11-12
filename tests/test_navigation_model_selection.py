"""Both navigation roles use the explicitly selected experiment model."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from AVDN.agent.io import save_json
from AVDN.agent.contracts import validate_action
from AVDN.tools.llm import AgentBudget, Model


class ModelSelectionTests(unittest.TestCase):
    def test_offset_view_label_is_redundant_but_unknown_fields_remain_errors(self):
        action = dict(action='explore', mode='offset', turn_deg=-15, step_scale=.8, reason='Move')
        self.assertEqual(validate_action(dict(action, view_id='r00-main')), action)
        with self.assertRaises(ValueError):
            validate_action(dict(action, view_id='r00-main', point=[500, 500]))

    def test_flash_is_used_for_decision_and_review(self):
        response = dict(status=200, text='{}', usage=dict(input_tokens=10, output_tokens=2))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            budget = AgentBudget(root / 'budget.json', None, save_json)
            model = Model(root / 'requests', budget, 'qwen3.7-flash', 'test-only')
            with patch('AVDN.tools.llm.call_model', return_value=response) as call:
                for mode in ('decision', 'review'):
                    record = model.request(dict(mode=mode), [])
                    self.assertEqual(record['model'], 'qwen3.7-flash')
            self.assertEqual([args.args[1] for args in call.call_args_list],
                             ['qwen3.7-flash', 'qwen3.7-flash'])


if __name__ == '__main__':
    unittest.main()
