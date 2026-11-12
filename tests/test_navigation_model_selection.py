"""Both navigation roles use the explicitly selected experiment model."""
import tempfile
import unittest
import copy
import json
from pathlib import Path
from unittest.mock import patch

from AVDN.agent.io import save_json
from AVDN.agent.contracts import validate_action
from AVDN.tools.llm import AgentBudget, Model


class ModelSelectionTests(unittest.TestCase):
    def test_alternative_candidate_alias_preserves_proposals(self):
        proposal = dict(view_id='r01-main', bbox=[100, 100, 200, 200], reason='Other roof')
        action = dict(action='review', verdict='reject', reason='Wrong roof',
                      alternative_candidates=[proposal])
        normalized = validate_action(action, review=True, alternatives=True)
        self.assertEqual(normalized, dict(action='review', verdict='reject', reason='Wrong roof',
                                         alternatives=[proposal]))
        self.assertIn('alternative_candidates', action)
        with self.assertRaises(ValueError):
            validate_action(dict(action, alternatives=[]), review=True, alternatives=True)
        with self.assertRaises(ValueError):
            validate_action(action, review=True, alternatives=False)

    def test_review_transport_filters_candidate_history(self):
        context = dict(mode='review', memory=dict(
            visits=[dict(view_id='r00-main')], candidates=[dict(status='rejected')],
            recent_decisions=[dict(action='locate')],
            confirmed_auxiliary=[dict(view_id='r00-main', bbox=[10, 10, 20, 20])]))
        original = copy.deepcopy(context)
        response = dict(status=200, text='{}', usage=dict(input_tokens=10, output_tokens=2))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = Model(root / 'requests', AgentBudget(root / 'budget.json', None, save_json),
                          'qwen3.7-flash', 'test-only')
            with patch('AVDN.tools.llm.call_model', return_value=response) as call:
                record = model.request(context, [])
                transmitted = json.loads(call.call_args.args[3][1]['content'][0]['text'])
            self.assertEqual(transmitted['memory'], dict(
                confirmed_auxiliary=context['memory']['confirmed_auxiliary']))
            self.assertEqual(record['context'], transmitted)
            self.assertEqual(context, original)

    def test_review_evidence_text_is_preserved_in_reason(self):
        action = dict(action='review', verdict='reject', reason='Wrong candidate',
                      contradiction='Roof is rectangular', unobservable='Wall color')
        result = validate_action(action, review=True)
        self.assertEqual(set(result), {'action', 'verdict', 'reason'})
        self.assertIn('Roof is rectangular', result['reason'])
        self.assertIn('Wall color', result['reason'])
        for absent in (None, []):
            empty = validate_action(dict(action='review', verdict='reject', reason='Wrong candidate',
                                         unobservable=absent), review=True)
            self.assertEqual(empty, dict(action='review', verdict='reject', reason='Wrong candidate'))
        with self.assertRaises(ValueError):
            validate_action(dict(action, unobservable={'bbox': [1, 2, 3, 4]}), review=True)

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
