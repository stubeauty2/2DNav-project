import json
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from navcore.runtime import Halt


class RequestJournalTests(unittest.TestCase):
    def test_large_request_without_a_price_entry_still_obeys_request_limit(self):
        for dataset in ('AVDN', 'CityNav'):
            llm = import_module(dataset + '.navigation')
            with self.subTest(dataset=dataset), TemporaryDirectory() as directory:
                client = llm.Model(directory, 'custom-model', 'fixture', decision_model='custom-model',
                                   max_requests=1)
                context = dict(mode='decision', instruction_raw='a' * 300_000)
                with patch.object(llm, 'call_model', return_value=dict(status=200, text='{}')) as transport:
                    record = client.request(context, [])
                    self.assertEqual(record['status'], 'ok')
                    with self.assertRaisesRegex(Halt, 'model_request_limit'):
                        client.request(context, [])
                    transport.assert_called_once()
                self.assertEqual([p.name for p in Path(directory).iterdir()], ['000.json'])
                self.assertTrue({'reservation', 'budget_path', 'reservation_cny'}.isdisjoint(record))

                path = Path(directory) / '000.json'
                path.write_text(json.dumps(dict(record, status='pending')), encoding='utf-8')
                resumed = llm.Model(directory, 'custom-model', 'fixture', decision_model='custom-model')
                with patch.object(llm, 'call_model') as transport:
                    with self.assertRaisesRegex(Halt, 'uncertain_request_pending'):
                        resumed.request(context, [])
                    transport.assert_not_called()
