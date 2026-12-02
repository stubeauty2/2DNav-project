"""Regression checks for independent online calls and experiment isolation."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

from navcore.io import read_jsonl
from navcore.runner import run_baseline_episode
from navcore.transport import DEFAULT_URL, MODEL, SEED, LiveCalls


class OnlineBaselineTests(unittest.TestCase):
    def test_unified_cli_dispatches_prepared_run_for_each_dataset(self):
        from navcore.__main__ import main

        for dataset in ('avdn', 'citynav', 'satnav'):
            target = 'SatNav.cli.run' if dataset == 'satnav' else 'navcore.runner.run_prepared'
            with self.subTest(dataset=dataset), patch(target) as run:
                main([dataset, 'run', '--root', 'prepared'])
                run.assert_called_once()

    def test_identical_input_is_sent_again_with_fixed_sampling_in_each_run(self):
        sent = []

        def post(url, *, headers, json, **kwargs):
            prepared = requests.Request("POST", url, json=json, headers=headers).prepare()
            sent.append(prepared)
            reply = MagicMock(status_code=200, headers={})
            reply.__enter__.return_value = reply
            reply.request = prepared
            reply.json.return_value = {"output": {"choices": [{"message": {"content": str(len(sent))}}]}}
            return reply

        messages = [{"role": "user", "content": "Public instruction"}]
        with tempfile.TemporaryDirectory() as tmp, patch("navcore.transport.requests.post", side_effect=post):
            rows = []
            for i in (1, 2):
                folder = Path(tmp) / str(i)
                folder.mkdir()
                live = LiveCalls(folder, "test-key")
                result = live.request(DEFAULT_URL, MODEL, "test-key", messages, timeout=1)
                self.assertEqual(result["text"], str(i))
                rows.extend(read_jsonl(folder / "wire.jsonl"))
            self.assertEqual(len(sent), 2)
            self.assertEqual(sent[0].body, sent[1].body)
            data = json.loads(sent[0].body)
            self.assertEqual(data["model"], MODEL)
            self.assertEqual(data["parameters"]["seed"], SEED)
            self.assertEqual(data["parameters"]["temperature"], 0)
            self.assertEqual(data["parameters"]["top_k"], 1)
            self.assertFalse(data["parameters"]["enable_thinking"])
            self.assertTrue(all(r["request_sha256"] == hashlib.sha256(sent[0].body).hexdigest() for r in rows))
            self.assertNotEqual(rows[0]["id"], rows[1]["id"])
            self.assertNotEqual(rows[0]["response_sha256"], rows[1]["response_sha256"])

    def test_fresh_cli_refuses_an_existing_trajectory_before_model_calls(self):
        with tempfile.TemporaryDirectory() as tmp, patch("navcore.transport.requests.post") as post:
            with self.assertRaises(FileExistsError):
                run_baseline_episode("AVDN", "id", {}, Path(tmp), Path(tmp), {}, "test-key")
            post.assert_not_called()

