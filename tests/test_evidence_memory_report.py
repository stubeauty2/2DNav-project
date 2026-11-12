"""Cross-directory comparisons preserve paired input validation and provenance."""
import json
from pathlib import Path
import tempfile
import unittest

from evidence_memory_report import report


class ReportTests(unittest.TestCase):
    def write_run(self, folder, digest='same'):
        episode = folder / 'episodes' / 'sample'
        episode.mkdir(parents=True)
        (folder / 'run_manifest.json').write_text(json.dumps({'model': 'qwen3.7-flash'}))
        (folder / 'evaluation.json').write_text(json.dumps({
            'rows': [{'episode_id': 'sample', 'iou': .5}]}))
        (episode / 'result.json').write_text(json.dumps({
            'completed': True, 'input_sha256': digest, 'model_requests': 1,
            'rounds': 1, 'tool_calls': [], 'termination': 'confirmed_final'}))

    def test_external_baseline_checks_inputs_and_records_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'experiment'
            baseline = Path(directory) / 'baseline' / 'avdn'
            module = root / 'instruction_graph' / 'avdn'
            self.write_run(baseline)
            self.write_run(module)
            (root / 'sample_manifest.json').write_text(json.dumps({'episode_ids': ['sample']}))
            result = report(root, 'avdn', ('off', 'instruction_graph'), baseline)
            self.assertTrue(result['complete'])
            self.assertEqual(result['sources']['off'], str(baseline.resolve()))
            self.assertEqual(result['metrics'][0]['baseline'], 1)
            self.assertEqual(result['continuous_values']['off'], dict(count=1, mean=.5))
            result_path = module / 'episodes' / 'sample' / 'result.json'
            data = json.loads(result_path.read_text())
            data['input_sha256'] = 'different'
            result_path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'public inputs differ'):
                report(root, 'avdn', ('off', 'instruction_graph'), baseline)


if __name__ == '__main__':
    unittest.main()
