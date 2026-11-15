"""Full-cohort selection must not mark a still-running ablation suite complete."""
import json
from pathlib import Path
import tempfile
import unittest
from dino35_memory_report import report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class ReportTests(unittest.TestCase):
    def test_selected_full_cohorts_preserve_pending_suite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            variants = ['baseline', 'candidate_entities', 'candidate_images']
            write(root / 'protocol.json', dict(variants=variants, shards=1, scope='test',
                comparisons=[['baseline', 'candidate_entities'], ['baseline', 'candidate_images']]))
            write(root / 'baseline_audit.json', dict(rows=[dict(episode_id=str(i)) for i in range(432)]))
            for variant in variants[:2]:
                folder = root / 'shard_0' / variant
                write(folder / 'run_manifest.json', dict(runtime_sha256='same',
                    decision_model='qwen3.5-flash', review_model='qwen3.8-flash'))
                write(folder / 'evaluation.json', dict(rows=[dict(episode_id=str(i),
                    iou=.5 if variant == 'candidate_entities' and i == 0 else .4) for i in range(432)]))
                for i in range(432):
                    write(folder / 'episodes' / str(i) / 'result.json', dict(
                        completed=True, input_sha256=str(i), termination='confirmed_final'))
            result = report(root, variants[:2])
            self.assertFalse(result['complete'])
            self.assertTrue(result['evaluated_cohorts_complete'])
            self.assertEqual(result['pending_variants'], ['candidate_images'])
            self.assertFalse((root / 'summary.json').exists())
            self.assertEqual(result['variants']['baseline']['successes'], 0)
            self.assertEqual(result['comparisons']['baseline_vs_candidate_entities']['gained'], ['0'])
            path = root / 'shard_0/candidate_entities/evaluation.json'
            value = json.loads(path.read_text())
            value['rows'].pop()
            write(path, value)
            with self.assertRaises(AssertionError):
                report(root, variants[:2])


if __name__ == '__main__':
    unittest.main()
