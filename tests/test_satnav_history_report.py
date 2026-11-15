"""Regression for full-cohort coverage, replay accounting and reviewer isolation."""
import json
from pathlib import Path
import tempfile
import unittest
from satnav_history_report import report
from test_satnav_decision_report import write


class ReportTests(unittest.TestCase):
    def test_full_cohort_and_invalid_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'reference'
            variants = ['off', 'route_map']
            write(root / 'protocol.json', dict(variants=variants, shards=2, count=100,
                decision_model='qwen3.7-plus', review_model='qwen3.8-max', max_rounds=18,
                max_requests=72, source=str(source), evaluation='Confirmed stop within 30m',
                scope='test', reproduction='replay then online'))
            write(root / 'sample_manifest.json', dict(episode_ids=[str(i) for i in range(100)],
                episode_metadata={str(i): dict(difficulty=i % 4,
                    split='val_seen' if i < 50 else 'val_unseen') for i in range(100)}))
            for variant in variants:
                for shard in range(2):
                    folder = root / f'shard_{shard}' / variant
                    write(folder / 'run_manifest.json', dict(history_mode=variant,
                        decision_model='qwen3.7-plus', model='qwen3.8-max', max_rounds=18,
                        max_requests=72, runtime_sha256='same', public_sha256=str(shard),
                        route_plans_sha256='same', semantic_plans_sha256='same', search_priors_sha256='same'))
                    rows = []
                    for i in range(shard, 100, 2):
                        success = i % 2 == 0 or (variant == 'route_map' and i == 1)
                        rows.append(dict(episode_id=str(i), success=success,
                                         stop_distance_m=30 if success else 31))
                        episode = folder / 'episodes' / str(i)
                        write(episode / 'result.json', dict(completed=True, termination='confirmed_final'))
                        write(episode / 'requests/000.json', dict(context=dict(mode='decision'),
                            model='qwen3.7-plus', status='ok', prefix_replayed=variant == 'off'))
                    write(folder / 'evaluation.json', dict(episodes=rows))
                    if variant == 'off':
                        write(source / f'shard_{shard}/qwen3.7-plus/evaluation.json', dict(episodes=rows))
            result = report(root)
            self.assertEqual(result['comparisons']['off_vs_route_map']['gained'], ['1'])
            self.assertEqual(result['variants']['off']['costs']['replayed_requests'], 100)
            self.assertEqual(result['variants']['route_map']['costs']['online_requests'], 100)
            (root / 'summary.json').unlink()
            selected = report(root, ['off'])
            self.assertFalse(selected['complete'])
            self.assertTrue(selected['evaluated_cohorts_complete'])
            self.assertEqual(selected['pending_variants'], ['route_map'])
            self.assertFalse((root / 'summary.json').exists())
            path = root / 'shard_0/route_map/episodes/0/requests/000.json'
            write(path, dict(context=dict(mode='review', history_context=dict(phase='numeric_route')),
                             model='qwen3.8-max', status='ok'))
            with self.assertRaises(AssertionError):
                report(root)
            path.unlink()
            evaluation = root / 'shard_0/route_map/evaluation.json'
            data = json.loads(evaluation.read_text())
            data['episodes'].pop()
            write(evaluation, data)
            with self.assertRaises(AssertionError):
                report(root)


if __name__ == '__main__':
    unittest.main()
