"""Check paired counts, full cohort coverage and role audits."""
import json
from pathlib import Path
import tempfile
import unittest

from satnav_decision_report import report


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


class ReportTests(unittest.TestCase):
    def test_full_pair_and_missing_case(self):
        models = ['qwen3.7-plus', 'qwen3.5-flash']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ids = [str(i) for i in range(100)]
            write(root / 'protocol.json', dict(decision_models=models, review_model='qwen3.8-max',
                                               evaluation='Confirmed stop within 30m', scope='test'))
            write(root / 'sample_manifest.json', dict(episode_ids=ids, episode_metadata={
                str(i): dict(difficulty=i % 4, split='val_seen' if i < 50 else 'val_unseen')
                for i in range(100)}))
            for model in models:
                for shard in range(2):
                    folder = root / f'shard_{shard}' / model
                    write(folder / 'run_manifest.json', dict(
                        decision_model=model, model='qwen3.8-max', max_rounds=18, max_requests=72,
                        runtime_sha256='same', public_sha256=str(shard), route_plans_sha256='same',
                        semantic_plans_sha256='same', search_priors_sha256='same'))
                    rows = []
                    for i in range(shard, 100, 2):
                        success = i % 2 == 0
                        if model == models[1] and i in (0, 1):
                            success = not success
                        rows.append(dict(episode_id=str(i), success=success,
                                         stop_distance_m=30 if success else 31))
                        episode = folder / 'episodes' / str(i)
                        write(episode / 'result.json', dict(completed=True, termination='confirmed_final'))
                        write(episode / 'requests/000.json', dict(
                            context=dict(mode='decision'), model=model, status='ok',
                            response=dict(usage=dict(input_tokens=1, output_tokens=1))))
                    write(folder / 'evaluation.json', dict(episodes=rows))
            result = report(root)
            self.assertEqual(result['comparison']['gained'], ['1'])
            self.assertEqual(result['comparison']['lost'], ['0'])
            self.assertEqual(result['comparison']['difference_percentage_points'], 0)
            self.assertEqual(result['summaries'][models[0]]['success_rate'], .5)
            path = root / 'shard_0' / models[1] / 'evaluation.json'
            value = json.loads(path.read_text(encoding='utf-8'))
            value['episodes'].pop()
            write(path, value)
            with self.assertRaises(AssertionError):
                report(root)


if __name__ == '__main__':
    unittest.main()
