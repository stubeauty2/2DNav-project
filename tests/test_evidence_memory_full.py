"""Check shard accounting, difficulty groups and runtime consistency."""
from pathlib import Path
import tempfile
import unittest

from evidence_memory_full_run import aggregate
from AVDN.agent.io import save_json, load_json


class FullReportTests(unittest.TestCase):
    def prepare_fixture(self, root):
        for dataset in ('avdn', 'satnav'):
            ids = ['case0', 'case1']
            manifest = dict(episode_ids=ids, shards=2, variants=['off', 'review_evidence'],
                            purpose='test', episode_metadata={
                                ident: dict(split='val_seen', difficulty=index) for index, ident in enumerate(ids)})
            save_json(root / dataset / 'sample_manifest.json', manifest)
            for index, ident in enumerate(ids):
                shard = root / dataset / f'shard_{index}'
                save_json(shard / 'sample_manifest.json', dict(manifest, episode_ids=[ident]))
                for variant in manifest['variants']:
                    folder = shard / variant / ('avdn' if dataset == 'avdn' else '')
                    save_json(folder / 'run_manifest.json', dict(model='qwen3.7-flash', runtime_sha256='same'))
                    success = variant != 'off' or index == 0
                    row = dict(episode_id=ident, iou=.5 if success else 0.,
                               success=success, stop_distance_m=10. if success else None)
                    save_json(folder / 'evaluation.json', {('rows' if dataset == 'avdn' else 'episodes'): [row]})
                    save_json(folder / 'episodes' / ident / 'result.json', dict(
                        completed=True, input_sha256=ident, model_requests=2, rounds=1,
                        tool_calls=[], termination='confirmed_final'))

    def test_aggregate_counts_pairs_and_missing_distances(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.prepare_fixture(root)
            result = aggregate(root)
            metric = result['avdn']['review_evidence'][0]
            self.assertEqual((metric['baseline'], metric['module'], metric['gained'], metric['count']), (1, 2, 1, 2))
            grouped = load_json(root / 'satnav/stratified_results.json')
            self.assertEqual(grouped['off']['all/difficulty_all']['distance_count'], 1)
            self.assertEqual(grouped['review_evidence']['all/difficulty_1']['successes'], 1)

    def test_mixed_runtime_and_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.prepare_fixture(root)
            path = root / 'avdn/shard_1/review_evidence/avdn/run_manifest.json'
            save_json(path, dict(model='qwen3.7-flash', runtime_sha256='different'))
            with self.assertRaisesRegex(ValueError, 'Mixed runtime'):
                aggregate(root)
            save_json(path, dict(model='qwen3.7-flash', runtime_sha256='same'))
            path = root / 'avdn/shard_1/sample_manifest.json'
            value = load_json(path)
            save_json(path, dict(value, episode_ids=['case0']))
            with self.assertRaisesRegex(ValueError, 'partition'):
                aggregate(root)


if __name__ == '__main__':
    unittest.main()
