"""Audit both complete online runs and compare the same 100 SatNav trajectories."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def report(root):
    protocol = load(root / 'protocol.json')
    sample = load(root / 'sample_manifest.json')
    expected = set(sample['episode_ids'])
    assert len(expected) == 100
    metadata = sample['episode_metadata']
    assert Counter(metadata[i]['difficulty'] for i in expected) == Counter({0:25, 1:25, 2:25, 3:25})
    assert Counter(metadata[i]['split'] for i in expected) == Counter(val_seen=50, val_unseen=50)
    rows_by_model = {}
    summaries = {}
    runtime_hashes = set()
    inputs_by_model = {}
    for model in protocol['decision_models']:
        rows = {}
        inputs = {}
        costs = Counter()
        terminations = Counter()
        for shard in range(2):
            folder = root / f'shard_{shard}' / model
            manifest = load(folder / 'run_manifest.json')
            assert manifest['decision_model'] == model
            assert manifest['model'] == protocol['review_model']
            assert manifest['max_rounds'] == 18 and manifest['max_requests'] == 72
            runtime_hashes.add(manifest['runtime_sha256'])
            inputs[shard] = {key: manifest[key] for key in (
                'public_sha256', 'route_plans_sha256', 'semantic_plans_sha256', 'search_priors_sha256')}
            for row in load(folder / 'evaluation.json')['episodes']:
                ident = row['episode_id']
                assert ident not in rows and row['success'] is not None
                directory = folder / 'episodes' / ident
                result = load(directory / 'result.json')
                assert result['completed']
                assert row['success'] == (result['termination'] == 'confirmed_final' and row['stop_distance_m'] <= 30)
                rows[ident] = row
                terminations[result['termination']] += 1
                for path in (directory / 'requests').glob('*.json'):
                    if not path.stem.isdigit():
                        continue
                    request = load(path)
                    mode = request['context']['mode']
                    assert mode in ('decision', 'review')
                    assert request['model'] == (model if mode == 'decision' else protocol['review_model'])
                    assert request['status'] != 'pending'
                    costs['requests'] += 1
                    costs[request['status']] += 1
                    usage = request.get('response', {}).get('usage') or {}
                    costs['input_tokens'] += usage.get('input_tokens', 0)
                    costs['output_tokens'] += usage.get('output_tokens', 0)
        assert set(rows) == expected
        rows_by_model[model] = rows
        inputs_by_model[model] = inputs
        strata = {}
        for split in ('all', 'val_seen', 'val_unseen'):
            for difficulty in ('all', 0, 1, 2, 3):
                selected = [ident for ident in expected
                            if (split == 'all' or metadata[ident]['split'] == split)
                            and (difficulty == 'all' or metadata[ident]['difficulty'] == difficulty)]
                successes = sum(rows[ident]['success'] for ident in selected)
                strata[f'{split}/difficulty_{difficulty}'] = dict(
                    count=len(selected), successes=successes, success_rate=successes / len(selected))
        successes = sum(row['success'] for row in rows.values())
        summaries[model] = dict(successes=successes, count=100, success_rate=successes / 100,
                               mean_stop_distance_m=sum(row['stop_distance_m'] for row in rows.values()) / 100,
                               terminations=dict(terminations), costs=dict(costs), strata=strata)
    assert len(runtime_hashes) == 1
    before, after = protocol['decision_models']
    assert inputs_by_model[before] == inputs_by_model[after]
    gained = sorted(i for i in expected if not rows_by_model[before][i]['success'] and rows_by_model[after][i]['success'])
    lost = sorted(i for i in expected if rows_by_model[before][i]['success'] and not rows_by_model[after][i]['success'])
    discordant = len(gained) + len(lost)
    p = min(1., 2 * sum(comb(discordant, k) for k in range(min(len(gained), len(lost)) + 1)) / 2**discordant)
    result = dict(complete=True, evaluation=protocol['evaluation'], summaries=summaries,
                  comparison=dict(before=before, after=after, gained=gained, lost=lost,
                                  difference_percentage_points=len(gained)-len(lost), exact_mcnemar_p=p),
                  runtime_hashes=sorted(runtime_hashes), scope=protocol['scope'])
    (root / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(report(parser.parse_args().root), indent=2))
