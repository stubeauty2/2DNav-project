"""Audit the complete paired SatNav history ablation and its baseline reproduction."""
import argparse
from collections import Counter
from itertools import combinations
import json
from math import comb
from pathlib import Path
from satnav_decision_report import load


def report(root, selected_variants=None):
    protocol = load(root / 'protocol.json')
    selected_variants = protocol['variants'] if selected_variants is None else selected_variants
    assert 'off' in selected_variants
    assert len(set(selected_variants)) == len(selected_variants)
    assert set(selected_variants) <= set(protocol['variants'])
    sample = load(root / 'sample_manifest.json')
    expected = set(sample['episode_ids'])
    metadata = sample['episode_metadata']
    assert len(expected) == protocol['count'] == 100
    assert Counter(metadata[i]['difficulty'] for i in expected) == Counter({0:25, 1:25, 2:25, 3:25})
    assert Counter(metadata[i]['split'] for i in expected) == Counter(val_seen=50, val_unseen=50)
    rows_by_variant = {}
    summaries = {}
    input_hashes = {}
    runtime_hashes = set()
    for variant in selected_variants:
        rows = {}
        costs = Counter()
        histories = Counter()
        terminations = Counter()
        inputs = {}
        for shard in range(protocol['shards']):
            folder = root / f'shard_{shard}' / variant
            manifest = load(folder / 'run_manifest.json')
            assert manifest['decision_model'] == protocol['decision_model']
            assert manifest['model'] == protocol['review_model']
            assert manifest['history_mode'] == variant
            assert manifest['max_rounds'] == protocol['max_rounds']
            assert manifest['max_requests'] == protocol['max_requests']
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
                    context = request['context']
                    mode = context['mode']
                    assert mode in ('decision', 'review')
                    assert request['model'] == protocol['decision_model' if mode == 'decision' else 'review_model']
                    assert request['status'] != 'pending'
                    if mode == 'review' or variant == 'off':
                        assert 'history_context' not in context
                    if 'history_context' in context:
                        histories[context['history_context']['phase']] += 1
                    source = 'replayed' if request.get('prefix_replayed') else 'online'
                    costs[source + '_requests'] += 1
                    costs[request['status']] += 1
                    usage = request.get('response', {}).get('usage') or {}
                    for key in ('input_tokens', 'output_tokens'):
                        costs[source + '_' + key] += usage.get(key, 0)
        assert set(rows) == expected
        rows_by_variant[variant] = rows
        input_hashes[variant] = inputs
        strata = {}
        for split in ('all', 'val_seen', 'val_unseen'):
            for difficulty in ('all', 0, 1, 2, 3):
                selected = [i for i in expected if (split == 'all' or metadata[i]['split'] == split)
                            and (difficulty == 'all' or metadata[i]['difficulty'] == difficulty)]
                successes = sum(rows[i]['success'] for i in selected)
                strata[f'{split}/difficulty_{difficulty}'] = dict(
                    count=len(selected), successes=successes, success_rate=successes / len(selected))
        successes = sum(row['success'] for row in rows.values())
        summaries[variant] = dict(count=100, successes=successes, success_rate=successes / 100,
                                  costs=dict(costs), history_requests_by_phase=dict(histories),
                                  terminations=dict(terminations), strata=strata)
    assert len(runtime_hashes) == 1
    assert all(value == input_hashes['off'] for value in input_hashes.values())
    reference = {}
    for shard in range(protocol['shards']):
        folder = Path(protocol['source']) / f'shard_{shard}' / protocol['decision_model']
        reference.update({row['episode_id']: row for row in load(folder / 'evaluation.json')['episodes']})
    assert set(reference) == expected
    for ident in expected:
        for key in ('success', 'stop_distance_m'):
            assert reference[ident][key] == rows_by_variant['off'][ident][key], (ident, key)
    comparisons = {}
    for before, after in combinations(selected_variants, 2):
        gained = sorted(i for i in expected if not rows_by_variant[before][i]['success'] and rows_by_variant[after][i]['success'])
        lost = sorted(i for i in expected if rows_by_variant[before][i]['success'] and not rows_by_variant[after][i]['success'])
        count = len(gained) + len(lost)
        p = min(1., 2 * sum(comb(count, k) for k in range(min(len(gained), len(lost)) + 1)) / 2**count)
        comparisons[before + '_vs_' + after] = dict(gained=gained, lost=lost,
            difference_percentage_points=len(gained)-len(lost), exact_mcnemar_p=p)
    complete = set(selected_variants) == set(protocol['variants'])
    result = dict(complete=complete, evaluated_cohorts_complete=True,
                  pending_variants=[variant for variant in protocol['variants'] if variant not in selected_variants],
                  evaluation=protocol['evaluation'], variants=summaries,
                  comparisons=comparisons, baseline_reproduction='All 100 success labels and stopping distances match',
                  runtime_hashes=sorted(runtime_hashes), scope=protocol['scope'],
                  reproduction=protocol['reproduction'])
    filename = 'summary.json' if complete else 'summary_' + '_'.join(selected_variants) + '.json'
    (root / filename).write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--variants', nargs='+')
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.variants), indent=2))
