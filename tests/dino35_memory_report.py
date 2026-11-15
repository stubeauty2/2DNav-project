"""Audit complete full-split ablations using benchmark IoU strictly above 0.4."""
import argparse
from collections import Counter
import json
from math import comb
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def report(root, selected_variants=None):
    protocol = load(root / 'protocol.json')
    decision_model = protocol.get('decision_model', 'qwen3.5-flash')
    review_model = protocol.get('review_model', 'qwen3.8-flash')
    selected_variants = protocol['variants'] if selected_variants is None else selected_variants
    assert 'baseline' in selected_variants
    assert len(set(selected_variants)) == len(selected_variants)
    assert set(selected_variants) <= set(protocol['variants'])
    expected = {x['episode_id'] for x in load(root / 'baseline_audit.json')['rows']}
    assert len(expected) == 432
    variants = {}
    evaluations = {}
    runtime_hashes = set()
    public_inputs = {}
    for variant in selected_variants:
        rows = {}
        inputs = {}
        cost = Counter()
        terminations = Counter()
        for index in range(protocol['shards']):
            folder = root / f'shard_{index}' / variant
            manifest = load(folder / 'run_manifest.json')
            runtime_hashes.add(manifest['runtime_sha256'])
            assert manifest['decision_model'] == decision_model
            assert manifest['review_model'] == review_model
            for row in load(folder / 'evaluation.json')['rows']:
                ident = row['episode_id']
                assert ident not in rows
                rows[ident] = row
                directory = folder / 'episodes' / ident
                result = load(directory / 'result.json')
                assert result['completed']
                inputs[ident] = result['input_sha256']
                terminations[result['termination']] += 1
                for path in (directory / 'requests').glob('*.json'):
                    if not path.stem.isdigit():
                        continue
                    request = load(path)
                    mode = request['context']['mode']
                    assert mode in ('decision', 'review')
                    if mode == 'review':
                        assert 'grounded_history' not in request['context']
                        assert 'candidate_history' not in request['context']
                        assert 'execution_memory' not in request['context']
                        assert 'visual_memory_contract' not in request['context']
                        assert all(view.get('source') != 'memory_map'
                                   for view in request['context'].get('views', []))
                    assert request['model'] == (decision_model if mode == 'decision' else review_model)
                    assert request['status'] != 'pending'
                    cost['requests'] += 1
                    replayed = bool(request.get('prefix_replayed'))
                    cost['replayed' if replayed else 'online_attempts'] += 1
                    cost[request['status']] += 1
                    usage = request.get('response', {}).get('usage') or {}
                    cost['input_tokens'] += usage.get('input_tokens', 0)
                    cost['output_tokens'] += usage.get('output_tokens', 0)
                    token_source = 'replayed' if replayed else 'online'
                    cost[token_source + '_' + request['status']] += 1
                    cost[token_source + '_input_tokens'] += usage.get('input_tokens', 0)
                    cost[token_source + '_output_tokens'] += usage.get('output_tokens', 0)
        assert set(rows) == expected
        public_inputs[variant] = inputs
        evaluations[variant] = rows
        successes = sum((row.get('iou') or 0) > .4 for row in rows.values())
        variants[variant] = dict(count=len(rows), successes=successes, success_rate=successes/len(rows),
            mean_iou=sum(row.get('iou') or 0 for row in rows.values())/len(rows),
            costs=dict(cost), terminations=dict(terminations))
    assert len(runtime_hashes) == 1
    assert all(value == public_inputs['baseline'] for value in public_inputs.values())
    comparisons = {}
    pairs = protocol.get('comparisons', [('baseline','repaired'), ('repaired','map'), ('repaired','review_map'), ('map','review_map')])
    for before, after in pairs:
        if before not in evaluations or after not in evaluations:
            continue
        gained = [i for i in expected if (evaluations[before][i].get('iou') or 0)<=.4 and (evaluations[after][i].get('iou') or 0)>.4]
        lost = [i for i in expected if (evaluations[before][i].get('iou') or 0)>.4 and (evaluations[after][i].get('iou') or 0)<=.4]
        n = len(gained)+len(lost)
        p = min(1., 2*sum(comb(n,k) for k in range(min(len(gained),len(lost))+1))/2**n)
        comparisons[before+'_vs_'+after] = dict(gained=sorted(gained), lost=sorted(lost), exact_mcnemar_p=p)
    recoveries = []
    for directory in sorted(root.glob('shard_*/transport_recovery_*/*')):
        requests = [path for path in directory.glob('*.json') if path.stem.isdigit()]
        recoveries.append(dict(directory=str(directory.relative_to(root)),
                               archived_attempts=len(requests),
                               statuses=dict(Counter(load(path)['status'] for path in requests))))
    complete = set(selected_variants) == set(protocol['variants'])
    result = dict(complete=complete, evaluated_cohorts_complete=True,
                  pending_variants=[variant for variant in protocol['variants'] if variant not in selected_variants],
                  threshold='IoU > 0.4', variants=variants, comparisons=comparisons,
                  runtime_hashes=list(runtime_hashes), scope=protocol['scope'],
                  reproduction=protocol.get('reproduction') or ('Fresh online baseline; paired history run replays its identical prefix and calls online after divergence'
                                if protocol.get('suite') == 'replication' else
                                'Historical response replay for identical inputs, online calls after divergence'),
                  transport_recoveries=recoveries,
                  cost_note='Replayed token usage is historical. Online token usage covers returned usage only. '
                            'Archived transport attempts are listed separately and have unknown billed usage.')
    filename = 'summary.json' if complete else 'summary_' + '_'.join(selected_variants) + '.json'
    (root/filename).write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--variants', nargs='+')
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.variants), indent=2))
