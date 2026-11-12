"""Report paired pilot results only after every planned episode is evaluated."""
import argparse
import json
from math import comb
from pathlib import Path


def report(root, dataset, variants=('off', 'full'), baseline_folder=None):
    if len(variants) != 2 or variants[0] == variants[1]:
        raise ValueError('Choose two distinct variants for a paired comparison')
    root = Path(root)
    sample = json.loads((root / 'sample_manifest.json').read_text(encoding='utf-8'))
    planned = sample['episode_ids']
    evaluations = {}
    costs = {}
    inputs = {}
    models = {}
    sources = {}
    for variant in variants:
        folder = root / variant / 'avdn' if dataset == 'avdn' else root / variant
        if variant == variants[0] and baseline_folder is not None:
            folder = Path(baseline_folder)
        sources[variant] = str(folder.resolve())
        manifest_path = folder / 'run_manifest.json'
        if not manifest_path.exists():
            return dict(complete=False, waiting_for=str(manifest_path))
        models[variant] = json.loads(manifest_path.read_text(encoding='utf-8'))['model']
        path = folder / 'evaluation.json'
        if not path.exists():
            return dict(complete=False, waiting_for=str(path))
        value = json.loads(path.read_text(encoding='utf-8'))
        rows = value['rows'] if dataset == 'avdn' else value['episodes']
        evaluations[variant] = {row['episode_id']: row for row in rows}
        if set(evaluations[variant]) != set(planned):
            raise ValueError('Evaluated episodes differ from the frozen sample')
        costs[variant] = dict(requests=0, rounds=0, tool_calls=0, interface_failures=0,
                              image_inputs=0, memory_image_inputs=0, replayed_requests=0,
                              input_tokens=0, output_tokens=0, image_tokens=0,
                              usage_records=0)
        inputs[variant] = {}
        for episode in planned:
            result = folder / 'episodes' / episode / 'result.json'
            if not result.exists() or not json.loads(result.read_text(encoding='utf-8')).get('completed'):
                return dict(complete=False, waiting_for=str(result))
            data = json.loads(result.read_text(encoding='utf-8'))
            inputs[variant][episode] = data['input_sha256']
            costs[variant]['requests'] += data['model_requests']
            costs[variant]['rounds'] += data['rounds']
            costs[variant]['tool_calls'] += len(data['tool_calls'])
            costs[variant]['interface_failures'] += data['termination'] == 'interface_error'
            for request_path in sorted((result.parent / 'requests').glob('*.json')):
                request = json.loads(request_path.read_text(encoding='utf-8'))
                assets = request.get('assets', [])
                costs[variant]['image_inputs'] += len(assets)
                costs[variant]['memory_image_inputs'] += sum(
                    asset.get('view_id', '').startswith('memory-') for asset in assets)
                costs[variant]['replayed_requests'] += bool(request.get('prefix_replayed'))
                usage = request.get('response', {}).get('usage')
                if isinstance(usage, dict):
                    costs[variant]['usage_records'] += 1
                    costs[variant]['input_tokens'] += usage.get('input_tokens', 0)
                    costs[variant]['output_tokens'] += usage.get('output_tokens', 0)
                    costs[variant]['image_tokens'] += usage.get(
                        'image_tokens', usage.get('input_tokens_details', {}).get('image_tokens', 0))
    if inputs[variants[0]] != inputs[variants[1]]:
        raise ValueError('Paired public inputs differ')
    if models[variants[0]] != models[variants[1]]:
        raise ValueError('Paired review models differ; rerun the baseline with the same model')
    continuous = {}
    for variant in variants:
        rows = evaluations[variant].values()
        values = ([row.get('iou') or 0. for row in rows] if dataset == 'avdn'
                  else [row['stop_distance_m'] for row in rows if row.get('stop_distance_m') is not None])
        continuous[variant] = dict(count=len(values), mean=sum(values) / len(values) if values else None)
    thresholds = (0.3, 0.4) if dataset == 'avdn' else (None,)
    metrics = []
    for threshold in thresholds:
        pairs = []
        for episode in planned:
            pair = []
            for variant in variants:
                row = evaluations[variant][episode]
                success = row['success'] if threshold is None else (row.get('iou') or 0) > threshold
                pair.append(bool(success))
            pairs.append(pair)
        gained = sum(not before and after for before, after in pairs)
        lost = sum(before and not after for before, after in pairs)
        discordant = gained + lost
        p = min(1., 2 * sum(comb(discordant, k) for k in range(min(gained, lost) + 1)) / 2**discordant)
        metrics.append(dict(iou_threshold=threshold, baseline=sum(p[0] for p in pairs),
                            module=sum(p[1] for p in pairs), gained=gained, lost=lost,
                            exact_mcnemar_p=p, count=len(planned)))
    result = dict(complete=True, dataset=dataset, variants=variants, models=models, sources=sources, metrics=metrics, costs=costs,
                  continuous_metric='mean_iou_all_episodes' if dataset == 'avdn' else 'mean_stop_distance_m',
                  continuous_values=continuous,
                  cost_scope='Logical journaled requests including replay. Token totals cover available usage records; replay incurs no new provider charge.',
                  scope=sample.get('purpose', 'Sample selection scope unspecified'))
    name = 'paired_report.json' if tuple(variants) == ('off', 'full') else '_vs_'.join(variants) + '.json'
    (root / name).write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('--dataset', choices=('avdn', 'satnav'), required=True)
    parser.add_argument('--baseline-folder', type=Path,
                        help='Existing evaluated first-variant folder with matching frozen public inputs')
    parser.add_argument('--variants', nargs=2, default=['off', 'full'],
                        choices=['off', 'full', 'no_proposals', 'no_association', 'no_conditional_negative', 'active','consensus','visual','visual_evidence','visual_alternatives','alternatives_no_write','visual_independent','independent_no_write','history_evidence','instruction_graph','instruction_no_temporal','instruction_isolated','deferred_instruction','adaptive_instruction','history_independent','review_instruction','review_independent','review_evidence','visual_isolated'])
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.dataset, args.variants, args.baseline_folder), indent=2))
