"""Report paired pilot results only after every planned episode is evaluated."""
import argparse
import json
from math import comb
from pathlib import Path


def report(root, dataset):
    root = Path(root)
    planned = json.loads((root / 'sample_manifest.json').read_text())['episode_ids']
    evaluations = {}
    for variant in ('off', 'full'):
        folder = root / variant / 'avdn' if dataset == 'avdn' else root / variant
        path = folder / 'evaluation.json'
        if not path.exists():
            return dict(complete=False, waiting_for=str(path))
        value = json.loads(path.read_text())
        rows = value['rows'] if dataset == 'avdn' else value['episodes']
        evaluations[variant] = {row['episode_id']: row for row in rows}
        if set(evaluations[variant]) != set(planned):
            raise ValueError('Evaluated episodes differ from the frozen sample')
        for episode in planned:
            result = folder / 'episodes' / episode / 'result.json'
            if not result.exists() or not json.loads(result.read_text()).get('completed'):
                return dict(complete=False, waiting_for=str(result))
    thresholds = (0.3, 0.4) if dataset == 'avdn' else (None,)
    metrics = []
    for threshold in thresholds:
        pairs = []
        for episode in planned:
            pair = []
            for variant in ('off', 'full'):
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
    result = dict(complete=True, dataset=dataset, metrics=metrics,
                  scope='Previously evaluated development sample; independent validation pending')
    (root / 'paired_report.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root')
    parser.add_argument('--dataset', choices=('avdn', 'satnav'), required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.root, args.dataset), indent=2))
