"""Audit negative-review history opportunities over a complete evaluation cohort."""
import argparse
from collections import Counter
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit(root, variant, dataset):
    expected_count = 432 if dataset == 'AVDN' else 100
    rows = []
    counts = Counter()
    identifiers = set()
    for folder in sorted(root.glob('shard_*')):
        experiment = folder / variant
        evaluation = load(experiment / 'evaluation.json')
        for result in evaluation['rows' if dataset == 'AVDN' else 'episodes']:
            ident = result['episode_id']
            assert ident not in identifiers
            identifiers.add(ident)
            trace = load(experiment / 'episodes' / ident / 'trace.json')
            reviews = [event['answer']['verdict'] for event in trace['events']
                       if event['kind'] == 'review_result']
            negative = sum(verdict in ('reject', 'uncertain') for verdict in reviews)
            success = (result.get('iou') or 0) > .4 if dataset == 'AVDN' else result['success']
            assert isinstance(success, bool)
            outcome = 'success' if success else 'failure'
            category = '/'.join((outcome, 'negative_review' if negative else 'no_negative_review',
                                 trace['termination']))
            counts[category] += 1
            rows.append(dict(episode_id=ident, success=success, termination=trace['termination'],
                             review_count=len(reviews), negative_reviews=negative))
    assert len(identifiers) == expected_count
    summary = dict(dataset=dataset, variant=variant, count=len(rows), counts=dict(counts), rows=rows,
                   interpretation='Observed baseline review sequence only. A negative-review-triggered '
                   'module cannot intervene before the first such review. This does not measure '
                   'the effect of history triggered by route deferral or earlier observations.')
    (root / (variant + '_history_activation_audit.json')).write_text(
        json.dumps(summary, indent=2), encoding='utf-8')
    return {key: value for key, value in summary.items() if key != 'rows'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('variant')
    parser.add_argument('dataset', choices=('AVDN', 'SatNav'))
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.variant, args.dataset), indent=2))
