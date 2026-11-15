"""Compare every completed AVDN trace and retain all paired outcome changes."""
import argparse
from collections import Counter
import json
from pathlib import Path
from dino35_memory_report import load


def compare(root, before, after):
    expected = {row['episode_id'] for row in load(root / 'baseline_audit.json')['rows']}
    assert len(expected) == 432
    variants = {}
    summaries = {}
    for variant in (before, after):
        rows = {}
        events = Counter()
        errors = Counter()
        for folder in sorted(root.glob('shard_*')):
            for evaluation in load(folder / variant / 'evaluation.json')['rows']:
                ident = evaluation['episode_id']
                assert ident not in rows
                trace = load(folder / variant / 'episodes' / ident / 'trace.json')
                episode_events = Counter(event['kind'] for event in trace['events'])
                events.update(episode_events)
                reviews = []
                for event in trace['events']:
                    if event['kind'] == 'invalid_action':
                        error = event['error']
                        errors['outside_map' if 'is outside map.' in error else error] += 1
                    if event['kind'] == 'review_result':
                        reviews.append(event['answer'])
                rows[ident] = dict(iou=evaluation.get('iou') or 0,
                                   termination=trace['termination'], requests=trace['model_requests'],
                                   events=dict(episode_events), reviews=reviews)
        assert set(rows) == expected
        variants[variant] = rows
        summaries[variant] = dict(count=432, events=dict(events), invalid_actions=dict(errors))
    changes = {'gained': [], 'lost': []}
    for ident in sorted(expected):
        first, second = variants[before][ident], variants[after][ident]
        if (first['iou'] > .4) == (second['iou'] > .4):
            continue
        direction = 'gained' if second['iou'] > .4 else 'lost'
        changes[direction].append(dict(episode_id=ident, before=first, after=second))
    result = dict(count=432, threshold='IoU > 0.4', before=before, after=after,
                  summaries=summaries, changes=changes,
                  interpretation='Event frequencies and paired observations; causal attribution requires ablation.')
    (root / f'trace_comparison_{before}_vs_{after}.json').write_text(
        json.dumps(result, indent=2), encoding='utf-8')
    return summaries


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('before')
    parser.add_argument('after')
    args = parser.parse_args()
    print(json.dumps(compare(args.root, args.before, args.after), indent=2))
