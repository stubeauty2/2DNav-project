"""Measure repeated observed failures across all baseline trajectories."""
import argparse
from collections import Counter
import json
from pathlib import Path
from shapely.geometry import Polygon


def overlap(first, second):
    a, b = Polygon(first), Polygon(second)
    return a.intersection(b).area / a.union(b).area if a.is_valid and b.is_valid else 0


def audit(root):
    counts = Counter()
    rows = []
    for folder in sorted(root.glob('shard_*/baseline')):
        evaluations = json.loads((folder / 'evaluation.json').read_text(encoding='utf-8'))['rows']
        for evaluation in evaluations:
            ident = evaluation['episode_id']
            trace = json.loads((folder / 'episodes' / ident / 'trace.json').read_text(encoding='utf-8'))
            rejected = []
            failed = set()
            repeated_review = False
            repeated_action = False
            for event in trace['events']:
                if event['kind'] == 'move':
                    failed.clear()
                if event['kind'] == 'invalid_action':
                    action = {key: value for key, value in event['action'].items() if key != 'reason'}
                    signature = json.dumps(action, sort_keys=True)
                    repeated_action |= signature in failed
                    failed.add(signature)
                if event['kind'] == 'review_result' and event['answer']['verdict'] == 'reject':
                    polygon = event['candidate']['polygon_xy_m']
                    repeated_review |= any(overlap(polygon, previous) >= .5 for previous in rejected)
                    rejected.append(polygon)
            success = (evaluation.get('iou') or 0) > .4
            outcome = 'successful' if success else 'failed'
            counts[outcome] += 1
            counts[outcome + '_repeated_review'] += repeated_review
            counts[outcome + '_repeated_action'] += repeated_action
            counts[outcome + '_either'] += repeated_review or repeated_action
            rows.append(dict(episode_id=ident, success=success, repeated_review=repeated_review,
                             repeated_action=repeated_action))
    assert len(rows) == 432
    report = dict(count=432, threshold='IoU > 0.4', counts=dict(counts), rows=rows,
                  interpretation='Outcome-stratified diagnosis only; trigger uses observed events, never evaluator labels.')
    (root / 'memory_trigger_audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(counts, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    audit(parser.parse_args().root)
