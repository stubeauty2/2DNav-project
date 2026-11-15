"""Audit full paired traces for historical-view actions and rejected movement."""
import argparse
from collections import Counter
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit(root):
    summary = read(root / 'summary.json')
    changed = summary['comparisons']['baseline_vs_candidate_images']
    output = {}
    for variant in ('baseline', 'candidate_images'):
        counts = Counter()
        episodes = []
        for path in sorted(root.glob(f'shard_*/{variant}/episodes/*/trace.json')):
            trace = read(path)
            local = Counter()
            for event in trace['events']:
                if event['kind'] == 'invalid_action':
                    action = event['action']
                    label = action['action'] + '/' + action.get('mode', '')
                    local['invalid/' + label] += 1
                    if 'is outside map.' in event['error']:
                        local['outside_map/' + label] += 1
                if event['kind'] == 'decision':
                    action = event['action']
                    local['decision/' + action['action'] + '/' + action.get('mode', '')] += 1
            counts.update(local)
            ident = trace['episode_id']
            episodes.append(dict(episode_id=ident, counts=dict(local),
                                 outcome='gained' if ident in changed['gained'] else
                                 'lost' if ident in changed['lost'] else 'unchanged'))
        assert len(episodes) == 432
        output[variant] = dict(counts=dict(counts), episodes=episodes)
    (root / 'memory_action_audit.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps({key: value['counts'] for key, value in output.items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    audit(parser.parse_args().root)
