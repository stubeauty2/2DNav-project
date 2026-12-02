"""Check all component orders against a single set of predictions per ablation arm."""
import argparse
from itertools import permutations
from pathlib import Path

from experiments.history_ablation import ABLATION_DATASETS, POLICIES, read
from navcore.io import save_json


COMPONENTS = tuple(POLICIES[-1].split('+'))


def recorded_counts(reports, split):
    counts = {}
    outcomes = {}
    for path in reports:
        if not path.is_file():
            continue
        report = read(path)
        grouped = {}
        for row in report['summary']:
            if row['split'] == split and row['paired'] == row['eligible'] and row['paired'] > 0:
                grouped.setdefault(row['policy'], {})[row['dataset']] = row['after']
        for policy, values in grouped.items():
            if set(values) != set(ABLATION_DATASETS):
                continue
            profile = {(row['dataset'], row['id']): (row['arms'][policy]['success'], row['arms'][policy]['value'])
                       for row in report['episodes'] if policy in row['arms'] and (split == 'all' or row['split'] == split)}
            if policy in outcomes and outcomes[policy] != profile:
                raise ValueError(f'Conflicting outcomes for {policy} at {path}')
            if any(sum(outcome[0] for (dataset, _), outcome in profile.items() if dataset == ds) != successes
                   for ds, successes in values.items()):
                raise ValueError(f'Inconsistent aggregate for {policy} at {path}')
            outcomes[policy] = profile
            counts[policy] = values
    return counts


def check_order(order, counts):
    path = ['off']
    for size in range(1, len(order) + 1):
        path.append('+'.join(name for name in COMPONENTS if name in order[:size]))
    if path[0] not in counts or path[-1] not in counts:
        raise ValueError('Baseline and full-system counts are required')
    missing = [name for name in path if name not in counts]
    observed = [(i, name) for i, name in enumerate(path) if name in counts]
    for (i, before), (j, after) in zip(observed, observed[1:]):
        gains = {ds: counts[after][ds] - counts[before][ds] for ds in ABLATION_DATASETS}
        if min(gains.values()) < j - i:
            return dict(order=order, status='impossible', before=before, after=after,
                        required_gain_on_each=j-i, observed_gains=gains)
    return dict(order=order, status='unresolved' if missing else 'strict', missing=missing)


def analyze(root):
    base = root.parent
    common = [base / 'scores.json', base / 'leave_one_out/removals.json', root / 'fixed-control.json']
    reports = {
        'primary': (common, 'all'),
        'development': (common + [base / 'single_components_development/fixed-control-development.json'], 'development'),
        'independent': ([base / 'replication/scores.json'], 'all'),
    }
    result = {}
    for cohort, (paths, split) in reports.items():
        counts = recorded_counts(paths, split)
        checks = [check_order(order, counts) for order in permutations(COMPONENTS)]
        missing = sorted({arm for row in checks if row['status'] == 'unresolved' for arm in row['missing']})
        result[cohort] = dict(success_counts=counts, orders=checks, needed_arms=missing)
        print(cohort, {state: sum(row['status'] == state for row in checks)
                       for state in ('strict', 'impossible', 'unresolved')}, 'needed', missing)
    save_json(root / 'orders.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    analyze(parser.parse_args().out.resolve())
