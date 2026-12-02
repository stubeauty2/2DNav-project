"""Execute the public instruction gate against its two frozen, previously run branches."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import os
from pathlib import Path

from experiments import history_ablation as experiment


def common_prefix(first, second):
    left = sorted((first / 'requests').glob('[0-9]*.json'))
    right = sorted((second / 'requests').glob('[0-9]*.json'))
    for a, b in zip(left, right):
        x, y = experiment.read(a), experiment.read(b)
        if not experiment.same_request(x, y):
            return 'divergent_input'
        if x['response'] != y['response']:
            raise ValueError(f'Unpaired model answer on the same input in {a} and {b}')
    return 'identical_model_transcript' if len(left) == len(right) else 'one_transcript_ends'


def verify_comparisons(root, plan):
    from navcore.io import save_json
    old = root / 'reference_development'
    new = root / 'candidate_paired'
    arms = experiment.read(root / 'design.json')['fixed_order']
    counts = {}
    for parent, arm in zip(arms, arms[1:]):
        counterpart = arm.replace('landmark_retrieval', 'retrieval')
        for name, run, policy in [('legacy', old, counterpart), ('previous', new, parent)]:
            for ds, ids in plan['ids'].items():
                group = Counter()
                for ident in ids:
                    reference = experiment.accepted(experiment.arm_directory(run, policy) / ds / ident)
                    candidate = experiment.accepted(new / arm / ds / ident)
                    if not reference or not candidate:
                        raise ValueError(f'Incomplete comparison for {arm} {ident}')
                    group[common_prefix(reference, candidate)] += 1
                counts[f'{ds}/{arm}/{name}'] = dict(group)
    save_json(root / 'common-prefix-audit.json', dict(comparisons=counts, identical_response_required=True))


def replay_worker(source, runner, inputs):
    experiment.initialize(source, runner, inputs)
    from experiments import keyframe_history

    def unreachable(*args, **kwargs):
        raise RuntimeError('Conditional policy diverged from its instruction-selected trajectory')

    # The client constructor accepts a key. Every new model request must fail locally.
    os.environ['DASHSCOPE_API_KEY'] = ''
    keyframe_history.compact_transport = lambda transport: unreachable


def certify(folder, reference):
    from navcore.io import save_json
    receipt = experiment.read(folder / 'verified.json')
    previous = experiment.read(reference / 'result.json')
    current = experiment.read(folder / 'result.json')
    keys = ('termination', 'final', 'actual_stop_xy_m', 'model_requests')
    equal = (receipt['clean'] and receipt['live'] == 0 and receipt['requests'] == receipt['replayed']
             and Path(receipt['reference']) == reference and all(previous[k] == current[k] for k in keys)
             and experiment.read(reference / 'trace.json')['trajectory'] == experiment.read(folder / 'trace.json')['trajectory'])
    if not equal or not receipt.get('exact_source_replay'):
        save_json(folder / 'verified.json', dict(receipt, clean=bool(equal), exact_source_replay=bool(equal)))
    if not equal:
        raise RuntimeError(f"Inexact replay for {receipt['dataset']} {receipt['id']}")


def replay(job):
    experiment.dispatch_frozen(job)
    certify(job[3], job[4])
    return job[0]


def run(root, workers, ready_only):
    from navcore.history_route_map import route_cues, source_constraint
    from navcore.io import digest, save_json

    root = root.resolve()
    out = root / 'conditional-paired'
    old, new = root / 'reference_development', root / 'candidate_paired'
    selection = experiment.read(out / 'selection.json')
    plan = experiment.protocol(out, root / 'training-development')
    experiment.share(out, old, ['off'], plan)
    inputs = experiment.public_directory(plan)
    hashes = {}
    for ds, ids in plan['ids'].items():
        hashes[ds] = {}
        for ident in ids:
            row = experiment.read(inputs / ds / (ident + '.json'))
            ep = row['episode']
            turns = ep['agent_input']['turns']
            if source_constraint(route_cues(ep['initialization'], turns), turns) != selection['active'][ds][ident]:
                raise ValueError(f'Frozen public selection differs for {ident}')
            hashes[ds][ident] = digest(row)
        if hashes[ds] != experiment.read(old / ('public-inputs-' + ds + '.json')):
            raise ValueError('Reference public inputs differ')
        save_json(out / ('public-inputs-' + ds + '.json'), hashes[ds])
    for arm in selection['arms']:
        source = out / 'source' / arm
        if experiment.read(source / 'manifest.json')['runtime'] != selection['version']:
            raise ValueError('Frozen conditional code differs')
        file = source / 'experiments/history_ablation.py'
        code = file.read_bytes()
        worker = out / 'workers' / hashlib.sha256(code).hexdigest() / file.name
        if not worker.exists():
            worker.parent.mkdir(parents=True, exist_ok=True)
            worker.write_bytes(code)
        jobs = []
        for ds, ids in plan['ids'].items():
            for ident in ids:
                dest = out / arm / ds / ident
                enabled = selection['active'][ds][ident]
                variant = 'landmark_retrieval' if enabled else 'retrieval'
                parent = (new if enabled else old) / arm.replace('conditional_landmark_retrieval', variant)
                ref = experiment.accepted(parent / ds / ident)
                if ref is None:
                    if ready_only:
                        continue
                    raise ValueError('Missing selected source for ' + ident)
                previous = experiment.accepted(dest)
                if previous is not None:
                    certify(previous, ref)
                    continue
                if dest.exists():
                    prior_attempts = len(list(dest.glob('attempt-*')))
                    dest = dest / ('attempt-' + str(prior_attempts+1))
                jobs.append((ds, ident, arm, dest, ref, [], hashes[ds][ident]))
        if jobs:
            with ProcessPoolExecutor(workers, initializer=replay_worker, initargs=(source, worker, inputs)) as pool:
                completed = sum(1 for _ in pool.map(replay, jobs))
            print(arm, completed, 'exact trajectories', flush=True)
    if not ready_only:
        verify_comparisons(root, plan)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--ready-only', action='store_true')
    args = parser.parse_args()
    run(args.root, args.workers, args.ready_only)
