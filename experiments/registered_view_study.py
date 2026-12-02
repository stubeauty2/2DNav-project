"""Fresh online comparison of the registered-view component on the locked development cohort."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import shutil

from experiments import fresh_history_study as fresh
from experiments.history_factorial import immutable
from navcore.io import digest


ROOT = fresh.ab.REPO/'out/registered_view_dev'
SOURCE = ROOT/'source'
DRIVERS = ('history_ablation.py', 'keyframe_history.py', 'history_cohort.py',
           'fresh_history_study.py', 'registered_view_study.py')


def policies(design, groups):
    keys = ('baseline', 'legacy', 'revised') if groups == 3 else ('baseline', 'revised')
    return {design[key]: key for key in keys}


def prepare():
    import AVDN.adapter as avdn
    import SatNav.adapter as satnav
    from experiments import history_cohort as cohort
    from navcore.runtime import runtime_hash, snapshot_sources

    design = fresh.ab.read(ROOT/'design.json')
    ids = design['ids']
    selection = fresh.ab.read(fresh.ab.REPO/'out/cor_cohort/selection.json')
    assert digest(selection) == design['selection_source_sha256']
    assert design['runtime'] == runtime_hash(*fresh.ab.DATASETS)
    assert all(len(set(selected)) == len(selected) == 32 for selected in ids.values())
    assert all(set(selected) <= set(selection['ids'][ds]) for ds, selected in ids.items())
    assert len({selection['avdn_episode_maps'][i] for i in ids['AVDN']}) == 32
    assert len({tuple(selection['satnav_tracks'][i]) for i in ids['SatNav']}) == 32
    if not (SOURCE/'manifest.json').is_file():
        snapshot_sources(SOURCE, *fresh.ab.DATASETS)
        (SOURCE/'experiments').mkdir(exist_ok=True)
        (SOURCE/'experiments/__init__.py').touch()
        for name in DRIVERS:
            shutil.copyfile(fresh.ab.REPO/'experiments'/name, SOURCE/'experiments'/name)
        immutable(SOURCE/'manifest.json', dict(runtime=design['runtime'], inference_files={
            name: fresh.content_hash((SOURCE/'experiments'/name).read_bytes()) for name in DRIVERS}))
    manifest = fresh.ab.read(SOURCE/'manifest.json')
    assert manifest['runtime'] == design['runtime']
    public_hashes = {ds: {} for ds in ids}
    truth_hashes = {ds: {} for ds in ids}

    def record(ds, ident, public, truth):
        immutable(ROOT/'raw'/ds/(ident+'.json'), public)
        score = dict(episode_id=ident, truth=truth)
        immutable(ROOT/'scoring'/ds/(ident+'.json'), score)
        public_hashes[ds][ident] = digest(public)
        truth_hashes[ds][ident] = digest(score)

    for split in ('val_seen', 'val_unseen'):
        for ident, agent, _, ctx in avdn.load_episodes(cohort.DATASETS/'FULL'/(split+'_full_data.json')):
            if ident in ids['AVDN']:
                row = ctx['row']
                geometry = {k: row[k] for k in ('map_name', 'gps_botm_left', 'gps_top_right')}
                geometry['gt_path_corners'] = [row['gt_path_corners'][0]]
                public = dict(agent=agent, context=dict(start=ctx['start'], row=geometry))
                truth = [cohort.latlon_to_xy(p, ctx['start']) for p in row['gt_path_corners'][-1]]
                record('AVDN', ident, public, truth)
        for row in cohort.raw_sat(split):
            ident = f"satnav-{split}-{row['scene_id']}-{row['episode_id']}"
            if ident in ids['SatNav']:
                public = {k: row[k] for k in ('scene_id', 'start_position', 'start_rotation')}
                public['instruction'] = dict(instruction_text=row['instruction']['instruction_text'])
                assert satnav.public_input(public) == satnav.public_input(row)
                record('SatNav', ident, public, satnav.local_xy(row['goals'][0]['position'], row['start_position']))
    assert all(set(public_hashes[ds]) == set(ids[ds]) for ds in ids)
    immutable(ROOT/'public-hashes.json', public_hashes)
    immutable(ROOT/'scoring/hashes.json', truth_hashes)
    immutable(ROOT/'training-text-prior.json', cohort.training_prior())


def configure(groups):
    """Each spawned Windows process must select the same run directories as its parent."""
    design = fresh.ab.read(ROOT/'design.json')
    labels = policies(design, groups)
    fresh.ROOT, fresh.SOURCES, fresh.ARMS = ROOT, SOURCE, tuple(labels)
    fresh.episode_directory = lambda ds, ident, arm: ROOT/labels[arm]/ds/ident
    return design


def verify_source(design):
    import hashlib
    import json
    manifest = fresh.ab.read(SOURCE/'manifest.json')
    files = {p.relative_to(SOURCE).as_posix(): fresh.content_hash(p.read_bytes())
             for pkg in (*fresh.ab.DATASETS, 'navcore') for p in (SOURCE/pkg).rglob('*.py')}
    assert hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == manifest['runtime'] == design['runtime']
    for name, signature in manifest['inference_files'].items():
        assert fresh.content_hash((SOURCE/'experiments'/name).read_bytes()) == signature
        assert fresh.content_hash((fresh.ab.REPO/'experiments'/name).read_bytes()) == signature
    return manifest


def worker_initializer():
    plan = fresh.ab.read(ROOT/'protocol.json')
    configure(len(plan['arms']))
    assert list(fresh.ARMS) == plan['arms']
    fresh.init_worker()


def check_worker(groups):
    """Exercise public input, frozen imports and the actual scheduler without making a request."""
    design = configure(groups)
    fresh.init_worker()
    from navcore.history import history_policy
    from navcore.history_registration import RegisteredHistory
    from inspect import getfile
    assert Path(getfile(RegisteredHistory)).is_relative_to(SOURCE)
    jobs = fresh.scheduled(design, False)
    assert len(jobs) == len(set(jobs))
    for ds, ident, arm in jobs:
        raw = fresh.ab.read(ROOT/'raw'/ds/(ident+'.json'))
        assert digest(raw) == fresh.hashes[ds][ident] and arm == history_policy(arm)
        assert fresh.episode_directory(ds, ident, arm).is_relative_to(ROOT)
        if ds == 'AVDN':
            assert set(raw['context']['row']) == {'map_name', 'gps_botm_left', 'gps_top_right', 'gt_path_corners'}
            assert len(raw['context']['row']['gt_path_corners']) == 1
        else:
            assert set(raw) == {'scene_id', 'start_position', 'start_rotation', 'instruction'}
            assert set(raw['instruction']) == {'instruction_text'}
    return dict(groups=groups, pending=len(jobs), per_dataset=dict(Counter(ds for ds, _, _ in jobs)))


def run(groups, workers, pilot):
    design = configure(groups)
    manifest = verify_source(design)
    immutable(ROOT/'protocol.json', dict(arms=list(fresh.ARMS), ids=design['ids'], runtime_sha256=manifest['runtime'],
              inference_files=manifest['inference_files'], design_sha256=digest(design), model=design['decision_model'],
              initialization_model=design['initialization_model'], review_model=design['review_model'],
              target_evidence=design['evidence'], repetitions_per_episode_and_policy=1))
    fresh.run(pilot, workers, worker_initializer=worker_initializer)


def audit(pilot):
    plan = fresh.ab.read(ROOT/'protocol.json')
    design = configure(len(plan['arms']))
    assert list(fresh.ARMS) == plan['arms'] and digest(design) == plan['design_sha256']
    verify_source(design)
    truth_hashes = fresh.ab.read(ROOT/'scoring/hashes.json')
    for ds, ids in plan['ids'].items():
        for ident in ids:
            assert digest(fresh.ab.read(ROOT/'scoring'/ds/(ident+'.json'))) == truth_hashes[ds][ident]
    fresh.audit(pilot, truth_root=ROOT/'scoring', prior_prefix=False)
    file = ROOT/('pilot-audit.json' if pilot else 'result.json')
    report = fresh.ab.read(file)
    activity = {}
    for ds, episodes in report['episodes'].items():
        activity[ds] = {}
        for arm in fresh.ARMS:
            counts = []
            for case in episodes:
                row = case['arms'][arm]
                if row['terminal'] == 'initialization_failure':
                    counts.append(0)
                    continue
                nav = fresh.episode_directory(ds, case['id'], arm)/row['directory']/'nav'
                receipt = fresh.ab.read(nav/'verified.json')
                assert (receipt['id'], receipt['dataset'], receipt['policy']) == (case['id'], ds, arm)
                counts.append(receipt['interventions'].get('history_registered_observation', 0))
            activity[ds][arm] = dict(episodes=sum(v > 0 for v in counts), decisions=sum(counts))
            assert arm == design['revised'] or not any(counts)
    fresh.write(file, dict(report, registration_activity=activity))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'check', 'run', 'audit'))
    parser.add_argument('--groups', type=int, choices=(2, 3), help='2 compares baseline and revised, 3 includes legacy')
    parser.add_argument('--workers', type=int, default=24)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'check':
        verify_source(fresh.ab.read(ROOT/'design.json'))
        with ProcessPoolExecutor(2) as pool:
            print(list(pool.map(check_worker, [2, 3])))
    elif args.action == 'run':
        if args.groups is None:
            parser.error('Select --groups 2 or 3 for online execution')
        run(args.groups, args.workers, args.pilot)
    else:
        audit(args.pilot)
