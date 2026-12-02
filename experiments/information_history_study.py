"""Full, separately initialized online ablation of viewpoint selection and instance registration."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

from experiments import fresh_history_study as fresh
from experiments.history_factorial import immutable
from navcore.io import digest
from navcore.runtime import runtime_hash, snapshot_sources


ab = fresh.ab
ROOT = ab.REPO/'out/info_flash_full'
REFERENCE = ab.REPO/'out/fresh_flash_four'
SOURCE = ROOT/'source'
BASE = 'transition_retrieval+branch_correction'
FRONTIER = BASE+'+information_frontier'
ARMS = ('off', 'transition_retrieval', BASE, FRONTIER, FRONTIER+'+instance_registration')
DRIVERS = ('history_ablation.py','keyframe_history.py','history_cohort.py',
           'fresh_history_study.py','information_history_study.py')


def directory(ds, ident, arm):
    return ROOT/f'a{ARMS.index(arm)}'/ds/ident


def configure():
    fresh.ROOT, fresh.SOURCES, fresh.ARMS, fresh.episode_directory = ROOT, SOURCE, ARMS, directory


def prepare():
    ref = ab.read(REFERENCE/'protocol.json')
    assert [len(ref['ids'][ds]) for ds in fresh.DS] == [432,100]
    manifest = SOURCE/'manifest.json'
    if not manifest.is_file():
        snapshot_sources(SOURCE,*ab.DATASETS)
        dest = SOURCE/'experiments'
        dest.mkdir(exist_ok=True)
        (dest/'__init__.py').touch()
        for name in DRIVERS:
            shutil.copyfile(ab.REPO/'experiments'/name,dest/name)
        immutable(manifest,dict(runtime=runtime_hash(*ab.DATASETS),inference_files={
            name:fresh.content_hash((dest/name).read_bytes()) for name in DRIVERS}))
    source = ab.read(manifest)
    hashes = ab.read(REFERENCE/'public-hashes.json')
    for ds, ids in ref['ids'].items():
        assert set(ids)==set(hashes[ds])
        for ident in ids:
            raw = ab.read(REFERENCE/'raw'/ds/(ident+'.json'))
            assert digest(raw)==hashes[ds][ident]
            immutable(ROOT/'raw'/ds/(ident+'.json'),raw)
    immutable(ROOT/'public-hashes.json',hashes)
    immutable(ROOT/'training-text-prior.json',ab.read(REFERENCE/'training-text-prior.json'))
    immutable(ROOT/'protocol.json',dict(ids=ref['ids'],arms=ARMS,decision_model=ab.MODEL,review_model=ab.MODEL,
        initialization_model=ab.MODEL,temperature=0,target_evidence='active',metrics=ref['metrics'],
        repetitions_per_episode_and_policy=1,runtime_sha256=source['runtime'],inference_files=source['inference_files'],
        raw_public_input_hash=digest(hashes),training_prior_hash=digest(ab.read(ROOT/'training-text-prior.json')),
        assessment='Every arm starts from raw public input. Each model reply requires an independent live POST. '
                   'No prefix, initialization or accepted episode inherited from prior experiments. Evaluate each fixed '
                   'ID, count unusable initialization as failure, report gains/losses and mechanism counts. '
                   'The standard datasets were previously evaluated and informed the design.'))


def verify_source():
    plan = ab.read(ROOT/'protocol.json')
    files = {p.relative_to(SOURCE).as_posix():fresh.content_hash(p.read_bytes())
             for pkg in (*ab.DATASETS,'navcore') for p in (SOURCE/pkg).rglob('*.py')}
    assert hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==plan['runtime_sha256']
    for name,signature in plan['inference_files'].items():
        assert fresh.content_hash((SOURCE/'experiments'/name).read_bytes())==signature
        assert fresh.content_hash((ab.REPO/'experiments'/name).read_bytes())==signature
    assert tuple(plan['arms'])==ARMS and digest(ab.read(ROOT/'public-hashes.json'))==plan['raw_public_input_hash']
    assert digest(ab.read(ROOT/'training-text-prior.json'))==plan['training_prior_hash']


def init_worker():
    configure()
    fresh.init_worker()


def audit(pilot):
    fresh.audit(pilot,prior_prefix=False)
    path = ROOT/('pilot-audit.json' if pilot else 'result.json')
    report = ab.read(path)
    mechanisms, previous = {}, {}
    old = ab.read(REFERENCE/'result.json')
    for ds, episodes in report['episodes'].items():
        mechanisms[ds] = {}
        for arm in ARMS:
            counts = Counter()
            for case in episodes:
                row = case['arms'][arm]
                if row['terminal']=='initialization_failure':
                    continue
                folder = directory(ds,case['id'],arm)/row['directory']/'nav'
                r = ab.read(folder/'verified.json')
                assert (r['id'],r['dataset'],r['policy'])==(case['id'],ds,arm)
                data = r['interventions']
                for event in ('history_information_probe','history_forward_comparison','history_registered_observation'):
                    n = data.get(event,0)
                    counts[event+'_episodes'] += n>0
                    counts[event+'_decisions'] += n
                if data.get('history_registered_observation'):
                    assert arm==ARMS[-1]
                    trace = ab.read(folder/'trace.json')
                    registrations = [e for e in trace['events'] if e['kind']=='history_registered_observation']
                    counts['candidate_association_episodes'] += any(e.get('associations') for e in registrations)
                    counts['stable_match_episodes'] += any(any(i['relation']=='same ground region' for i in
                                                        e.get('associations',[])) for e in registrations)
                assert arm in ARMS[-2:] or not data.get('history_information_probe')
            mechanisms[ds][arm] = dict(counts)
        before = {e['id']:e['arms'] for e in old['episodes'][ds]}
        previous[ds]={arm:ab.paired_counts([dict(new=case['arms'][arm],old=before[case['id']][prior])
                                for case in episodes],'old','new') for arm,prior in zip(ARMS,(*old['arms'],old['arms'][-1]))}
    fresh.write(path,dict(report,mechanisms=mechanisms,previous_independent_run=previous))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','run','audit'))
    p.add_argument('--workers',type=int,default=24)
    p.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    if args.action=='prepare':
        prepare()
    else:
        configure()
        verify_source()
        if args.action=='run':
            fresh.run(args.pilot,args.workers,worker_initializer=init_worker)
        else:
            audit(args.pilot)
