"""Paired ablation of geometric support for publishing instruction landmarks."""
import argparse
from collections import Counter
from pathlib import Path
import shutil
from types import SimpleNamespace

from experiments import course_factors as factorial
from experiments import course_history_study as course
from experiments import history_cohort
from navcore.io import digest, save_json


ab, paired = course.ab, course.paired
DEV, STD, VAL, COHORT = (ab.REPO/'out'/name for name in ('cor_dev','cor_std','cor_val','cor_cohort'))
K = 'corroborated_retrieval'
C, F = (arm.replace(course.K,K) for arm in (course.C,course.F))
LADDER = (course.OFF,K,C,F)


def selection_arguments():
    groups = ab.read(factorial.COHORT/'overlap.json')['overlap']
    roots = [ab.REPO/Path(name) for name in groups if not name.startswith('official/')]
    return SimpleNamespace(out=COHORT, per_dataset=96, partition='unseen-instructions',
                           exclude_cohort=[*roots,factorial.COHORT], selection_seed='two-camera-landmarks-01',
                           selection_only=True, workers=6)


def cases(stage):
    if stage == 'validation':
        return [(VAL,None,COHORT)]
    return [(DEV/r.name if stage=='development' else STD,r,q) for r,_,q in course.cases(stage)]


def prepare():
    args = selection_arguments()
    history_cohort.main(args)
    sample = ab.read(COHORT/'selection.json')
    for path in args.exclude_cohort:
        prior = ab.read(path/'selection.json')
        assert all(not set(ids) & set(prior['ids'][ds]) for ds,ids in sample['ids'].items())
        assert not set(map(tuple, sample['satnav_tracks'].values())) & set(map(tuple, prior['satnav_tracks'].values()))
    hashes = set()
    for stage in ('development','standard'):
        for root,control,cohort in cases(stage):
            plan = ab.protocol(root,cohort)
            ab.share(root,control,course.LADDER,plan)
            for arm in LADDER:
                hashes.add(ab.read(ab.freeze(root,arm)/'manifest.json')['runtime'])
    assert len(hashes) == 1
    paired.immutable(DEV/'design.json',dict(runtime=hashes.pop(), model=ab.MODEL,review_model=ab.MODEL,
        evidence='active', datasets=list(ab.ABLATION_DATASETS), order=LADDER, controls=course.LADDER,
        independent_selection=digest(sample), development_exposed=True, standard_exposed=True,
        last_independent_used_for_diagnosis=digest(ab.read(course.VALIDATION/'result.json')),
        hypothesis='Single-camera unconfirmed references can distract the decision. Suppress their text, '
                   'stored reference boxes on the overview, and reference-driven frame selection until two translated '
                   'observations support the same physical object, or two unambiguous landmarks agree in time, '
                   'instruction order and the sign of their displacement along actual flight. Ordinary registered '
                   'RGB lookup, tool accounting, movement, branch recovery, frontier and review remain identical.',
        gate='Run every development arm. Advance the single unchanged ladder to the exposed standard set only '
             'if every adjacent development increment is positive on both datasets, the full result reaches '
             'both incumbent development full scores and the gate actually suppresses packets in both datasets. '
             'Advance to the preselected independent instructions only if every standard increment is positive '
             'on both datasets and the full scores meet both incumbent standard full scores. Always report plateaus '
             'and regressions. Never use revealed splits for threshold selection. Disclose previously used AVDN '
             'map clusters; no SatNav tracks or selected episode IDs repeat the earlier cohorts.'))


def stage_open(stage):
    if stage == 'standard':
        return ab.read(DEV/'result.json')['advance']
    if stage == 'validation':
        return ab.read(STD/'result.json')['advance']
    return True


def run(stage, workers):
    design = ab.read(DEV/'design.json')
    assert stage_open(stage) and digest(ab.read(COHORT/'selection.json'))==design['independent_selection']
    split = {'development':'development','standard':'all','validation':'holdout'}[stage]
    for i, arm in enumerate(LADDER):
        for root,control,cohort in cases(stage):
            if control and not i:
                continue
            plan = ab.protocol(root,cohort)
            snapshot = root/'source'/arm
            if not (snapshot/'manifest.json').is_file():
                shutil.copytree(DEV/course.base.GROUPS[0]/'source'/arm,snapshot,ignore=shutil.ignore_patterns('__pycache__'))
            assert ab.read(snapshot/'manifest.json')['runtime'] == design['runtime']
            parent = course.LADDER[i] if control else LADDER[i-1] if i else None
            options = [*reversed(LADDER[:i])]
            if control:
                options.extend(course.LADDER)
            paired.run_arm(root,plan,arm,parent,list(dict.fromkeys(a for a in options if a!=parent)),workers,split)


def score(stage):
    split = {'development':'development','standard':'all','validation':'holdout'}[stage]
    rows = {ds:[] for ds in ab.ABLATION_DATASETS}
    activity = Counter()
    gated_rows = {ds:{arm:[] for arm in LADDER[1:]} for ds in rows}
    for root,control,cohort in cases(stage):
        plan = ab.protocol(root,cohort)
        arms = list(dict.fromkeys([*LADDER, *(course.LADDER if control else ())]))
        scored = course.base.scored_rows(root,plan,arms,split)
        for ds, ids in plan['ids'].items():
            rows[ds].extend(scored[ds])
            assert len(ids)==len(scored[ds])
            for ident, outcomes in zip(ids,scored[ds]):
                for i,arm in enumerate(LADDER[1:],1):
                    folder = ab.accepted(ab.arm_directory(root,arm)/ds/ident)
                    events = ab.read(folder/'trace.json')['events']
                    withheld = [e for e in events if e['kind']=='history_landmark_withheld']
                    activity[ds+'/'+arm+'/withheld_episodes'] += bool(withheld)
                    activity[ds+'/'+arm+'/withheld_packets'] += len(withheld)
                    activity[ds+'/'+arm+'/published_packets'] += sum(e['kind']=='history_landmark_alignment' for e in events)
                    if control and withheld:
                        gated_rows[ds][arm].append(outcomes)
                    if i>1:
                        course.verify_mechanisms(folder)
                    if control:
                        older = ab.accepted(ab.arm_directory(control,course.LADDER[i])/ds/ident)
                        old_events = ab.read(older/'trace.json')['events']
                        if not any(e['kind']=='history_landmark_probe' for e in old_events):
                            course.same_navigation(older,folder)
                            activity[ds+'/'+arm+'/no_probe_control'] += 1
    steps = paired.compare(rows,list(zip(LADDER,LADDER[1:])))
    result = dict(order=LADDER,steps=steps,against_off=paired.compare(rows,[(course.OFF,F)]),
                  every_step_positive=paired.passes(steps),activity=activity)
    if stage!='validation':
        result['paired_incumbents'] = paired.compare(rows,list(zip(course.LADDER[1:],LADDER[1:])))
        result['withheld_subset_vs_incumbent'] = {
            ds:{arm:ab.paired_counts(gated_rows[ds][arm],old,arm) for old,arm in zip(course.LADDER[1:],LADDER[1:])}
            for ds in rows}
        result['advance'] = (result['every_step_positive'] and all(
            result['paired_incumbents'][ds][-1]['after'] >= result['paired_incumbents'][ds][-1]['before']
            and activity[ds+'/'+K+'/withheld_episodes']>0 for ds in rows))
    save_json({'development':DEV,'standard':STD,'validation':VAL}[stage]/'result.json',result)
    print(stage,{ds:[s[0]['before'],*[x['after'] for x in s]] for ds,s in steps.items()},
          'all positive',result['every_step_positive'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','inputs','run','score'))
    parser.add_argument('stage',choices=('development','standard','validation'),nargs='?',default='development')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='inputs':
        assert stage_open('validation')
        options=selection_arguments()
        options.selection_only=False
        options.workers=args.workers
        history_cohort.main(options)
    elif args.action=='run':
        run(args.stage,args.workers)
    else:
        score(args.stage)
