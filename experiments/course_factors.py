"""Separate corrections inside an active search from continuing an abandoned search."""
import argparse
from collections import Counter
import math
import shutil

from experiments import course_history_study as course
from experiments.history_conditional_replay import common_prefix
from navcore.io import digest, save_json


ab, paired = course.ab, course.paired
DEV, STD, VAL, COHORT = (ab.REPO/'out'/name for name in
                         ('course_factor_dev','course_factor_std','course_factor_val','course_factor_cohort'))
OFF, K = course.OFF, course.K
ACTIVE, RESUME = K+'+ongoing_correction', K+'+resume_search'
BOTH = ACTIVE+'+resume_search'
ORDER = (OFF,K,ACTIVE,BOTH)
ARMS = (OFF,K,ACTIVE,RESUME,BOTH)


def cases(stage):
    if stage=='validation':
        return [(VAL,None,COHORT)]
    return [(DEV/r.name if stage=='development' else STD,r,q) for r,_,q in course.cases(stage)]


def prepare():
    versions=set()
    for stage in ('development','standard'):
        for root,control,cohort in cases(stage):
            plan=ab.protocol(root,cohort)
            ab.share(root,control,(OFF,K,course.C,course.F),plan)
            for arm in ARMS:
                versions.add(ab.read(ab.freeze(root,arm)/'manifest.json')['runtime'])
    assert len(versions)==1
    fresh=ab.read(COHORT/'selection.json')
    assert fresh['dev_per_dataset']==0 and len(set(fresh['avdn_maps']))==32
    assert len(set(map(tuple,fresh['satnav_tracks'].values())))==32
    paired.immutable(DEV/'design.json', dict(
        runtime=versions.pop(), order=ORDER, factorial=ARMS, parent=course.F, fresh=digest(fresh),
        model=ab.MODEL,review_model=ab.MODEL,target_evidence='active',development_exposed=True,
        purpose='Disentangle the active-loop correction from after-give-up resumption previously bundled '
                'in the correction arm. The full algorithm must be identical to the preceding unmarked '
                'two-view algorithm on every standard and development episode. No new movement rule, '
                'weight or per-dataset policy is fitted. Ignore the separate map-readout alternative.',
        contrast='Test both singles and their combination on top of identical keyframe retrieval. '
                 'The primary cumulative order follows execution: first ordinary active-loop action correction, '
                 'then residual exploration after the native agent and its existing recovery have finished.',
        rule='Design is exploratory on the development set. After a positive increase at each development '
             'step, run the same predetermined five conditions on the exposed standard set and the independent '
             '32-per-dataset cohort, regardless of each other\'s outcomes. No model, threshold or order '
             'changes between them. Report the reverse order and every nonpositive comparison as measured.'))


def run(stage,workers):
    design=ab.read(DEV/'design.json')
    if stage!='development':
        assert ab.read(DEV/'result.json')['every_step_positive']
    if stage=='validation':
        assert digest(ab.read(COHORT/'selection.json'))==design['fresh']
    split={'development':'development','standard':'all','validation':'holdout'}[stage]
    for arm in ARMS:
        for root,control,cohort in cases(stage):
            if control and arm in (OFF,K):
                continue
            plan=ab.protocol(root,cohort)
            snapshot=root/'source'/arm
            if not control and not (snapshot/'manifest.json').is_file():
                shutil.copytree(DEV/course.base.GROUPS[0]/'source'/arm,snapshot,ignore=shutil.ignore_patterns('__pycache__'))
            assert ab.read(snapshot/'manifest.json')['runtime']==design['runtime']
            parent={OFF:None,K:OFF,ACTIVE:course.F if control else K,RESUME:K,
                    BOTH:course.F if control else ACTIVE}[arm]
            options=[a for a in [ACTIVE,RESUME,K,OFF] if a!=arm and ab.arm_directory(root,a).is_dir()]
            if control:
                options += [course.C,course.F]
            paired.run_arm(root,plan,arm,parent,options,workers,split)


def preserved_parent(parent,child,first_resume):
    if not first_resume:
        course.same_navigation(parent,child)
        return
    trace=ab.read(parent/'trace.json')
    assert trace['termination']=='give_up' and trace['final'] is None
    assert trace['model_requests']==first_resume['prior_request_count']
    assert common_prefix(parent,child)=='one_transcript_ends'
    assert math.dist(trace['trajectory'][-1]['xy_m'],first_resume['previous_xy_m'])<1e-5


def score(stage):
    split={'development':'development','standard':'all','validation':'holdout'}[stage]
    rows={ds:[] for ds in ab.ABLATION_DATASETS}
    counts=Counter()
    for root,control,cohort in cases(stage):
        plan=ab.protocol(root,cohort)
        scores=course.base.scored_rows(root,plan,ARMS,split)
        for ds,ids in plan['ids'].items():
            rows[ds].extend(scores[ds])
            for ident in ids:
                def folder(arm):
                    return ab.accepted(ab.arm_directory(root,arm)/ds/ident)
                if control:
                    course.same_navigation(folder(course.F),folder(BOTH))
                assert not course.verify_mechanisms(folder(ACTIVE))[1]
                for parent,child in ((K,RESUME),(ACTIVE,BOTH)):
                    events,resume=course.verify_mechanisms(folder(child))
                    if child==RESUME:
                        assert not events['history_course_probe']
                    preserved_parent(folder(parent),folder(child),resume)
                    counts[ds+'/'+child+'/resumed']+=bool(resume)
    primary=paired.compare(rows,list(zip(ORDER,ORDER[1:])))
    reverse=paired.compare(rows,[(K,RESUME),(RESUME,BOTH)])
    assert all(x['lost']==0 for ds in rows for x in (primary[ds][-1],reverse[ds][0]))
    result=dict(order=ORDER,steps=primary,reverse=reverse,against_off=paired.compare(rows,[(OFF,BOTH)]),
                counts=counts,every_step_positive=paired.passes(primary))
    save_json({'development':DEV,'standard':STD,'validation':VAL}[stage]/'result.json',result)
    print(stage,{ds:[v[0]['before'],*[x['after'] for x in v]] for ds,v in primary.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','score'))
    parser.add_argument('stage',choices=('development','standard','validation'),nargs='?',default='development')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='run':
        run(args.stage,args.workers)
    else:
        score(args.stage)
