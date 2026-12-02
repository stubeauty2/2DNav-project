"""Compare the same physically acquired course views with and without a registered readout."""
import argparse
from collections import Counter

from experiments import course_history_study as primary
from navcore.io import digest, save_json


ab, paired = primary.ab, primary.paired
MAP = primary.C+'+mapped_course_frontier'
DEV, STANDARD = (ab.REPO/'out'/name for name in ('course_map_dev','course_map_std'))


def cases(stage):
    for source, _, cohort in primary.cases(stage):
        yield (DEV/source.name if stage=='development' else STANDARD), source, cohort


def prepare():
    versions = set()
    for stage in ('development','standard'):
        for root,control,cohort in cases(stage):
            plan = ab.protocol(root,cohort)
            ab.share(root,control,primary.LADDER,plan)
            versions.add(ab.read(ab.freeze(root,MAP)/'manifest.json')['runtime'])
    assert len(versions)==1
    paired.immutable(DEV/'design.json', dict(runtime=versions.pop(), parent=primary.F, readout=MAP,
        control_design=digest(ab.read(primary.DEV/'design.json')), model=ab.MODEL, review_model=ab.MODEL,
        contrast='Same physical course probe and original decision plus one observed two-camera map, '
                 'registered to the explicit clock instruction. Draw the launch ray and two one-hour side lines. '
                 'Require native camera coordinates and normal independent review.',
        test='Explore on the 96 development cases in each dataset. Advance only if each cumulative increment '
             'is positive on both development datasets, the map improves over the original readout on AVDN '
             'and all guided-route transcripts are exactly preserved. This decision uses no standard scores. '
             'If advanced, report both fixed ladders on the exposed standard set. The primary study retains '
             'priority for independent validation; never retest alternatives on a revealed validation set.'))


def run(stage,workers):
    design = ab.read(DEV/'design.json')
    if stage=='standard':
        assert ab.read(DEV/'result.json')['advance'] and (primary.STANDARD/'result.json').is_file()
    split = 'development' if stage=='development' else 'all'
    for root,control,cohort in cases(stage):
        assert ab.read(root/'source'/MAP/'manifest.json')['runtime']==design['runtime']
        paired.run_arm(root,ab.protocol(root,cohort),MAP,primary.F,[primary.C,primary.K,primary.OFF],workers,split)


def score(stage):
    rows = {ds:[] for ds in ab.ABLATION_DATASETS}
    activity = Counter()
    split = 'development' if stage=='development' else 'all'
    for root,control,cohort in cases(stage):
        plan=ab.protocol(root,cohort)
        policies = [*primary.LADDER,MAP]
        scores=primary.base.scored_rows(root,plan,policies,split)
        for ds, ids in plan['ids'].items():
            rows[ds].extend(scores[ds])
            for ident in ids:
                old=ab.accepted(ab.arm_directory(control,primary.F)/ds/ident)
                new=ab.accepted(root/MAP/ds/ident)
                trace=ab.read(new/'trace.json')
                items=[e for e in trace['events'] if e['kind']=='history_course_map']
                probes,_=primary.verify_mechanisms(new)
                assert len(items)==probes['history_course_probe']
                if not items:
                    primary.same_navigation(old,new)
                    activity[ds+'/unchanged']+=1
                    continue
                reference=next(e for e in ab.read(old/'trace.json')['events'] if e['kind']=='history_course_probe')
                proposal=next(e for e in trace['events'] if e['kind']=='history_course_probe')
                assert reference==proposal
                item=items[0]
                response=next(e for e in trace['events'][trace['events'].index(item)+1:] if e['kind']=='model_response')
                request=ab.read(new/'requests'/f"{response['request_index']:03d}.json")
                assert {item['map_view'],*item['sources']} <= {a['view_id'] for a in request['assets']}
                assert not trace['final'] or trace['final']['view_id']!=item['map_view']
                assert any('course_map' in i for i in request['context']['feedback'])
                activity[ds+'/mapped']+=1
    order=(*primary.LADDER[:3],MAP)
    steps=paired.compare(rows,list(zip(order,order[1:])))
    difference=paired.compare(rows,[(primary.F,MAP)])
    result=dict(ladder=order,steps=steps,readout=difference,activity=activity,
                advance=paired.passes(steps) and difference['AVDN'][0]['after']>difference['AVDN'][0]['before']
                        and activity['SatNav/unchanged']==len(rows['SatNav']))
    save_json((DEV if stage=='development' else STANDARD)/'result.json',result)
    print(stage,{ds:[v[0]['before'],*[x['after'] for x in v]] for ds,v in steps.items()},'advance',result['advance'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','score'))
    parser.add_argument('stage',choices=('development','standard'),nargs='?',default='development')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='run':
        run(args.stage,args.workers)
    else:
        score(args.stage)
