"""End-to-end ablation of branch resumption and instruction-constrained camera selection."""
import argparse
from collections import Counter
import math
import shutil

from experiments import retained_history_study as prior
from experiments.history_conditional_replay import common_prefix
from navcore.io import digest, save_json


ab, base, paired = prior.ab, prior.base, prior.previous
DEV, STANDARD, VALIDATION = (ab.REPO/'out'/f'course_{suffix}' for suffix in ('dev','std','val'))
OFF, K = prior.OFF, prior.K
C = K+'+branch_correction'
F = C+'+course_frontier'
LADDER = (OFF,K,C,F)


def cases(stage):
    if stage == 'development':
        return [(DEV/g,prior.DEV/g,base.DEVELOPMENT[g]) for g in base.GROUPS]
    if stage == 'standard':
        return [(STANDARD,prior.STANDARD,None)]
    return [(VALIDATION,None,prior.COHORT)]


def prepare():
    hashes = set()
    for stage in ('development','standard'):
        for root,control,cohort in cases(stage):
            plan = ab.protocol(root,cohort)
            ab.share(root,control,(prior.C,prior.SCAN,prior.F,prior.FULL),plan)
            for arm in LADDER:
                hashes.add(ab.read(ab.freeze(root,arm)/'manifest.json')['runtime'])
    assert len(hashes) == 1
    paired.immutable(DEV/'design.json', dict(runtime=hashes.pop(), ladder=LADDER,
        decision_model=ab.MODEL, review_model=ab.MODEL, target_evidence='active',
        datasets=list(ab.ABLATION_DATASETS), holdout=digest(prior.selection()),
        standard_ids=digest(ab.read(prior.STANDARD/'protocol.json')['ids']),
        correction='Retain ordinary free-motion correction. Preserve every native constrained-route action. '
                   'Only after give_up and all native unresolved recovery have failed, use an unused motion '
                   'round to reach a viable unvisited position, reserving another round and two model calls. '
                   'Continue normal decisions from the actual camera. No episode budget increase.',
        frontier='For constrained routes use the previously tested reviewed frontier. For free-motion routes '
                 'a provisional target wholly behind the unique direction stated relative to launch can '
                 'trigger one bounded forward camera. Compare its actual RGB with the saved proposal in '
                 'the original camera before native independent review. Both algorithms use public input.',
        test='Execute the one fixed ladder on the standard set after verifying both physical mechanisms on '
             'development, irrespective of development point estimates. No choosing a ladder on the standard '
             'set. Release the preselected independent cohort only when every standard increment is positive '
             'on both datasets and the full scores reach the best prior full versions (94 AVDN, 46 SatNav).'))


def run(stage, workers):
    design = ab.read(DEV/'design.json')
    if stage == 'standard':
        assert ab.read(DEV/'result.json')['observed_mechanisms']
    if stage == 'validation':
        assert ab.read(STANDARD/'result.json')['advance'] and digest(prior.selection()) == design['holdout']
    split = {'development':'development','standard':'all','validation':'holdout'}[stage]
    for index, arm in enumerate(LADDER):
        for root,control,cohort in cases(stage):
            plan = ab.protocol(root,cohort)
            snapshot = root/'source'/arm
            if not control and not (snapshot/'manifest.json').is_file():
                shutil.copytree(DEV/base.GROUPS[0]/'source'/arm,snapshot,ignore=shutil.ignore_patterns('__pycache__'))
            assert ab.read(snapshot/'manifest.json')['runtime'] == design['runtime']
            others = [*reversed(LADDER[:index])]
            if control:
                others.extend([prior.C,prior.SCAN,prior.FULL,prior.F])
            paired.run_arm(root,plan,arm,LADDER[index-1] if index else None,others,workers,split,
                           prior_roots=(control,) if control else ())


def verify_mechanisms(folder):
    trace = ab.read(folder/'trace.json')
    events = trace['events']
    counts = Counter()
    first_resume = None
    for i,event in enumerate(events):
        kind = event['kind']
        if kind in ('history_branch_resume','history_course_probe'):
            move = next(e for e in events[i+1:] if e['kind']=='move')
            assert move['round'] == event['round']
            assert math.dist(move['xy_m'],event['scheduled_xy_m']) < 1e-4, (folder, event, move)
            if kind == 'history_branch_resume':
                assert move['source']=='explore_history_resume' and event['previous_round']==event['round']-1
                earlier = [e for e in events[:i] if e['kind']=='decision' and e['round']==event['previous_round']]
                assert earlier[-1]['action']['action']=='give_up'
                assert math.dist(event['previous_xy_m'],move['xy_m'])>1e-5
                assert any(e['kind']=='model_response' and e['round']>event['round'] for e in events[i+1:])
                first_resume = event if first_resume is None else first_resume
            else:
                assert move['source']=='history_forward_probe' and max(event['forward_extent_m']) < 0
                assert event['sector_fraction'] >= .12 and event['provisional_view'] in trace['delivered_view_ids']
            counts[kind] += 1
        elif kind == 'history_forward_comparison':
            assert {event['earlier_view'],event['new_view']} <= set(trace['delivered_view_ids'])
            assert event['earlier_view'] != event['new_view']
            response = next(e for e in events[i+1:] if e['kind']=='model_response')
            request = ab.read(folder/'requests'/f"{response['request_index']:03d}.json")
            attached = {v['view_id'] for v in request['assets']}
            assert response['round']==event['round'] and {event['earlier_view'],event['new_view']} <= attached
            assert any('forward_comparison' in item for item in request['context']['feedback'])
            counts[kind] += 1
    assert counts['history_course_probe'] == counts['history_forward_comparison'] <= 1
    return counts, first_resume


def same_navigation(left,right):
    assert common_prefix(left,right) == 'identical_model_transcript', (left,right)
    a,b = (ab.read(p/'trace.json') for p in (left,right))
    assert a['final']==b['final'] and a['trajectory']==b['trajectory'], (left,right)


def score(stage):
    split = {'development':'development','standard':'all','validation':'holdout'}[stage]
    rows = {ds:[] for ds in ab.ABLATION_DATASETS}
    activity = {}
    groups = {ds: {'resumed': [], 'no_resumption': [], 'course_probe': [], 'guided_route': [],
                   'open_course_without_probe': []} for ds in rows}
    for root,control,cohort in cases(stage):
        plan = ab.protocol(root,cohort)
        scores = base.scored_rows(root,plan,LADDER,split)
        for ds,ids in plan['ids'].items():
            rows[ds].extend(scores[ds])
            counts = Counter()
            assert len(scores[ds])==len(ids)
            for ident, episode in zip(ids,scores[ds]):
                def folder(run,arm):
                    return ab.accepted(ab.arm_directory(run,arm)/ds/ident)
                branch,full = folder(root,C),folder(root,F)
                sat = ab.read(ab.public_directory(plan)/ds/(ident+'.json'))['sat']
                constrained = any(sat.get(k) for k in ('route','ray','prior'))
                for arm,path in [('correction',branch),('full',full)]:
                    events, first_resume = verify_mechanisms(path)
                    for key, n in events.items():
                        counts[arm+'/'+key] += n
                        counts[arm+'/'+key+'/episodes'] += bool(n)
                    if arm=='correction':
                        correction_resume = first_resume
                    else:
                        course_probe = events['history_course_probe'] > 0
                groups[ds]['resumed' if correction_resume else 'no_resumption'].append(episode)
                if constrained:
                    groups[ds]['guided_route'].append(episode)
                    counts.update({'full/'+name: n for name,n in prior.verify_events(full).items()})
                elif course_probe:
                    groups[ds]['course_probe'].append(episode)
                else:
                    groups[ds]['open_course_without_probe'].append(episode)
                    same_navigation(branch,full)
                if control:
                    for arm in (OFF,K):
                        same_navigation(folder(control,arm),folder(root,arm))
                if constrained or control:
                    reference = folder(root,K) if constrained else folder(control,prior.C)
                    if correction_resume is None:
                        same_navigation(reference,branch)
                    else:
                        ref_trace = ab.read(reference/'trace.json')
                        assert ref_trace['final'] is None and ref_trace['termination']=='give_up'
                        assert common_prefix(reference,branch)=='one_transcript_ends'
                        assert correction_resume['prior_request_count']==ref_trace['model_requests']
                        assert math.dist(correction_resume['previous_xy_m'],ref_trace['trajectory'][-1]['xy_m']) < 1e-5
            activity[root.name+'/'+ds] = dict(counts)
    steps = paired.compare(rows,list(zip(LADDER,LADDER[1:])))
    result = dict(ladder=LADDER,steps=steps,against_off=paired.compare(rows,[(OFF,F)]),
                  every_step_positive=paired.passes(steps),activity=activity)
    result['subgroups'] = {
        ds: {name: ab.paired_counts(items, *((K,C) if name in ('resumed','no_resumption') else (C,F)))
             for name,items in sets.items()} for ds,sets in groups.items()}
    if stage=='development':
        def events(ds,name):
            return sum(v.get(name,0) for k,v in activity.items() if k.endswith('/'+ds))
        result['observed_mechanisms'] = (events('SatNav','correction/history_branch_resume') > 0
                                         and events('AVDN','full/history_forward_comparison') > 0)
    if stage=='standard':
        result['advance'] = (result['every_step_positive'] and steps['AVDN'][-1]['after'] >= 94
                             and steps['SatNav'][-1]['after'] >= 46)
    target = {'development':DEV,'standard':STANDARD,'validation':VALIDATION}[stage]
    save_json(target/'result.json',result)
    print(stage, {ds:[steps[ds][0]['before'],*[r['after'] for r in steps[ds]]] for ds in steps},flush=True)


def compare_footprints():
    """After trajectories are fixed, measure which annotated areas the two actual cameras contain."""
    from shapely.geometry import Polygon
    rows = []
    for root, _, cohort in cases('development'):
        for row in ab.read(root/'scores-development.json')['episodes']:
            if row['dataset']!='AVDN':
                continue
            ident=row['id']
            trace=ab.read(ab.accepted(root/F/'AVDN'/ident)/'trace.json')
            event=next((e for e in trace['events'] if e['kind']=='history_forward_comparison'),None)
            if not event:
                continue
            views={v['view_id']:v for v in trace['views']}
            truth=Polygon(ab.read(cohort/'scoring/AVDN'/(ident+'.json'))['truth'])
            areas=[Polygon(views[event[k]]['world_corners_xy_m']) for k in ('earlier_view','new_view')]
            cover=[a.intersection(truth).area/truth.area for a in areas]
            rows.append(dict(id=ident, earlier=cover[0], later=cover[1], success=row['arms'][F]['success']))
    result=dict(episodes=len(rows), newly_fully_framed=sum(r['earlier']<.999 and r['later']>=.999 for r in rows),
                lost_full_framing=sum(r['earlier']>=.999 and r['later']<.999 for r in rows),
                successful=sum(r['success'] for r in rows), rows=rows)
    save_json(DEV/'course-coverage.json',result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','score','describe-views'))
    parser.add_argument('stage',choices=('development','standard','validation'),nargs='?',default='development')
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare()
    elif args.action == 'run':
        run(args.stage,args.workers)
    elif args.action == 'describe-views':
        compare_footprints()
    else:
        score(args.stage)
