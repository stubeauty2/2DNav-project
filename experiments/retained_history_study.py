"""Paired tests of preserving the first scan and independently reviewing a candidate before displacement."""
import argparse
from collections import Counter
import math
import shutil

from shapely.geometry import Polygon
from experiments import route_phase_study as base
from experiments.history_conditional_replay import common_prefix
from navcore.geometry import box_points, world
from navcore.history import same_pose
from navcore.history_search import similar_region
from navcore.io import digest, save_json


ab, previous = base.ab, base.previous
DEV = ab.REPO/'out/retain_dev'
STANDARD = ab.REPO/'out/retain_std'
VALIDATION = ab.REPO/'out/retain_val'
COHORT = ab.REPO/'out/retain_cohort'
OFF, K, C, F = base.OLD
SCAN = K+'+retained_scan_correction'
REVIEW = C+'+reviewed_frontier'
SCAN_FRONTIER = SCAN+'+frontier'
FULL = SCAN+'+reviewed_frontier'
LADDER = (OFF, K, SCAN, FULL)


def cases(stage):
    if stage == 'development':
        return [(DEV/g,base.DEV/g,base.DEVELOPMENT[g]) for g in base.GROUPS]
    if stage == 'standard':
        return [(STANDARD,base.STANDARD,None)]
    return [(VALIDATION,None,COHORT)]


def selection():
    fresh = ab.read(COHORT/'selection.json')
    assert len(fresh['avdn_maps'])==96 and len(set(map(tuple,fresh['satnav_tracks'].values())))==96
    for other in [*base.DEVELOPMENT.values(),previous.FRESH,previous.FRESH.parents[1]/'disjoint_routes',
                  previous.study.ROOT.parent/'independent-development',base.COHORT]:
        old = ab.read(other/'selection.json')
        assert not set(old['avdn_maps']).intersection(fresh['avdn_maps'])
        assert not set(map(tuple,old['satnav_tracks'].values())).intersection(map(tuple,fresh['satnav_tracks'].values()))
        assert all(not set(ids).intersection(old['ids'][ds]) for ds,ids in fresh['ids'].items())
    ids = ab.read(base.STANDARD/'protocol.json')['ids']
    assert all(not set(items).intersection(ids[ds]) for ds,items in fresh['ids'].items())
    return fresh


def prepare():
    runtimes = set()
    for stage in ('development','standard'):
        for root,control,cohort in cases(stage):
            plan = ab.protocol(root,cohort)
            ab.share(root,control,(C,F),plan)
            for arm in ((*LADDER,REVIEW,SCAN_FRONTIER) if stage=='development' else LADDER):
                runtimes.add(ab.read(ab.freeze(root,arm)/'manifest.json')['runtime'])
    assert len(runtimes)==1
    previous.immutable(DEV/'design.json', dict(
        runtime=runtimes.pop(), model=ab.MODEL, review_model=ab.MODEL, evidence='active', ladder=LADDER,
        development_controls=base.OLD, factorial=[REVIEW,SCAN_FRONTIER,FULL],
        standard_ids=digest(ab.read(base.STANDARD/'protocol.json')['ids']), heldout=digest(selection()),
        method='Deliver the native first spiral scan before any optional redirection. During a subsequent '
               'ordinary exploration step, require nondecreasing residual visible mass under both public '
               'route priors and more than 15 percent joint gain. Keep the nominal scan queued. '
               'Before frontier search replaces a native final location, submit the original location for '
               'independent review. An immediate same-pose repeat can release search only after a fresh '
               'matching nonconfirming review with no intervening crop or comparison.',
        rule='Run the single stated ladder on the exposed standard benchmark once a real supplementary '
             'scan and a real protected review have been observed on development and controls pass. '
             'Development factorial alternatives do not select a new order. Release the new held-out '
             'cohort if every standard increment is positive on both datasets and each full success count '
             'meets both previous full-version counts. Do not tune on either new primary result.'))
    # The exact public instruction parses used by the previous standard controls are experimental inputs.
    for source in (base.STANDARD/'public-instruction-cache').rglob('*.json'):
        dest = STANDARD/source.relative_to(base.STANDARD)
        if dest.is_file():
            assert dest.read_bytes()==source.read_bytes()
        else:
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,dest)


def run(stage,workers):
    design = ab.read(DEV/'design.json')
    if stage=='standard':
        assert ab.read(DEV/'result.json')['observed_both_mechanisms']
    if stage=='validation':
        assert ab.read(STANDARD/'result.json')['advance'] and digest(selection())==design['heldout']
    arms = [OFF,K,SCAN,*([REVIEW,SCAN_FRONTIER] if stage=='development' else []),FULL]
    for arm in arms:
        for root,control,cohort in cases(stage):
            plan = ab.protocol(root,cohort)
            if not control and not (root/'source'/arm/'manifest.json').is_file():
                shutil.copytree(DEV/base.GROUPS[0]/'source'/arm,root/'source'/arm,dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns('__pycache__'))
            assert ab.read(root/'source'/arm/'manifest.json')['runtime']==design['runtime']
            parent = {OFF:None,K:OFF,SCAN:K,REVIEW:C,SCAN_FRONTIER:SCAN,FULL:SCAN}[arm]
            others = {
                OFF:[],K:[OFF],SCAN:[C,F,OFF],REVIEW:[F,SCAN,K,OFF],
                SCAN_FRONTIER:[F,C,REVIEW,K,OFF],FULL:[REVIEW,SCAN_FRONTIER,F,C,K,OFF],
            }[arm]
            # Only completed configurations can contribute an exact-prefix response.
            others = [a for a in others if ab.arm_directory(root,a).is_dir()]
            previous.run_arm(root,plan,arm,parent,others,workers,
                             {'development':'development','standard':'all','validation':'holdout'}[stage],
                             prior_roots=(control,) if control else ())


def verify_events(folder):
    trace = ab.read(folder/'trace.json')
    events = trace['events']
    views = {v['view_id']:v for v in trace['views']}
    count = Counter()
    releases = set()
    for i,e in enumerate(events):
        kind=e['kind']
        if kind=='history_retained_scan':
            assert e['source'] in ('explore_point','explore_offset')
            view=views[e['camera']]
            center=Polygon(view['world_corners_xy_m']).centroid.coords[0]
            assert view['source']=='main' and e['camera'] in trace['delivered_view_ids']
            assert math.dist(center,e['first_xy_m'])<.0001
            assert any(old['kind']=='move' and max(abs(a-b) for a,b in zip(old['xy_m'],e['first_xy_m']))<.0001
                       for old in events[:i])
            count['scans_assessed']+=1
            if e['proposal']:
                assert min(e['proposal']['relative_mass'])>=1 and e['proposal']['combined_gain']>1.15
                selected = e['proposal']['selected_xy_m']
                assert math.dist(center,selected) <= .7*view['height_m']+.0001
                move = next((event for event in events[i+1:] if event['kind']=='move'),None)
                assert move and move['round']==e['round'] and move['source']==e['source']
                assert math.dist(move['xy_m'],selected)<.0001
                count['scans_changed']+=1
        elif kind=='history_frontier_review_first':
            count['reserved']+=1
            submitted = False
            for after in events[i+1:]:
                if after['round']!=e['round']:
                    break
                if after['kind']=='decision' and not submitted:
                    action=after['action']
                    assert action['action']=='locate' and action['target']=='final'
                    footprint=Polygon(world(views[action['view_id']],box_points(action['bbox'])))
                    assert similar_region(footprint,Polygon(e['footprint']))>.999
                    submitted = True
                if (after['kind']=='review_result' and
                        similar_region(Polygon(e['footprint']),Polygon(after['candidate']['polygon_xy_m']))>=.9):
                    count['native_reviews']+=1
                    count['native_'+after['answer']['verdict']]+=1
                    break
            assert submitted
        elif kind=='history_frontier_review_reused':
            start,verdict=events[e['reservation']],events[e['review']]
            assert e['reservation']<e['review']<i and start['kind']=='history_frontier_review_first'
            assert verdict['kind']=='review_result' and verdict['answer']['verdict']==e['verdict']
            assert e['verdict'] in ('reject','uncertain') and start['round']==verdict['round']==e['round']-1
            native=Polygon(verdict['candidate']['polygon_xy_m'])
            assert similar_region(native,Polygon(start['footprint']))>=.9
            assert similar_region(native,Polygon(e['footprint']))>=(.55 if e['verdict']=='reject' else .7)
            releases.add(e['round'])
        elif kind=='history_frontier' and e['replaced']=='locate':
            assert e['round'] in releases
    return count


def score(stage):
    arms = [OFF,K,SCAN,FULL]
    if stage!='validation':
        arms.extend([C,F])
    if stage=='development':
        arms.extend([REVIEW,SCAN_FRONTIER])
    counts,rows = {},{ds:[] for ds in ab.ABLATION_DATASETS}
    subgroup_policies = {'supplementary_scan': (K, SCAN), 'no_supplementary_scan': (K, SCAN),
                         'protected_candidate': (SCAN, FULL), 'no_protected_candidate': (SCAN, FULL)}
    groups = {ds: {name: [] for name in subgroup_policies} for ds in rows}
    for root,control,cohort in cases(stage):
        plan=ab.protocol(root,cohort)
        split={'development':'development','standard':'all','validation':'holdout'}[stage]
        data=base.scored_rows(root,plan,arms,split)
        for ds,ids in plan['ids'].items():
            rows[ds].extend(data[ds])
            activity=Counter()
            assert len(ids) == len(data[ds])
            for ident, row in zip(ids,data[ds]):
                def folder(run,arm):
                    return ab.accepted(ab.arm_directory(run,arm)/ds/ident)
                try:
                    full = verify_events(folder(root,FULL))
                    scan = verify_events(folder(root,SCAN))
                except AssertionError as error:
                    raise AssertionError(f'Invalid execution trace in {root.name}/{ds}/{ident}') from error
                activity.update(full)
                groups[ds]['supplementary_scan' if scan['scans_changed'] else 'no_supplementary_scan'].append(row)
                groups[ds]['protected_candidate' if full['reserved'] else 'no_protected_candidate'].append(row)
                if control:
                    public=ab.read(ab.public_directory(plan)/ds/(ident+'.json'))
                    sat = public['sat']
                    statistical_route = sat.get('prior') and not (sat.get('route') or sat.get('ray'))
                    pairs=[(OFF,OFF),(K,K)]
                    if not statistical_route:
                        pairs.append((C,SCAN))
                    for old,new in pairs:
                        left,right=folder(control,old),folder(root,new)
                        assert common_prefix(left,right)=='identical_model_transcript', (ds,ident,new)
                        a,b=(ab.read(p/'trace.json') for p in (left,right))
                        assert a['trajectory']==b['trajectory'] and a['final']==b['final']
                    if statistical_route:
                        a,b=(folder(r,p)/'public-sector-plan.json' for r,p in [(control,C),(root,SCAN)])
                        assert ab.read(a)==ab.read(b)
            counts[root.name+'/'+ds]=dict(activity)
    steps=previous.compare(rows,list(zip(LADDER,LADDER[1:])))
    result=dict(ladder=LADDER,steps=steps,against_off=previous.compare(rows,[(OFF,FULL)]),
                every_step_positive=previous.passes(steps),activity=counts)
    result['intervention_subgroups'] = {
        ds: {name: ab.paired_counts(items, *subgroup_policies[name])
             for name, items in subgroups.items()} for ds, subgroups in groups.items()
    }
    target={'development':DEV,'standard':STANDARD,'validation':VALIDATION}[stage]
    if stage=='development':
        result['factorial']=previous.compare(rows,[(C,SCAN),(C,REVIEW),(SCAN,SCAN_FRONTIER),
                                                   (F,REVIEW),(F,SCAN_FRONTIER),(REVIEW,FULL),(SCAN_FRONTIER,FULL),(F,FULL)])
        result['observed_both_mechanisms']=(sum(v.get('scans_changed',0) for k,v in counts.items() if k.endswith('/SatNav'))>0
                                          and sum(v.get('native_reviews',0) for k,v in counts.items() if k.endswith('/AVDN'))>0)
    if stage=='standard':
        result['previous_full']=previous.compare(rows,[(F,FULL)])
        archived=ab.read(base.STANDARD/'result.json')['archived_comparison']
        result['previous_full_counts']={ds:[x['full']['before'],x['full']['after']] for ds,x in archived.items()}
        result['advance']=result['every_step_positive'] and all(
            steps[ds][-1]['after']>=max(old) for ds,old in result['previous_full_counts'].items())
    save_json(target/'result.json',result)
    print(stage,{d:[v[0]['before'],*[r['after'] for r in v]] for d,v in steps.items()},flush=True)


def review_diagnostic():
    """Compare the actual RGB inputs of adjacent native reviews on the development episodes."""
    output = {ds: [] for ds in ab.ABLATION_DATASETS}
    for root, _, _ in cases('development'):
        for row in ab.read(root/'scores-development.json')['episodes']:
            ds, ident = row['dataset'], row['id']
            folder = ab.accepted(ab.arm_directory(root, FULL)/ds/ident)
            trace = ab.read(folder/'trace.json')
            views = {v['view_id']: v for v in trace['views']}
            history = []
            reserved = target = request_index = None
            last_new_evidence = -1
            for i, event in enumerate(trace['events']):
                kind = event['kind']
                if kind == 'history_frontier_review_first':
                    reserved = event
                elif kind == 'candidate':
                    target = event['target']
                elif kind == 'model_response':
                    request_index = event['request_index']
                elif kind == 'target_comparison' or kind == 'tool' and event.get('input',{}).get('tool') == 'zoom':
                    last_new_evidence = i
                elif kind == 'review_result' and target == 'final':
                    candidate = event['candidate']
                    view = views[candidate['view_id']]
                    while view.get('parent_id'):
                        view = views[view['parent_id']]
                    region = Polygon(candidate['polygon_xy_m'])
                    request = ab.read(folder/'requests'/f'{request_index:03d}.json')
                    assert request['context']['mode'] == 'review'
                    record = dict(index=i, round=event['round'], view=view, region=region,
                                  assets=[v['sha256'] for v in request['assets']], verdict=event['answer']['verdict'])
                    if (reserved and event['round'] == reserved['round']
                            and similar_region(region, Polygon(reserved['footprint'])) >= .9):
                        prior = next((v for v in reversed(history) if v['round'] == event['round']-1
                                      and v['index'] > last_new_evidence and same_pose(view, v['view'])
                                      and similar_region(region, v['region']) >= .9), None)
                        output[ds].append(dict(id=ident, round=event['round'], verdict=record['verdict'],
                                               prior_verdict=prior['verdict'] if prior else None,
                                               identical_review_images=prior['assets']==record['assets'] if prior else None,
                                               episode_success=row['arms'][FULL]['success']))
                        reserved = None
                    history.append(record)
                    target = None
    expected = ab.read(DEV/'result.json')['activity']
    totals = {}
    for ds, events in output.items():
        assert len(events) == sum(v.get('native_reviews', 0) for k,v in expected.items() if k.endswith('/'+ds))
        same_region = [e for e in events if e['prior_verdict']]
        same_images = [e for e in same_region if e['identical_review_images']]
        totals[ds] = dict(protected_reviews=len(events), same_region=len(same_region), same_images=len(same_images),
                          same_images_verdict_changed=sum(e['verdict'] != e['prior_verdict'] for e in same_images),
                          confirmations_with_same_images=sum(e['verdict']=='confirm' for e in same_images),
                          successes_with_same_images=sum(e['verdict']=='confirm' and e['episode_success'] for e in same_images))
    save_json(DEV/'repeated-reviews.json', dict(totals=totals, reviews=output))
    print(totals,flush=True)


def outcome_diagnostic(stage):
    """Describe outcomes before adding frontier search, including unsuccessful early confirmations."""
    totals = {ds: Counter() for ds in ab.ABLATION_DATASETS}
    for root, _, _ in cases(stage):
        scores = root/('scores-development.json' if stage == 'development' else 'scores.json')
        for row in ab.read(scores)['episodes']:
            ds, ident = row['dataset'], row['id']
            folder = ab.accepted(ab.arm_directory(root, SCAN)/ds/ident)
            trace = ab.read(folder/'trace.json')
            outcome = ('success' if row['arms'][SCAN]['success'] else
                       'confirmed_miss' if trace['final'] else 'unconfirmed')
            counts = totals[ds]
            counts[outcome] += 1
            rejects, target, last_round = set(), None, 0
            for event in trace['events']:
                last_round = max(last_round, event['round'])
                if event['kind'] == 'candidate':
                    target = event['target']
                elif event['kind'] == 'review_result' and target == 'final':
                    if event['answer']['verdict'] in ('reject','uncertain'):
                        rejects.add(event['round'])
                    target = None
            if not rejects:
                counts[outcome+'_without_prior_nonconfirming_final_review'] += 1
            if last_round == 0:
                counts[outcome+'_in_first_round'] += 1
            if outcome == 'unconfirmed':
                max_rounds = 12 if ds == 'AVDN' else 18
                used = ab.read(folder/'verified.json')['requests']
                if last_round+1 < max_rounds and used+2 <= 4*max_rounds:
                    counts['unconfirmed_with_round_and_two_requests_left'] += 1
    target = DEV if stage == 'development' else STANDARD
    save_json(target/'outcomes-before-frontier.json', dict(arm=SCAN, totals=totals))
    print(totals,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','score','diagnose-development','diagnose-outcomes'))
    parser.add_argument('stage',nargs='?',choices=('development','standard','validation'),default='development')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='diagnose-development':
        review_diagnostic()
    elif args.action=='diagnose-outcomes':
        if args.stage=='validation':
            parser.error('Outcome diagnostics use development or standard trajectories')
        outcome_diagnostic(args.stage)
    elif args.action=='run':
        run(args.stage,args.workers)
    else:
        score(args.stage)
