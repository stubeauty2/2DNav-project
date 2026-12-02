"""Verify the Flash ablation against native target annotations and executed flight records."""
import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon

from AVDN import adapter as avdn
from CityNav.adapter import named_catalog, select_catalog
from CityNav.navigation import named_references
from SatNav.adapter import local_xy
from experiments.adapted_history_study import ARMS, DEFAULT, verify_driver
from experiments.information_history_readout import camera_events, recompute
from navcore.geometry import world
from navcore.io import digest, load_json, read_jsonl, save_json
from navcore.transport import SEED


def native_inputs(root, plan):
    data = Path(plan['datasets'])
    ids = {ds:{i for panel in plan['panels'].values() for i in panel.get(ds,[])} for ds in plan['policies']}
    entries = {ds:{} for ds in ids}

    def retain(ds, ident, target, scene, instruction, group):
        raw = load_json(root/'raw'/ds/(ident+'.json'))
        truth = load_json(root/'scoring'/ds/(ident+'.json'))
        assert ident not in entries[ds] and digest(raw)==plan['raw_hashes'][ds][ident]
        assert digest(truth)==plan['truth_hashes'][ds][ident]
        np.testing.assert_allclose(truth,target,rtol=0,atol=1e-7)
        text = raw['instruction']['instruction_text'] if ds=='SatNav' else raw['agent']['instruction_raw']
        assert text==instruction
        entries[ds][ident] = (str(scene),truth,group)
        return raw

    ann = data/'FULL/test_unseen_full_data.json'
    for ident, agent, _, ctx in avdn.load_episodes(ann):
        if ident in ids['AVDN']:
            row = ctx['row']
            truth = [avdn.latlon_to_xy(p,ctx['start']) for p in row['gt_path_corners'][-1]]
            questions = sum(turn['role']=='QUE' for turn in agent['turns'])
            raw = retain('AVDN',ident,truth,row['map_name'],agent['instruction_raw'],f'clarifying_questions_{questions}')
            launch = raw['context']['row']
            assert set(launch)=={'gt_path_corners','map_name','gps_botm_left','gps_top_right'}
            assert launch['gt_path_corners']==[row['gt_path_corners'][0]] and launch['map_name']==row['map_name']
    city = data/'CityNav/data/refined_label'
    objects = load_json(city/'cityrefer/objects.json')
    landmarks = {scene:named_catalog(items) for scene,items in load_json(city/'cityrefer/landmarks.json').items()}
    catalog_sources = {}
    for split in ('test_unseen','val_seen','val_unseen'):
        ann = city/'processed_citynav'/('citynav_'+split+'.json')
        for i, row in enumerate(load_json(ann)):
            code = hashlib.sha256(f'{ann.name}:{i}'.encode()).hexdigest()[:16]
            ident = 'city-'+code+'-landmark_assisted'
            if ident in ids['CityNav']:
                assert len(row['object_ids'])==len(row['descriptions'])==1
                scene = f"{row['area']}_block_{row['block']}"
                target = objects[scene][str(row['object_ids'][0])]['position'][:2]
                instruction = row['descriptions'][0]
                selected,method = select_catalog(instruction,landmarks[scene])
                count = len(named_references(instruction,selected))
                city_group = ('no_named_reference','one_named_reference','two_or_more_named_references')[min(count,2)]
                raw = retain('CityNav',ident,target,scene,instruction,city_group)
                assert set(raw)=={'agent','environment','catalog'}
                assert set(raw['agent'])=={'initial_pose','turns','instruction_raw','named_landmarks',
                                           'coordinate_frame','views','dataset','setting'}
                assert raw['agent']['named_landmarks']==selected
                catalog_sources[ident] = method
                assert Path(raw['environment']['image_path']).stem==scene
                assert raw['agent']['initial_pose']['xy_m']==row['trajectory'][0][:2]
    for split in ('val_seen','val_unseen'):
        records = load_json(data/'SatNav/episodes/eval'/split/'all_episodes.json')
        for row in records if isinstance(records,list) else records['episodes']:
            ident = f"satnav-{split}-{row['scene_id']}-{row['episode_id']}"
            if ident in ids['SatNav']:
                truth = local_xy(row['goals'][0]['position'],row['start_position'])
                level = row['instruction']['difficulty_level']
                raw = retain('SatNav',ident,truth,row['scene_id'],row['instruction']['instruction_text'],f'difficulty_level_{level}')
                assert set(raw)=={'scene_id','start_position','start_rotation','instruction'}
                assert set(raw['instruction'])=={'instruction_text'}
                assert all(raw[k]==row[k] for k in ('scene_id','start_position','start_rotation'))
    assert all(set(entries[ds])==selected for ds,selected in ids.items())
    summary = {}
    for panel, datasets in plan['panels'].items():
        summary[panel] = {ds:dict(Counter(entries[ds][i][0] for i in selected)) for ds,selected in datasets.items()}
    city_maps = [set(summary[s]['CityNav']) for s in ('formal','development','holdout')]
    assert all(not a.intersection(b) for j,a in enumerate(city_maps) for b in city_maps[j+1:])
    catalog_counts = {panel:Counter(catalog_sources[i] for i in groups['CityNav'])
                      for panel,groups in plan['panels'].items()}
    input_groups = {panel:{ds:Counter(entries[ds][i][2] for i in ids) for ds,ids in groups.items()}
                    for panel,groups in plan['panels'].items()}
    audit = dict(instructions_by_map=summary,sha256=digest(summary),citynav_public_catalog_selection=catalog_counts,
                 instructions_by_input_group=input_groups,
                 citynav_formal_annotation='citynav_test_unseen.json',avdn_public_cameras_per_input=1)
    return entries,audit


def independent_score(ds, trace, truth):
    if ds=='SatNav':
        return recompute(ds,trace,truth)
    final = trace['final']
    if final is None:
        return None, False
    if ds=='AVDN':
        return recompute(ds,trace,Polygon(truth))
    view = next(v for v in trace['views'] if v['view_id']==final['view_id'])
    x1,y1,x2,y2 = final['bbox']
    center = world(view,[[(x1+x2)/2,(y1+y2)/2]])[0]
    np.testing.assert_allclose(center,final['center_xy_m'],rtol=0,atol=1e-6)
    value = math.dist(center,truth)
    return value, value<=20


def postflight_geometry(ds, trace, truth, success):
    """Locate losses between seeing a target, proposing it and completing the native task."""
    polygon = Polygon(truth) if ds=='AVDN' else None
    center = polygon.centroid if polygon is not None else Point(truth)
    cameras = [Polygon(v['world_corners_xy_m']) for v in trace['views'] if v['source']=='main']
    covered = any(footprint.covers(center) for footprint in cameras)
    counts = Counter(with_trace=1,first_main_covers_target_center=int(bool(cameras) and cameras[0].covers(center)),
                     any_main_covers_target_center=int(covered),covered_and_successful=int(covered and success))
    if ds=='SatNav':
        nearby = [math.dist(position['xy_m'],truth)<=30 for position in trace['trajectory']]
        counts.update(ever_within_30m=int(any(nearby)),ended_within_30m=int(nearby[-1]),
                      entered_then_ended_outside_30m=int(any(nearby) and not nearby[-1]),
                      ended_within_30m_without_confirming=int(nearby[-1] and trace['termination']!='confirmed_final'))
        return counts
    proposals = [event['candidate'] for event in trace['events']
                 if event['kind']=='candidate' and event.get('target')=='final']
    if ds=='AVDN':
        good = any(recompute(ds,dict(final=candidate,views=trace['views']),polygon)[1] for candidate in proposals)
    else:
        good = any(math.dist(candidate['center_xy_m'],truth)<=20 for candidate in proposals)
    counts.update(final_candidate_proposed=int(bool(proposals)),proposed_box_met_native_metric=int(good),
                  proposal_met_metric_but_final_failed=int(good and not success),
                  success_without_passing_proposal=int(success and not good))
    return counts


GEOMETRIC_MOVES = {'history_boundary_projection':'proposed_xy_m', 'history_executable_motion':'selected_xy_m',
                   'history_branch_resume':'scheduled_xy_m', 'history_city_reference_probe':None}
RETRIEVAL_FEEDBACK = {'route_landmark_memory','registered_route_map','keyframe_archive',
                      'reference_view_memory','retained_map_candidate'}


def mechanisms(nav, trace):
    counts = Counter()
    delivered = set()
    for request in sorted((nav/'requests').glob('[0-9]*.json')):
        message = load_json(request)
        if message['status']!='ok':
            continue
        ctx = message['context']
        if ctx.get('paired_observation'):
            counts['registration_requests_answered'] += 1
        assets = {a['view_id'] for a in message['assets']}
        delivered.update(assets)
        feedback = {k for f in ctx.get('feedback',[]) if isinstance(f,dict) for k in f}
        if 'cross_view_history' in ctx or 'keyframe_history' in ctx or feedback & RETRIEVAL_FEEDBACK:
            counts['retrieval_requests_answered'] += 1
        if 'forward_comparison' in feedback:
            counts['followup_viewpoint_requests_answered'] += 1
        for feedback_item in ctx.get('feedback',[]):
            if isinstance(feedback_item,dict) and 'reference_view_memory' in feedback_item:
                note = feedback_item['reference_view_memory']
                if {note['prior_view_id'],note['current_view_id']}<=assets:
                    counts['city_reference_image_pairs_delivered'] += 1
        if ctx.get('reference_recovery') or ctx.get('keyframe_history',{}).get('geometry_suggestion'):
            counts['correction_guidance_answered'] += 1
    events = trace['events']
    mains = {v['view_id']:v for v in trace['views'] if v['source']=='main'}
    for i,e in enumerate(events):
        kind = e['kind']
        if kind in ('history_motion_repair','history_leg_progress'):
            counts['action_revisions_issued'] += 1
        if kind in GEOMETRIC_MOVES:
            key = GEOMETRIC_MOVES[kind]
            target = e[key] if key else e['proposal']['waypoint_xy_m']
            later = next((x for x in events[i+1:] if x['kind']=='move' and x['round']==e['round']),None)
            counts['geometric_waypoints_proposed'] += 1
            if later and math.dist(later['xy_m'],target)<1e-4:
                counts['geometric_waypoints_reached'] += 1
            if kind=='history_city_reference_probe':
                counts['city_reference_waypoints_offered'] += 1
                # CityNav creates a new main-view ID in every visited round.
                next_id = f"r{e['round']+1:02d}-main"
                if later and next_id in delivered and next_id in mains:
                    footprint = Polygon(mains[next_id]['world_corners_xy_m'])
                    counts['city_reference_in_next_camera'] += int(footprint.covers(Point(target)))
        if kind=='history_route_map' and e.get('transferred'):
            counts['route_map_actions_transferred'] += 1
    # This check compares the chosen position to the recorded move and checks the
    # hashes of the registered RGB sheets/crops actually sent to the model.
    camera_events(nav,trace,counts)
    return counts


def paired_groups(rows,left,right,group):
    grouped = defaultdict(Counter)
    for row in rows:
        a,b = row[left],row[right]
        grouped[group(row)].update(n=1,before=int(a),after=int(b),gained=int(b and not a),lost=int(a and not b))
    return dict(grouped)


def map_differences(rows,left,right):
    by_map = paired_groups(rows,left,right,lambda row:row['map'])
    maps = [by_map[k] for k in sorted(by_map)]
    n = np.array([r['n'] for r in maps])
    net = np.array([r['gained']-r['lost'] for r in maps])
    weights = np.random.default_rng(SEED).multinomial(len(maps),np.full(len(maps),1/len(maps)),size=20000)
    bootstrap = 100*(weights@net)/(weights@n)
    omitted = {key:100*float(net.sum()-(r['gained']-r['lost']))/int(n.sum()-r['n'])
               for key,r in by_map.items() if r['n']<n.sum()}
    return dict(by_map=dict(by_map),maps_up=int((net>0).sum()),maps_down=int((net<0).sum()),
                maps_tied=int((net==0).sum()),equal_map_mean_delta_pp=float(100*np.mean(net/n)),
                map_bootstrap_ci95_pp=np.quantile(bootstrap,[.025,.975]).tolist(),
                leave_one_map_out_delta_pp=omitted)


def observed_components(counts):
    return dict(retrieval=bool(counts['retrieval_requests_answered']),
                correction=bool(counts['geometric_waypoints_proposed'] or counts['action_revisions_issued']
                                or counts['correction_guidance_answered']),
                viewpoint=bool(counts['executed_at_selected_position']),
                registration=bool(counts['registration_requests_answered']))


def activation_counts(rows,left,right,primary):
    def group(row):
        markers = row['signals'][right]
        hit = any(markers.values()) if primary else markers[right]
        return 'signal_observed' if hit else 'no_recorded_signal'
    return {'signal_observed':Counter(),'no_recorded_signal':Counter(),**paired_groups(rows,left,right,group)}


def adjusted_tests(datasets, primary_pair):
    """Apply Holm's step-down adjustment separately to the full/off and adjacent comparisons."""
    families = {'full_vs_off':[], 'adjacent':[]}
    for ds, data in datasets.items():
        for row in data['comparisons']:
            pair = [row['before'],row['after']]
            family = 'full_vs_off' if pair==primary_pair else 'adjacent'
            families[family].append(dict(dataset=ds,before=pair[0],after=pair[1],delta_pp=row['delta_pp'],
                                         exact_mcnemar_p=row['exact_mcnemar_p']))
    for tests in families.values():
        ordered = sorted(tests,key=lambda t:t['exact_mcnemar_p'])
        adjusted = 0.
        for index,test in enumerate(ordered):
            adjusted = max(adjusted,min(1.,(len(tests)-index)*test['exact_mcnemar_p']))
            test['holm_p'] = adjusted
    return families


def read_panel(root,panel,plan,entries):
    report = load_json(root/panel/'report.json')
    verified = {}
    for ds, data in report['datasets'].items():
        arms = plan['panel_arms'][panel]
        total = {arm:Counter() for arm in arms}
        exposed = {arm:Counter() for arm in arms}
        geometry = {arm:Counter() for arm in arms}
        paired = []
        for row in data['rows']:
            ident = row['id']
            scene,truth,group = entries[ds][ident]
            item = dict(map=scene,input_group=group,signals={})
            for arm in arms:
                outcome = row[arm]
                base = root/panel/arm/ds/ident
                nav = base/load_json(base/'accepted.json')['directory']/'navigation'
                if outcome['terminal']=='initialization_failure':
                    assert not (nav/'trace.json').exists()
                    value,success,counts = None,False,Counter()
                else:
                    trace = load_json(nav/'trace.json')
                    assert trace['episode_id']==ident and trace['termination']==outcome['terminal']
                    value,success = independent_score(ds,trace,truth)
                    geometry[arm].update(postflight_geometry(ds,trace,truth,success))
                    counts = mechanisms(nav,trace)
                assert bool(success)==outcome['success'],(ds,ident,arm)
                assert (value is None and outcome['value'] is None or
                        value is not None and math.isclose(value,outcome['value'],rel_tol=0,abs_tol=1e-6)),(ds,ident,arm)
                item[arm] = bool(success)
                item['signals'][arm] = observed_components(counts)
                total[arm].update(counts)
                total[arm].update(episodes=1,successes=int(success),model_answers=outcome['initialization']+outcome['navigation'],
                                  denied_requests=outcome.get('denied_requests',0))
                exposed[arm].update({k:1 for k,v in counts.items() if v})
            paired.append(item)
        assert all(total[k]['successes']==data['successes'][k] for k in arms)
        assert not exposed['off']
        for arm in arms:
            if ARMS.index(arm)<ARMS.index('viewpoint'):
                assert not total[arm]['proposed_views']
            if arm!='registration':
                assert not total[arm]['registration_packets']
        comparisons = {r['before']+'__'+r['after']:map_differences(paired,r['before'],r['after']) for r in data['comparisons']}
        activation = {r['before']+'__'+r['after']:activation_counts(paired,r['before'],r['after'],
                      r['before']==arms[0] and r['after']==arms[-1]) for r in data['comparisons']}
        groups = {r['before']+'__'+r['after']:paired_groups(paired,r['before'],r['after'],lambda row:row['input_group'])
                  for r in data['comparisons']}
        verified[ds] = dict(action_counts=total,episodes_with_action=exposed,postflight_geometry=geometry,map_comparisons=comparisons,
                            paired_outcomes_by_observed_signal=activation,paired_outcomes_by_input_group=groups)
    save_json(root/panel/'mechanism-readout.json',dict(datasets=verified,
              adjusted_tests=adjusted_tests(report['datasets'],plan['primary_pair']),
              note='Map intervals resample map blocks or scenes. The prespecified instruction-paired intervals are in report.json. '
                   'Exposure counts describe realized runs and are not randomized subgroup effects. '
                   'Supplementary two-sided Holm p-values use separate full-vs-off and adjacent families within this panel.'))
    print({ds:{arm:r['successes'] for arm,r in d['action_counts'].items()} for ds,d in verified.items()})


def audit_calls(root, plan, panels):
    """Count actual POST attempts across panels and compare answers to identical inputs."""
    used_ids = set()
    output = {}
    for panel in panels:
        datasets = {}
        panel_attempts = 0
        for ds, instructions in plan['panels'][panel].items():
            totals = Counter()
            for ident in instructions:
                first_requests, first_answers, parsed_states = set(), set(), set()
                navigation_answers = defaultdict(lambda: defaultdict(set))
                for arm in plan['panel_arms'][panel]:
                    base = root/panel/arm/ds/ident
                    receipt = load_json(base/'accepted.json')
                    assert receipt['replayed']==0
                    folder = base/receipt['directory']
                    for attempt in base.glob('run-*'):
                        wire_path = attempt/'wire.jsonl'
                        wire = read_jsonl(wire_path) if wire_path.is_file() else []
                        unique = {row['id'] for row in wire}
                        if len(unique)!=len(wire) or not used_ids.isdisjoint(unique):
                            raise ValueError(f'Duplicate HTTP attempt in {attempt}')
                        used_ids.update(unique)
                        assert all(row['model']==plan['model'] for row in wire)
                        if attempt!=folder:
                            totals.update(earlier_flights=1,earlier_http_attempts=len(wire),
                                          earlier_answers=sum('response_sha256' in row for row in wire))
                            continue
                        assert wire and len(wire)==receipt['http_attempts']
                        assert wire[0]['phase']=='initialization'
                        assert next(row['request_sha256'] for row in wire if row.get('request_sha256'))==receipt['first_request']
                        first_requests.add(receipt['first_request'])
                        first_answers.add(receipt['first_answer'])
                        totals.update(flights=1,http_attempts=len(wire),fresh_initialization_answers=receipt['init'],
                                      fresh_navigation_answers=receipt['nav'],first_answer_missing=int(receipt['first_answer'] is None))
                        for row in wire:
                            if 'response_sha256' in row:
                                assert row['http']==200 and row.get('request_sha256') and row.get('text_sha256')
                                if row['phase']=='navigation':
                                    navigation_answers[row['request_sha256']][arm].add(row['text_sha256'])
                            else:
                                totals['unanswered_attempts'] += 1
                                totals['transport_errors'] += int(bool(row.get('transport_error')))
                                totals['http_400'] += int(row.get('http')==400)
                    parsed_path = folder/'initialized.json'
                    if parsed_path.is_file():
                        state = load_json(parsed_path)
                        parsed_states.add(digest([state['episode']['initialization'],state['route']]))
                    else:
                        parsed_states.add(None)
                        totals['parsed_initial_state_missing'] += 1
                assert len(first_requests)==1
                totals['instructions'] += 1
                totals['different_returned_first_text'] += int(len(first_answers-{None})>1)
                totals['different_available_parsed_state'] += int(len(parsed_states-{None})>1)
                for seen in navigation_answers.values():
                    if len(seen)>1:
                        totals['navigation_payloads_answered_across_arms'] += 1
                        totals['different_text_on_same_navigation_payload'] += int(len(set.union(*seen.values()))>1)
            assert totals['flights']==len(instructions)*len(plan['panel_arms'][panel])
            assert totals['http_attempts']==totals['unanswered_attempts']+totals['fresh_initialization_answers']+totals['fresh_navigation_answers']
            panel_attempts += totals['http_attempts']
            datasets[ds] = totals
        assert panel_attempts==load_json(root/panel/'report.json')['unique_http_attempts']
        output[panel] = datasets
    name = 'online-calls.json' if 'formal' in panels else 'validation-calls.json'
    save_json(root/name,dict(panels=output,unique_attempt_ids_including_earlier_flights=len(used_ids),
              model=plan['model'],replayed_answers=0))
    print(name, len(used_ids), 'unique attempt IDs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scope',choices=('inputs','development','holdout','formal','validation-calls','all-calls'))
    parser.add_argument('--root',type=Path,default=DEFAULT)
    args = parser.parse_args()
    root = args.root.resolve()
    plan = verify_driver(root)
    if args.scope in ('validation-calls','all-calls'):
        panels = ('development','holdout') if args.scope=='validation-calls' else ('development','holdout','formal')
        audit_calls(root,plan,panels)
        return
    entries,audit = native_inputs(root,plan)
    if args.scope=='inputs':
        save_json(root/'native-input-audit.json',audit)
        print({ds:len(v) for ds,v in entries.items()})
    else:
        read_panel(root,args.scope,plan,entries)


if __name__=='__main__':
    main()
