"""Paired route-phase landmark retrieval and a locked validation on unused maps and tracks."""
import argparse
from collections import Counter
import shutil

from PIL import Image

from experiments import history_ablation as ab
from experiments import history_factorial as previous
from experiments.history_conditional_replay import common_prefix
from experiments.history_map_study import require_proofs
from navcore.geometry import normalized, pixels
from navcore.io import digest, save_json


DEV = ab.REPO / 'out/phase_dev'
VALIDATION = ab.REPO / 'out/phase_val'
COHORT = ab.REPO / 'out/phase_cohort'
STANDARD = ab.REPO / 'out/flash_standard'
HISTORICAL_STANDARD = ab.REPO / 'out/history_components_flash/paired_components'
GROUPS = previous.study.GROUPS
DEVELOPMENT = previous.study.COHORT
OLD = (previous.OFF, previous.RETRIEVE, previous.CORRECT, previous.FRONTIER)
ORDER = tuple(a.replace('transition_retrieval','route_phase_retrieval') for a in OLD)


def check_cohort():
    selected = ab.read(COHORT / 'selection.json')
    a_ids, s_ids = (selected['ids'][ds] for ds in ab.ABLATION_DATASETS)
    assert len(a_ids) == len(set(selected['avdn_maps'])) == len(s_ids) == 96
    tracks = {tuple(v) for v in selected['satnav_tracks'].values()}
    assert len(tracks) == 96 and selected['dev_per_dataset'] == 0
    quotas = selected['satnav_strata']
    assert all(sum(quotas[f'{s}/{d}'] for s in ('val_seen','val_unseen')) == 24 for d in range(4))
    assert all(sum(quotas[f'{s}/{d}'] for d in range(4)) == 48 for s in ('val_seen','val_unseen'))
    old_roots = [*DEVELOPMENT.values(), previous.FRESH, previous.FRESH.parents[1]/'disjoint_routes',
                 previous.study.ROOT.parent/'independent-development']
    for other in old_roots:
        old = ab.read(other / 'selection.json')
        assert not tracks.intersection(map(tuple, old['satnav_tracks'].values()))
        assert not set(old['avdn_maps']).intersection(selected['avdn_maps'])
        assert all(not set(ids).intersection(old['ids'][ds]) for ds,ids in selected['ids'].items())
    return selected


def prepare():
    validation = check_cohort()
    runtime = set()
    for g in GROUPS:
        out = DEV/g
        plan = ab.protocol(out, DEVELOPMENT[g])
        ab.share(out,previous.ROOT/g,OLD,plan)
        for arm in ORDER[1:]:
            runtime.add(ab.read(ab.freeze(out,arm)/'manifest.json')['runtime'])
    assert len(runtime) == 1
    previous.immutable(DEV/'design.json', dict(
        runtime=runtime.pop(), model=ab.MODEL, review_model=ab.MODEL, datasets=list(ab.ABLATION_DATASETS),
        order=ORDER, comparator=OLD, target_evidence='active',
        development={g:digest(ab.read(DEVELOPMENT[g]/'selection.json')) for g in GROUPS},
        validation=digest(validation), validation_source=str(COHORT),
        selection='Defer the auxiliary landmark probe/packet on a public numeric route until the predicted '
                  'endpoint falls inside a valid native camera pixel, and on a partial ray until the actual '
                  'controller reaches the known prefix. Preserve ordinary target evidence, the stored keyframes, '
                  'native route handling, and the remaining history components. On free or statistical search '
                  'the new arms must reproduce the corresponding old transcripts and physical results.',
        promotion='Advance the revised ladder only if all three steps strictly improve success on each '
                  'development dataset, the full method is at least as good as the earlier full method on '
                  'both, and the transit constraint actually withheld a premature probe. Otherwise replicate '
                  'the previously fixed three-component ladder on the same larger validation sample. '
                  'If the revision advances, also run the earlier complete policy as a matched comparator. '
                  'Report each increment and failures on all 96 held-out episodes per dataset, without '
                  'retuning on the validation outcomes.',
    ))


def valid_endpoint(view, xy):
    uv = normalized(view, [xy])[0]
    if not all(0 <= v <= 1000 for v in uv):
        return False
    with Image.open(view['valid_mask_path']) as mask:
        return bool(mask.getpixel(tuple(round(v) for v in pixels(view,[uv])[0])))


def phase_audit(root, plan, arm, control=None):
    groups = {}
    for ds, ids in plan['ids'].items():
        counts = Counter()
        for ident in ids:
            row = ab.read(ab.public_directory(plan)/ds/(ident+'.json'))
            sat = row['sat']
            route, ray = sat.get('route'), sat.get('ray')
            case = ab.accepted(ab.arm_directory(root,arm)/ds/ident)
            trace = ab.read(case/'trace.json')
            events = trace['events']
            if not (route or ray):
                assert not any(v['kind'] in ('history_landmark_search_phase','history_landmark_transit') for v in events)
                if control:
                    old = ab.accepted(ab.arm_directory(root,control)/ds/ident)
                    assert common_prefix(old, case) == 'identical_model_transcript'
                    other = ab.read(old/'trace.json')
                    assert other['final'] == trace['final'] and other['trajectory'] == trace['trajectory']
                    counts['unchanged_unconstrained_transcripts'] += 1
                continue
            views = {v['view_id']:v for v in trace['views']}
            opened = prefix_reached = delayed = False
            for e in events:
                kind = e['kind']
                if kind == 'partial_route_advance':
                    prefix_reached = bool(e['prefix_reached'])
                if kind in ('history_landmark_transit','history_landmark_search_phase'):
                    assert not opened
                    observable = valid_endpoint(views[e['camera']],route['endpoint_xy_m']) if route else prefix_reached
                    assert observable == (kind == 'history_landmark_search_phase')
                    opened = observable
                    delayed |= not observable
                if kind in ('history_landmark_probe','history_landmark_alignment'):
                    assert opened
            counts['explicit_routes'] += 1
            counts['episodes_with_deferred_probe'] += delayed
            counts['episodes_admitted_at_search'] += opened
        groups[ds] = counts
    return groups


def scored_rows(root, plan, arms, split):
    require_proofs(root, arms, plan)
    ab.audit(root,plan,arms,ab.ABLATION_DATASETS,split)
    ab.report(root,plan,arms,split)
    report = 'scores.json' if split == 'all' else f'scores-{split}.json'
    data = ab.read(root / report)['episodes']
    return {ds:[r['arms'] for r in data if r['dataset']==ds] for ds in ab.ABLATION_DATASETS}


def run_development(workers):
    for index, arm in enumerate(ORDER[1:], 1):
        for g in GROUPS:
            root = DEV/g
            parent = OLD[1] if index == 1 else ORDER[index-1]
            alternates = list(dict.fromkeys([OLD[index], *ORDER[:index], *OLD]))
            previous.run_arm(root, ab.protocol(root,DEVELOPMENT[g]), arm, parent, alternates, workers, 'development')


def score_development():
    rows = {ds:[] for ds in ab.ABLATION_DATASETS}
    audits = {}
    for g in GROUPS:
        root = DEV/g
        plan = ab.protocol(root,DEVELOPMENT[g])
        result = scored_rows(root, plan, list(dict.fromkeys([*ORDER,*OLD])), 'development')
        for ds in rows:
            rows[ds].extend(result[ds])
        for old, new in zip(OLD[1:],ORDER[1:]):
            audits[g+'/'+new]=phase_audit(root,plan,new,old)
    steps = previous.compare(rows,list(zip(ORDER,ORDER[1:])))
    versions = previous.compare(rows,list(zip(OLD[1:],ORDER[1:])))
    interventions = sum(audits[g+'/'+ORDER[1]]['SatNav']['episodes_with_deferred_probe'] for g in GROUPS)
    assert interventions > 0
    advance = previous.passes(steps) and all(v[-1]['after']>=v[-1]['before'] for v in versions.values())
    save_json(DEV/'result.json',dict(steps=steps,version_comparisons=versions,audits=audits,
                                     selected_order=ORDER if advance else OLD))
    print('Development', {d:[r['after'] for r in v] for d,v in steps.items()}, 'advance', advance, flush=True)


def use_development_snapshot(root, arm, runtime):
    template = DEV/GROUPS[0]/'source'/ORDER[1]
    snapshot = root/'source'/arm
    if not (snapshot/'manifest.json').is_file():
        shutil.copytree(template, snapshot, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
        save_json(snapshot/'manifest.json', dict(ab.read(template/'manifest.json'), policy=arm))
    assert ab.read(snapshot/'manifest.json')['runtime'] == runtime


def validate(workers):
    design = ab.read(DEV/'design.json')
    dev = ab.read(DEV/'result.json')
    selected = dev['selected_order']
    assert digest(check_cohort()) == design['validation']
    plan = ab.protocol(VALIDATION,COHORT)
    arms = list(dict.fromkeys([*selected, OLD[-1]]))
    previous.immutable(VALIDATION/'design.json',dict(selection=design['validation'],runtime=design['runtime'],
                       development=digest(dev), selected_order=selected, matched_full_control=OLD[-1], arms=arms))
    for i, arm in enumerate(arms):
        use_development_snapshot(VALIDATION, arm, design['runtime'])
        previous.run_arm(VALIDATION,plan,arm,arms[i-1] if i else None, arms[:i], workers,'holdout')
    rows = scored_rows(VALIDATION,plan,arms,'holdout')
    steps = previous.compare(rows,list(zip(selected,selected[1:])))
    comparator = previous.compare(rows,[(OLD[-1],selected[-1]),(selected[0],selected[-1])])
    audits = phase_audit(VALIDATION,plan,selected[-1],OLD[-1]) if selected[-1]!=OLD[-1] else {}
    success = previous.passes(steps) and all(v[0]['after']>=v[0]['before'] for v in comparator.values())
    save_json(VALIDATION/'result.json',dict(order=selected,steps=steps,controls=comparator,phase_audit=audits,
                                          every_step_positive_and_no_full_regression=success))
    print('Validation', {d:[r['after'] for r in v] for d,v in steps.items()}, 'passed',success,flush=True)


def register_standard():
    design = ab.read(DEV/'design.json')
    development = ab.read(DEV/'result.json')
    arms = development['selected_order']
    plan = ab.protocol(STANDARD)
    assert {ds:len(ids) for ds,ids in plan['ids'].items()} == {'AVDN':432, 'SatNav':100}
    assert ab.compatible(ab.read(HISTORICAL_STANDARD/'protocol.json'), plan)
    registration = dict(
        runtime=design['runtime'], development=digest(development), public_ids=digest(plan['ids']),
        arms=arms, model=ab.MODEL, review_model=ab.MODEL, evidence=plan['target_evidence'],
        metrics=plan['metrics'], per_dataset={ds:len(ids) for ds,ids in plan['ids'].items()},
        assessment='Evaluate every frozen arm on the complete project benchmark using the same source '
                   'snapshot. Report the three successive paired changes and the full method versus off. '
                   'These benchmark episodes were used by earlier studies and are not fresh validation. '
                   'Report independently of the new validation outcome. Only byte-matched model requests '
                   'with the same entire response prefix may reuse answers from prior benchmark runs.')
    previous.immutable(STANDARD/'design.json', registration)
    ab.share(STANDARD, HISTORICAL_STANDARD, ab.POLICIES[1:], plan)
    for arm in arms:
        use_development_snapshot(STANDARD, arm, design['runtime'])
    return arms, plan


def historical_standard_comparison(plan, arms):
    previous_scores = ab.read(HISTORICAL_STANDARD/'scores.json')
    current_scores = ab.read(STANDARD/'scores.json')
    old_audit = ab.read(HISTORICAL_STANDARD/'audit.json')
    assert previous_scores['models'] == current_scores['models']
    old = {(r['dataset'],r['id']):r['arms'] for r in previous_scores['episodes']}
    new = {(r['dataset'],r['id']):r['arms'] for r in current_scores['episodes']}
    results = {}
    for ds,ids in plan['ids'].items():
        public = 'public-inputs-'+ds+'.json'
        assert ab.read(HISTORICAL_STANDARD/public) == ab.read(STANDARD/public)
        results[ds] = {}
        for name, earlier, selected in [('baseline',ab.POLICIES[0],arms[0]),('full',ab.POLICIES[-1],arms[-1])]:
            assert old_audit['groups'][ds+'/'+earlier]['episodes'] == len(ids)
            pairs = [dict(archived=old[ds,i][earlier], selected=new[ds,i][selected]) for i in ids]
            results[ds][name] = dict(archived_policy=earlier, selected_policy=selected,
                                     **ab.paired_counts(pairs,'archived','selected'))
    return results


def benchmark(workers):
    arms, plan = register_standard()
    for i,arm in enumerate(arms):
        alternatives = list(dict.fromkeys([*arms[:i], *ab.POLICIES[1:]]))
        previous.run_arm(STANDARD, plan, arm, arms[i-1] if i else None, alternatives, workers, 'all',
                         prior_roots=(HISTORICAL_STANDARD,))
    rows = scored_rows(STANDARD, plan, arms, 'all')
    steps = previous.compare(rows, list(zip(arms, arms[1:])))
    full = previous.compare(rows, [(arms[0], arms[-1])])
    save_json(STANDARD/'result.json', dict(order=arms, steps=steps, against_baseline=full,
                                          archived_comparison=historical_standard_comparison(plan,arms),
                                          every_step_positive=previous.passes(steps)))
    print('Standard', {d:[r['after'] for r in v] for d,v in steps.items()}, flush=True)


def diagnose_standard():
    result = ab.read(STANDARD/'result.json')
    arms = result['order']
    groups = {ds:{} for ds in ab.ABLATION_DATASETS}
    for row in ab.read(STANDARD/'scores.json')['episodes']:
        ds = row['dataset']
        before, after = arms[2:4] if ds == 'AVDN' else arms[1:3]
        first, last = (row['arms'][arm] for arm in (before,after))
        events = ab.read(STANDARD/last['path']/'trace.json')['events']
        if ds == 'AVDN':
            move = next((e for e in events if e['kind']=='history_frontier'), None)
            group = ('no_frontier_move' if move is None else move['replaced'] +
                     ('/uncertain' if move['has_uncertain_region'] else '/no_uncertain_region'))
        else:
            changed = any(e['kind']=='history_sector_scan' and e['changed'] for e in events)
            group = 'changed_scan' if changed else 'no_changed_scan'
        bucket = groups[ds].setdefault(group, dict(episodes=0, gained=[], lost=[]))
        bucket['episodes'] += 1
        if first['success'] != last['success']:
            bucket['gained' if last['success'] else 'lost'].append(row['id'])
    save_json(STANDARD/'interventions.json', dict(
        result_sha256=digest(result), groups=groups,
        description='Post hoc, descriptive. Group the AVDN correction-to-frontier contrast by the first '
                    'frontier move and its preceding review state. Group the SatNav retrieval-to-correction '
                    'contrast by whether a coverage scan selected a different view.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','score','validate','register-standard','benchmark','diagnose'))
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='run':
        run_development(args.workers)
    elif args.action=='score':
        score_development()
    elif args.action=='validate':
        validate(args.workers)
    elif args.action=='register-standard':
        register_standard()
    elif args.action=='diagnose':
        diagnose_standard()
    else:
        benchmark(args.workers)
