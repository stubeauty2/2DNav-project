"""Paired study of camera witnesses and executable search corrections on AVDN and SatNav."""
import argparse
from collections import Counter
import math
from pathlib import Path
from types import SimpleNamespace

from experiments import history_ablation as ab
from experiments.history_conditional_replay import common_prefix
from experiments.history_map_study import complete, require_proofs
from navcore.io import digest, save_json

ROOT = ab.REPO / 'out/history_components_flash'
OUT = ROOT / 'observed_motion'
FRAME = ROOT / 'route_frame_memory'
ARMS = ('off', 'witness_retrieval', 'witness_retrieval+motion_correction',
        'witness_retrieval+motion_correction+recall', 'witness_retrieval+motion_correction+recall+frontier')
TEMPORAL_ARMS = ('off', 'witness_retrieval', 'witness_retrieval+route_correction',
                 'witness_retrieval+route_correction+temporal_recall',
                 'witness_retrieval+route_correction+temporal_recall+frontier')
WITHIN_ARMS = (*ARMS[:3], *(a.replace('route_correction','motion_correction') for a in TEMPORAL_ARMS[3:]))
BEARING_ARMS = tuple(a.replace('witness_retrieval','bearing_retrieval') for a in WITHIN_ARMS)
FAMILIES = {'original': (OUT, ARMS), 'temporal': (OUT/'temporal', TEMPORAL_ARMS),
            'within': (OUT/'within-episode', WITHIN_ARMS), 'bearing': (OUT/'bearing', BEARING_ARMS)}
COHORTS = {'pilot32': ROOT / 'landmark_progress/training-development', 'pilot64': FRAME / 'confirmation',
           'independent': OUT / 'independent-development'}


def setup():
    version = ab.read(ab.freeze(OUT / 'pilot32', ARMS[1]) / 'manifest.json')['runtime']
    for group in COHORTS:
        for arm in ARMS[1:]:
            if ab.read(ab.freeze(OUT / group, arm) / 'manifest.json')['runtime'] != version:
                raise ValueError('All new arms must use the same frozen runtime')
    design = dict(runtime=version, models={'decision': ab.MODEL, 'review': ab.MODEL}, target_evidence='active',
                  arms=ARMS, selection={k: digest(ab.read(v / 'selection.json')) for k, v in COHORTS.items()},
                  pilot='The 32 and 64 training routes per dataset have previously been evaluated. Report them separately.',
                  independent='Separately sampled unseen training maps/tracks. Open only after positive pilot admission.',
                  admission='Sum paired successes across both disjoint pilots within each dataset. Every adjacent increment must be positive on both datasets before sending this version to independent replication.',
                  metrics=['AVDN IoU strictly above 0.4', 'SatNav confirmed final and actual stop at most 30 m'],
                  witnesses='Request map readout with two distinct delivered native footprints. Adopt a changed box only if native target detections improve the number of corroborating views or ground IoU. Prior rejected locations carry no support.',
                  correction='Evaluate executable viewpoints with a common quadrature of remaining search mass. Change at most two steps, only with at least 15 percent more predicted visible mass. Exact route and ray remain native.',
                  primary='Preserve original denominators. Report ties, losses, newly gained routes and mirrored-prefix provenance.')
    path = OUT / 'design.json'
    if path.exists() and digest(ab.read(path)) != digest(design):
        raise ValueError('Study was already registered differently')
    save_json(path, design)
    print('Frozen', version, flush=True)


def run(group, workers, last):
    out, cohort = OUT / group, COHORTS[group]
    plan = ab.protocol(out, cohort)
    if ab.read(OUT / 'design.json')['selection'][group] != digest(ab.read(cohort / 'selection.json')):
        raise ValueError('Fixed cohort differs')
    controls = []
    if group == 'independent':
        if not ab.read(OUT / 'pilot-decision.json')['advance']:
            raise ValueError('The frozen version did not meet its pilot admission criterion')
        baseline = None
    else:
        tag = 'diagnostic' if group == 'pilot32' else 'confirmation'
        old = FRAME / ('verified_source_readout' if group == 'pilot32' else 'verified_readout_confirmation')
        baseline = FRAME / ('verified_reference_' + tag)
        registry = ab.read(FRAME / 'design.json')
        ab.share(out, baseline, registry['controls'], plan)
        ab.share(out, old, registry['fixed_order'][1:], plan)
        controls = [*registry['controls'], *registry['fixed_order'][1:]]
    for j, arm in enumerate(ARMS[:last + 1]):
        if complete(out, arm, plan):
            continue
        opts = SimpleNamespace(datasets=list(plan['ids']), split='development', policies=[arm], workers=workers,
                               reference=ARMS[j - 1] if j else None, chain_from=None, paired_revision=[],
                               ready_only=False, retry_failed_only=False, alternate_references=[*ARMS[:j], *controls],
                               limit=0)
        for attempt in range(3):
            try:
                ab.run(opts, out, plan)
                break
            except RuntimeError as error:
                if 'incomplete episodes' not in str(error) or attempt == 2:
                    raise


def assess(group, last, family='original'):
    root, order = FAMILIES[family]
    out, arms = root / group, order[:last + 1]
    plan = ab.protocol(out)
    require_proofs(out, arms, plan)
    ab.audit(out, plan, arms, plan['ids'], 'development')
    ab.report(out, plan, arms, 'development', plan['ids'])
    scores = ab.read(out / 'scores-development.json')
    result = {}
    for ds, ids in plan['ids'].items():
        rows = [r['arms'] for r in scores['episodes'] if r['dataset'] == ds]
        steps, motion = [], {}
        for before, after in zip(arms, arms[1:]):
            stats = Counter()
            for ident in ids:
                earlier = ab.accepted(ab.arm_directory(out, before) / ds / ident)
                current = ab.accepted(ab.arm_directory(out, after) / ds / ident)
                stats[common_prefix(earlier, current)] += 1
                trace = ab.read(current / 'trace.json')
                old_trace = ab.read(earlier / 'trace.json')
                poses = lambda t: [(v['xy_m'], v['heading_deg']) for v in t['trajectory']]
                stats['physically_changed'] += poses(trace) != poses(old_trace)
                events = trace['events']
                changes = [j for j, event in enumerate(events) if event['kind'] == 'history_executable_motion']
                stats['episodes_with_correction'] += bool(changes)
                for j in changes:
                    step = events[j]
                    move = next(e for e in events[j + 1:] if e['kind'] == 'move')
                    if move['round'] != step['round'] or math.dist(step['selected_xy_m'], move['xy_m']) > 1e-5:
                        raise ValueError('Selected camera was not executed on ' + ident)
                    stats['executed_' + step['controller']] += 1
                for event in events:
                    if event['kind'] == 'history_launch_bearing':
                        stats['bearing_proposals'] += 1
                    if event['kind'] == 'history_route_map':
                        stats['queried_maps'] += 1
                        stats['accepted_native_witness'] += bool(event.get('native_witness_accepted'))
                        if event.get('transferred', {}) and event['transferred']['action'] == 'locate':
                            assert event['native_witness_accepted']
            steps.append(ab.paired_counts(rows, before, after))
            motion[after] = dict(stats)
        result[ds] = dict(n=len(rows), counts=[sum(r[a]['success'] for r in rows) for a in arms],
                          steps=steps, behavior=motion)
    save_json(out / ('result-' + str(last) + '.json'), result)
    print(group, {ds: row['counts'] for ds, row in result.items()}, flush=True)


def decide(family='original'):
    root, arms = FAMILIES[family]
    pilots = ('pilot32', 'pilot64')
    sets = [ab.read(root / name / 'result-4.json') for name in pilots]
    full = {ds: [a+b for a, b in zip(sets[0][ds]['counts'], sets[1][ds]['counts'])] for ds in ab.ABLATION_DATASETS}
    passed = all(a < b for counts in full.values() for a, b in zip(counts, counts[1:]))
    rows = [r for name in pilots for r in ab.read(root/name/'scores-development.json')['episodes']]
    comparisons = {}
    for ds in full:
        subset = [r['arms'] for r in rows if r['dataset'] == ds]
        comparisons[ds] = dict(successive=[ab.paired_counts(subset, a, b) for a, b in zip(arms, arms[1:])],
                               full_vs_off=ab.paired_counts(subset, arms[0], arms[-1]))
    save_json(root / 'pilot-decision.json', dict(advance=passed, combined_counts=full, paired=comparisons,
              n_per_dataset=sum(s['AVDN']['n'] for s in sets), independent_evaluated=False))
    print('Admission', passed, full, flush=True)


def motion_diagnostic(group):
    """Score the geometric opportunity at the first corrected step, before later decisions diverge."""
    from shapely.geometry import Point, Polygon
    from navcore.geometry import bearing, rect_corners
    out, cohort = OUT / group, COHORTS[group]
    plan = ab.protocol(out)
    arm = ARMS[2]
    require_proofs(out, [arm], plan)
    rows, counts = [], {ds: Counter() for ds in plan['ids']}
    for ds, ids in plan['ids'].items():
        for ident in ids:
            path = ab.accepted(ab.arm_directory(out, arm) / ds / ident)
            trace = ab.read(path / 'trace.json')
            events = trace['events']
            step_index = next((i for i, e in enumerate(events) if e['kind'] == 'history_executable_motion'), None)
            if step_index is None:
                continue
            step = events[step_index]
            move = next(e for e in events[step_index + 1:] if e['kind'] == 'move')
            episode = ab.read(cohort / 'inputs' / ds / (ident + '.json'))['episode']
            spec = episode['environment']
            truth = ab.read(cohort / 'scoring' / ds / (ident + '.json'))['truth']
            ref = Polygon(truth) if ds == 'AVDN' else Point(truth)
            prior = next((e['xy_m'] for e in reversed(events[:step_index]) if e['kind'] == 'move'),
                         episode['agent_input']['initial_pose']['xy_m'])
            nominal_heading = (move['heading_deg'] if step['controller'] == 'uncertain_search' else
                               bearing(prior, step['nominal_xy_m'], move['heading_deg']))
            if math.dist(step['selected_xy_m'], move['xy_m']) > 1e-5:
                raise ValueError('Movement differs from registration')
            coverage = []
            for xy, heading in ((step['nominal_xy_m'], nominal_heading), (move['xy_m'], move['heading_deg'])):
                fov = Polygon(rect_corners(xy, heading, spec['main_width_m'], spec['main_height_m']))
                coverage.append(fov.intersection(ref).area / ref.area if ds == 'AVDN' else float(fov.covers(ref)))
            a, b = coverage
            counts[ds].update(physical_cases=1, greater=int(b > a + 1e-6), smaller=int(b < a - 1e-6),
                              equal=int(abs(a-b) <= 1e-6))
            rows.append(dict(dataset=ds, id=ident, controller=step['controller'], coverage_before=a, coverage_after=b))
    save_json(out / 'correction-opportunity.json', dict(measure='AVDN fraction of final FoV covered by each next '
              'camera; SatNav annotated stop included in each next camera. These measure geometry only.', counts=counts, rows=rows))
    print(group, counts, flush=True)


def certify_off(group, workers):
    """Execute this exact runtime with history disabled and prohibit any new model inference."""
    from concurrent.futures import ProcessPoolExecutor
    from experiments.history_conditional_replay import certify, replay, replay_worker
    run = OUT / group
    out = OUT / ('baseline-' + group)
    plan = ab.protocol(out, COHORTS[group])
    src = ab.freeze(out, 'off')
    manifest = ab.read(src/'manifest.json')
    if manifest['runtime'] != ab.read(OUT/'design.json')['runtime']:
        raise ValueError('Frozen runtime differs')
    worker = out / 'workers' / manifest['runner_sha256'] / 'history_ablation.py'
    if not worker.exists():
        worker.parent.mkdir(parents=True, exist_ok=True)
        worker.write_bytes((src/'experiments/history_ablation.py').read_bytes())
    inputs = ab.public_directory(plan)
    jobs = []
    for ds, ids in plan['ids'].items():
        hashes = {i: digest(ab.read(inputs/ds/(i+'.json'))) for i in ids}
        save_json(out/('public-inputs-'+ds+'.json'), hashes)
        for i in ids:
            dest = out/'off'/ds/i
            ref = ab.accepted(ab.arm_directory(run, 'off')/ds/i)
            if not ref:
                raise ValueError('Missing baseline ' + i)
            done = ab.accepted(dest)
            if done:
                certify(done, ref)
                continue
            if dest.exists():
                dest = dest / ('attempt-' + str(1 + len(list(dest.glob('attempt-*')))))
            jobs.append((ds, i, 'off', dest, ref, [], hashes[i]))
    if jobs:
        with ProcessPoolExecutor(workers, initializer=replay_worker,
                                 initargs=(src, worker, inputs)) as pool:
            for _ in pool.map(replay, jobs):
                pass
    require_proofs(out, ['off'], plan)
    ab.audit(out, plan, ['off'], plan['ids'], 'development')


def physical_control(group):
    study = ab.read(OUT/'physical-control-design.json')
    out, run = OUT/('physical-control-'+group), OUT/group
    plan = ab.protocol(out, COHORTS[group])
    old, new = study['comparator'], study['treatment']
    arms = [old, new]
    ab.share(out, run, arms, plan)
    for ds in plan['ids']:
        save_json(out/('public-inputs-'+ds+'.json'), ab.read(run/('public-inputs-'+ds+'.json')))
    require_proofs(out, arms, plan)
    ab.audit(out, plan, arms, plan['ids'], 'development')
    ab.report(out, plan, arms, 'development', plan['ids'])
    scores = ab.read(out/'scores-development.json')
    checks = {}
    for ds, ids in plan['ids'].items():
        stats = Counter()
        for ident in ids:
            ref, treatment = (ab.accepted(ab.arm_directory(out, arm)/ds/ident) for arm in arms)
            before, after = (ab.read(p/'trace.json') for p in (ref, treatment))
            changed = before['trajectory'] != after['trajectory']
            activated = any(e['kind'] == 'history_executable_motion' for e in after['events'])
            prefix = common_prefix(ref, treatment)
            if not activated and (prefix != 'identical_model_transcript' or changed or before['final'] != after['final']):
                raise ValueError('Dormant controller changed the trajectory: ' + ident)
            stats.update(activated=int(activated), different_trajectory=int(changed),
                         identical_prefix_to_end=int(prefix == 'identical_model_transcript'))
        pairs = [r['arms'] for r in scores['episodes'] if r['dataset'] == ds]
        checks[ds] = dict(behavior=stats, success=ab.paired_counts(pairs, old, new))
    save_json(out/'mechanism-check.json', checks)
    print(group, checks, flush=True)


def failure_locations():
    from shapely.geometry import Point, Polygon
    counts = {ds: Counter() for ds in ab.ABLATION_DATASETS}
    for group in ('pilot32', 'pilot64'):
        cohort, out = COHORTS[group], OUT/group
        scores = ab.read(out/'scores-development.json')
        for row in scores['episodes']:
            ds, ident = row['dataset'], row['id']
            arm = ARMS[-1]
            if row['arms'][arm]['success']:
                continue
            trace = ab.read(ab.accepted(ab.arm_directory(out, arm)/ds/ident)/'trace.json')
            views = {v['view_id']:v for v in trace['views']}
            gt = ab.read(cohort/'scoring'/ds/(ident+'.json'))['truth']
            target = Polygon(gt).centroid if ds == 'AVDN' else Point(gt)
            mains = [v for v in views.values() if v['source']=='main' and v['view_id'] in trace['delivered_view_ids']]
            stats = counts[ds]
            stats['failed'] += 1
            covered = any(Polygon(v['world_corners_xy_m']).covers(target) for v in mains)
            stats['truth_in_delivered_main'] += covered
            if trace['termination'] != 'confirmed_final':
                continue
            stats['confirmed_wrong'] += 1
            stats['confirmed_wrong_but_truth_in_delivered_main'] += covered
            final = trace['final']
            ref = views[final['view_id']]
            while ref.get('parent_id'):
                ref = views[ref['parent_id']]
            stats['confirmed_wrong_but_truth_in_final_parent_camera'] += Polygon(ref['world_corners_xy_m']).covers(target)
            if ds == 'AVDN':
                stats['predicted_square_contains_reference_fov_center'] += Polygon(final['evaluation_polygon_xy_m']).covers(target)
    save_json(OUT/'failure-locations.json', dict(measure='AVDN reference final FoV center or SatNav annotated stop '
              'within an observed main-camera footprint. A stop point is not necessarily the visible object center.',
              groups=counts))
    print(counts)


def route_scan(group, prepare):
    """Attribute the empirical next-view rule with the same keyframe and legacy geometric controller."""
    from SatNav.sector_search import conditional_routes
    from SatNav.route_text_prior import TRAINING_BANK_SHA256
    root = OUT/'route-scan'
    out, source, cohort = root/group, OUT/group, COHORTS[group]
    old, new = 'witness_retrieval+correction', 'witness_retrieval+route_correction'
    plan = ab.protocol(out, cohort)
    arms = [ARMS[1], old, new]
    if prepare:
        ab.share(out, source, [*ARMS, old], plan)
        runtime = ab.read(ab.freeze(out, new)/'manifest.json')['runtime']
        public_count = Counter()
        for ident in plan['ids']['SatNav']:
            data = ab.read(cohort/'inputs/SatNav'/(ident+'.json'))
            ep, sat = data['episode'], data['sat']
            if sat.get('prior') and not sat.get('ray') and not sat.get('route'):
                public_count['uncertain'] += 1
                public_count['reconstructed'] += conditional_routes(ep['agent_input'], sat['prior'],
                                                                    ep['environment']['main_height_m']) is not None
        design = dict(runtime=runtime, bank=TRAINING_BANK_SHA256, policies=arms, public=public_count,
                      cohort_sha256=digest(ab.read(cohort/'selection.json')), primary='One executable scan after '
                      'reaching the statistical search area, scored by conditional text-script support and distinct '
                      'observed camera coverage. Other guidance keeps its original geometric correction.',
                      admission='AVDN matches the original correction trajectory for every case. The extra '
                      'controller must yield positive pooled SatNav success relative to original correction and '
                      'no decline on either pilot. Prior geometry diagnostics were used to select this design.')
        if (out/'design.json').exists() and ab.read(out/'design.json') != design:
            raise ValueError('Route-scan protocol differs')
        save_json(out/'design.json', design)
        print(group, runtime, public_count, flush=True)
        return
    require_proofs(out, arms, plan)
    ab.audit(out, plan, arms, plan['ids'], 'development')
    ab.report(out, plan, arms, 'development', plan['ids'])
    rows = ab.read(out/'scores-development.json')['episodes']
    stats = {}
    for ds, ids in plan['ids'].items():
        behavior = Counter()
        for ident in ids:
            ref, test = (ab.accepted(ab.arm_directory(out, m)/ds/ident) for m in (old, new))
            original, actual = (ab.read(p/'trace.json') for p in (ref, test))
            prefix = common_prefix(ref, test)
            events = actual['events']
            indices = [k for k, e in enumerate(events) if e['kind'] == 'history_executable_motion']
            assert len(indices) <= 1 and (ds == 'SatNav' or not indices)
            if not indices:
                assert prefix == 'identical_model_transcript' and original['trajectory'] == actual['trajectory']
                assert original['final'] == actual['final']
            for k in indices:
                move = next(e for e in events[k + 1:] if e['kind'] == 'move')
                assert move['round'] == events[k]['round'] and math.dist(move['xy_m'], events[k]['selected_xy_m']) < 1e-5
            behavior.update(evaluated=int(any(e['kind'] == 'history_route_distribution' for e in events)),
                            executed=len(indices), identical_transcripts=int(prefix == 'identical_model_transcript'))
        subset = [r['arms'] for r in rows if r['dataset'] == ds]
        stats[ds] = dict(success=ab.paired_counts(subset, old, new), from_retrieval=ab.paired_counts(subset, *arms[::2]),
                         behavior=behavior)
    save_json(out/'result.json', stats)
    print(group, stats, flush=True)


def prepare_temporal(group, family='temporal'):
    root, arms = FAMILIES[family]
    out, source = root/group, OUT/group
    plan = ab.protocol(out, COHORTS[group])
    ab.share(out, source, [*ARMS, 'witness_retrieval+correction'], plan)
    ab.share(out, OUT/'route-scan'/group, [TEMPORAL_ARMS[2]], plan)
    if family == 'within':
        frozen = OUT/'temporal'/group
        if not all(complete(frozen, arm, plan) for arm in TEMPORAL_ARMS[3:]):
            raise ValueError('Wait for the fixed comparator to complete')
        ab.share(out, frozen, TEMPORAL_ARMS[3:], plan)
    versions = {ab.read(ab.freeze(out, arm)/'manifest.json')['runtime'] for arm in arms[3:]}
    assert len(versions) == 1
    design = dict(runtime=versions.pop(), arms=list(arms), cohort_sha256=digest(ab.read(COHORTS[group]/'selection.json')),
                  exploration='Selected after inspecting errors in the first frozen study on these same development sets.',
                  contrast='Recall uses movement since the specific objection, limits repeat reads of the same '
                  'ground region and camera, and retrieves up to two observed alternatives. A revision must produce '
                  'a distinct candidate or a new zoom. The final stage adds the same archived-view/frontier policy.',
                  endpoint='Report every adjacent step on both pilot cohorts. Reserve untouched routes until '
                  'every pooled development step has a positive net effect within both datasets.')
    if family == 'within':
        design['correction'] = 'Preserve the first within-episode camera-planning variant. Do not add an empirical training-text distribution to the common controller.'
    if (out/'design.json').exists() and ab.read(out/'design.json') != design:
        raise ValueError('Temporal study already registered differently')
    save_json(out/'design.json', design)
    print(group, design['runtime'], flush=True)


def prepare_bearing(group):
    out, source = OUT/'bearing'/group, OUT/group
    plan = ab.protocol(out, COHORTS[group])
    ab.share(out, source, ARMS, plan)
    ab.share(out, OUT/'within-episode'/group, WITHIN_ARMS[3:], plan)
    versions = {ab.read(ab.freeze(out, arm)/'manifest.json')['runtime'] for arm in BEARING_ARMS[1:]}
    assert len(versions) == 1
    design = dict(runtime=versions.pop(), arms=list(BEARING_ARMS), cohort_sha256=digest(ab.read(COHORTS[group]/'selection.json')),
                  trigger='At the launch pose an unambiguous first operator clock reference disagrees by 90 degrees '
                          'or more with the first final draft. An observed target candidate within 45 degrees of '
                          'that reference may receive native independent review. Keep the draft available on rejection.',
                  diagnostic=ab.read(OUT/'initial-bearing/score.json')['advance'],
                  gate='Start the downstream paired arms only when bearing retrieval gains success in pooled AVDN, '
                       'loses no net AVDN cases in either pilot, and does not regress on SatNav in either pilot.')
    if not design['diagnostic'] or (out/'design.json').exists() and ab.read(out/'design.json') != design:
        raise ValueError('Initial bearing design differs')
    save_json(out/'design.json', design)
    print(group, design['runtime'], flush=True)


def bearing_gate():
    root = OUT/'bearing'
    results = {}
    for group in ('pilot32', 'pilot64'):
        out = root/group
        plan = ab.protocol(out)
        new = ab.read(out/'scores-development.json')['episodes']
        old = ab.read(OUT/group/'scores-development.json')['episodes']
        before = {(r['dataset'],r['id']):r['arms'][ARMS[1]] for r in old}
        for ds, ids in plan['ids'].items():
            pairs = [dict(before=before[ds,r['id']], after=r['arms'][BEARING_ARMS[1]]) for r in new if r['dataset']==ds]
            checks = Counter()
            for ident in ids:
                base = ab.accepted(ab.arm_directory(out, ARMS[1])/ds/ident)
                case = ab.accepted(ab.arm_directory(out, BEARING_ARMS[1])/ds/ident)
                prefix = common_prefix(base, case)
                trace = ab.read(case/'trace.json')
                changes = [e for e in trace['events'] if e['kind'] == 'history_launch_bearing']
                checks['active'] += len(changes)
                if not changes:
                    assert prefix == 'identical_model_transcript' and ab.read(base/'trace.json')['trajectory'] == trace['trajectory']
                checks[prefix] += 1
            results[group+'/'+ds] = dict(success=ab.paired_counts(pairs, 'before', 'after'), checks=checks)
    passed = (all(r['success']['after'] >= r['success']['before'] for r in results.values()) and
              any(r['success']['after'] > r['success']['before'] for k,r in results.items() if k.endswith('/AVDN')))
    save_json(root/'retrieval-decision.json', dict(advance=passed, results=results))
    print('Bearing retrieval admission', passed, results, flush=True)


def summarize():
    from shapely.geometry import Polygon
    from navcore.target_evidence import overlap
    runs = {}
    for family in ('original', 'within', 'temporal'):
        root, arms = FAMILIES[family]
        runs[family] = dict(cohorts={g:{ds:r['counts'] for ds,r in ab.read(root/g/'result-4.json').items()}
                                    for g in ('pilot32','pilot64')}, order=arms, combined=ab.read(root/'pilot-decision.json'))
    calls = Counter()
    bearing_cases = []
    for group in ('pilot32', 'pilot64'):
        paths = [OUT/group, OUT/('baseline-'+group), *(OUT/k/group for k in ('route-scan','temporal','within-episode','bearing'))]
        for p in paths:
            for arm in [*set(ARMS+TEMPORAL_ARMS+WITHIN_ARMS+BEARING_ARMS), 'witness_retrieval+correction']:
                if not (p/arm).is_dir():
                    continue
                plan = ab.protocol(p)
                assert complete(p,arm,plan)
                for ds, ids in plan['ids'].items():
                    for ident in ids:
                        receipt = ab.read(ab.accepted(p/arm/ds/ident)/'verified.json')
                        calls.update(trajectories=1, logical=receipt['requests'], live=receipt['live'], matched=receipt['replayed'])
        root = OUT/'bearing'/group
        public_probe = {r['id']:r for r in ab.read(OUT/'initial-bearing'/(group+'-proposals.json'))}
        for ident in ab.protocol(root)['ids']['AVDN']:
            path = ab.accepted(root/BEARING_ARMS[1]/'AVDN'/ident)
            t = ab.read(path/'trace.json')
            for j,step in enumerate(t['events']):
                if step['kind'] != 'history_launch_bearing':
                    continue
                gt = Polygon(ab.read(COHORTS[group]/'scoring/AVDN'/(ident+'.json'))['truth'])
                review = next(e for e in t['events'][j+1:] if e['kind'] == 'review_result')
                receipt = public_probe[ident]
                bearing_cases.append(dict(group=group, id=ident, verdict=review['answer']['verdict'],
                                          reviewer_reason=review['answer']['reason'], trace=str(path/'trace.json'),
                                          proposed_iou=overlap(Polygon(receipt['after']),gt) if receipt.get('applied') else None,
                                          final_iou=overlap(Polygon(t['final']['evaluation_polygon_xy_m']),gt) if t['final'] else 0.))
    evidence = dict(models={'decision':ab.MODEL,'review':ab.MODEL}, datasets=list(ab.ABLATION_DATASETS),
                    fixed_target_evidence='active', groups='The same 32 and 64 nonoverlapping development routes '
                    'per dataset across paired arms; no formal test-set score for these variants.',
                    cumulative=runs, unique_new_run_receipts=calls, bearing=ab.read(OUT/'bearing/retrieval-decision.json'),
                    bearing_cases=bearing_cases, failures=ab.read(OUT/'failure-locations.json')['groups'])
    assert calls['live'] + calls['matched'] == calls['logical']
    save_json(OUT/'study-summary.json',evidence)
    print('Unique trajectory receipts', calls, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('setup', 'run', 'assess', 'decide', 'diagnose', 'certify-off',
                                              'control', 'localize-failures', 'prepare-route-scan', 'assess-route-scan',
                                              'prepare-temporal', 'assess-temporal', 'decide-temporal',
                                              'prepare-within', 'assess-within', 'decide-within',
                                              'prepare-bearing', 'assess-bearing', 'decide-bearing', 'bearing-gate', 'summarize'))
    parser.add_argument('--group', choices=COHORTS, default='pilot32')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--last', type=int, choices=range(1, len(ARMS)), default=4)
    args = parser.parse_args()
    if args.operation == 'setup':
        setup()
    elif args.operation == 'run':
        run(args.group, args.workers, args.last)
    elif args.operation == 'assess':
        assess(args.group, args.last)
    elif args.operation == 'diagnose':
        motion_diagnostic(args.group)
    elif args.operation == 'certify-off':
        certify_off(args.group, args.workers)
    elif args.operation == 'control':
        physical_control(args.group)
    elif args.operation == 'localize-failures':
        failure_locations()
    elif args.operation in ('prepare-route-scan', 'assess-route-scan'):
        route_scan(args.group, args.operation == 'prepare-route-scan')
    elif args.operation == 'prepare-bearing':
        prepare_bearing(args.group)
    elif args.operation == 'bearing-gate':
        bearing_gate()
    elif args.operation == 'summarize':
        summarize()
    elif args.operation.startswith('prepare-'):
        prepare_temporal(args.group, args.operation.removeprefix('prepare-'))
    elif args.operation.startswith('assess-'):
        assess(args.group, args.last, args.operation.removeprefix('assess-'))
    elif args.operation.startswith('decide-'):
        decide(args.operation.removeprefix('decide-'))
    else:
        decide()
