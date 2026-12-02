"""Paired development ablations for delayed landmark retrieval and contextual review recall."""
import argparse
from collections import Counter
from types import SimpleNamespace

from PIL import Image, ImageChops

from experiments import history_ablation as ab
from experiments.coverage_component_study import COHORT, ORDER as OLD, ROOT as PREVIOUS
from experiments.history_conditional_replay import common_prefix
from experiments.history_map_study import require_proofs
from navcore.io import digest, save_json


ROOT = PREVIOUS.parent / 'contextual-history'
GROUPS = ('pilot32', 'pilot64')
RETRIEVAL = 'transition_retrieval'
CORRECTION = RETRIEVAL + '+coverage_correction'
NATIVE_RECALL = CORRECTION + '+recall'
RECALL = CORRECTION + '+context_recall'
ORDER = ('off', RETRIEVAL, CORRECTION, RECALL, RECALL + '+frontier')
ARMS = (RETRIEVAL, CORRECTION, NATIVE_RECALL, RECALL, ORDER[-1])
ORIGINAL_ACTION_ROOT = ROOT / 'route-intent'
# Model views and retry folders are nested below the arm name. Keep their Windows paths short.
ACTION_ROOT = ab.REPO / 'out' / 'intent_flash'
ACTION_ORDER = tuple(a.replace('coverage_correction','action_conditioned_correction') for a in ORDER)
ACTION_ARMS = tuple(a.replace('coverage_correction','action_conditioned_correction') for a in ARMS[1:])
ACTION_CONTROLS = tuple(dict.fromkeys([*OLD, *ARMS]))


def prepare_conditioned():
    versions = set()
    for group in GROUPS:
        root = ACTION_ROOT/group
        plan = ab.protocol(root,COHORT[group])
        ab.share(root,ROOT/group,ACTION_CONTROLS,plan)
        original = ORIGINAL_ACTION_ROOT / group
        if (original / 'protocol.json').is_file():
            completed = [arm for arm in ACTION_ARMS if all(
                ab.accepted(ab.arm_directory(original, arm) / ds / ident)
                for ds, ids in plan['ids'].items() for ident in ids
            )]
            if completed:
                ab.share(root, original, completed, plan)
        for arm in ACTION_ARMS:
            versions.add(ab.read(ab.freeze(root,arm)/'manifest.json')['runtime'])
    if len(versions)!=1:
        raise ValueError('Action-conditioned arms differ in runtime')
    design = dict(runtime=versions.pop(), datasets=list(ab.ABLATION_DATASETS), model=ab.MODEL, review_model=ab.MODEL,
                  target_evidence='active', order=ACTION_ORDER, development=list(GROUPS), extra_control=ACTION_ARMS[1],
                  cohorts={g:digest(ab.read(COHORT[g]/'selection.json')) for g in GROUPS},
                  previous_protocol=digest(ab.read(ROOT/'design.json')),
                  correction='In statistical route search apply residual-coverage selection to explicit explore '
                             'moves only; preserve the native reaction to an independent review or auxiliary '
                             'observation. A launch-relative leg can override a final proposal only when the '
                             'first operator instruction specifies an intervening passage; repeated objections '
                             'to local appearance belong to spatial recall and frontier recovery. Established '
                             'route phases retain their control.',
                  adapter_check='Require a signed public plan for every statistical-route trial. For each '
                                'such correction, check the complete model transcript and executed trajectory '
                                'against the unaltered search policy on the appropriate motion branch.',
                  other_components='Identical delayed keyframe retrieval, contextual recall and frontier search.',
                  criteria='Test all four adjacent steps on both pooled development datasets and compare the '
                           'action-conditioned correction with the original on the same retrieval. A strictly '
                           'positive ladder is required before testing this architecture on the unopened cohort.')
    path=ACTION_ROOT/'design.json'
    registered = ORIGINAL_ACTION_ROOT / 'design.json'
    if registered.is_file() and digest(ab.read(registered)) != digest(design):
        raise ValueError('Relocated run differs from its registered design')
    if path.exists() and digest(ab.read(path))!=digest(design):
        raise ValueError('Registered action-conditioned study changed')
    save_json(path,design)


def prepare():
    versions = set()
    for group in GROUPS:
        root = ROOT / group
        plan = ab.protocol(root, COHORT[group])
        ab.share(root, PREVIOUS / group, OLD, plan)
        for arm in ARMS:
            versions.add(ab.read(ab.freeze(root, arm) / 'manifest.json')['runtime'])
    if len(versions) != 1:
        raise ValueError('New arms have differing runtime snapshots')
    design = dict(runtime=versions.pop(), datasets=list(ab.ABLATION_DATASETS), model=ab.MODEL,
                  review_model=ab.MODEL, target_evidence='active', development=list(GROUPS),
                  cohorts={g:digest(ab.read(COHORT[g] / 'selection.json')) for g in GROUPS},
                  order=ORDER, extra_control=NATIVE_RECALL,
                  retrieval='Defer native landmark sensing and its feedback until a displaced delivered main '
                            'camera or an unresolved final review exists. Then use the ordinary landmark and map policy.',
                  recall='On a repeated disputed region, select the earlier observed parent and intermediate '
                         'field of view that retains its surroundings and nearby observed references. Add this '
                         'read-only RGB crop to the existing independent review, at most once per region, twice '
                         'per episode. No new model request or access to unobserved ground is needed to build it.',
                  criteria='All four successive paired increments must be positive on each dataset across the '
                           '96 development tasks before independent testing of this ladder. Record all steps, '
                           'including regressions. Isolate delayed landmarks against previous witness retrieval '
                           'and the review crop against standard recall with identical predecessor components. '
                           'No already-scored independent sample is reused for development or replication.')
    path = ROOT / 'design.json'
    if path.exists() and digest(ab.read(path)) != digest(design):
        raise ValueError('Registered design changed')
    save_json(path, design)


def run(workers, first=None, *, study_root=ROOT, arms=ARMS, controls=OLD, prior_root=None,
        parents=('off', RETRIEVAL, CORRECTION, NATIVE_RECALL, RECALL)):
    design = ab.read(study_root / 'design.json')
    for arm, parent in zip(arms, parents):
        if first and arm != first:
            continue
        for group in GROUPS:
            root = study_root / group
            plan = ab.protocol(root, COHORT[group])
            assert design['cohorts'][group] == digest(ab.read(COHORT[group] / 'selection.json'))
            assert ab.read(root / 'source' / arm / 'manifest.json')['runtime'] == design['runtime']
            previous = [prior_root / group] if prior_root and (prior_root / group / 'protocol.json').is_file() else []
            opts = SimpleNamespace(datasets=list(ab.ABLATION_DATASETS), split='development', workers=workers,
                                   policies=[arm], reference=parent, chain_from=None, paired_revision=previous,
                                   alternate_references=list(dict.fromkeys([*controls, *arms[:arms.index(arm)]])),
                                   ready_only=False, retry_failed_only=False, limit=0)
            for attempt in range(3):
                try:
                    ab.run(opts, root, plan)
                    break
                except RuntimeError as error:
                    if attempt == 2 or 'incomplete episodes' not in str(error):
                        raise
            if study_root == ACTION_ROOT and arm == ACTION_ORDER[2]:
                stats = verify_route_motion(group,plan)
                save_json(root/'motion-branch-audit.json',stats)
                print('Verified motion branches',group,dict(stats),flush=True)


def verify_context(root, dataset, ident, recall=RECALL, native_recall=NATIVE_RECALL, *, same_recall_logic=True):
    case = ab.accepted(ab.arm_directory(root, recall) / dataset / ident)
    control = ab.accepted(ab.arm_directory(root, native_recall) / dataset / ident)
    trace = ab.read(case / 'trace.json')
    views = {v['view_id']:v for v in trace['views']}
    events = trace['events']
    triggers = [i for i, e in enumerate(events) if e['kind'] == 'history_review_context']
    behavior = Counter(episodes_with_rgb=bool(triggers), queries=len(triggers))
    if not triggers and same_recall_logic:
        assert common_prefix(control, case) == 'identical_model_transcript'
    for i in triggers:
        e = events[i]
        assert e['historical_round'] < e['round']
        assert e['memory_view'] not in views
        delivered = {v for earlier in events[:i] if earlier['kind'] == 'model_response'
                     and earlier['status'] == 'ok' for v in earlier['view_ids']}
        assert {e['historical_camera'], e['historical_review']} <= delivered
        source = views[e['historical_camera']]
        with Image.open(source.get('unmarked_image_path', source['image_path'])) as original:
            expected = original.convert('RGB').crop(e['crop_pixels'])
        with Image.open(case / 'history_context' / (e['memory_view'] + '.png')) as actual:
            assert actual.size == expected.size and not ImageChops.difference(actual.convert('RGB'), expected).getbbox()
        following = next(x for x in events[i+1:] if x['kind'] == 'model_response')
        record = ab.read(case / 'requests' / f"{following['request_index']:03d}.json")
        assert record['context']['mode'] == 'review' and any(v['view_id'] == e['memory_view'] for v in record['context']['views'])
        behavior['with_observed_neighbors'] += bool(e['references'])
    return behavior


def verify_route_motion(group, plan):
    root = ACTION_ROOT/group
    counts = Counter()
    for ident in plan['ids']['SatNav']:
        row = ab.read(COHORT[group]/'inputs/SatNav'/(ident+'.json'))
        sat = row['sat']
        if not sat.get('prior') or sat.get('ray') or sat.get('route'):
            continue
        def accepted(arm):
            return ab.accepted(ab.arm_directory(root,arm)/'SatNav'/ident)
        original, revised = accepted(CORRECTION), accepted(ACTION_ORDER[2])
        assert ab.read(revised/'public-sector-plan.json') == ab.read(original/'public-sector-plan.json')
        events = ab.read(original/'trace.json')['events']
        reference = original
        for i,e in enumerate(events):
            if e['kind'] != 'history_sector_scan':
                continue
            source = next(v['source'] for v in events[i+1:] if v['kind']=='move')
            if source not in ('explore_offset','explore_point'):
                reference=accepted(RETRIEVAL)
                new_events=ab.read(revised/'trace.json')['events']
                assert any(v['kind']=='history_preserved_search_recovery' and v['motion_source']==source for v in new_events)
            counts[source] += 1
        assert common_prefix(reference,revised)=='identical_model_transcript'
        assert ab.read(reference/'trace.json')['trajectory'] == ab.read(revised/'trace.json')['trajectory']
        counts['verified_route_transcripts'] += 1
    return counts


def score(study_root=ROOT, order=ORDER, native_recall=NATIVE_RECALL, extra_contrasts=()):
    recall = order[3]
    comparisons = [*zip(order,order[1:]), (OLD[1],order[1]), (native_recall,recall), (order[0],order[-1]),
                   *extra_contrasts]
    all_arms = list(dict.fromkeys([*order, *(p for pair in comparisons for p in pair)]))
    pooled = {d:[] for d in ab.ABLATION_DATASETS}
    by_group = {}
    behavior = {}
    for g in GROUPS:
        root = study_root / g
        plan = ab.protocol(root, COHORT[g])
        require_proofs(root, all_arms, plan)
        ab.audit(root, plan, all_arms, ab.ABLATION_DATASETS, 'development')
        # Pair each reported contrast explicitly below, including the extra controls.
        ab.report(root, plan, all_arms, 'development')
        data = ab.read(root / 'scores-development.json')['episodes']
        for ds in ab.ABLATION_DATASETS:
            rows = [r['arms'] for r in data if r['dataset'] == ds]
            pooled[ds].extend(rows)
            by_group[g+'/'+ds] = [sum(r[p]['success'] for r in rows) for p in order]
            action = Counter()
            for ident in plan['ids'][ds]:
                action.update(verify_context(root, ds, ident, recall, native_recall))
            behavior[g+'/'+ds] = action
        if study_root == ACTION_ROOT:
            behavior[g+'/statistical_motion'] = verify_route_motion(g,plan)
    table = {ds:[dict(before_policy=p, after_policy=q, **ab.paired_counts(rows,p,q)) for p,q in comparisons]
             for ds,rows in pooled.items()}
    advance = all(r['after'] > r['before'] for stats in table.values() for r in stats[:4])
    save_json(study_root / 'result.json', dict(order=order, by_group=by_group, contrasts=table, behavior=behavior,
                                         every_component_increased_both=advance))
    print('Paired results', by_group, 'advance', advance, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'score'))
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--arm', choices=tuple(dict.fromkeys([*ARMS,*ACTION_ARMS])))
    parser.add_argument('--action-conditioned', action='store_true')
    args = parser.parse_args()
    if args.action_conditioned:
        if args.action == 'prepare':
            prepare_conditioned()
        elif args.action == 'run':
            run(args.workers,args.arm,study_root=ACTION_ROOT,arms=ACTION_ARMS,prior_root=ORIGINAL_ACTION_ROOT,
                controls=tuple(dict.fromkeys([RETRIEVAL,*ACTION_CONTROLS])),parents=(CORRECTION,*ACTION_ARMS[:-1]))
        else:
            score(ACTION_ROOT,ACTION_ORDER,ACTION_ARMS[1],((CORRECTION,ACTION_ORDER[2]),))
    elif args.action == 'prepare':
        prepare()
    elif args.action == 'run':
        run(args.workers, args.arm)
    else:
        score()
