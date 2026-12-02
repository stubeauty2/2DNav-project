"""Factor the two ways of obtaining more visual evidence after a disputed review."""
import argparse
from collections import Counter
import shutil
from types import SimpleNamespace

from experiments import contextual_history_study as study
from experiments import history_ablation as ab
from experiments.history_map_study import require_proofs
from navcore.io import digest, save_json


ROOT = ab.REPO / 'out' / 'intent_factor'
FRESH = ab.REPO / 'out/history_components_flash/landmark_progress/fresh-validation'
VALIDATION = ab.REPO / 'out' / 'intent_validation'
DISPUTE_ROOT = ab.REPO / 'out' / 'intent_dispute'
OFF, RETRIEVE, CORRECT, RECALL, BOTH = study.ACTION_ORDER
FRONTIER = CORRECT + '+frontier'
POLICIES = (OFF, RETRIEVE, CORRECT, RECALL, FRONTIER, BOTH)
DISPUTE = CORRECT + '+dispute_recall'
DISPUTE_ORDER = (OFF, RETRIEVE, CORRECT, DISPUTE, DISPUTE + '+frontier')


def immutable(path, data):
    if path.is_file() and digest(ab.read(path)) != digest(data):
        raise ValueError(f'Registration changed at {path}')
    save_json(path, data)


def cohort_overlap():
    sample = ab.read(FRESH / 'selection.json')
    checks = {}
    for root in [*study.COHORT.values(), FRESH.parents[1] / 'disjoint_routes',
                 study.ROOT.parent / 'independent-development']:
        other = ab.read(root / 'selection.json')
        def tracks(selection):
            return {tuple(track) for track in selection['satnav_tracks'].values()}
        counts = dict(episodes=sum(len(set(ids) & set(other['ids'][d])) for d, ids in sample['ids'].items()),
                      avdn_maps=len(set(sample['avdn_maps']) & set(other['avdn_maps'])),
                      satnav_tracks=len(tracks(sample) & tracks(other)))
        if any(counts.values()):
            raise ValueError(f'Independent samples overlap with {root}')
        checks[str(root)] = counts
    return checks


def prepare():
    source = ab.read(study.ACTION_ROOT / 'design.json')
    for group in study.GROUPS:
        root = ROOT / group
        plan = ab.protocol(root, study.COHORT[group])
        ab.share(root, study.ACTION_ROOT / group, study.ACTION_ORDER, plan)
        snapshot = ab.freeze(root, FRONTIER)
        assert ab.read(snapshot / 'manifest.json')['runtime'] == source['runtime']
    immutable(ROOT / 'design.json', dict(
        development=digest(source), runtime=source['runtime'], datasets=list(ab.ABLATION_DATASETS),
        policies=list(POLICIES), model=ab.MODEL, review_model=ab.MODEL, target_evidence='active',
        comparisons='Cross contextual recall of a disputed location with active frontier search, on '
                    'the identical corrected history. Report all four cells and both conditional effects per factor.',
        selection='Keep the registered four-component ladder if all its increments are strictly positive '
                  'on each development dataset. Otherwise test the first three without frontier if that '
                  'entire prefix passes. Only if it does not, test the three-component ladder with frontier '
                  'alone when each of its increments passes. Do not select by aggregate score or try '
                  'another ladder on the same validation sample. Report nonpositive contrasts as measured.',
        validation_selection=digest(ab.read(FRESH / 'selection.json')), overlap=cohort_overlap(),
    ))


def run_arm(root, plan, arm, parent, alternatives, workers, split, *, prior_roots=()):
    opts = SimpleNamespace(datasets=list(ab.ABLATION_DATASETS), split=split, workers=workers, policies=[arm],
                           reference=parent, chain_from=None, paired_revision=prior_roots, alternate_references=alternatives,
                           ready_only=False, retry_failed_only=False, limit=0)
    for attempt in range(3):
        try:
            ab.run(opts, root, plan)
            return
        except RuntimeError as error:
            if attempt == 2 or 'incomplete episodes' not in str(error):
                raise


def compare(rows, arms):
    return {ds: [dict(before_policy=a, after_policy=b, **ab.paired_counts(items, a, b))
                 for a, b in arms] for ds, items in rows.items()}


def passes(steps):
    return all(r['paired'] == r['eligible'] and r['after'] > r['before']
               for ds in steps.values() for r in ds)


def prepare_dispute():
    versions = set()
    for group in study.GROUPS:
        root = DISPUTE_ROOT / group
        plan = ab.protocol(root, study.COHORT[group])
        ab.share(root, ROOT / group, POLICIES, plan)
        ab.share(root, study.ACTION_ROOT / group, [study.ACTION_ARMS[1]], plan)
        for arm in DISPUTE_ORDER[3:]:
            versions.add(ab.read(ab.freeze(root, arm) / 'manifest.json')['runtime'])
    if len(versions) != 1:
        raise ValueError('Dispute policies differ in runtime')
    immutable(DISPUTE_ROOT / 'design.json', dict(
        runtime=versions.pop(), datasets=list(ab.ABLATION_DATASETS), model=ab.MODEL, review_model=ab.MODEL,
        target_evidence='active', order=DISPUTE_ORDER, validation_selection=digest(ab.read(FRESH / 'selection.json')),
        development={g:digest(ab.read(study.COHORT[g] / 'selection.json')) for g in study.GROUPS},
        recall='For the same disputed region, count camera displacement since the matching review, '
               'not since launch. A repeated same-pose objection, a materially changed box or corroboration '
               'from different viewpoints can still trigger retrieval. Add a previously observed intermediate '
               'crop at review only when the public goal names a spatial relation or a passage.',
        selection='Report every step and compare both recall variants. If the earlier registered factorial '
                  'study selects a validation ladder it takes precedence. Otherwise advance this entire ladder '
                  'if every increment is positive per dataset, or its first three components only if that '
                  'entire prefix passes. Use the same untouched validation set once, with no tuning on it.',
        overlap=cohort_overlap(),
    ))


def score(dispute=False):
    study_root = DISPUTE_ROOT if dispute else ROOT
    policies = (*DISPUTE_ORDER, RECALL, BOTH) if dispute else POLICIES
    rows = {ds: [] for ds in ab.ABLATION_DATASETS}
    activity = {}
    for group in study.GROUPS:
        root = study_root / group
        plan = ab.protocol(root, study.COHORT[group])
        require_proofs(root, policies, plan)
        ab.audit(root, plan, policies, ab.ABLATION_DATASETS, 'development')
        ab.report(root, plan, policies, 'development')
        for row in ab.read(root / 'scores-development.json')['episodes']:
            rows[row['dataset']].append(row['arms'])
        if dispute:
            from navcore.history_search import needs_surroundings
            for ds, ids in plan['ids'].items():
                counts = Counter()
                for ident in ids:
                    target = ab.read(study.COHORT[group] / 'inputs' / ds / (ident + '.json'))['episode']['initialization']['final_target']
                    rgb = study.verify_context(root, ds, ident, DISPUTE, CORRECT, same_recall_logic=False)
                    assert not rgb['queries'] or needs_surroundings(target)
                    counts.update(rgb)
                    case = ab.accepted(ab.arm_directory(root, DISPUTE) / ds / ident)
                    calls = ab.read(case/'verified.json')['interventions'].get('history_review_recall',0)
                    counts['review_retrievals'] += calls
                    if not rgb['queries'] and not calls:
                        control = ab.accepted(ab.arm_directory(root, CORRECT) / ds / ident)
                        assert study.common_prefix(control, case) == 'identical_model_transcript'
                        counts['unchanged_transcripts'] += 1
                activity[group+'/'+ds] = counts
    if dispute:
        comparisons = [*zip(DISPUTE_ORDER, DISPUTE_ORDER[1:]), (RECALL, DISPUTE), (BOTH, DISPUTE_ORDER[-1]),
                       (OFF, DISPUTE_ORDER[-1])]
        candidates = (DISPUTE_ORDER, DISPUTE_ORDER[:-1])
    else:
        comparisons = [(OFF, RETRIEVE), (RETRIEVE, CORRECT), (CORRECT, RECALL),
                       (CORRECT, FRONTIER), (FRONTIER, BOTH), (RECALL, BOTH), (OFF, BOTH)]
        candidates = (study.ACTION_ORDER, study.ACTION_ORDER[:-1], (OFF, RETRIEVE, CORRECT, FRONTIER))
    contrasts = compare(rows, comparisons)
    choice = []
    for ladder in candidates:
        if passes(compare(rows, list(zip(ladder, ladder[1:])))):
            choice = list(ladder)
            break
    assessment = dict(contrasts=contrasts, independent_ladder=choice, activity=activity)
    if dispute:
        assessment['eligible_development_ladder'] = choice
        if ab.read(ROOT / 'result.json')['independent_ladder']:
            assessment['independent_ladder'] = []
            assessment['validation_selection_source'] = str(ROOT / 'result.json')
    save_json(study_root / 'result.json', assessment)
    print('Selected for independent validation', assessment['independent_ladder'], flush=True)


def replicate(workers):
    study_root = ROOT if ab.read(ROOT / 'result.json')['independent_ladder'] else DISPUTE_ROOT
    registration = ab.read(study_root / 'design.json')
    choice = ab.read(study_root / 'result.json')['independent_ladder']
    if not choice or digest(ab.read(FRESH / 'selection.json')) != registration['validation_selection']:
        raise ValueError('An eligible development design and the fixed validation cohort are required')
    immutable(VALIDATION / 'design.json', dict(ladder=choice, runtime=registration['runtime'],
              development=digest(ab.read(study_root / 'result.json')), selection=registration['validation_selection'],
              model=ab.MODEL, review_model=ab.MODEL, target_evidence='active', overlap=cohort_overlap()))
    plan = ab.protocol(VALIDATION, FRESH)
    for i, arm in enumerate(choice):
        snapshot = VALIDATION / 'source' / arm
        if not (snapshot / 'manifest.json').exists():
            template = (study.ACTION_ROOT / study.GROUPS[0] / 'source' / CORRECT if study_root == ROOT
                        else DISPUTE_ROOT / study.GROUPS[0] / 'source' / DISPUTE)
            shutil.copytree(template, snapshot, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
            metadata = ab.read(template / 'manifest.json')
            save_json(snapshot / 'manifest.json', dict(metadata, policy=arm))
        assert ab.read(snapshot / 'manifest.json')['runtime'] == registration['runtime']
        run_arm(VALIDATION, plan, arm, choice[i-1] if i else None, choice[:i], workers, 'holdout')
    require_proofs(VALIDATION, choice, plan)
    ab.audit(VALIDATION, plan, choice, ab.ABLATION_DATASETS, 'holdout')
    ab.report(VALIDATION, plan, choice, 'holdout')
    data = ab.read(VALIDATION / 'scores-holdout.json')['episodes']
    rows = {ds: [r['arms'] for r in data if r['dataset'] == ds] for ds in ab.ABLATION_DATASETS}
    comparisons = compare(rows, list(zip(choice, choice[1:])))
    save_json(VALIDATION / 'result.json', dict(ladder=choice, comparisons=comparisons,
              full_vs_off=compare(rows, [(choice[0], choice[-1])]), every_increment_positive=passes(comparisons)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'score', 'replicate'))
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--dispute', action='store_true')
    args = parser.parse_args()
    if args.action == 'prepare':
        (prepare_dispute if args.dispute else prepare)()
    elif args.action == 'run':
        stages = ([(DISPUTE_ROOT, DISPUTE, CORRECT), (DISPUTE_ROOT, DISPUTE_ORDER[-1], DISPUTE)]
                  if args.dispute else [(ROOT, FRONTIER, CORRECT)])
        for study_root, arm, parent in stages:
            for g in study.GROUPS:
                alternates = [RETRIEVE, OFF, RECALL, BOTH]
                if args.dispute:
                    alternates += [study.ACTION_ARMS[1], FRONTIER, CORRECT]
                run_arm(study_root / g, ab.protocol(study_root / g, study.COHORT[g]), arm, parent,
                        alternates, args.workers, 'development')
    elif args.action == 'score':
        score(args.dispute)
    else:
        replicate(args.workers)
