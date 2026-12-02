"""Freeze and audit the historical referent comparison in the two paired pilot cohorts."""
import argparse
from collections import Counter

from experiments import history_ablation as ab
from experiments.history_conditional_replay import common_prefix
from experiments.history_map_study import require_proofs
from experiments.observed_motion_study import ARMS, COHORTS, OUT
from navcore.io import digest, save_json


ROOT = OUT / 'referent-memory'
GROUPS = ('pilot32','pilot64')
POLICY = 'referent_retrieval'


def prepare():
    frozen = {}
    for group in GROUPS:
        root = ROOT/group
        plan = ab.protocol(root, COHORTS[group])
        ab.share(root, OUT/group, ARMS, plan)
        frozen[group] = ab.read(ab.freeze(root, POLICY)/'manifest.json')['runtime']
    if len(set(frozen.values())) != 1:
        raise ValueError('Pilot implementations differ')
    design = dict(runtime=frozen, pilots={g:digest(ab.read(COHORTS[g]/'selection.json')) for g in GROUPS},
                  datasets=list(ab.ABLATION_DATASETS), model=ab.MODEL, review_model=ab.MODEL, target_evidence='active',
                  control=ARMS[1], treatment=POLICY,
                  intervention='Once before submitting a final candidate to native review, compare its source RGB '
                  'with previously observed detector instances. Register each against the launch dialogue, distinct '
                  'observation poses or a delivered intermediate landmark. Change only for a unique supported rival.',
                  admission='Positive pooled first-stage increment over history off on both datasets. Improve on '
                  'witness retrieval on AVDN, with no net loss relative to witness retrieval in either pilot of '
                  'either dataset. Evaluate all original IDs and log separately each real change in submitted instance.',
                  evaluation='Use complete journaled end-to-end outcomes, strict AVDN IoU > 0.4 and confirmed '
                  'SatNav actual stop <= 30m. Test-scoring and disjoint validation unopened for this design.')
    if (ROOT/'design.json').exists() and ab.read(ROOT/'design.json') != design:
        raise ValueError('Study design changed')
    save_json(ROOT/'design.json', design)
    print('Registered', frozen, flush=True)


def score():
    order = ['off', ARMS[1], POLICY]
    groups, pooled = {}, {d:[] for d in ab.ABLATION_DATASETS}
    for group in GROUPS:
        root = ROOT/group
        plan = ab.protocol(root)
        require_proofs(root, order, plan)
        ab.audit(root, plan, order, ab.ABLATION_DATASETS, 'development')
        ab.report(root, plan, order, 'development', ab.ABLATION_DATASETS)
        data = ab.read(root/'scores-development.json')['episodes']
        groups[group] = {}
        for ds in ab.ABLATION_DATASETS:
            pairs, behavior = [], Counter()
            for row in data:
                if row['dataset'] != ds:
                    continue
                pairs.append(row['arms'])
                case = ab.accepted(root/POLICY/ds/row['id'])
                base = ab.accepted(ab.arm_directory(root,ARMS[1])/ds/row['id'])
                trace = ab.read(case/'trace.json')
                matches = [e for e in trace['events'] if e['kind']=='history_referent_comparison']
                assert len(matches) <= 1
                kind = common_prefix(base, case)
                if not matches:
                    assert kind == 'identical_model_transcript'
                behavior[kind] += 1
                for e in matches:
                    behavior['queried'] += 1
                    behavior['selected_rival'] += bool(e['selected'])
                    if e['selected']:
                        choice = next(p for p in e['panels'] if p['id']==e['selected'])
                        later = trace['events'][trace['events'].index(e)+1:]
                        proposed = next(x['candidate'] for x in later if x['kind']=='candidate')
                        assert proposed['view_id']==choice['view_id'] and proposed['bbox']==choice['bbox']
                check=ab.read(case/'verified.json')
                behavior.update(logical=check['requests'], live=check['live'], prefix_replayed=check['replayed'])
            pooled[ds].extend(pairs)
            groups[group][ds] = dict(delta=ab.paired_counts(pairs, ARMS[1], POLICY), behavior=behavior)
    totals = {ds:{p:ab.paired_counts(rows,p,POLICY) for p in order[:2]} for ds,rows in pooled.items()}
    advance = (all(v['delta']['after'] >= v['delta']['before'] for group in groups.values() for v in group.values())
               and all(t['off']['after'] > t['off']['before'] for t in totals.values())
               and totals['AVDN'][ARMS[1]]['after'] > totals['AVDN'][ARMS[1]]['before'])
    save_json(ROOT/'retrieval-decision.json', dict(advance=advance, pooled=totals, groups=groups))
    print('Admission', advance, totals, flush=True)


ADJUDICATED = ROOT/'adjudicated'
SHAM = 'referent_sham'


def prepare_adjudication():
    previous = ab.read(ROOT/'retrieval-decision.json')
    if any(v['behavior'].get('selected_rival') for group in previous['groups'].values() for v in group.values()):
        raise ValueError('This interface repair is for the documented zero-switch comparison')
    versions = set()
    for g in GROUPS:
        root = ADJUDICATED/g
        plan = ab.protocol(root,COHORTS[g])
        ab.share(root,OUT/g,ARMS,plan)
        for arm in (POLICY, SHAM):
            versions.add(ab.read(ab.freeze(root,arm)/'manifest.json')['runtime'])
    if len(versions)!=1:
        raise ValueError('Counterfactual and treatment implementations differ')
    design = dict(runtime=versions.pop(), groups=list(GROUPS), models=[ab.MODEL], datasets=list(ab.ABLATION_DATASETS),
                  previous=digest(previous), treatment=POLICY, call_matched_control=SHAM, native_control=ARMS[1],
                  repair='For descriptive RGB reports, ask Flash to choose one real listed ID or abstain from '
                  'the recorded visual evidence and dialogue. A recognized three-facet report retains its native '
                  'strict comparison. Both arms receive the identical extra queries and identical answers while '
                  'on the shared history. Only treatment dispatches a distinctly selected camera candidate for review.',
                  gate='Require real switches and a positive net change over the call-matched control and history off '
                  'in both pooled datasets, plus a positive gain over witness retrieval on AVDN with no net losses '
                  'versus witness retrieval in either dataset. Report per-pilot counts and all discordant pairs.')
    if (ADJUDICATED/'design.json').exists() and ab.read(ADJUDICATED/'design.json')!=design:
        raise ValueError('Fixed adjudication design changed')
    save_json(ADJUDICATED/'design.json',design)
    print('Registered corrected selector and call-matched control',design['runtime'],flush=True)


def score_adjudication():
    from navcore.evaluate import candidate_correct
    arms = ['off', ARMS[1], SHAM, POLICY]
    pooled = {d:[] for d in ab.ABLATION_DATASETS}
    groups = {}
    for g in GROUPS:
        root=ADJUDICATED/g
        plan=ab.protocol(root)
        require_proofs(root, arms, plan)
        ab.audit(root, plan, arms, ab.ABLATION_DATASETS, 'development')
        ab.report(root, plan, arms, 'development', ab.ABLATION_DATASETS)
        groups[g]={}
        for ds in ab.ABLATION_DATASETS:
            rows,counts=[],Counter()
            for case in ab.read(root/'scores-development.json')['episodes']:
                if case['dataset']!=ds:
                    continue
                rows.append(case['arms'])
                s,t=(ab.accepted(root/arm/ds/case['id']) for arm in [SHAM,POLICY])
                control,treatment=(ab.read(p/'trace.json') for p in (s,t))
                def comparison(trace):
                    return next((e for e in trace['events'] if e['kind']=='history_referent_comparison'),{})
                left,right=comparison(control),comparison(treatment)
                check=lambda row:{k:row.get(k) for k in ('panels','draft','proposed_rival','vote','judgment','request','report')}
                assert check(left)==check(right) and not left.get('selected')
                kind=common_prefix(s,t)
                counts[kind]+=1
                if not right.get('selected'):
                    assert kind=='identical_model_transcript' and control['trajectory']==treatment['trajectory']
                else:
                    assert right['selected']==right['proposed_rival']
                    choice=next(p for p in right['panels'] if p['id']==right['selected'])
                    later=treatment['events'][treatment['events'].index(right)+1:]
                    candidate=next(e['candidate'] for e in later if e['kind']=='candidate')
                    assert (candidate['view_id'],candidate['bbox'])==(choice['view_id'],choice['bbox'])
                    review=next((e['answer']['verdict'] for e in later if e['kind']=='review_result'),None)
                    counts['selected']+=1
                    counts['first_review_'+str(review)]+=1
                    untouched=control['events'][control['events'].index(left)+1:]
                    draft_review=next((e['answer']['verdict'] for e in untouched if e['kind']=='review_result'),None)
                    outcome=case['arms']
                    switch_effect=int(outcome[POLICY]['success'])-int(outcome[SHAM]['success'])
                    counts['draft_review_'+str(draft_review)]+=1
                    if switch_effect:
                        key = 'gained' if switch_effect>0 else 'lost'
                        counts[key+'_on_draft_'+str(draft_review)] += 1
                    if ds == 'AVDN':
                        truth = ab.read(COHORTS[g]/'scoring/AVDN'/(case['id']+'.json'))['truth']
                        views = {v['view_id']:v for v in treatment['views']}
                        def adequate(ident):
                            p = next(p for p in right['panels'] if p['id']==ident)
                            proposal = dict(view_id=p['view_id'], bbox_pixels=[n*767/1000 for n in p['bbox']])
                            return candidate_correct(proposal,ds,{'evaluation_polygon_xy_m':truth},views)
                        original, alternative = adequate(right['draft']), adequate(right['selected'])
                        counts['draft_passes_iou'] += original
                        counts['alternative_passes_iou'] += alternative
                        counts['new_correct_proposal'] += alternative and not original
                        counts['lost_correct_proposal'] += original and not alternative
                if right:
                    counts[right['judgment']]+=1
                for arm,path in zip((SHAM,POLICY),(s,t)):
                    r=ab.read(path/'verified.json')
                    counts[arm+'_live']+=r['live']
                    counts[arm+'_replayed']+=r['replayed']
            groups[g][ds]=dict(counts={arm:sum(r[arm]['success'] for r in rows) for arm in arms},
                               behavior=counts, contrasts={arm:ab.paired_counts(rows,arm,POLICY) for arm in arms[:-1]})
            pooled[ds].extend(rows)
    totals={ds:{arm:ab.paired_counts(rows,arm,POLICY) for arm in arms[:-1]} for ds,rows in pooled.items()}
    advance=(all(t[arm]['after']>t[arm]['before'] for t in totals.values() for arm in ('off',SHAM))
             and all(t[ARMS[1]]['after']>=t[ARMS[1]]['before'] for t in totals.values())
             and totals['AVDN'][ARMS[1]]['after']>totals['AVDN'][ARMS[1]]['before'])
    save_json(ADJUDICATED/'decision.json',dict(advance=advance,groups=groups,pooled=totals))
    print('Matched adjudication admission',advance,totals,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions={'prepare':prepare,'score':score,'prepare-adjudication':prepare_adjudication,
             'score-adjudication':score_adjudication}
    parser.add_argument('action', choices=actions)
    actions[parser.parse_args().action]()
