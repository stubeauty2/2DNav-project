"""Run the calibrated secondary search with and without previously delivered camera footprints."""
import argparse
from collections import Counter
import math

from experiments import history_ablation as ab
from experiments.calibrated_turn_probe import OUT as GEOMETRY
from experiments.history_conditional_replay import common_prefix
from experiments.history_map_study import require_proofs
from experiments.observed_motion_study import ARMS,COHORTS,OUT
from experiments.route_instruction_pairs import DEST as PAIRS
from experiments.sector_geometry_probe import GROUPS,public_plan
from navcore.io import digest,save_json
from SatNav.sector_search import TURN_MEDIANS,calibrated_center,next_camera


STUDY=OUT/'sector-search-online'
ORDER=(ARMS[1], ARMS[1]+'+sector_text_scan', ARMS[1]+'+sector_scan')


def prepare():
    evidence=ab.read(GEOMETRY/'score.json')
    assert evidence['advance_scan_text'] and evidence['advance_scan_memory']
    training=ab.read(PAIRS/'training-summary.json')
    frozen={a+'>'+b:v for a,row in TURN_MEDIANS.items() for b,v in row.items()}
    assert frozen=={k:v['angle'] for k,v in training['templates'].items()}
    versions=set()
    for g in GROUPS:
        root=STUDY/g
        plan=ab.protocol(root,COHORTS[g])
        ab.share(root,OUT/g,ARMS,plan)
        for arm in ORDER[1:]:
            versions.add(ab.read(ab.freeze(root,arm)/'manifest.json')['runtime'])
        for r in ab.read(GEOMETRY/(g+'.json')):
            p=ab.read(COHORTS[g]/'inputs/SatNav'/(r['id']+'.json'))
            ep=p['episode']
            inp=ep['agent_input']
            route=public_plan(COHORTS[g],r['id'],inp['instruction_raw'])
            alt=calibrated_center(route,p['sat']['prior'],inp['initial_pose'])
            expected=r['calibrated']['search_center_xy_m']
            if alt is None:
                if math.dist(expected,r['native']['search_center_xy_m'])>.001:
                    raise ValueError('Missing calibrated geometry')
                continue
            assert math.dist(alt,expected)<.001
            if 'scan' in r:
                s=r['scan']
                for cov,key in [(s['cameras'],'memory'),([],'text')]:
                    xy=next_camera(r['native']['search_center_xy_m'],alt,r['native']['estimated_final_heading_deg'],
                                   r['width'],r['height'],cov,ep['environment'])
                    assert math.dist(xy,s[key])<.001
    assert len(versions)==1
    design=dict(runtime=versions.pop(),datasets=list(ab.ABLATION_DATASETS),model=ab.MODEL,review_model=ab.MODEL,
                arms=list(ORDER),calibration=digest(training['templates']),pilot_geometry=digest(evidence),
                active='After a delivered visit to the original search center, compare physically reachable cameras. '
                'The text comparator uses the calibrated and nominal hypotheses. The history arm has the same '
                'candidates and also discounts previously observed ground. AVDN and explicit SatNav routes have no '
                'statistical sector controller. Revisit the skipped native scan slot subsequently.',
                gate='Require higher pooled SatNav success than both native and text, and identical AVDN trajectories. '
                'Report each pilot plus every gain/loss; an unchanged successful count cannot establish a gain.')
    if (STUDY/'design.json').exists() and ab.read(STUDY/'design.json')!=design:
        raise ValueError('Search study already registered')
    save_json(STUDY/'design.json',design)
    print('Frozen and matched against geometric proposals',design['runtime'], flush=True)


def score():
    totals={d:[] for d in ab.ABLATION_DATASETS}
    groups={}
    for g in GROUPS:
        root=STUDY/g
        plan=ab.protocol(root)
        require_proofs(root,ORDER,plan)
        ab.audit(root,plan,ORDER,ab.ABLATION_DATASETS,'development')
        ab.report(root,plan,ORDER,'development',ab.ABLATION_DATASETS)
        rows=ab.read(root/'scores-development.json')['episodes']
        groups[g]={}
        for ds in ab.ABLATION_DATASETS:
            pairs=[r['arms'] for r in rows if r['dataset']==ds]
            behavior=Counter()
            for ident in plan['ids'][ds]:
                baseline=ab.accepted(ab.arm_directory(root,ORDER[0])/ds/ident)
                baseline_trace=ab.read(baseline/'trace.json')
                sources=[]
                for arm in ORDER[1:]:
                    run=ab.accepted(root/arm/ds/ident)
                    trace=ab.read(run/'trace.json')
                    receipt=ab.read(run/'verified.json')
                    sources.append(run)
                    if (run/'public-sector-plan.json').is_file():
                        public=ab.read(COHORTS[g]/'inputs'/ds/(ident+'.json'))
                        known=public_plan(COHORTS[g],ident,public['episode']['agent_input']['instruction_raw'])
                        assert digest(known)==digest(ab.read(run/'public-sector-plan.json'))==receipt['sector_plan_sha256']
                    changed=[(i,e) for i,e in enumerate(trace['events']) if e['kind']=='history_sector_scan' and e['changed']]
                    assert len(changed)<=1
                    for i,e in changed:
                        suffix=trace['events'][i+1:]
                        move=next(m for m in suffix if m['kind']=='move')
                        assert math.dist(move['xy_m'],e['selected_xy_m'])<1e-4
                        delivered={v for event in suffix if event['kind']=='model_response' for v in event['view_ids']}
                        observed=any(v['view_id'] in delivered and v['source']=='main' and
                                     math.dist([sum(c[j] for c in v['world_corners_xy_m'])/4 for j in (0,1)],
                                               e['selected_xy_m'])<1e-4 for v in trace['views'])
                        behavior[arm+'_changed_camera_delivered']+=observed
                    behavior[arm+'_changes']+=len(changed)
                    behavior[arm+'_live']+=receipt['live']
                    behavior[arm+'_matched']+=receipt['replayed']
                    if not changed:
                        assert common_prefix(baseline,run)=='identical_model_transcript'
                        assert baseline_trace['trajectory']==trace['trajectory']
                if ds=='AVDN':
                    assert common_prefix(*sources)=='identical_model_transcript'
            groups[g][ds]=dict(counts={a:sum(r[a]['success'] for r in pairs) for a in ORDER},behavior=behavior)
            totals[ds].extend(pairs)
    contrasts={d:{a:ab.paired_counts(rows,a,ORDER[-1]) for a in ORDER[:-1]} for d,rows in totals.items()}
    advance=all(v['after']>v['before'] for v in contrasts['SatNav'].values())
    save_json(STUDY/'decision.json',dict(advance=advance,groups=groups,contrasts=contrasts))
    print('Navigation admission',advance,contrasts,flush=True)


REPLICA=STUDY/'replication'
REPLICA_COHORT=STUDY/'replication-cohort'
REPLICA_ARMS=('off',*ORDER)


def register_replication():
    dev=ab.read(STUDY/'decision.json')
    if not dev['advance']:
        raise ValueError('Development camera comparison failed')
    selection=ab.read(REPLICA_COHORT/'selection.json')
    assert selection['dev_per_dataset']==0 and all(len(ids)==32 for ids in selection['ids'].values())
    assert selection['partition']=='disjoint-train-avdn-val-satnav'
    src=ab.read(STUDY/'design.json')['runtime']
    for arm in REPLICA_ARMS:
        assert ab.read(ab.freeze(REPLICA,arm)/'manifest.json')['runtime']==src
    design=dict(source=src,selection=digest(selection),development=digest(dev),models=[ab.MODEL],
                arms=list(REPLICA_ARMS),target_evidence='active',
                sampling='All standard validation tracks excluded from turn-table calibration. SatNav is '
                'balanced across two validation splits and four difficulties. AVDN is an invariant-adapter '
                'control from previously unused training maps, after only three unused val_unseen samples remained.',
                primary='SatNav coverage history vs. the same calibrated text controller. Require a positive '
                'independent net success change and report the exact paired test, all three main contrasts, '
                'and the AVDN equality check. Do not pool the replication into the development estimate.')
    if (REPLICA/'design.json').exists() and ab.read(REPLICA/'design.json')!=design:
        raise ValueError('Locked replication differs')
    save_json(REPLICA/'design.json',design)
    print('Independent routes and frozen policies registered',flush=True)


def score_replication():
    plan=ab.protocol(REPLICA,REPLICA_COHORT)
    assert digest(ab.read(REPLICA_COHORT/'selection.json'))==ab.read(REPLICA/'design.json')['selection']
    require_proofs(REPLICA,REPLICA_ARMS,plan)
    ab.audit(REPLICA,plan,REPLICA_ARMS,ab.ABLATION_DATASETS,'holdout')
    ab.report(REPLICA,plan,REPLICA_ARMS,'holdout',ab.ABLATION_DATASETS)
    scored=ab.read(REPLICA/'scores-holdout.json')['episodes']
    result={}
    for ds in ab.ABLATION_DATASETS:
        rows=[r['arms'] for r in scored if r['dataset']==ds]
        behavior=Counter()
        for ident in plan['ids'][ds]:
            paths=[ab.accepted(REPLICA/arm/ds/ident) for arm in ORDER]
            for arm,path in zip(ORDER[1:],paths[1:]):
                trace=ab.read(path/'trace.json')
                steps=[(i,e) for i,e in enumerate(trace['events']) if e['kind']=='history_sector_scan' and e['changed']]
                behavior[arm+'_physical_changes']+=len(steps)
                for i,e in steps:
                    move=next(ev for ev in trace['events'][i+1:] if ev['kind']=='move')
                    assert math.dist(move['xy_m'],e['selected_xy_m'])<1e-4
                if not steps:
                    assert common_prefix(paths[0],path)=='identical_model_transcript'
            if ds=='AVDN':
                assert common_prefix(paths[0],paths[1])==common_prefix(paths[1],paths[2])=='identical_model_transcript'
        result[ds]=dict(n=len(rows),counts={a:sum(r[a]['success'] for r in rows) for a in REPLICA_ARMS},
                        vs_coverage={a:ab.paired_counts(rows,a,ORDER[-1]) for a in REPLICA_ARMS[:-1]},behavior=behavior)
    comparison=result['SatNav']['vs_coverage'][ORDER[1]]
    save_json(REPLICA/'result.json',dict(confirmed_increment=comparison['after']>comparison['before'],
                                        groups=result))
    print('Independent outcomes',result,flush=True)


def run_replication():
    from types import SimpleNamespace
    design=ab.read(REPLICA/'design.json')
    assert design['selection']==digest(ab.read(REPLICA_COHORT/'selection.json'))
    plan=ab.protocol(REPLICA,REPLICA_COHORT)
    common=dict(datasets=list(ab.ABLATION_DATASETS),split='holdout',workers=4,reference=None,paired_revision=[],
                ready_only=False,retry_failed_only=False,limit=0)
    predecessor=None
    for arm in REPLICA_ARMS:
        opts=SimpleNamespace(**common,policies=[arm],chain_from=predecessor,
                             alternate_references=[p for p in ('off',ORDER[0]) if p not in (arm,predecessor)])
        for attempt in range(3):
            try:
                ab.run(opts,REPLICA,plan)
                break
            except RuntimeError as error:
                if 'incomplete episodes' not in str(error) or attempt==2:
                    raise
        predecessor=arm


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    actions={'prepare':prepare,'score':score,'register-replication':register_replication,
             'run-replication':run_replication,'score-replication':score_replication}
    p.add_argument('action',choices=actions)
    actions[p.parse_args().action]()
