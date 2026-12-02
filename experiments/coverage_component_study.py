"""Evaluate one shared coverage correction inside the fixed four-component history ladder."""
import argparse
from collections import Counter
from types import SimpleNamespace

from experiments import history_ablation as ab
from experiments.history_conditional_replay import common_prefix
from experiments.history_map_study import require_proofs
from experiments.observed_motion_study import ARMS,COHORTS,OUT
from experiments.sector_scan_study import STUDY,ORDER as SCANS,REPLICA,REPLICA_COHORT
from navcore.io import digest,save_json


ROOT=OUT/'coverage-components'
ORDER=tuple(a.replace('motion_correction','coverage_correction') for a in ARMS)
COHORT={g:p for g,p in COHORTS.items() if g in ('pilot32','pilot64')}
COHORT['replication']=REPLICA_COHORT


def prepare():
    versions=set()
    if not (ROOT/'design.json').exists() and (REPLICA/'scores-holdout.json').exists():
        raise ValueError('The integrated analysis must be registered before opening this replication')
    for g,cohort in COHORT.items():
        root=ROOT/g
        plan=ab.protocol(root,cohort)
        if g=='replication':
            ab.share(root,REPLICA,['off',*SCANS],plan)
        else:
            ab.share(root,OUT/g,ARMS,plan)
            ab.share(root,STUDY/g,SCANS[1:],plan)
        for arm in ORDER[2:]:
            versions.add(ab.read(ab.freeze(root,arm)/'manifest.json')['runtime'])
    assert len(versions)==1
    design=dict(version=versions.pop(),order=list(ORDER),datasets=list(ab.ABLATION_DATASETS),model=ab.MODEL,
                review_model=ab.MODEL,target_evidence='active',
                selection={g:digest(ab.read(p/'selection.json')) for g,p in COHORT.items()},
                correction='Select executable views using observed coverage. Free exploration also retains its '
                'trajectory and boundary correction; a public statistical search uses the calibrated alternate '
                'camera at the visited center, and exact routes retain their native motion. The controller type, '
                'rather than a dataset ID or its outcome, determines the eligible action set.',
                other_components='Use the previously fixed keyframe/witness retrieval, spatial review recall '
                'and frontier recovery. No reordering or redefinition after scoring.',
                criteria='Report all adjacent transitions on both datasets, with ties and losses. For a shared '
                'correction claim require a positive transition over retrieval in both datasets; evaluate '
                'separately on the new locked 32+32 sample. The official full-run results of the older ladder '
                'are not evidence for this new integrated policy.')
    if (ROOT/'design.json').exists() and ab.read(ROOT/'design.json')!=design:
        raise ValueError('Integrated history study already registered')
    save_json(ROOT/'design.json',design)
    print('Registered four component arms before independent scoring',design['version'],flush=True)


def run(g):
    root=ROOT/g
    plan=ab.protocol(root,COHORT[g])
    controls=[*SCANS, *ARMS] if g!='replication' else ['off',*SCANS]
    for index,arm in enumerate(ORDER[2:],2):
        opts=SimpleNamespace(datasets=list(ab.ABLATION_DATASETS),split='holdout' if g=='replication' else 'development',
                             workers=4,reference=ORDER[index-1],chain_from=None,policies=[arm],paired_revision=[],
                             alternate_references=list(dict.fromkeys([*controls,*ORDER[:index]])),ready_only=False,
                             retry_failed_only=False,limit=0)
        for attempt in range(3):
            try:
                ab.run(opts,root,plan)
                break
            except RuntimeError as error:
                if 'incomplete episodes' not in str(error) or attempt==2:
                    raise


def score():
    result={}
    pooled={d:[] for d in ab.ABLATION_DATASETS}
    for g,cohort in COHORT.items():
        root=ROOT/g
        split='holdout' if g=='replication' else 'development'
        plan=ab.protocol(root,cohort)
        require_proofs(root,ORDER,plan)
        ab.audit(root,plan,ORDER,ab.ABLATION_DATASETS,split)
        ab.report(root,plan,ORDER,split,ab.ABLATION_DATASETS)
        episodes=ab.read(root/('scores-'+split+'.json'))['episodes']
        result[g]={}
        for ds in ab.ABLATION_DATASETS:
            rows=[r['arms'] for r in episodes if r['dataset']==ds]
            if g!='replication':
                pooled[ds].extend(rows)
            behavior=Counter()
            for ident in plan['ids'][ds]:
                item=ab.read(cohort/'inputs'/ds/(ident+'.json'))
                for j,arm in enumerate(ORDER[2:],2):
                    run=ab.accepted(root/arm/ds/ident)
                    comparable=None
                    if ds=='AVDN' and g!='replication':
                        comparable=ARMS[j]
                    if ds=='SatNav' and j==2 and any(item['sat'].get(x) for x in ('prior','route','ray')):
                        comparable=SCANS[-1]
                    if comparable:
                        ref=ab.accepted(ab.arm_directory(root,comparable)/ds/ident)
                        assert common_prefix(ref,run)=='identical_model_transcript'
                        assert ab.read(ref/'trace.json')['trajectory']==ab.read(run/'trace.json')['trajectory']
                        behavior[arm+'_verified_adapter_equivalence']+=1
            result[g][ds]=dict(n=len(rows),counts=[sum(r[a]['success'] for r in rows) for a in ORDER],
                               steps=[ab.paired_counts(rows,a,b) for a,b in zip(ORDER,ORDER[1:])],behavior=behavior)
    combined={ds:dict(n=len(rows),counts=[sum(r[a]['success'] for r in rows) for a in ORDER],
                      steps=[ab.paired_counts(rows,a,b) for a,b in zip(ORDER,ORDER[1:])],
                      full_vs_off=ab.paired_counts(rows,ORDER[0],ORDER[-1])) for ds,rows in pooled.items()}
    strict={k:all(s['after']>s['before'] for d in rows.values() for s in d['steps'])
            for k,rows in [('development',combined),('replication',result['replication'])]}
    save_json(ROOT/'result.json',dict(order=ORDER,groups=result,development=combined,strict=strict))
    print('Fixed integrated ladder', {g:{d:r['counts'] for d,r in v.items()} for g,v in result.items()},strict,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','score'])
    p.add_argument('--group',choices=COHORT)
    args=p.parse_args()
    if args.action=='run':
        for group in ([args.group] if args.group else COHORT):
            run(group)
    elif args.action=='prepare':
        prepare()
    else:
        score()
