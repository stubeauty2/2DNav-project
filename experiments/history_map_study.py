"""Run and verify the fixed route-frame memory arms with the native SatNav guidance order."""
import argparse
from collections import Counter
import getpass
import os
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

from experiments import history_ablation as ab
from experiments.history_conditional_replay import common_prefix


def complete(run, arm, plan):
    return all(ab.accepted(ab.arm_directory(run, arm)/ds/i) for ds, ids in plan['ids'].items() for i in ids)


def chain(out, plan, policies, workers, *, prior_runs=(), controls=()):
    if any(not ab.compatible(ab.read(prior/'protocol.json'),plan) for prior in prior_runs):
        raise ValueError('Source and requested cohort differ')
    for index, arm in enumerate(policies):
        if complete(out,arm,plan):
            continue
        parent = policies[index-1] if index else None
        revisions = [prior for prior in prior_runs if complete(prior,arm,plan)]
        args = SimpleNamespace(datasets=list(plan['ids']),split='development',policies=[arm],workers=workers,
                               reference=parent,chain_from=None,paired_revision=revisions,ready_only=False,
                               retry_failed_only=False,alternate_references=[*policies[:index],*controls],limit=0)
        for attempt in range(3):
            try:
                ab.run(args,out,plan)
                break
            except RuntimeError as error:
                if 'incomplete episodes' not in str(error) or attempt==2:
                    raise
                print('Retrying unfinished trajectories in',arm,flush=True)
        if not complete(out,arm,plan):
            raise ValueError('Missing verified trajectories in '+arm)


def run(root, group, workers):
    design = ab.read(root/'design.json')
    refs, maps = design['controls'], design['fixed_order']
    ref, new = (root/f'native_{kind}_{group}' for kind in ('reference','map'))
    plan = ab.protocol(ref)
    raw_ref = (root.parent/'landmark_progress/candidate_paired' if group=='diagnostic'
               else root/'reference_confirmation')
    if not complete(raw_ref,'off',plan):
        raise ValueError('Wait for the source baseline before issuing paired requests')
    if not os.environ.get('DASHSCOPE_API_KEY'):
        os.environ['DASHSCOPE_API_KEY'] = getpass.getpass('Qwen credential: ')
    chain(ref,plan,refs,workers,prior_runs=[raw_ref])
    ab.share(new,ref,refs,plan)
    chain(new,plan,maps,workers,prior_runs=[root/'map_diagnostic'] if group=='diagnostic' else [],
          controls=refs)


def copy_sources(target, source_run, arms):
    for arm in arms:
        src=ab.arm_directory(source_run,arm).parent/'source'/arm
        dest=target/'source'/arm
        if not dest.exists():
            copytree(src,dest)
        if ab.read(src/'manifest.json')!=ab.read(dest/'manifest.json'):
            raise ValueError('Frozen source differs for '+arm)


def require_proofs(run, arms, plan):
    for arm in arms:
        for ds, ids in plan['ids'].items():
            for ident in ids:
                path=ab.accepted(ab.arm_directory(run,arm)/ds/ident)
                if not path or not ab.read(path/'verified.json').get('loaded_runtime'):
                    raise ValueError('Missing runtime import attestation: '+ident+' '+arm)


def replay_legacy(root, workers):
    """Certify the previous supplemental comparison using its original answers, with network inference disabled."""
    from concurrent.futures import ProcessPoolExecutor
    import hashlib
    import time
    from experiments.history_conditional_replay import replay, replay_worker
    from navcore.io import digest, save_json
    source=root/'native_legacy_replication'
    out=root/'verified_legacy_replication'
    plan=ab.protocol(out,ab.read(source/'protocol.json')['cohort'])
    arms=list(ab.POLICIES)
    copy_sources(out,source,arms)
    data=ab.public_directory(plan)
    code=Path(ab.__file__).read_bytes()
    worker=out/'workers'/hashlib.sha256(code).hexdigest()/'history_ablation.py'
    if not worker.exists():
        worker.parent.mkdir(parents=True,exist_ok=True)
        worker.write_bytes(code)
    hashes={}
    for ds,ids in plan['ids'].items():
        hashes[ds]={i:digest(ab.read(data/ds/(i+'.json'))) for i in ids}
        save_json(out/('public-inputs-'+ds+'.json'),hashes[ds])
    for arm in arms:
        jobs=[]
        for ds,ids in plan['ids'].items():
            for i in ids:
                dest=out/arm/ds/i
                if ab.accepted(dest):
                    continue
                ref=ab.accepted(source/arm/ds/i)
                if not ref:
                    raise ValueError('Missing native source trajectory')
                if dest.exists():
                    dest=dest/('attempt-'+str(time.time_ns()))
                jobs.append((ds,i,arm,dest,ref,[],hashes[ds][i]))
        if jobs:
            with ProcessPoolExecutor(workers,initializer=replay_worker,
                                     initargs=(out/'source'/arm,worker,data)) as pool:
                for _ in pool.map(replay,jobs):
                    pass
    require_proofs(out,arms,plan)
    ab.audit(out,plan,arms,plan['ids'],'holdout')
    ab.report(out,plan,arms,'holdout',plan['ids'])


def certify(root, group, workers, readout=False, only_controls=False):
    design=ab.read(root/'design.json')
    refs,maps=design['controls'],design['fixed_order']
    warm_ref,warm_new=(root/f'native_{kind}_{group}' for kind in ('reference','map'))
    ref,new=(root/f'verified_{kind}_{group}' for kind in ('reference','map'))
    plan=ab.protocol(warm_ref)
    if not os.environ.get('DASHSCOPE_API_KEY'):
        os.environ['DASHSCOPE_API_KEY']=getpass.getpass('Qwen credential: ')
    if readout:
        if group!='diagnostic':
            raise ValueError('Readout pilot is restricted to the registered original 32')
        require_proofs(new,[maps[1]],plan)
        source=root/'source_readout_diagnostic'
        if not complete(source,maps[1],plan):
            raise ValueError('Complete the source readout pilot prefix bank first')
        out=root/'verified_source_readout'
        ab.protocol(out,plan['cohort'])
        ab.share(out,ref,refs,plan)
        copy_sources(out,source,maps[1:2])
        chain(out,plan,maps[:2],workers,prior_runs=[new,source],controls=refs)
        require_proofs(out,maps[:2],plan)
        return
    if not all(complete(warm_ref,a,plan) for a in refs):
        raise ValueError('Complete the reference prefix bank before issuing verification requests')
    banks=[(ref,warm_ref,refs)]
    if not only_controls:
        if not all(complete(warm_new,a,plan) for a in maps[1:]):
            raise ValueError('Complete the map prefix bank before issuing verification requests')
        banks.append((new,warm_new,maps[1:]))
    for target,bank,arms in banks:
        ab.protocol(target,plan['cohort'])
        copy_sources(target,bank,arms)
    earlier_ref=[root.parent/'landmark_progress/candidate_paired'] if group=='diagnostic' else []
    chain(ref,plan,refs,workers,prior_runs=[warm_ref,*earlier_ref])
    require_proofs(ref,refs,plan)
    if only_controls:
        return
    ab.share(new,ref,refs,plan)
    earlier_maps=[root/'map_diagnostic'] if group=='diagnostic' else []
    chain(new,plan,maps,workers,prior_runs=[warm_new,*earlier_maps],controls=refs)
    require_proofs(new,maps,plan)


def assess_readout(root):
    from navcore.io import save_json
    pilot=root/'verified_source_readout'
    original=root/'verified_map_diagnostic'
    plan=ab.protocol(pilot)
    arm='map_retrieval'
    require_proofs(pilot,['off',arm],plan)
    ab.audit(pilot,plan,['off',arm],plan['ids'],'development')
    ab.report(pilot,plan,['off',arm],'development',plan['ids'])
    previous=ab.read(original/'scores-development.json')
    old={(r['dataset'],r['id']):r['arms'][arm] for r in previous['episodes']}
    rows=ab.read(pilot/'scores-development.json')['episodes']
    groups={}
    for ds,ids in plan['ids'].items():
        pairs=[]
        for row in (r for r in rows if r['dataset']==ds):
            ident=row['id']
            candidate=ab.accepted(pilot/arm/ds/ident)
            common_prefix(ab.accepted(original/arm/ds/ident),candidate)
            common_prefix(ab.accepted(ab.arm_directory(pilot,'off')/ds/ident),candidate)
            pairs.append(dict(off=row['arms']['off'],original=old[ds,ident],new=row['arms'][arm]))
        groups[ds]=dict(against_off=ab.paired_counts(pairs,'off','new'),
                        against_previous_map=ab.paired_counts(pairs,'original','new'))
    prev=[v['against_previous_map'] for v in groups.values()]
    passed=(all(v['against_off']['after']>v['against_off']['before'] for v in groups.values())
            and all(r['after']>=r['before'] for r in prev) and any(r['after']>r['before'] for r in prev))
    save_json(pilot/'pilot-decision.json',dict(advance=passed,groups=groups,runtime_attested=True))
    print('Readout pilot',passed,groups,flush=True)


def readout_chain(root,group,workers):
    design=ab.read(root/'design.json')
    controls,arms=design['controls'],design['fixed_order']
    pilot=root/'verified_source_readout'
    if not ab.read(pilot/'pilot-decision.json')['advance']:
        raise ValueError('The readout pilot did not meet admission')
    plan=ab.protocol(root/f'verified_reference_{group}')
    original=root/f'verified_map_{group}'
    require_proofs(original,arms,plan)
    out=pilot if group=='diagnostic' else root/'verified_readout_confirmation'
    ab.protocol(out,plan['cohort'])
    ab.share(out,root/f'verified_reference_{group}',controls,plan)
    expected=ab.read(root/'source_readout_diagnostic/design.json')['version']
    for arm in arms[1:]:
        if ab.read(ab.freeze(out,arm)/'manifest.json')['runtime']!=expected:
            raise ValueError('Readout runtime differs from pilot')
    if not os.environ.get('DASHSCOPE_API_KEY'):
        os.environ['DASHSCOPE_API_KEY']=getpass.getpass('Qwen credential: ')
    chain(out,plan,arms,workers,prior_runs=[original,root/f'native_map_{group}'],controls=controls)
    require_proofs(out,arms,plan)


def analyze(root, group, certified=False, readout=False):
    from navcore.io import save_json
    design = ab.read(root/'design.json')
    controls, maps = design['controls'], design['fixed_order']
    prefix='verified' if certified else 'native'
    ref, new = (root/f'{prefix}_{kind}_{group}' for kind in ('reference','map'))
    original=new
    if readout:
        new=root/('verified_source_readout' if group=='diagnostic' else 'verified_readout_confirmation')
    plan = ab.protocol(ref)
    for run_root, arms in [(ref, controls),(new, maps)]:
        if certified:
            require_proofs(run_root,arms,plan)
        ab.audit(run_root,plan,arms,plan['ids'],'development')
        ab.report(run_root,plan,arms,'development',plan['ids'])
    old = ab.read(ref/'scores-development.json')
    scores = ab.read(new/'scores-development.json')
    old_rows = {(row['dataset'],row['id']): row['arms'] for row in old['episodes']}
    stats, comparisons, outcomes = {}, {}, {}
    for ds, ids in plan['ids'].items():
        samples = [r for r in scores['episodes'] if r['dataset']==ds]
        outcomes[ds] = dict(n=len(samples), map=[sum(r['arms'][a]['success'] for r in samples) for a in maps],
                            landmark=[sum(old_rows[ds,r['id']][a]['success'] for r in samples) for a in controls])
        for idx,(arm,control) in enumerate(zip(maps[1:],controls[1:]),1):
            counts = Counter()
            for row in samples:
                ident = row['id']
                trajectory = ab.accepted(ab.arm_directory(new,arm)/ds/ident)
                trace = ab.read(trajectory/'trace.json')
                events = trace['events']
                queries = [e for e in events if e['kind']=='history_route_map']
                if queries:
                    counts['queried_episodes'] += 1
                virtual = {e['map_view_id'] for e in queries}
                delivered = set(trace['delivered_view_ids'])
                native = {v['view_id'] for v in trace['views'] if v['source']!='memory_map'}
                assert not trace['final'] or trace['final']['view_id'] not in virtual
                counts['queries'] += len(queries)
                for e in queries:
                    proposal = e['transferred']
                    if not proposal:
                        continue
                    counts['transferred_'+proposal['action']] += 1
                    if proposal['action']=='locate':
                        assert proposal['view_id'] in set(e['sources']) & delivered & native
                if ds=='SatNav':
                    sat=ab.read(ab.public_directory(plan)/ds/(ident+'.json'))['sat']
                    if sat.get('ray') or sat.get('route'):
                        assert not any(e['kind'] in ('uncertain_prior_search','prior_early_candidate_deferred') for e in events)
                        counts['native_explicit_or_ray'] += 1
                checks=[('previous',new,maps[idx-1]),('landmark',ref,control)]
                if readout:
                    checks.append(('original_map',original,arm))
                for label, other_root, other in checks:
                    other_path=ab.accepted(ab.arm_directory(other_root,other)/ds/ident)
                    counts[label+'_'+common_prefix(other_path,trajectory)] += 1
            stats[ds+'/'+arm] = dict(counts)
            pairs = [dict(before=old_rows[ds,r['id']][control],after=r['arms'][arm]) for r in samples]
            comparisons[ds+'/'+arm]=ab.paired_counts(pairs,'before','after')
    result=dict(outcomes=outcomes, against_landmark=comparisons, actions_and_prefixes=stats, runtime_attested=certified,
                successive=scores['summary'])
    kind='readout-' if readout else '' if certified else 'preview-'
    save_json(root/(kind+group+'-results.json'),result)
    print(outcomes,flush=True)


def decision(root,readout=False):
    from navcore.io import save_json
    prefix='readout-' if readout else ''
    original, independent = (ab.read(root/(prefix+name+'-results.json')) for name in ('diagnostic','confirmation'))
    if not all(run.get('runtime_attested') for run in (original,independent)):
        raise ValueError('Only verified frozen runtime executions may determine admission')
    checks={}
    for ds,row in independent['outcomes'].items():
        values = row['map']
        checks[ds]=dict(standalone_above_baseline=values[1]>values[0],
                        full_at_least_landmark=values[-1]>=row['landmark'][-1],
                        monotonic=all(b>=a for a,b in zip(values,values[1:])),
                        four_strict_increments=all(b>a for a,b in zip(values,values[1:])))
        if readout:
            first=ab.read(root/'confirmation-results.json')['outcomes'][ds]['map']
            checks[ds]['full_at_least_original_map']=values[-1]>=first[-1]
    advance=all(row['standalone_above_baseline'] and row['full_at_least_landmark'] and row['monotonic']
                for row in checks.values())
    if readout:
        advance=advance and all(r['full_at_least_original_map'] for r in checks.values())
    result=dict(criterion='original prospective design evaluated on native-guidance confirmation',
                diagnostic=original['outcomes'],confirmation=independent['outcomes'],conditions=checks,
                advance_to_official=advance,four_strict_on_confirmation=all(row['four_strict_increments'] for row in checks.values()))
    save_json(root/(prefix+'development-decision.json'),result)
    print(result,flush=True)


def response_origins(root):
    """Count distinct provider responses used by each verified cumulative comparison."""
    from functools import lru_cache
    import json
    from navcore.io import save_json
    design=ab.read(root/'design.json')
    groups={}

    @lru_cache(maxsize=None)
    def wire(folder):
        return {int(r['index']) for line in (folder/'wire.jsonl').read_text().splitlines()
                if (r:=json.loads(line))['model']==ab.MODEL and r['http']==200}

    @lru_cache(maxsize=None)
    def origin(path):
        record=ab.read(path)
        if record['status']!='ok' or record['model']!=ab.MODEL:
            raise ValueError('Unverified model answer in '+str(path))
        if not record.get('prefix_replayed'):
            if int(path.stem) not in wire(path.parent.parent):
                raise ValueError('Missing original successful provider receipt for '+str(path))
            return path
        parent=Path(record['prefix_source'])
        if ab.source_digest(parent)!=record['prefix_source_sha256']:
            raise ValueError('Recorded parent response changed')
        return origin(parent)

    for group in ('diagnostic','confirmation'):
        for name,out in [('map',root/f'verified_map_{group}'),
                         ('source_readout',root/('verified_source_readout' if group=='diagnostic' else 'verified_readout_confirmation'))]:
            plan=ab.protocol(out)
            for ds,ids in plan['ids'].items():
                sources=set()
                logical=live=0
                for arm in design['fixed_order']:
                    for ident in ids:
                        folder=ab.accepted(ab.arm_directory(out,arm)/ds/ident)
                        receipt=ab.read(folder/'verified.json')
                        if not receipt.get('loaded_runtime'):
                            raise ValueError('Unaudited trajectory')
                        files=sorted((folder/'requests').glob('[0-9]*.json'))
                        sources.update(origin(f) for f in files)
                        logical+=len(files)
                        live+=receipt['live']
                groups['/'.join((group,name,ds))]=dict(trajectories=len(ids)*5,logical_requests=logical,
                                                       distinct_provider_responses=len(sources),
                                                       live_in_verified_execution=live)
    save_json(root/'response-origins.json',dict(model=ab.MODEL,groups=groups,
              scope='Navigation decisions and reviews in the five cumulative arms. Each ultimate response '
                    'links to a successful provider receipt; counts may overlap across algorithm versions. '
                    'Initialization, failed attempts and unused exploratory requests are outside this count.'))
    print(groups)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['run','response-origins','replay-legacy','certify','certify-controls','certify-readout','assess-readout','readout-chain',
                                         'analyze','analyze-verified','analyze-readout','decision','readout-decision'])
    parser.add_argument('--root',type=Path,default=Path('out/history_components_flash/route_frame_memory'))
    parser.add_argument('--group',choices=['diagnostic','confirmation'],default='confirmation')
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    root=args.root.resolve()
    if args.action=='run':
        run(root,args.group,args.workers)
    elif args.action=='response-origins':
        response_origins(root)
    elif args.action=='replay-legacy':
        replay_legacy(root,args.workers)
    elif args.action in ('certify','certify-controls','certify-readout'):
        certify(root,args.group,args.workers,readout=args.action=='certify-readout',only_controls=args.action=='certify-controls')
    elif args.action=='assess-readout':
        assess_readout(root)
    elif args.action=='readout-chain':
        readout_chain(root,args.group,args.workers)
    elif args.action in ('analyze','analyze-verified','analyze-readout'):
        analyze(root,args.group,certified=args.action!='analyze',readout=args.action=='analyze-readout')
    else:
        decision(root,readout=args.action=='readout-decision')
