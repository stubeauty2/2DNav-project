"""Fresh, paired Flash navigation with dataset-specific history components."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time

from experiments import baseline_stability as baseline
from experiments.baseline_equivalence import score
from navcore.history import history_policy
from navcore.io import digest, load_json, read_jsonl, replace_retry, save_json
from navcore.runtime import ROOT, runtime_hash, snapshot_sources
from navcore.transport import MODEL, SEED


ARMS = ('off', 'retrieval', 'correction', 'viewpoint', 'registration')
DRIVERS = ('adapted_history_study.py', 'baseline_stability.py', 'baseline_equivalence.py')
DEFAULT = ROOT/'out/adapted_history_flash_20261202'


def study_policies():
    policies = {}
    for dataset, retrieval, correction in (
        ('AVDN', 'transition_retrieval', 'branch_correction'),
        ('CityNav', 'reference_extent_retrieval', 'branch_correction'),
        ('SatNav', 'route_phase_retrieval', 'route_correction+resume_search'),
    ):
        parts = [retrieval, correction, 'information_frontier', 'instance_registration']
        policies[dataset] = dict(zip(ARMS, ['off'] + [history_policy('+'.join(parts[:i])) for i in range(1,5)]))
    return policies


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root):
    if (root/'protocol.json').exists():
        raise ValueError('Protocol is already frozen')
    old = baseline.DEFAULT_ROOT
    ref = load_json(old/'protocol.json')
    cohort = old.parent/'development/cohort'
    panel_manifest = load_json(cohort/'manifest.json')
    id_sets = {'formal': ref['ids']}
    for name in ('development','holdout'):
        id_sets[name] = {'CityNav': sorted(i for i,row in panel_manifest['hashes']['CityNav'].items() if row['panel']==name)}
        assert len(id_sets[name]['CityNav']) == 32
    hashes, truths = {ds:{} for ds in baseline.DATASETS}, {ds:{} for ds in baseline.DATASETS}
    for name, datasets in id_sets.items():
        for ds, ids in datasets.items():
            source = old if name == 'formal' else cohort/name
            for ident in ids:
                if ident in hashes[ds]:
                    raise ValueError('An episode appears in two panels')
                for dest, records in (('raw', hashes), ('scoring', truths)):
                    rel = Path(dest)/ds/(ident+'.json')
                    value = load_json(source/rel)
                    if name == 'formal':
                        expected = ref['raw_hashes' if dest=='raw' else 'truth_hashes'][ds][ident]
                    else:
                        expected = panel_manifest['hashes'][ds][ident]['public_sha256' if dest=='raw' else 'truth_sha256']
                    if digest(value) != expected:
                        raise ValueError(f'Changed input {name}/{rel}')
                    records[ds][ident] = expected
                    save_json(root/rel, value)
    training = load_json(old/'training-prior.json')
    assert digest(training) == ref['training_sha256']
    save_json(root/'training-prior.json', training)
    src = root/'source'
    snapshot_sources(src, *baseline.DATASETS)
    programs = src/'experiments'
    programs.mkdir(parents=True,exist_ok=True)
    for name in DRIVERS:
        shutil.copyfile(ROOT/'experiments'/name, programs/name)
    plan = dict(panels=id_sets, arms=ARMS, panel_arms=dict(formal=ARMS,development=[ARMS[0],ARMS[-1]],
                holdout=[ARMS[0],ARMS[-1]]), policies=study_policies(), model=MODEL, seed=SEED,
                roles=ref['roles'], temperature=0, top_k=1, independent_answers=True, repetitions=1,
                metrics=ref['metrics'], maxima=ref['maxima'], target_evidence='active', evidence_memory='off',
                adapted=True, datasets=str((ROOT/'datasets').resolve()), runtime_sha256=runtime_hash(*baseline.DATASETS),
                driver_hashes={name:file_sha(programs/name) for name in DRIVERS},
                raw_hashes=hashes, truth_hashes=truths, training_sha256=digest(training),
                primary_pair=['off','registration'], secondary_pairs=list(zip(ARMS,ARMS[1:])),
                comparison='One fresh full run per arm. Score the same instructions, including zero-final failures. '
                           'Report absolute SR, gains, losses, signed differences and paired uncertainty. '
                           'All five settings share the same base adapter, prompts, evidence, limits and initial request. '
                           'The formal standard sets have been examined in earlier studies. The two CityNav '
                           'validation panels use separate maps disjoint from the 500 formal items. '
                           'No formal score is used to select a revision of this frozen protocol.')
    save_json(root/'protocol.json',plan)


def verify_driver(root):
    plan = load_json(root/'protocol.json')
    for name, expected in plan['driver_hashes'].items():
        if file_sha(root/'source/experiments'/name) != expected:
            raise RuntimeError('Original experiment snapshot changed')
    revision_path = root/'audit-revision.json'
    hashes = plan['driver_hashes']
    if revision_path.is_file():
        revision = load_json(revision_path)
        if revision['original_driver_hashes'] != hashes or revision['inference_sha256'] != plan['runtime_sha256']:
            raise RuntimeError('Audit revision belongs to another experiment')
        hashes = revision['driver_hashes']
        if any(file_sha(root/'audit-source/experiments'/name)!=value for name,value in hashes.items()):
            raise RuntimeError('Recorded audit revision changed')
    incident = root/'service-incident'
    if (incident/'recovery-revision.json').is_file():
        revision = load_json(incident/'recovery-revision.json')
        if (revision['parent_driver_hashes']!=hashes or revision['inference_sha256']!=plan['runtime_sha256']
                or file_sha(incident/'manifest.json')!=revision['incident_manifest_sha256']):
            raise RuntimeError('Service recovery does not match its recorded inputs')
        hashes = revision['driver_hashes']
        if any(file_sha(incident/'source/experiments'/name)!=v for name,v in hashes.items()):
            raise RuntimeError('Recorded recovery driver changed')
    for name, expected in hashes.items():
        if file_sha(Path(__file__).resolve().parent/name) != expected:
            raise RuntimeError('Launch the matching frozen experiment driver')
    return plan


def service_exclusions(root):
    path = root/'service-incident/manifest.json'
    if not path.is_file():
        return {}
    record = load_json(path)
    return {rel:entry['original_receipt']['directory'] for rel,entry in record['affected'].items()}


def pending_flight(root, job, exclusions):
    panel, ds, ident, arm = job
    rel = f'{panel}/{arm}/{ds}/{ident}'
    receipt = root/rel/'accepted.json'
    return not receipt.is_file() or rel in exclusions and load_json(receipt)['directory']==exclusions[rel]


def account_blocked(root):
    folder = root/'service-incident'
    block, restored = folder/'account-blocked.json',folder/'account-restored.json'
    return block.is_file() and (not restored.is_file() or block.stat().st_mtime_ns>=restored.stat().st_mtime_ns)


def record_account_block(root, details):
    path = root/'service-incident/account-blocked.json'
    path.parent.mkdir(exist_ok=True)
    # Several independent requests can hit the same account outage at once.
    temp = path.with_name(f'block-{os.getpid()}-{time.time_ns()}.tmp')
    temp.write_text(json.dumps(details),encoding='utf8')
    replace_retry(temp,path)


def service_error(response):
    try:
        body = response.json()
    except (ValueError,OSError):
        body = {}
    details = (body.get('error') or body) if isinstance(body,dict) else {}
    code = str(details.get('code') or details.get('type') or 'unknown') if isinstance(details,dict) else 'unknown'
    if (not code or len(code)>100 or code.lower().startswith('sk-')
            or not all(c.isalnum() or c in '._-' for c in code)):
        code = 'unknown'
    blocked = response.status_code in (401,402) or code.lower() in {
        'arrearage','invalidapikey','invalid_api_key','insufficientbalance','insufficient_balance'}
    return dict(http=response.status_code,code=code),blocked


def note_interrupted(folder, details):
    path = folder/'provider-interruption.json'
    if not path.exists():
        save_json(path,details)


def worker(root):
    global flight_plan, study, excluded_attempts, current_folder
    study = root
    verify_driver(root)
    excluded_attempts, current_folder = service_exclusions(root),None
    baseline.initialize_worker(root)
    flight_plan = load_json(root/'protocol.json')
    # When the configured proxy loses a connection, the existing retry can use the direct route.
    from navcore.transport import DEFAULT_URL
    import requests
    send = requests.Session.send
    direct = False

    def connect(session, prepared, **kwargs):
        nonlocal direct
        if prepared.url != DEFAULT_URL:
            return send(session,prepared,**kwargs)
        if account_blocked(root):
            if current_folder is not None:
                note_interrupted(current_folder,dict(reason='provider_account_block',sent=False))
            raise RuntimeError('Provider account unavailable. Confirm service recovery before resuming.')
        if direct:
            kwargs['proxies'] = {}
        try:
            response = send(session,prepared,**kwargs)
        except requests.ConnectionError:
            direct = not direct
            raise
        direct = False
        if 400<=response.status_code<500:
            details,blocked = service_error(response)
            details.update(time_ns=time.time_ns())
            if current_folder is not None:
                with (current_folder/'service-errors.jsonl').open('a',encoding='utf8') as journal:
                    journal.write(json.dumps(details)+'\n')
            if blocked:
                record_account_block(root,details)
                if current_folder is not None:
                    note_interrupted(current_folder,dict(reason='provider_account_block',sent=True,**details))
            # The native transport still records the actual HTTP status and request hash.
        return response

    requests.Session.send = connect


def request_groups(wire):
    groups = []
    for row in wire:
        if row['attempt'] == 1:
            groups.append([])
        assert groups and row['attempt'] == len(groups[-1])+1
        groups[-1].append(row)
    return groups


def audit_flight(folder, result):
    if (folder/'provider-interruption.json').is_file():
        raise RuntimeError('Provider account unavailable during this attempt')
    try:
        return baseline.audit_episode(folder,result)
    except (AssertionError, RuntimeError):
        wire = read_jsonl(folder/'wire.jsonl')
        groups = request_groups(wire)
        last = [g[-1] for g in groups]
        if any(w['attempt']==5 and not w.get('response_sha256')
               and (w.get('transport_error') or w.get('http') in (429,500,502,503,504)) for w in last):
            raise RuntimeError('Online transport exhausted its retry allowance')
        if not any(w.get('http')==400 for w in last):
            raise
    # A rejected POST counts as an attempted action. It supplies no model text.
    # Account for every returned answer in order, including attempts after a denial.
    assert len({w['id'] for w in wire})==len(wire) and all(w['model']==MODEL for w in wire)
    replies = [w for w in wire if w.get('response_sha256')]
    assert [w['index'] for w in replies] == list(range(len(replies)))
    for group in groups:
        w = group[-1]
        assert all(x['phase']==w['phase'] and not x.get('response_sha256') for x in group[:-1])
        assert w['phase'] in ('initialization','navigation') and w.get('request_sha256')
        assert (w['seed'],w['temperature'],w['top_k'])==(SEED,0,1)
        assert (w['http']==200 and w.get('response_sha256')) or (w['http']==400 and not w.get('response_sha256'))
    init = [w for w in last if w['phase']=='initialization']
    nav = [w for w in last if w['phase']=='navigation']
    assert init and last==init+nav
    assert Counter(w['response_sha256'] for w in init if w['http']==200) == Counter(
        digest(load_json(p)) for p in (folder/'initialization').glob('*-[0-9].json'))
    logs = [load_json(p) for p in sorted((folder/'navigation/requests').glob('[0-9]*.json'))]
    assert len(nav)==len(logs)==result['model_requests']
    for log, w in zip(logs,nav):
        assert log['model']==MODEL and not log.get('prefix_replayed')
        if w['http']==200:
            assert log['status']=='ok' and digest(log['response'])==w['response_sha256']
        else:
            assert log['status']=='api_error' and log.get('error')=='RuntimeError' and 'response' not in log
    if result['termination']!='initialization_failure':
        assert logs and result['tool_capabilities']==dict(sam3='available',dino='available',locate_anything='unavailable')
        if any(t['status']=='error' for t in result['tool_calls']):
            raise RuntimeError('Perception tool failed')
    return dict(init=sum(w['http']==200 for w in init), nav=sum(w['http']==200 for w in nav),
                first_request=init[0]['request_sha256'],first_answer=init[0].get('text_sha256'),
                http_attempts=len(wire),replayed=0,initialization_http_400=sum(w['http']==400 for w in init),
                navigation_http_400=sum(w['http']==400 for w in nav))


def flight(job):
    global current_folder
    panel, ds, ident, arm = job
    base = study/panel/arm/ds/ident
    policy = flight_plan['policies'][ds][arm]
    if not pending_flight(study,job,excluded_attempts):
        return
    if account_blocked(study):
        raise RuntimeError('Provider account unavailable. Confirm service recovery before resuming.')
    raw = load_json(study/'raw'/ds/(ident+'.json'))
    if digest(raw) != baseline.public_hashes[ds][ident]:
        raise ValueError('Changed public input')
    # Recover a complete result whose audit was interrupted. Every incomplete flight remains on disk.
    for path in sorted(base.glob('run-*/result.json')):
        if (path.parent.name==excluded_attempts.get(base.relative_to(study).as_posix())
                or (path.parent/'provider-interruption.json').is_file()):
            continue
        result = load_json(path)
        try:
            receipt = audit_flight(path.parent,result)
        except RuntimeError as exc:
            if str(exc) not in ('Online transport exhausted its retry allowance','Perception tool failed'):
                raise
            save_json(path.parent/'infrastructure-exclusion.json',dict(reason=str(exc)))
            continue
        save_json(base/'accepted.json',dict(directory=path.parent.name,policy=policy,**receipt))
        return
    folder = base/f'run-{time.time_ns()}'
    current_folder = folder
    try:
        result = baseline.run_baseline(ds,ident,raw,folder,Path(flight_plan['datasets']),baseline.training,
                                       os.environ['DASHSCOPE_API_KEY'],history=policy,adapted=True)
    except RuntimeError as exc:
        if (folder/'provider-interruption.json').is_file():
            raise RuntimeError('Provider account unavailable during this attempt') from exc
        if str(exc)!='Online inference returned HTTP 400' or (folder/'initialized.json').exists():
            raise
        wire = read_jsonl(folder/'wire.jsonl')
        assert all(w['phase']=='initialization' for w in wire) and wire[-1].get('http')==400
        result = dict(episode_id=ident,termination='initialization_failure',stage='initialization_http_400',
                      final=None,actual_stop_xy_m=None,model_requests=0)
        save_json(folder/'result.json',result)
    finally:
        current_folder = None
    receipt = audit_flight(folder,result)
    save_json(base/'accepted.json',dict(directory=folder.name,policy=policy,**receipt))


def jobs_for(plan, panel):
    jobs = [(panel,ds,i,arm) for ds,ids in plan['panels'][panel].items() for i in ids for arm in plan['panel_arms'][panel]]
    return sorted(jobs,key=lambda j:hashlib.sha256('/'.join(j).encode()).digest())


def remaining_jobs(root,plan,panel):
    exclusions = service_exclusions(root)
    return [job for job in jobs_for(plan,panel) if pending_flight(root,job,exclusions)]


def status(root,panel):
    plan = verify_driver(root)
    counts = Counter(job[1] for job in remaining_jobs(root,plan,panel))
    datasets = {}
    for ds,ids in plan['panels'][panel].items():
        planned = len(ids)*len(plan['panel_arms'][panel])
        datasets[ds] = dict(planned=planned,accepted=planned-counts[ds],pending=counts[ds])
    return dict(panel=panel,datasets=datasets,account_blocked=account_blocked(root))


def run(root, panel, workers):
    plan = verify_driver(root)
    jobs = remaining_jobs(root,plan,panel)
    if not jobs:
        return
    if account_blocked(root):
        raise RuntimeError('Provider account unavailable. Confirm service recovery before resuming.')
    key = os.environ.get('DASHSCOPE_API_KEY') or getpass.getpass('Qwen credential: ')
    if not key:
        raise ValueError('Missing Qwen credential')
    os.environ.update(DASHSCOPE_API_KEY=key,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    pending = iter(jobs)
    attempts = Counter()
    done = 0
    print('Starting',panel,len(jobs),'fresh flights, workers',workers,flush=True)
    with ProcessPoolExecutor(workers,initializer=worker,initargs=(root,)) as pool:
        active = {}
        def submit():
            if account_blocked(root):
                return
            job = next(pending,None)
            if job is not None:
                active[pool.submit(flight,job)] = job
        for _ in range(min(workers,len(jobs))):
            submit()
        while active:
            finished,_ = wait(active,return_when=FIRST_COMPLETED)
            for future in finished:
                job = active.pop(future)
                try:
                    future.result()
                except Exception as exc:
                    detail = str(exc).replace(key,'[redacted]')
                    with (root/'errors.jsonl').open('a',encoding='utf8') as log:
                        log.write(json.dumps(dict(job=job,error=type(exc).__name__,detail=detail[:400]))+'\n')
                    attempts[job] += 1
                    if attempts[job] <= 2 and any(t in detail for t in ('transport exhausted','Perception tool failed','requires both local')):
                        active[pool.submit(flight,job)] = job
                        continue
                    raise
                done += 1
                if done <= 5 or done%20 == 0 or done == len(jobs):
                    print(panel,done,'/',len(jobs),flush=True)
                submit()
    if account_blocked(root):
        raise RuntimeError('Provider account unavailable. Remaining flights are pending.')


def paired(rows,left,right):
    import numpy as np
    differences = [int(r[right]['success'])-int(r[left]['success']) for r in rows]
    gained, lost, n = differences.count(1), differences.count(-1), len(rows)
    k = gained+lost
    p = min(1., 2*sum(math.comb(k,i) for i in range(min(gained,lost)+1))/2**k)
    # Resample paired task outcomes, keeping wins, ties and losses together by instruction.
    rng = np.random.default_rng(SEED)
    samples = rng.multinomial(n,[gained/n,lost/n,(n-k)/n],size=20000)
    ci = np.quantile((samples[:,0]-samples[:,1])*100/n,[.025,.975]).tolist()
    return dict(before=left,after=right,paired=n,gained=gained,lost=lost,delta_pp=(gained-lost)*100/n,
                paired_bootstrap_ci95_pp=ci,exact_mcnemar_p=p)


def report(root, panel):
    plan = verify_driver(root)
    remaining = len(remaining_jobs(root,plan,panel))
    if remaining:
        raise RuntimeError(f'{remaining} {panel} flights still need independent online answers')
    output, wires = {}, set()
    for ds,ids in plan['panels'][panel].items():
        arms = plan['panel_arms'][panel]
        rows = []
        for ident in ids:
            truth = load_json(root/'scoring'/ds/(ident+'.json'))
            assert digest(truth) == plan['truth_hashes'][ds][ident]
            row, initial = {}, set()
            for arm in arms:
                base = root/panel/arm/ds/ident
                receipt = load_json(base/'accepted.json')
                folder = base/receipt['directory']
                result = load_json(folder/'result.json')
                audited = audit_flight(folder,result)
                assert result['episode_id']==ident and receipt['policy']==plan['policies'][ds][arm]
                assert all(receipt[k]==v for k,v in audited.items())
                initial.add(receipt['first_request'])
                ids_on_wire = {r['id'] for r in read_jsonl(folder/'wire.jsonl')}
                if not wires.isdisjoint(ids_on_wire):
                    raise ValueError('A request was shared by two flights')
                wires.update(ids_on_wire)
                value, success = score(ds,result,truth)
                trace = folder/'navigation/trace.json'
                events = load_json(trace)['events'] if trace.exists() else []
                history = Counter(e['kind'] for e in events if e['kind'].startswith('history_'))
                row[arm] = dict(value=value,success=bool(success),history_events=dict(history),
                                terminal=result['termination'],initialization=receipt['init'],navigation=receipt['nav'],
                                denied_requests=receipt.get('initialization_http_400',0)+receipt.get('navigation_http_400',0))
            assert len(initial)==1
            rows.append(dict(id=ident,**row))
        pairs = [(arms[0],arms[-1])]
        if len(arms)>2:
            pairs.extend(zip(arms,arms[1:]))
        totals = {arm:sum(r[arm]['success'] for r in rows) for arm in arms}
        output[ds] = dict(n=len(rows),successes=totals,rates={k:100*v/len(rows) for k,v in totals.items()},
                          comparisons=[paired(rows,a,b) for a,b in pairs],rows=rows)
    save_json(root/panel/'report.json',dict(datasets=output,unique_http_attempts=len(wires),replayed=0))
    print({ds:s['successes'] for ds,s in output.items()},flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=('prepare','run','report','status'))
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--panel',choices=('development','holdout','formal'),default='formal')
    p.add_argument('--workers',type=int,default=14)
    args = p.parse_args()
    root = args.root.resolve()
    if args.command == 'prepare':
        prepare(root)
    elif args.command == 'run':
        run(root,args.panel,args.workers)
    elif args.command == 'status':
        print(json.dumps(status(root,args.panel),indent=2))
    else:
        report(root,args.panel)


if __name__ == '__main__':
    main()
