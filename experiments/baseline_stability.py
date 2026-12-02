"""Repeat the complete history-off benchmark with independent live requests."""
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

from navcore.io import digest, load_json, read_jsonl, save_json
from navcore.transport import MODEL, SEED
from navcore.runtime import ROOT as REPO, runtime_hash, snapshot_sources


DATASETS = ('AVDN', 'CityNav', 'SatNav')
SIZES = dict(AVDN=432, CityNav=500, SatNav=100)
FLOORS = dict(AVDN=79, CityNav=144, SatNav=44)
DEFAULT_ROOT = REPO/'out/baseline_flash_stability/v1'
REFERENCE = REPO/'out/info_flash_full'
CITY = REPO/'out/full_online_evidence_20261127/inputs/CityNav'
TRUTH = REPO/'out/target_evidence_20261127/scoring'


def prepare(root):
    if (root/'protocol.json').exists():
        raise ValueError('Protocol already frozen')
    ids = load_json(REFERENCE/'protocol.json')['ids']
    ids['CityNav'] = sorted(p.stem for p in CITY.glob('*.json'))
    raw_hashes = load_json(REFERENCE/'public-hashes.json')
    raw_hashes['CityNav'] = {}
    truth_hashes = {}
    for dataset in DATASETS:
        assert len(set(ids[dataset])) == len(ids[dataset]) == SIZES[dataset]
        truth_hashes[dataset] = {}
        for ident in ids[dataset]:
            filename = ident + '.json'
            if dataset == 'CityNav':
                old = load_json(CITY/filename)
                ep = old['episode']
                raw = dict(agent=ep['agent_input'], environment=ep['environment'], catalog=old['catalog'])
                raw_hashes[dataset][ident] = digest(raw)
            else:
                raw = load_json(REFERENCE/'raw'/dataset/filename)
            assert digest(raw) == raw_hashes[dataset][ident]
            save_json(root/'raw'/dataset/filename, raw)
            truth = load_json(TRUTH/dataset/filename)['truth']
            save_json(root/'scoring'/dataset/filename, truth)
            truth_hashes[dataset][ident] = digest(truth)
    training = load_json(REFERENCE/'training-text-prior.json')
    save_json(root/'training-prior.json', training)
    src = root/'source'
    snapshot_sources(src, *DATASETS)
    (src/'experiments').mkdir(exist_ok=True)
    shutil.copyfile(__file__, src/'experiments/baseline_stability.py')
    plan = dict(ids=ids, sizes=SIZES, model=MODEL, roles=['initialization','decision','evidence','review'],
                temperature=0, top_k=1, seed=SEED, history='off', evidence_memory='off', target_evidence='active',
                fresh_model_answers=True, repetitions=2, max_range_pp=2, minimum_successes=FLOORS,
                baseline_reference=dict(AVDN='best previous fresh 3.7 Flash history-off repeat',
                                        SatNav='best previous fresh 3.7 Flash history-off repeat',
                                        CityNav='previous 144/500 history-off control, 3.7 Plus decision, prepared init and some prefix reuse'),
                satnav_numeric_route_guard=True, maxima=dict(AVDN=[12,48], CityNav=[12,48], SatNav=[18,72]),
                metrics=dict(AVDN='final IoU > 0.4',CityNav='submitted target center distance <= 20 m',
                             SatNav='confirmed physical stop distance <= 30 m'),
                protocol='New launch and live initialization for every trajectory. Both predeclared repeats scored in full. '
                         'Transport errors are separated and recorded. Valid model failures count. No per-score reruns.',
                raw_hashes=raw_hashes, truth_hashes=truth_hashes, training_sha256=digest(training),
                runtime_sha256=runtime_hash(*DATASETS), driver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save_json(root/'protocol.json', plan)


def initialize_worker(root):
    global study, training, public_hashes, run_baseline
    study = root
    source = (root/'source').resolve()
    sys.path.insert(0,str(source))
    for name in list(sys.modules):
        if name.split('.')[0] in (*DATASETS,'navcore'):
            del sys.modules[name]
    from navcore.runner import run_baseline_episode
    from navcore.runtime import runtime_hash as frozen_hash
    from PIL import Image

    plan = load_json(root/'protocol.json')
    if frozen_hash(*DATASETS) != plan['runtime_sha256']:
        raise ValueError('Frozen source differs from protocol')
    assert Path(sys.modules['navcore.runner'].__file__).resolve().is_relative_to(source)
    Image.MAX_IMAGE_PIXELS = None
    training = load_json(root/'training-prior.json')
    assert digest(training) == plan['training_sha256']
    public_hashes = plan['raw_hashes']
    run_baseline = run_baseline_episode


def audit_episode(folder, result):
    wire = read_jsonl(folder/'wire.jsonl')
    replies = [r for r in wire if r.get('http') == 200 and r.get('response_sha256')]
    assert len({r['id'] for r in wire}) == len(wire)
    assert all(r['model'] == MODEL for r in wire)
    assert all((r['seed'], r['temperature'], r['top_k']) == (SEED, 0, 1) for r in replies)
    assert [r['index'] for r in replies] == list(range(len(replies)))
    init = [r for r in replies if r['phase'] == 'initialization']
    nav = [r for r in replies if r['phase'] == 'navigation']
    assert init and Counter(r['response_sha256'] for r in init) == Counter(
        digest(load_json(p)) for p in (folder/'initialization').glob('*-[0-9].json'))
    logs = [load_json(p) for p in sorted((folder/'navigation/requests').glob('[0-9]*.json'))]
    assert len(nav) == len(logs) == result['model_requests']
    for log, reply in zip(logs, nav):
        if log['status'] != 'ok' or log.get('prefix_replayed') or log['model'] != MODEL:
            raise RuntimeError('Missing independent navigation response')
        assert digest(log['response']) == reply['response_sha256']
    if result['termination'] != 'initialization_failure':
        assert logs and result['tool_capabilities'] == dict(sam3='available',dino='available',locate_anything='unavailable')
        errors = [tool for tool in result['tool_calls'] if tool['status'] == 'error']
        if errors:
            raise RuntimeError('Perception tool failed')
    return dict(init=len(init), nav=len(nav), first_request=init[0]['request_sha256'],
                first_answer=init[0]['text_sha256'], http_attempts=len(wire), replayed=0)


def episode(job):
    dataset, ident, repeat = job
    base = study/f'repeat-{repeat}'/dataset/ident
    raw = load_json(study/'raw'/dataset/(ident+'.json'))
    if digest(raw) != public_hashes[dataset][ident]:
        raise ValueError('Public input changed')
    # Recover a completed trajectory after an interrupted audit without rerunning the agent.
    for existing in sorted(base.glob('run-*/result.json')):
        folder = existing.parent
        prior = load_json(existing)
        try:
            receipt = audit_episode(folder, prior)
        except (AssertionError, RuntimeError):
            continue
        save_json(base/'accepted.json', dict(directory=folder.name, terminal=prior['termination'], **receipt))
        return job
    folder = base/f'run-{time.time_ns()}'
    result = run_baseline(dataset,ident,raw,folder,REPO/'datasets',training,os.environ['DASHSCOPE_API_KEY'])
    receipt = audit_episode(folder,result)
    save_json(base/'accepted.json', dict(directory=folder.name, terminal=result['termination'], **receipt))
    return job


def run(root, workers, pilot):
    plan = load_json(root/'protocol.json')
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != plan['driver_sha256']:
        raise RuntimeError('Launch the driver stored with the frozen source')
    key = os.environ.get('DASHSCOPE_API_KEY') or getpass.getpass('Qwen credential: ')
    if not key:
        raise ValueError('A Qwen credential is required')
    os.environ['DASHSCOPE_API_KEY'] = key
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    jobs = []
    for ds in DATASETS:
        ids = plan['ids'][ds][:1] if pilot else plan['ids'][ds]
        for ident in ids:
            for repeat in (1,2):
                if not (root/f'repeat-{repeat}'/ds/ident/'accepted.json').exists():
                    jobs.append((ds,ident,repeat))
    # Interleave replicas, keep the public order independent of target values or earlier outcomes.
    jobs.sort(key=lambda j:hashlib.sha256(('/'.join(map(str,j))).encode()).digest())
    pending = iter(jobs)
    retries = Counter()
    with ProcessPoolExecutor(workers, initializer=initialize_worker, initargs=(root,)) as pool:
        active = {}
        def submit():
            job = next(pending,None)
            if job:
                active[pool.submit(episode,job)] = job
        for _ in range(min(workers,len(jobs))):
            submit()
        n = 0
        while active:
            done,_ = wait(active,return_when=FIRST_COMPLETED)
            for f in done:
                job = active.pop(f)
                try:
                    f.result()
                except Exception as exc:
                    with (root/'errors.jsonl').open('a',encoding='utf8') as log:
                        log.write(json.dumps(dict(job=job,error=type(exc).__name__,detail=str(exc).replace(key,'[redacted]')[:300]))+'\n')
                    retries[job] += 1
                    if retries[job] <= 2 and not isinstance(exc, (FileNotFoundError, ImportError, NameError, TypeError)) and not any(
                            str(status) in str(exc) for status in (401, 402, 403)):
                        active[pool.submit(episode,job)] = job
                        continue
                    raise
                n += 1
                print(n,len(jobs),*job,flush=True)
                submit()


def report(root):
    from navcore.evaluate import iou
    from navcore.metrics import avdn_success

    plan = load_json(root/'protocol.json')
    report = {}
    calls = set()
    for ds in DATASETS:
        rows = []
        for ident in plan['ids'][ds]:
            truth = load_json(root/'scoring'/ds/(ident+'.json'))
            assert digest(truth) == plan['truth_hashes'][ds][ident]
            pair = []
            for repeat in (1,2):
                base = root/f'repeat-{repeat}'/ds/ident
                receipt = load_json(base/'accepted.json')
                folder = base/receipt['directory']
                result = load_json(folder/'result.json')
                checked = audit_episode(folder,result)
                assert all(receipt[k] == v for k,v in checked.items())
                assert result['episode_id'] == ident
                wires = [r['id'] for r in read_jsonl(folder/'wire.jsonl')]
                if not calls.isdisjoint(wires):
                    raise ValueError('Two trajectories share an HTTP call')
                calls.update(wires)
                final = result['final']
                value = None
                if ds == 'AVDN':
                    value = iou(final['evaluation_polygon_xy_m'],truth) if final else None
                    success = avdn_success(value)
                elif ds == 'CityNav':
                    value = math.dist(final['center_xy_m'],truth) if final else None
                    success = value is not None and value <= 20
                else:
                    if result.get('actual_stop_xy_m') is not None:
                        value = math.dist(result['actual_stop_xy_m'],truth)
                    success = result['termination']=='confirmed_final' and value is not None and value <= 30
                pair.append(dict(success=bool(success),value=value,**receipt))
            assert pair[0]['first_request'] == pair[1]['first_request']
            rows.append(dict(id=ident,repeat=pair))
        counts = [sum(row['repeat'][i]['success'] for row in rows) for i in (0,1)]
        n = len(rows)
        passed = min(counts) >= plan['minimum_successes'][ds] and abs(counts[0]-counts[1])*100 <= plan['max_range_pp']*n
        report[ds] = dict(n=n, counts=counts, rates=[100*c/n for c in counts],
                          range_pp=100*abs(counts[0]-counts[1])/n, passed=passed,
                          initialization_live=sum(r['init'] for row in rows for r in row['repeat']),
                          navigation_live=sum(r['nav'] for row in rows for r in row['repeat']), rows=rows)
    save_json(root/'report.json', dict(datasets=report, all_passed=all(x['passed'] for x in report.values()),
                                       unique_http_attempts=len(calls),replayed=0))
    print({d:(r['counts'],r['range_pp'],r['passed']) for d,r in report.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','run','report'))
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--workers', type=int, default=20)
    parser.add_argument('--pilot',action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if sys.flags.optimize:
        raise ValueError('Audit assertions must be enabled')
    if args.action == 'prepare':
        prepare(root)
    elif args.action == 'run':
        run(root,args.workers,args.pilot)
    else:
        report(root)


if __name__ == '__main__':
    main()

