"""Paired Flash navigation ablations. Only the separate report command opens evaluation labels."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import getpass
import hashlib
from functools import lru_cache
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import shutil
import socket
import sys
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO
sys.path.insert(0, str(REPO))
DATA = REPO / 'out/full_online_evidence_20261127/inputs'
ARCHIVE = REPO / 'out/avdn_test_unseen_full_flash_20261130'
MODEL = 'qwen3.7-flash'
DATASETS = ('AVDN', 'CityNav', 'SatNav')
ABLATION_DATASETS = ('AVDN', 'SatNav')
POLICIES = ('off', 'retrieval', 'retrieval+correction', 'retrieval+correction+recall',
            'retrieval+correction+recall+frontier')
SEED = 'history-component-flash-01'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def public_directory(plan):
    return Path(plan['cohort']) / 'inputs' if 'cohort' in plan else DATA


def protocol(out, cohort=None):
    from navcore.io import save_json
    path = out / 'protocol.json'
    prior = read(path) if path.exists() else {}
    cohort = Path(cohort or prior['cohort']).resolve() if cohort or prior.get('cohort') else None
    datasets = tuple(prior['ids']) if prior else ABLATION_DATASETS
    sizes = dict(AVDN=432, CityNav=500, SatNav=100)
    seed, development = SEED, 32
    if cohort:
        manifest = read(cohort / 'selection.json')
        ids, seed, development = manifest['ids'], manifest['seed'], manifest['dev_per_dataset']
        if set(ids) != set(ABLATION_DATASETS):
            raise ValueError('Unexpected supplemental datasets')
        for ds, rows in ids.items():
            if not rows or len(set(rows)) != len(rows) or set(rows) != {p.stem for p in (cohort/'inputs'/ds).glob('*.json')}:
                raise ValueError('Supplemental public inputs do not match the fixed ID list')
    else:
        ids = {ds: sorted((p.stem for p in (DATA / ds).glob('*.json')),
                          key=lambda i: hashlib.sha256((SEED + i).encode()).digest()) for ds in datasets}
        if any(len(rows) != sizes[ds] for ds, rows in ids.items()):
            raise ValueError('Incomplete public input set')
    metrics = dict(AVDN='AVDN IoU > 0.4', CityNav='CityNav target center <= 20 m', SatNav='SatNav confirmed stop <= 30 m')
    plan = dict(ids=ids, seed=seed, dev_per_dataset=development, decision_model=MODEL, review_model=MODEL,
                target_evidence='active', policies=list(POLICIES), encoding='JPEG 90 4:4:4',
                metrics=[metrics[ds] for ds in datasets])
    if cohort:
        plan['cohort'] = str(cohort)
    if prior and prior != plan:
        raise ValueError('Existing cohort differs')
    if not path.exists():
        save_json(path, plan)
    return plan


def freeze(out, policy):
    from navcore.io import save_json
    from navcore.runtime import runtime_hash, snapshot_sources
    directory = out / 'source' / policy
    manifest = directory / 'manifest.json'
    if not manifest.exists():
        snapshot_sources(directory, *DATASETS)
        dest = directory / 'experiments'
        dest.mkdir(parents=True, exist_ok=True)
        (dest / '__init__.py').touch()
        for name in ('history_ablation.py', 'keyframe_history.py'):
            shutil.copyfile(REPO / 'experiments' / name, dest / name)
        save_json(manifest, dict(runtime=runtime_hash(*DATASETS), policy=policy,
                                 runner_sha256=hashlib.sha256((dest / 'history_ablation.py').read_bytes()).hexdigest()))
    return directory


def clean(folder):
    receipt = folder / 'verified.json'
    return receipt.is_file() and read(receipt)['clean']


def accepted(folder):
    if clean(folder):
        return folder
    for run in sorted(folder.glob('attempt-*')):
        if clean(run):
            return run
    return None


def arm_directory(out, policy):
    shared = out / 'shared-arms.json'
    if shared.is_file() and policy in (paths := read(shared)):
        return Path(paths[policy])
    return out / policy


def share(out, source, policies, plan):
    from navcore.io import save_json
    if not source or not policies:
        raise ValueError('Specify both --inherit-root and --inherit-policies')
    source = source.resolve()
    if not compatible(read(source / 'protocol.json'), plan) or out == source:
        raise ValueError('Shared baseline must use the same cohort in a different run directory')
    shared = out / 'shared-arms.json'
    paths = {name: str(arm_directory(source, name)) for name in policies}
    old = read(shared) if shared.exists() else {}
    if any((out / name).exists() or name in old and old[name] != path for name, path in paths.items()):
        raise ValueError('Cannot replace an existing experiment arm')
    if any(name not in old for name in paths):
        save_json(shared, dict(old, **paths))


def compatible(old, plan):
    settings = ('seed', 'decision_model', 'review_model', 'dev_per_dataset', 'target_evidence', 'encoding', 'policies')
    return (old.get('cohort') == plan.get('cohort') and all(old.get(k) == plan[k] for k in settings)
            and all(old['ids'].get(ds) == ids for ds, ids in plan['ids'].items()))


def archive_reference(ds, ident):
    if ds != 'AVDN':
        return None
    for root in [ARCHIVE, *sorted((ARCHIVE / 'attempts').glob('*'))]:
        folder = root / 'episodes' / ds / ident
        record = folder / 'verified.json'
        if record.is_file():
            info = read(record)
            if info['completed'] and not info['errors'] and not info['tool_errors']:
                return folder
    return None


def provider_connection(connect, resolve, provider):
    """Prefer a working DNS address while keeping the original hostname for TLS and HTTP."""
    last_peer = None
    def open_socket(address, timeout=socket._GLOBAL_DEFAULT_TIMEOUT, **kwargs):
        nonlocal last_peer
        host, port = address
        if host == provider and isinstance(timeout, (int,float)) and timeout > 2:
            peers = dict.fromkeys(r[4][0] for r in resolve(host,port,type=socket.SOCK_STREAM))
            for peer in sorted(peers, key=lambda ip: ip != last_peer):
                try:
                    sock = connect((peer,port), 2, **kwargs)
                except OSError:
                    continue
                last_peer = peer
                sock.settimeout(timeout)
                return sock
        return connect(address, timeout, **kwargs)
    return open_socket


def initialize(source, worker_file=None, public_data=DATA):
    source = Path(source).resolve()
    sys.path.insert(0, str(source))
    # A spawned Windows worker may import the calling module before this initializer.
    # Discard cached runtime packages so their package search paths cannot point to the worktree.
    for name in list(sys.modules):
        if name.split('.')[0] in (*DATASETS,'navcore'):
            del sys.modules[name]
    helper_name = 'experiments.keyframe_history'
    helper_spec = spec_from_file_location(helper_name, source/'experiments/keyframe_history.py')
    helper = module_from_spec(helper_spec)
    sys.modules[helper_name] = helper
    helper_spec.loader.exec_module(helper)
    if 'experiments' in sys.modules:
        sys.modules['experiments'].keyframe_history = helper
    if os.getenv('NAV_STUDY_ADAPTIVE_CONNECT') == '1':
        if (source/'navcore/transport.py').is_file():
            from navcore.transport import DEFAULT_URL
        else:
            from AVDN.initialization.client import DEFAULT_URL
        from urllib3.util import connection
        connection.create_connection = provider_connection(connection.create_connection, socket.getaddrinfo,
                                                          urlsplit(DEFAULT_URL).hostname)
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    if worker_file is not None:
        global frozen_worker
        spec = spec_from_file_location('frozen_history_experiment', worker_file)
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        module.DATA = public_data
        module.SOURCE_ROOT = source
        sys.path.insert(0, str(source))
        frozen_worker = module.run_one


@lru_cache(maxsize=1024)
def source_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def loaded_runtime(source):
    files = {}
    for name, module in list(sys.modules.items()):
        if name.split('.')[0] not in (*DATASETS,'navcore') and name != 'experiments.keyframe_history':
            continue
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(source):
            raise RuntimeError('Worker imported outside its frozen source: ' + name)
        files[path.relative_to(source).as_posix()] = source_digest(path)
    return files


def dispatch_frozen(job):
    return frozen_worker(job)


REQUEST_SETTINGS = ('model', 'system_prompt', 'temperature', 'enable_thinking', 'thinking_budget',
                    'max_tokens', 'response_format', 'request_format')


def same_request(first, second):
    from navcore.io import digest
    return (all(first.get(k) == second.get(k) for k in REQUEST_SETTINGS)
            and digest(first['context']) == digest(second['context'])
            and [a['sha256'] for a in first['assets']] == [a['sha256'] for a in second['assets']])


class PairedPrefixes:
    """The direct predecessor has priority. Keep other sources only while their entire history agrees."""
    def __init__(self, roots):
        self.directories = [root / 'requests' for root in roots]

    def __call__(self, client, path, signature, context, assets, model, system, thinking, thinking_budget,
                 max_tokens, digest, save_json):
        from navcore.runtime import replay_prefix
        request = dict(model=model, system_prompt=system, temperature=0, enable_thinking=thinking,
                       thinking_budget=thinking_budget, max_tokens=max_tokens, response_format={'type': 'json_object'},
                       request_format='labelled-views-v6-json-object', context=context, assets=assets)
        matching = []
        for directory in self.directories:
            source = directory / path.name
            if source.is_file():
                previous = read(source)
                if previous.get('status') == 'ok' and same_request(previous, request):
                    matching.append((directory, previous['response']))
        if not matching:
            client.prefix_active = False
            save_json(client.directory / 'prefix_divergence.json', dict(
                request_index=client.cursor - 1, reason='No reference shares the complete request and response prefix'))
            return None
        client.prefix_directory, response = matching[0]
        self.directories = [p for p, prior_response in matching if prior_response == response]
        return replay_prefix(client, path, signature, context, assets, model, system, thinking, thinking_budget,
                             max_tokens, digest, save_json)


def paired_environment(env_type, episode, output, reference, model):
    """Read existing raw pixels only for the identical calibrated view of the same public input."""
    if reference is None:
        return env_type(episode['environment'], output)
    import numpy as np
    views = {v['view_id']: v for v in read(reference / 'trace.json')['views']}

    class Environment(env_type):
        def __init__(self):
            self.spec = episode['environment']
            self.output, self.views = output, {}
            self.output.mkdir(parents=True, exist_ok=True)
            self.image = SimpleNamespace(size=tuple(self.spec['image_size']))
            self.opened = False

        def render(self, corners, view_id, source, parent_id=None):
            v = views.get(view_id)
            if (model.prefix_active and v and v['source'] == source and v.get('parent_id') == parent_id
                    and np.array_equal(v['world_corners_xy_m'], corners)):
                original = v.get('unmarked_image_path', v['image_path'])
                if Path(original).is_file() and Path(v['valid_mask_path']).is_file():
                    record = dict(v, image_path=original)
                    if 'unmarked_image_path' in v:
                        for key in ('annotation', 'proposal_bbox', 'unmarked_image_path'):
                            record.pop(key, None)
                    self.views[view_id] = record
                    return record
            if not self.opened:
                self.image = env_type(self.spec, self.output).image
                self.opened = True
            return super().render(corners, view_id, source, parent_id)

        def close(self):
            if self.opened:
                super().close()

    return Environment()


def sat_navigation_options(sat):
    # The native constructor receives route diagnostics up front and only uses
    # a statistical search prior when both exact guidance modes are absent.
    prior = None if sat.get('route') or sat.get('ray') else sat.get('prior')
    return dict(route_stop_gate=True, search_prior=prior)


def run_one(job):
    import requests
    from experiments.keyframe_history import compact_transport, pack_catalog
    from navcore.grounding import GroundingDINO, LocateAnything, SAM3
    from navcore.history import enable_history
    from navcore.io import digest, save_json
    ds, ident, policy, folder, reference, alternatives, expected_hash, *extra_plan = job
    folder.mkdir(parents=True, exist_ok=False)
    row = read(DATA / ds / (ident + '.json'))
    if digest(row) != expected_hash:
        raise ValueError('Public episode, catalog or route initialization differs from the fixed input')
    episode = row['episode']
    base = 'CityNav' if ds == 'CityNav' else 'AVDN'
    llm = import_module(base + '.navigation')
    environment_module = {'AVDN':'navcore.views', 'CityNav':'CityNav.navigation', 'SatNav':'SatNav.adapter'}
    env_type = import_module(environment_module[ds]).Environment
    agent_type = (import_module('SatNav.navigation').PriorSearchAgent if ds == 'SatNav'
                  else import_module(ds + '.navigation').Agent)
    model = llm.Model(folder / 'requests', MODEL, os.environ['DASHSCOPE_API_KEY'],
                      decision_model=MODEL, max_requests=72 if ds == 'SatNav' else 48, enable_thinking=False,
                      # urllib3 also applies the connect timeout while uploading multi-view requests.
                      connect_timeout=90,
                      prefix_directory=reference / 'requests' if reference else None)
    sources = list(dict.fromkeys(p for p in (reference, *alternatives) if p is not None))
    for source in sources:
        if read(source / 'result.json')['input_sha256'] != digest(episode):
            raise ValueError('Paired public input differs')
    if sources:
        model.prefix_active = True
        model.replay_prefix = PairedPrefixes(sources)
    send = compact_transport(llm.call_model)
    wire = []
    retries = []

    def transmit(*args, **kwargs):
        assert args[1] == MODEL
        attempts = 7
        for attempt in range(attempts):
            rec = dict(index=model.cursor - 1, attempt=attempt + 1, model=MODEL)
            try:
                answer = send(*args, **kwargs)
                if answer['status'] not in (429, 500, 502, 503, 504) or attempt + 1 == attempts:
                    break
                rec['http'] = answer['status']
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as exc:
                rec['error'] = type(exc).__name__
                rec['detail'] = str(exc).replace(os.environ['DASHSCOPE_API_KEY'], '[redacted]')[:350]
                if attempt + 1 == attempts:
                    with (folder / 'network-retries.jsonl').open('a', encoding='utf-8') as f:
                        f.write(json.dumps(rec) + '\n')
                    raise
            retries.append(rec)
            with (folder / 'network-retries.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(rec) + '\n')
            time.sleep(min(30, 2 ** attempt) + (os.getpid() % 11) / 3)
        wire.append(dict(index=model.cursor - 1, model=args[1], http=answer['status']))
        with (folder / 'wire.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(wire[-1]) + '\n')
        return answer

    model.transport = transmit
    if row['catalog']:
        request = model.request
        model.request = lambda c, v: request(c if c['mode'] == 'target_evidence' else pack_catalog(c), v)
    if ds == 'SatNav':
        from SatNav.prompts import navigation_prompts
        model.decision_prompt, model.review_prompt = navigation_prompts()

    class Sensor:
        def __init__(self, backend):
            self.backend = backend

        def available(self):
            return self.backend.available()

        def candidates(self, view, query, path):
            # Reuse an immutable observation only on an exact public sensor input.
            if reference and model.prefix_active:
                src = reference / 'tools' / path.name
                if src.exists():
                    obs = read(src)
                    req = obs['input']
                    old = req['views'][0]
                    if (obs['status'] == 'ok' and req['backend'] == self.backend.backend
                            and req['concepts'][0]['text'] == query and old['view_id'] == view['view_id']
                            and Path(old['image_path']).read_bytes() == Path(view['image_path']).read_bytes()
                            and all(not c.get('mask_path') or Path(c['mask_path']).is_file() for c in obs['candidates'])):
                        save_json(path, obs)
                        return obs
            return self.backend.candidates(view, query, path)

    tools = dict(sam3=Sensor(SAM3('http://127.0.0.1:8765')),
                 dino=Sensor(GroundingDINO('http://127.0.0.1:8766')), locate_anything=LocateAnything(None))
    env = paired_environment(env_type, episode, folder / 'views', reference, model)
    try:
        sat = row['sat']
        options = sat_navigation_options(sat) if ds == 'SatNav' else {}
        if extra_plan:
            from SatNav.semantic_plan import validate_plan
            options['sector_plan'] = validate_plan(extra_plan[0], allow_qualitative=True)
            save_json(folder / 'public-sector-plan.json', options['sector_plan'])
        agent = agent_type(episode, env, model, tools['sam3'], folder, max_rounds=18 if ds == 'SatNav' else 12,
                           grounders=tools, observation_grounder='dino' if ds == 'AVDN' else 'sam3',
                           observation_query_mode='category' if ds == 'CityNav' else 'full',
                           target_evidence='active', **options)
        if agent.tool_status != dict(sam3='available', dino='available', locate_anything='unavailable'):
            raise RuntimeError('Grounding service unavailable')
        if ds == 'SatNav':
            if sat.get('ray'):
                agent.ray, agent.ray_side = sat['ray'], sat['side']
            if sat.get('route'):
                agent.language_route = sat['route']
        result = enable_history(agent, policy).run()
        assert result['input_sha256'] == digest(episode)
        logs = [read(p) for p in sorted((folder / 'requests').glob('[0-9]*.json'))]
        replayed = sum(bool(r.get('prefix_replayed')) for r in logs)
        assert len(logs) == result['model_requests'] and all(r['model'] == MODEL for r in logs)
        assert all(bool(r.get('prefix_replayed')) == (i < replayed) for i, r in enumerate(logs))
        http_errors = [r['http'] for r in wire if r['http'] != 200]
        terminal = result['completed'] or (ds == 'SatNav' and result['termination'] == 'invalid_stop_pose_limit')
        good = (terminal and not http_errors and all(r['status'] == 'ok' for r in logs)
                and all(r['status'] == 'ok' for r in result['tool_calls'])
                and [r['index'] for r in wire] == list(range(replayed, len(logs))))
        trace = read(folder / 'trace.json')
        assert trace['final'] == result['final'] and trace['trajectory'][-1]['xy_m'] == result['actual_stop_xy_m']
        receipt = dict(dataset=ds, id=ident, policy=policy, clean=good, reference=str(reference) if reference else None,
                       prefix_sources=[str(p) for p in sources],
                       worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       loaded_runtime=loaded_runtime(SOURCE_ROOT),
                       requests=len(logs), replayed=replayed, live=len(wire), network_retries=len(retries),
                       http_errors=http_errors,
                       terminal=result['termination'], interventions=dict(Counter(e['kind'] for e in trace['events']
                           if e['kind'].startswith('history_'))))
        if extra_plan:
            receipt['sector_plan_sha256'] = digest(extra_plan[0])
        save_json(folder / 'verified.json', receipt)
        return receipt
    finally:
        env.close()


def retry_prefix(folder, reference):
    """Resume from the longest verified sequence that already went beyond its paired source."""
    best = 0
    for failed in [folder, *sorted(folder.glob('attempt-*'))]:
        if not (failed / 'result.json').is_file() or not (failed / 'verified.json').is_file():
            continue
        count = 0
        for path in sorted((failed / 'requests').glob('[0-9]*.json')):
            if read(path)['status'] != 'ok':
                break
            count += 1
        receipt = read(failed / 'verified.json')
        if count > max(best, receipt['replayed']):
            best, reference = count, failed
    return reference


def jobs_for(out, plan, datasets, split, policy, limit, parent, previous=None, ready_only=False, other_arms=()):
    jobs = []
    for ds in datasets:
        ids = plan['ids'][ds]
        if split == 'development':
            ids = ids[:plan['dev_per_dataset']]
        elif split == 'holdout':
            ids = ids[plan['dev_per_dataset']:]
        for i, ident in enumerate(ids[:limit or None]):
            root = arm_directory(out, policy)
            folder = root / ds / ident
            if accepted(folder):
                continue
            if root != out / policy:
                raise ValueError('Inherited arm has pending episodes: ' + str(folder))
            ref = accepted(arm_directory(out, parent) / ds / ident) if parent else None
            if not parent and 'cohort' not in plan:
                ref = archive_reference(ds, ident)
            if parent and not ref:
                if ready_only:
                    continue
                raise ValueError('Missing clean predecessor for ' + ident)
            alternatives = []
            for prior in previous or ():
                old_arm = accepted(arm_directory(prior, policy) / ds / ident)
                if old_arm:
                    if ref is None:
                        ref = old_arm
                    else:
                        alternatives.append(old_arm)
            for other in other_arms:
                if other != policy:
                    available = accepted(arm_directory(out, other) / ds / ident)
                    if available:
                        alternatives.append(available)
            if folder.exists():
                resumed = retry_prefix(folder, ref)
                if resumed and resumed != ref:
                    alternatives.append(resumed)
            dest = folder if not folder.exists() else folder / ('attempt-' + str(time.time_ns()))
            jobs.append((i / len(ids), (ds, ident, policy, dest, ref, alternatives)))
    return [j for _, j in sorted(jobs)]


def attach_public_sector_plan(job, out, plan):
    ds, ident = job[:2]
    if ds != 'SatNav':
        return job
    inputs = public_directory(plan)
    row = read(inputs / ds / (ident + '.json'))
    sat = row['sat']
    if sat.get('route') or sat.get('ray') or not sat.get('prior'):
        return job
    from experiments.history_cohort import initialized_statistical_plan
    from SatNav.semantic_plan import SYSTEM
    messages = [dict(role='system', content=SYSTEM),
                dict(role='user', content=row['episode']['agent_input']['instruction_raw'])]
    original = inputs.parent / 'initialization' / ident / 'plan'
    cached = original.with_name('plan-0.json').is_file()
    path = original if cached else out / 'public-instruction-cache' / ident / 'plan'
    parsed = initialized_statistical_plan(path, messages, os.environ.get('DASHSCOPE_API_KEY'), cached_only=cached)
    return (*job, parsed)


def run(args, out, plan):
    from navcore.io import digest, save_json
    from navcore.history import uses_sector_plan
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['GDAL_CACHEMAX'] = '64'
    if not os.environ.get('DASHSCOPE_API_KEY'):
        os.environ['DASHSCOPE_API_KEY'] = getpass.getpass('Qwen credential: ')
    hashes = {}
    for ds in args.datasets:
        path = out / ('public-inputs-' + ds + '.json')
        if not path.is_file():
            save_json(path, {i: digest(read(public_directory(plan) / ds / (i + '.json'))) for i in plan['ids'][ds]})
        hashes[ds] = read(path)
    for position, policy in enumerate(args.policies):
        index = list(POLICIES).index(policy) if policy in POLICIES else 0
        if args.chain_from:
            parent = args.policies[position - 1] if position else args.chain_from
        else:
            parent = args.reference or (POLICIES[index - 1] if index else None)
        previous = [p.resolve() for p in args.paired_revision or ()]
        if any(not compatible(read(p / 'protocol.json'), plan) for p in previous):
            raise ValueError('Prior revision uses a different cohort or model')
        tasks = jobs_for(out, plan, args.datasets, args.split, policy, args.limit, parent, previous,
                         args.ready_only, args.alternate_references)
        if args.retry_failed_only:
            def finished_failures(job):
                base = arm_directory(out, policy) / job[0] / job[1]
                attempts = [base, *base.glob('attempt-*')]
                return all((attempt / 'verified.json').is_file() for attempt in attempts)
            tasks = [job for job in tasks if finished_failures(job)]
        tasks = [(*job, hashes[job[0]][job[1]]) for job in tasks]
        if uses_sector_plan(policy):
            tasks = [attach_public_sector_plan(job, out, plan) for job in tasks]
        if not tasks:
            continue
        archive = freeze(out, policy)
        source = Path(__file__).read_bytes()
        worker_file = out / 'workers' / hashlib.sha256(source).hexdigest() / 'history_ablation.py'
        if not worker_file.exists():
            worker_file.parent.mkdir(parents=True, exist_ok=True)
            worker_file.write_bytes(source)
        print(policy, 'scheduled', len(tasks), flush=True)
        failures = 0
        journal = policy + ('-retry-progress.jsonl' if args.retry_failed_only else '-progress.jsonl')
        with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(archive, worker_file, public_directory(plan))) as pool:
            iterator = iter(tasks)
            pending = {}

            def submit():
                job = next(iterator, None)
                if job:
                    pending[pool.submit(dispatch_frozen, job)] = job

            for _ in range(args.workers):
                submit()
            completed = 0
            while pending:
                ready, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in ready:
                    job = pending.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = dict(clean=False, dataset=job[0], id=job[1], error=repr(exc))
                    completed += 1
                    failures += not result['clean']
                    with (out / journal).open('a', encoding='utf-8') as f:
                        f.write(json.dumps(result) + '\n')
                    if not result['clean'] or completed % 25 == 0:
                        print(completed, '/', len(tasks), 'failures', failures,
                              result.get('error', result.get('terminal')), flush=True)
                    if any(c in (401, 402, 403) for c in result.get('http_errors', [])):
                        raise RuntimeError('Provider denied access; check the recorded HTTP status')
                    if failures >= 5 and completed <= 6:
                        raise RuntimeError('Repeated worker failures; inspect progress records')
                    submit()
        if failures:
            raise RuntimeError(f'{failures} incomplete episodes; rerun this command to retry them')


def paired_counts(subset, first, second):
    pairs = [(r[first]['success'], r[second]['success']) for r in subset if first in r and second in r]
    gained = sum(b and not a for a, b in pairs)
    lost = sum(a and not b for a, b in pairs)
    discordant = gained + lost
    probability = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(gained, lost) + 1)) / 2**discordant)
    return dict(eligible=len(subset), paired=len(pairs), before=sum(a for a, b in pairs),
                after=sum(b for a, b in pairs), gained=gained, lost=lost, exact_p=probability,
                delta_pp=round(100*(gained-lost)/len(pairs), 3) if pairs else None)


def report(out, plan, policies, requested_split='all', datasets=ABLATION_DATASETS, control=None):
    from shapely.geometry import Polygon
    from navcore.io import save_json
    from navcore.metrics import avdn_success
    rows = []
    for ds in datasets:
        for i, ident in enumerate(plan['ids'][ds]):
            obs = dict(dataset=ds, id=ident, split='development' if i < plan['dev_per_dataset'] else 'holdout',
                       arms={})
            if requested_split != 'all' and obs['split'] != requested_split:
                continue
            gt = None
            for policy in policies:
                folder = accepted(arm_directory(out, policy) / ds / ident)
                if not folder:
                    continue
                res = read(folder / 'result.json')
                if gt is None:
                    truth_dir = Path(plan['cohort']) / 'scoring' if 'cohort' in plan else REPO / 'out/target_evidence_20261127/scoring'
                    gt = read(truth_dir / ds / (ident + '.json'))['truth']
                final = res['final']
                if ds == 'AVDN':
                    a = Polygon(final['evaluation_polygon_xy_m']) if final else Polygon()
                    b = Polygon(gt)
                    value = a.intersection(b).area / a.union(b).area
                    success = avdn_success(value)
                elif ds == 'CityNav':
                    value = math.dist(final['center_xy_m'], gt) if final else None
                    success = value is not None and value <= 20
                else:
                    value = math.dist(res['actual_stop_xy_m'], gt)
                    success = res['termination'] == 'confirmed_final' and value <= 30
                receipt = read(folder / 'verified.json')
                obs['arms'][policy] = dict(value=value, success=bool(success), path=os.path.relpath(folder, out),
                    live=receipt['live'], replayed=receipt['replayed'], interventions=receipt['interventions'])
            rows.append(obs)
    totals, from_baseline = [], []
    for split in (('development', 'holdout', 'all') if requested_split == 'all' else (requested_split,)):
        for ds in datasets:
            subset = [r['arms'] for r in rows if r['dataset'] == ds and (split == 'all' or r['split'] == split)]
            for i, policy in enumerate(policies):
                prev = control or policies[max(0, i - 1)]
                group = dict(split=split, dataset=ds, policy=policy)
                totals.append(dict(group, **paired_counts(subset, prev, policy)))
                if not control:
                    from_baseline.append(dict(group, **paired_counts(subset, policies[0], policy)))
    name = 'scores'
    if control:
        name = 'removals' if control == POLICIES[-1] else 'fixed-control'
    filename = f'{name}.json' if requested_split == 'all' else f'{name}-{requested_split}.json'
    assessment = []
    for split in dict.fromkeys(r['split'] for r in totals):
        for policy in policies[1:]:
            metrics = [r for r in totals if r['split'] == split and r['policy'] == policy]
            complete = all(r['eligible'] == r['paired'] and r['eligible'] > 0 for r in metrics)
            assessment.append(dict(split=split, policy=policy, complete=complete,
                gained=sum(r['gained'] for r in metrics), lost=sum(r['lost'] for r in metrics),
                strictly_higher_on_each=all(r['after'] > r['before'] for r in metrics) if complete else None,
                strictly_higher_pooled=sum(r['after']-r['before'] for r in metrics) > 0 if complete else None))
    data = dict(models=dict(decision=MODEL, review=MODEL), datasets=list(datasets), summary=totals, episodes=rows)
    if control:
        data.update(comparison='before = fixed control, after = indicated configuration', control=control)
    else:
        data['component_assessment'] = assessment
        data['against_baseline'] = from_baseline
    save_json(out / filename, data)
    for r in totals:
        if r['split'] != 'all' and r['paired']:
            print(r['split'], r['dataset'], r['policy'], f"{r['before']} -> {r['after']} / {r['paired']}",
                  'gained', r['gained'], 'lost', r['lost'])


def audit(out, plan, policies, datasets, split='all'):
    """Check every evaluated trajectory against its public input, logged model requests and wire receipts."""
    from navcore.io import digest, save_json

    @lru_cache(maxsize=65536)
    def file_hash(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    runtime_by_policy = {}
    for policy in policies:
        root = arm_directory(out, policy).parent
        source = root / 'source' / policy
        manifest = read(source / 'manifest.json')
        files = {p.relative_to(source).as_posix(): file_hash(p) for package in (*DATASETS, 'navcore')
                 for p in (source / package).rglob('*.py')}
        runtime = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        assert runtime == manifest['runtime']
        assert file_hash(source / 'experiments' / 'history_ablation.py') == manifest['runner_sha256']
        runtime_by_policy[policy] = runtime
    groups = {}
    for ds in datasets:
        public_hashes = read(out / ('public-inputs-' + ds + '.json'))
        ids = plan['ids'][ds]
        if split == 'development':
            ids = ids[:plan['dev_per_dataset']]
        elif split == 'holdout':
            ids = ids[plan['dev_per_dataset']:]
        for policy in policies:
            counts = Counter()
            for ident in ids:
                folder = accepted(arm_directory(out, policy) / ds / ident)
                if not folder:
                    raise ValueError(f'Missing verified {ds} {policy} {ident}')
                check, result = read(folder / 'verified.json'), read(folder / 'result.json')
                worker = check.get('worker_sha256')
                if worker:
                    assert worker == file_hash(arm_directory(out, policy).parent / 'workers' / worker / 'history_ablation.py')
                if 'loaded_runtime' in check:
                    source = arm_directory(out, policy).parent/'source'/policy
                    records = check['loaded_runtime']
                    assert {'navcore/history.py','navcore/navigation.py','experiments/keyframe_history.py'} <= records.keys()
                    assert all(file_hash(source/name)==value for name,value in records.items())
                public = read(public_directory(plan) / ds / (ident + '.json'))
                assert digest(public) == public_hashes[ident]
                assert check['id'] == result['episode_id'] == ident and result['input_sha256'] == digest(public['episode'])
                assert result['observation_grounder'] == ('dino' if ds == 'AVDN' else 'sam3')
                assert result['tool_capabilities'] == dict(sam3='available', dino='available', locate_anything='unavailable')
                assert result['rounds'] <= (18 if ds == 'SatNav' else 12)
                if policy == 'off':
                    trace = read(folder / 'trace.json')
                    poses = {tuple(round(n, 4) for xy in v['world_corners_xy_m'] for n in xy)
                             for v in trace['memory']['visits']}
                    counts['one_distinct_main_pose'] += len(poses) == 1
                    counts['multiple_main_poses'] += len(poses) >= 2
                    reviews = sum(e['kind'] == 'review_result' for e in trace['events'])
                    counts['one_pose_one_review_confirmed'] += (
                        len(poses) == 1 and reviews == 1 and result['termination'] == 'confirmed_final')
                wire = folder / 'wire.jsonl'
                receipts = [json.loads(v) for v in wire.read_text().splitlines()] if wire.exists() else []
                assert [r['index'] for r in receipts] == list(range(check['replayed'], check['requests']))
                assert all(r['model'] == MODEL and r['http'] == 200 for r in receipts)
                logs = sorted((folder / 'requests').glob('[0-9]*.json'))
                assert len(logs) == result['model_requests'] == check['requests'] <= (72 if ds == 'SatNav' else 48)
                roots = [Path(p) for p in check.get('prefix_sources', [check['reference']]) if p]
                strict_pair = 'prefix_sources' in check
                active_roots = list(roots)
                for i, path in enumerate(logs):
                    rec = read(path)
                    assert int(path.stem) == i and rec['model'] == MODEL and rec['status'] == 'ok'
                    assert rec['temperature'] == 0 and not rec['enable_thinking']
                    assert bool(rec.get('prefix_replayed')) == (i < check['replayed'])
                    assert all(file_hash(a['image_path']) == a['sha256'] for a in rec['assets'])
                    if strict_pair and active_roots:
                        matching = []
                        for root in active_roots:
                            prior_path = root / 'requests' / path.name
                            if prior_path.is_file():
                                prior = read(prior_path)
                                if prior.get('status') == 'ok' and same_request(prior, rec):
                                    matching.append((root, prior['response']))
                        if matching:
                            chosen, answer = matching[0]
                            assert Path(rec['prefix_source']) == chosen / 'requests' / path.name
                            assert answer == rec['response']
                        else:
                            assert not rec.get('prefix_replayed')
                        active_roots = [p for p, answer in matching if answer == rec['response']]
                    if i < check['replayed']:
                        source = Path(rec['prefix_source'])
                        assert source in [p / 'requests' / path.name for p in roots]
                        assert file_hash(str(source)) == rec['prefix_source_sha256']
                        prior = read(source)
                        for key in ('context', 'model', 'system_prompt', 'temperature', 'enable_thinking',
                                    'thinking_budget', 'max_tokens', 'response_format', 'response'):
                            assert rec[key] == prior[key], (ident, i, key)
                        assert [a['sha256'] for a in rec['assets']] == [a['sha256'] for a in prior['assets']]
                counts.update(episodes=1, logical=len(logs), live=len(receipts), replayed=check['replayed'])
            groups[ds + '/' + policy] = dict(counts)
    filename = 'audit.json' if split == 'all' else f'audit-{split}.json'
    save_json(out / filename, dict(models=[MODEL], datasets=list(datasets), split=split, runtimes=runtime_by_policy, groups=groups))
    print('Verified', sum(r.get('episodes', 0) for r in groups.values()), 'trajectories', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['run', 'report', 'audit'])
    parser.add_argument('--out', type=Path, default=Path('out/history_components_flash'))
    parser.add_argument('--cohort', type=Path, help='prepared disjoint cohort with a fixed selection manifest')
    parser.add_argument('--policies', nargs='+', default=list(POLICIES))
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument('--reference', help='use the same control for each specified arm')
    baseline.add_argument('--chain-from', help='start at this control and pair each listed arm to the previous one')
    parser.add_argument('--compare-to', help='score every listed configuration against the same listed control')
    parser.add_argument('--paired-revision', type=Path, nargs='+',
                        help='additional same-arm references in priority order after the direct predecessor')
    parser.add_argument('--alternate-references', nargs='+', default=(),
                        help='other completed arms in this cohort available for exact matching after the direct control')
    parser.add_argument('--inherit-root', type=Path, help='use named identical arms from an earlier frozen run')
    parser.add_argument('--inherit-policies', nargs='+')
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=ABLATION_DATASETS)
    parser.add_argument('--split', choices=('development', 'holdout', 'all'))
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--ready-only', action='store_true', help='process completed predecessors while a previous arm is running')
    parser.add_argument('--retry-failed-only', action='store_true',
                        help='retry completed attempts with execution errors, skipping in-flight and unstarted episodes')
    parser.add_argument('--workers', type=int, default=10)
    args = parser.parse_args()
    args.split = args.split or ('all' if args.operation == 'audit' else 'development')
    output = args.out.resolve()
    plan = protocol(output, args.cohort)
    if args.inherit_root or args.inherit_policies:
        share(output, args.inherit_root, args.inherit_policies, plan)
    if args.operation == 'run':
        run(args, output, plan)
    elif args.operation == 'audit':
        audit(output, plan, args.policies, args.datasets, args.split)
    else:
        if args.compare_to and args.compare_to not in args.policies:
            parser.error('--compare-to must appear in --policies')
        report(output, plan, args.policies, args.split, args.datasets, args.compare_to)
