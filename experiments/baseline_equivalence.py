"""Verify every accepted live flight against a different source layout, without network access."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import requests

from .baseline_stability import DATASETS, REPO, audit_episode
from navcore.io import digest, load_json, read_jsonl, save_json


class Diverged(BaseException):
    """Pass through agent exception handlers so the first changed operation is reported."""


def require(condition, description):
    if not condition:
        raise Diverged(description)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relocate(value, original, replacement):
    if isinstance(value, str):
        if value == str(original) or value.startswith(str(original) + os.sep):
            return str(replacement) + value[len(str(original)):]
    elif isinstance(value, list):
        return [relocate(x, original, replacement) for x in value]
    elif isinstance(value, dict):
        return {key: relocate(x, original, replacement) for key, x in value.items()}
    return value


class RecordedTransport:
    def __init__(self, recorded, current):
        self.recorded = recorded
        self.current = current
        self.calls = [entry for entry in read_jsonl(recorded/'wire.jsonl') if entry.get('response_sha256')]
        answers = [load_json(p) for p in (recorded/'initialization').glob('*-[0-9].json')]
        answers.extend(load_json(p)['response'] for p in (recorded/'navigation/requests').glob('[0-9]*.json'))
        require(Counter(digest(r) for r in answers) == Counter(c['response_sha256'] for c in self.calls),
                'Recorded responses differ from live wire journal')
        self.answers = {digest(reply): reply for reply in answers}
        self.next_call = 0
        self.sensor_ids = set()

    def send(self, session, request, **kwargs):
        from navcore.transport import DEFAULT_URL
        sensors = {'http://127.0.0.1:8765': 'sam3', 'http://127.0.0.1:8766': 'dino'}
        if request.method == 'POST' and request.url == DEFAULT_URL:
            require(self.next_call < len(self.calls), 'Additional model request')
            wire = self.calls[self.next_call]
            body_hash = hashlib.sha256(request.body).hexdigest()
            require(body_hash == wire['request_sha256'], f'Model POST differs at {wire["phase"]} {self.next_call}')
            reply = self.answers[wire['response_sha256']]
            value = {'output': {'choices': [{'message': {'content': reply['text']}}]}, 'usage': reply.get('usage')}
            self.next_call += 1
        else:
            base, _, path = request.url.partition('/v1/candidates')
            if request.method == 'GET' and request.url.removesuffix('/health') in sensors and request.url.endswith('/health'):
                value = {'backend': sensors[request.url.removesuffix('/health')], 'ready': True}
            elif request.method == 'POST' and base in sensors and not path and request.url.endswith('/v1/candidates'):
                payload = json.loads(request.body)
                ident = payload['request_id']
                require(ident not in self.sensor_ids and Path(ident).name == ident, 'Unexpected or repeated sensor request')
                row = load_json(self.recorded/'navigation/tools'/(ident+'.json'))
                require(payload['backend'] == sensors[base] and relocate(payload, self.current, self.recorded) == row['input'],
                        f'Perception input differs at {ident}')
                for view, original in zip(payload['views'], row['input']['views']):
                    require(file_hash(view['image_path']) == file_hash(original['image_path']), f'Sensor image differs at {ident}')
                value = row['raw']
                self.sensor_ids.add(ident)
            else:
                raise Diverged(f'Unexpected network destination {request.method} {request.url.split("?")[0]}')
        response = requests.Response()
        response.request = request
        response.url = request.url
        response.status_code = 200
        response.headers['Content-Type'] = 'application/json'
        response._content = json.dumps(value).encode('utf8')
        response._content_consumed = True
        return response

    def verify_end(self):
        require(self.next_call == len(self.calls), 'Missing model request')
        expected = {p.stem for p in (self.recorded/'navigation/tools').glob('*.json')}
        require(self.sensor_ids == expected, 'Perception request set changed')
        # Compare the real new transport journal as well as the bytes at send time.
        fields = ('index', 'phase', 'model', 'temperature', 'seed', 'top_k', 'request_sha256', 'response_sha256')
        new = read_jsonl(self.current/'wire.jsonl')
        require([[r[k] for k in fields] for r in self.calls] == [[r[k] for k in fields] for r in new],
                'Model call phases, inputs or parsed answers changed')


def score(dataset, result, truth):
    from navcore.evaluate import iou
    from navcore.metrics import avdn_success

    final = result['final']
    if dataset == 'AVDN':
        value = iou(final['evaluation_polygon_xy_m'], truth) if final else None
        return value, avdn_success(value)
    if dataset == 'CityNav':
        value = math.dist(final['center_xy_m'], truth) if final else None
        return value, value is not None and value <= 20
    stop = result.get('actual_stop_xy_m')
    value = math.dist(stop, truth) if stop is not None else None
    return value, result['termination'] == 'confirmed_final' and value is not None and value <= 30


def initialize_worker(reference, candidate, output):
    global plan, training, study, destination, candidate_sha
    study, destination = reference, output
    source = (candidate/'source').resolve()
    sys.path.insert(0, str(source))
    for name in tuple(sys.modules):
        if name.split('.')[0] in (*DATASETS, 'navcore'):
            del sys.modules[name]
    from navcore.runtime import runtime_hash
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    candidate_sha = runtime_hash(*DATASETS)
    require(candidate_sha == load_json(candidate/'protocol.json')['runtime_sha256'], 'Candidate source changed')
    require(Path(sys.modules['navcore.runtime'].__file__).resolve().is_relative_to(source), 'Wrong candidate imports')
    plan = load_json(reference/'protocol.json')
    training = load_json(reference/'training-prior.json')
    require(digest(training) == plan['training_sha256'], 'Training prior changed')


def verify(receipt_path):
    from navcore.runner import run_baseline_episode

    base = receipt_path.parent
    ident, dataset, replica = base.name, base.parent.name, base.parent.parent.name
    target = destination/replica/dataset/(ident+'.json')
    receipt = load_json(receipt_path)
    key = dict(reference_run=receipt['directory'], reference_source=plan['runtime_sha256'], candidate_source=candidate_sha)
    try:
        recorded = base/receipt['directory']
        old_result = load_json(recorded/'result.json')
        audited = audit_episode(recorded, old_result)
        require(all(receipt[k] == v for k, v in audited.items()), 'Reference receipt changed')
        public = load_json(study/'raw'/dataset/(ident+'.json'))
        require(digest(public) == plan['raw_hashes'][dataset][ident], 'Public input changed')
        with TemporaryDirectory(prefix='nav-equivalence-') as temp:
            current = Path(temp).resolve()/'flight'
            transport = RecordedTransport(recorded, current)
            # A function bound to this transport would otherwise receive no Session instance.
            def replay_send(session, prepared, **options):
                return transport.send(session, prepared, **options)
            with patch.object(requests.Session, 'send', replay_send):
                new_result = run_baseline_episode(dataset, ident, public, current, REPO/'datasets', training, 'offline')
            transport.verify_end()
            require(relocate(new_result, current, recorded) == old_result, 'Final result changed')
            files = ['initialized.json', 'navigation/trace.json']
            for name in files:
                before, after = recorded/name, current/name
                require(before.is_file() == after.is_file(), f'{name} presence changed')
                if before.is_file():
                    actual = relocate(load_json(after), current, recorded)
                    expected = load_json(before)
                    changed = [k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)]
                    require(not changed, f'{name} differs at {changed}')
            truth = load_json(study/'scoring'/dataset/(ident+'.json'))
            require(digest(truth) == plan['truth_hashes'][dataset][ident], 'Scoring label changed')
            value, success = score(dataset, new_result, truth)
            require((value, success) == score(dataset, old_result, truth), 'Benchmark score changed')
            row = dict(**key, verified=True, initialization=audited['init'], navigation=audited['nav'],
                       perceptions=len(transport.sensor_ids), termination=new_result['termination'], value=value, success=bool(success))
    except (Diverged, Exception) as exc:
        save_json(target, dict(**key, verified=False, detail=f'{type(exc).__name__}: {exc}'))
        raise RuntimeError(f'{replica}/{dataset}/{ident}: {exc}') from exc
    save_json(target, row)
    return len(transport.calls)


def run(args):
    source, candidate, output = (p.resolve() for p in (args.reference, args.candidate, args.output))
    plan = load_json(source/'protocol.json')
    candidate_sha = load_json(candidate/'protocol.json')['runtime_sha256']
    checked = {}
    for p in output.glob('repeat-*/*/*.json'):
        row = load_json(p)
        if row.get('verified') and row['candidate_source'] == candidate_sha and row['reference_source'] == plan['runtime_sha256']:
            checked[p.relative_to(output).with_suffix('')] = row['reference_run']
    targets = [Path(f'repeat-{repeat}')/dataset/ident for dataset in DATASETS
               for ident in plan['ids'][dataset][:args.per_dataset or None] for repeat in (1, 2)]
    os.environ['OPENBLAS_NUM_THREADS'] = os.environ['OMP_NUM_THREADS'] = '1'
    with ProcessPoolExecutor(args.workers, initializer=initialize_worker, initargs=(source, candidate, output)) as pool:
        while True:
            pending = []
            for relative in targets:
                receipt = source/relative/'accepted.json'
                if receipt.is_file() and checked.get(relative) != load_json(receipt)['directory']:
                    pending.append(receipt)
            if pending:
                for count, sent in enumerate(pool.map(verify, pending), 1):
                    relative = pending[count-1].parent.relative_to(source)
                    checked[relative] = load_json(pending[count-1])['directory']
                    if count == len(pending) or count % 100 == 0:
                        print('verified', len(checked), 'requested', len(targets), flush=True)
            if all(t in checked for t in targets) or not args.follow:
                break
            time.sleep(12)
    rows = [(p.parts[1], load_json((output/p).with_suffix('.json'))) for p in targets if p in checked]
    datasets = {}
    for ds in DATASETS:
        group = [row for dataset, row in rows if dataset == ds]
        datasets[ds] = dict(trajectories=len(group), initialization=sum(r['initialization'] for r in group),
                            navigation=sum(r['navigation'] for r in group), perceptions=sum(r['perceptions'] for r in group))
    name = 'pilot-report.json' if args.per_dataset else 'report.json'
    save_json(output/name, dict(reference_source=plan['runtime_sha256'], candidate_source=candidate_sha,
                                requested=len(targets), verified=len(rows), complete=len(rows)==len(targets), datasets=datasets))
    print(datasets, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--per-dataset', type=int, default=0)
    parser.add_argument('--follow', action='store_true', help='Also verify trajectories accepted later')
    run(parser.parse_args())

