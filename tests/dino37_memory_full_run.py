"""Pair historical 99/432 Qwen3.7-Plus navigation with candidate image history."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import getpass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

WORKSPACE = Path(__file__).resolve().parents[1]
RUNTIME = WORKSPACE / 'tests/dino37_memory_runtime'
SOURCE = WORKSPACE / 'out/22_avdn213_decision37/20261103/avdn'
RETRY = SOURCE.parent / 'retry_network53_01/avdn'
ROOT = WORKSPACE / 'out/dino37_candidate_memory_full_v2_20261115'
VARIANTS = ('baseline', 'candidate_images')
SHARDS = 4
sys.path.insert(0, str(RUNTIME))
from AVDN.agent.io import load_json, save_json, read_jsonl, write_jsonl, digest


def prepare():
    import shapely
    from shapely.validation import make_valid
    shapely.make_valid = make_valid
    from AVDN.agent.evaluate import iou
    entries = read_jsonl(SOURCE / 'episodes.jsonl')
    truth = {row['episode_id']: row for row in read_jsonl(SOURCE / 'evaluator_only.jsonl')}
    retry_ids = set(load_json(RETRY / 'retry_manifest.json')['episode_ids'])
    assert len(entries) == len(truth) == 432 and len(retry_ids) == 53
    assert {row['episode_id'] for row in entries} == set(truth)
    assert retry_ids <= set(truth)
    rows = []
    for entry in entries:
        ident = entry['episode_id']
        source = RETRY if ident in retry_ids else SOURCE
        path = source / 'episodes' / ident / 'result.json'
        result = load_json(path)
        assert result['completed']
        value = iou(result['final']['evaluation_polygon_xy_m'], truth[ident]['evaluation_polygon_xy_m']) if result['final'] else None
        rows.append(dict(episode_id=ident, iou=value, result_path=str(path),
                         retry_replacement=ident in retry_ids, termination=result['termination']))
    assert sum((row['iou'] or 0) > .4 for row in rows) == 99
    ROOT.mkdir(exist_ok=False)
    save_json(ROOT / 'baseline_audit.json', dict(count=432, successes=99, threshold='IoU > 0.4', rows=rows))
    save_json(ROOT / 'historical_references.json', {row['episode_id']: str(Path(row['result_path']).parent / 'requests') for row in rows})
    save_json(ROOT / 'protocol.json', dict(variants=VARIANTS, count=432, shards=SHARDS,
        decision_model='qwen3.7-plus', review_model='qwen3.8-flash', observation_grounder='dino',
        comparisons=[['baseline', 'candidate_images']], threshold='IoU > 0.4',
        scope='Full-split transfer of the selected Qwen3.5 history module to the historical Qwen3.7-Plus baseline',
        reproduction='Historical 99/432 control reproduced with identical-input replay; history calls online after divergence',
        historical_errors='Replay recorded transient errors in an identical prefix, preserving original feedback and request consumption',
        historical_retry_rule='Replace all 53 listed network failures with their retry outcomes, including failures'))
    for index in range(SHARDS):
        selected = entries[index::SHARDS]
        for variant in VARIANTS:
            folder = ROOT / f'shard_{index}' / variant
            folder.mkdir(parents=True)
            write_jsonl(folder / 'episodes.jsonl', selected)
            write_jsonl(folder / 'evaluator_only.jsonl', [truth[row['episode_id']] for row in selected])


def worker(index):
    from AVDN.history_agent import HistoryAgent
    from AVDN.candidate_history import CandidateHistoryAgent
    from AVDN.tools.views import Environment
    from AVDN.tools.llm import Model, AgentBudget
    from AVDN.tools.sam3 import SAM3
    from AVDN.tools.dino import GroundingDINO
    from AVDN.tools.locate_anything import LocateAnything
    import shapely
    from shapely.validation import make_valid
    shapely.make_valid = make_valid
    from AVDN.agent.evaluate import evaluate
    shard = ROOT / f'shard_{index}'
    references = load_json(ROOT / 'historical_references.json')
    expected = {row['episode_id']: row for row in load_json(ROOT / 'baseline_audit.json')['rows']}
    runtime_hash = digest({str(path.relative_to(RUNTIME)): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in sorted(RUNTIME.rglob('*.py'))})
    sam, dino = SAM3('http://127.0.0.1:8765'), GroundingDINO('http://127.0.0.1:8766')
    if not sam.available() or not dino.available():
        raise RuntimeError('Historical grounding services unavailable')
    for variant in VARIANTS:
        folder = shard / variant
        entries = read_jsonl(folder / 'episodes.jsonl')
        manifest = dict(runtime_sha256=runtime_hash, public_sha256=digest(entries),
            decision_model='qwen3.7-plus', review_model='qwen3.8-flash', variant=variant,
            max_rounds=12, max_requests=48, observation_grounder='dino', threshold='IoU > 0.4')
        if (folder / 'run_manifest.json').exists():
            assert load_json(folder / 'run_manifest.json') == manifest
        save_json(folder / 'run_manifest.json', manifest)
        shutil.copytree(RUNTIME / 'AVDN', folder / 'source/AVDN', dirs_exist_ok=True)
        budget = AgentBudget(folder / 'budget.json', None, save_json)
        save_json(shard / 'status.json', dict(stage='running', variant=variant))
        for entry in entries:
            ident = entry['episode_id']
            output = folder / 'episodes' / ident
            if (output / 'result.json').exists() and load_json(output / 'result.json')['completed']:
                continue
            reference = Path(references[ident]) if variant == 'baseline' else shard / 'baseline' / 'episodes' / ident / 'requests'
            env = Environment(entry['environment'], output / 'views')
            try:
                model = Model(output / 'requests', budget, 'qwen3.8-flash', os.environ['DASHSCOPE_API_KEY'],
                    enable_thinking=False, prefix_directory=reference, replay_historical_errors=True,
                    request_timeout=180, connect_timeout=90)
                agent_type = HistoryAgent if variant == 'baseline' else CandidateHistoryAgent
                options = {} if variant == 'baseline' else dict(retrieve_images=True)
                agent = agent_type(entry, env, model, sam, output, history_mode='off',
                    normalize_review=variant != 'baseline', observation_grounder='dino',
                    grounders=dict(dino=dino, locate_anything=LocateAnything(None)), **options)
                result = agent.run()
                print(variant, ident, result['termination'], flush=True)
                if result['termination'] == 'interface_error':
                    failures = [p.name for p in (output / 'requests').glob('[0-9]*.json')
                                if load_json(p).get('status') == 'api_error' and not load_json(p).get('prefix_replayed')]
                    if failures:
                        save_json(shard / 'status.json', dict(stage='transport_failure', variant=variant,
                                  episode_id=ident, requests=failures))
                        raise RuntimeError('Transport failure requires recovery')
            finally:
                env.close()
        evaluate(folder)
        if variant == 'baseline':
            rows = load_json(folder / 'evaluation.json')['rows']
            assert all(abs((row.get('iou') or 0) - (expected[row['episode_id']]['iou'] or 0)) < 1e-12 for row in rows)
            save_json(shard / 'baseline_reproduction_audit.json', dict(count=len(rows), all_iou_match=True))
    save_json(shard / 'status.json', dict(stage='complete'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--worker', type=int, choices=range(SHARDS))
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    if not os.environ.get('DASHSCOPE_API_KEY'):
        os.environ['DASHSCOPE_API_KEY'] = os.environ.get('API_KEY') or getpass.getpass('API key: ')
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'
    if args.worker is not None:
        worker(args.worker)
        return
    def launch(index):
        with (ROOT / f'shard_{index}/worker.log').open('a', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-B', __file__, '--worker', str(index)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        print('completed', index, flush=True)
    with ThreadPoolExecutor(max_workers=SHARDS) as executor:
        list(executor.map(launch, range(SHARDS)))


if __name__ == '__main__':
    main()
