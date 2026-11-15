"""Full 432-case DINO memory ablations with frozen historical public inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import getpass
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

RUNTIME = Path(__file__).resolve().parent / 'dino35_memory_runtime'
sys.path.insert(0, str(RUNTIME))
from AVDN.agent.io import load_json, save_json, read_jsonl, write_jsonl, digest

ROOT = Path('out/dino35_context_memory_full_v2_20261114')
SOURCE = Path('out/21_avdn213_decision35/20261103/avdn')
VARIANTS = ('baseline', 'repaired', 'map', 'review_map')
EXECUTION_SUITE = False
REPLICATION_SUITE = False
SHARDS = 2


def worker(index):
    from AVDN.history_agent import HistoryAgent
    from AVDN.execution_memory import ExecutionMemoryAgent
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
    runtime_hash = digest({str(p.relative_to(RUNTIME)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(RUNTIME.rglob('*.py'))})
    sam = SAM3('http://127.0.0.1:8765')
    dino = GroundingDINO('http://127.0.0.1:8766')
    if not sam.available() or not dino.available():
        raise RuntimeError('Historical grounding services unavailable')
    for variant in VARIANTS:
        folder = shard / variant
        entries = read_jsonl(folder / 'episodes.jsonl')
        manifest = dict(runtime_sha256=runtime_hash, public_sha256=digest(entries),
                        decision_model='qwen3.5-flash', review_model='qwen3.8-flash',
                        variant=variant, max_rounds=12, max_requests=48,
                        observation_grounder='dino', threshold='IoU > 0.4')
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
            if REPLICATION_SUITE:
                reference = None if variant == 'baseline' else shard / 'baseline' / 'episodes' / ident / 'requests'
            elif EXECUTION_SUITE:
                prior_variant = 'review_map' if variant in ('review_map', 'execution_map') else 'baseline'
                reference = Path('out/dino35_context_memory_full_v2_20261114') / f'shard_{index}' / prior_variant / 'episodes' / ident / 'requests'
            else:
                reference = (Path(references[ident]) if variant == 'baseline' else
                             shard / ('baseline' if variant == 'repaired' else 'repaired') / 'episodes' / ident / 'requests')
            env = Environment(entry['environment'], output / 'views')
            try:
                model = Model(output / 'requests', budget, 'qwen3.8-flash',
                              os.environ['DASHSCOPE_API_KEY'], enable_thinking=False,
                              prefix_directory=reference, request_timeout=180, connect_timeout=90)
                agent_type = ExecutionMemoryAgent if variant in ('execution', 'execution_map') else HistoryAgent
                options = {}
                if variant in ('candidate_entities', 'candidate_images'):
                    agent_type = CandidateHistoryAgent
                    options['retrieve_images'] = variant == 'candidate_images'
                history_mode = 'review_map' if variant == 'execution_map' else variant
                agent = agent_type(entry, env, model, sam, output,
                    grounders=dict(dino=dino, locate_anything=LocateAnything(None)),
                    observation_grounder='dino', history_mode=history_mode if history_mode in ('map', 'review_map') else 'off',
                    normalize_review=variant != 'baseline', **options)
                result = agent.run()
                print(variant, ident, result['termination'], flush=True)
                if result['termination'] == 'interface_error':
                    failures = [p.name for p in (output / 'requests').glob('*.json')
                                if load_json(p).get('status') == 'api_error']
                    if failures:
                        save_json(shard / 'status.json', dict(stage='transport_failure',
                                  variant=variant, episode_id=ident, requests=failures))
                        raise RuntimeError('Transport failure requires recovery')
            finally:
                env.close()
        evaluate(folder)
    save_json(shard / 'status.json', dict(stage='complete'))


def main():
    global ROOT, VARIANTS, EXECUTION_SUITE, REPLICATION_SUITE, SHARDS
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--worker', type=int)
    parser.add_argument('--suite', choices=('map', 'execution', 'candidate', 'replication'), default='map')
    args = parser.parse_args()
    EXECUTION_SUITE = args.suite != 'map'
    if EXECUTION_SUITE:
        ROOT = Path('out/dino35_execution_memory_full_20261114')
        VARIANTS = ('baseline', 'review_map', 'execution', 'execution_map')
    if args.suite == 'candidate':
        ROOT = Path('out/dino35_candidate_memory_full_20261115')
        VARIANTS = ('baseline', 'review_map', 'candidate_entities', 'candidate_images')
    if args.suite == 'replication':
        ROOT = Path('out/dino35_candidate_memory_replication_20261115')
        VARIANTS = ('baseline', 'candidate_images')
        REPLICATION_SUITE = True
        SHARDS = 4
    if args.worker is not None and args.worker not in range(SHARDS):
        parser.error('Worker index is outside the configured shard range')
    if args.prepare:
        entries = read_jsonl(SOURCE / 'episodes.jsonl')
        truth = {x['episode_id']: x for x in read_jsonl(SOURCE / 'evaluator_only.jsonl')}
        if EXECUTION_SUITE:
            prior = Path('out/dino35_context_memory_full_v2_20261114')
            ROOT.mkdir(parents=True, exist_ok=False)
            shutil.copy2(prior / 'baseline_audit.json', ROOT / 'baseline_audit.json')
        audit = load_json(ROOT / 'baseline_audit.json')
        assert len(entries) == 432 and {x['episode_id'] for x in entries} == set(truth)
        save_json(ROOT / 'historical_references.json', {
            x['episode_id']: str(Path(x['result_path']).parent / 'requests') for x in audit['rows']})
        for index in range(SHARDS):
            shard = ROOT / f'shard_{index}'
            selected = entries[index::SHARDS]
            for variant in VARIANTS:
                folder = shard / variant
                folder.mkdir(parents=True, exist_ok=False)
                write_jsonl(folder / 'episodes.jsonl', selected)
                write_jsonl(folder / 'evaluator_only.jsonl', [truth[x['episode_id']] for x in selected])
        comparisons = ([['baseline', 'review_map'], ['baseline', 'execution'],
                        ['review_map', 'execution_map'], ['execution', 'execution_map'], ['baseline', 'execution_map']]
                       if EXECUTION_SUITE else [['baseline', 'repaired'], ['repaired', 'map'],
                                               ['repaired', 'review_map'], ['map', 'review_map']])
        if args.suite == 'candidate':
            comparisons = [['baseline', 'review_map'], ['baseline', 'candidate_entities'],
                           ['baseline', 'candidate_images'], ['candidate_entities', 'candidate_images'],
                           ['review_map', 'candidate_images']]
        if REPLICATION_SUITE:
            comparisons = [['baseline', 'candidate_images']]
        scope = ('Full-split independent repeat with fresh online baseline and identical-prefix paired memory run; '
                 'historical public inputs and initialization held fixed'
                 if REPLICATION_SUITE else 'Full-split development ablation after historical result inspection')
        save_json(ROOT / 'protocol.json', dict(variants=VARIANTS, count=432, shards=SHARDS,
                  comparisons=comparisons, threshold='IoU > 0.4',
                  scope=scope,
                  suite=args.suite))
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
            subprocess.run([sys.executable, '-B', __file__, '--suite', args.suite, '--worker', str(index)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        print('completed', index, flush=True)
    with ThreadPoolExecutor(max_workers=SHARDS) as executor:
        list(executor.map(launch, range(SHARDS)))


if __name__ == '__main__':
    main()
