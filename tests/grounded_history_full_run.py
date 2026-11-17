"""Full-split cross-model ablation of review and action history."""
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
MODEL_VERSION = os.environ.get('HISTORY_DECISION_VERSION', '37')
assert MODEL_VERSION in ('35', '37')
EXPERIMENT = os.environ.get('HISTORY_EXPERIMENT', 'grounded')
assert EXPERIMENT in ('grounded', 'loop', 'nohistory', 'unified')
DECISION_MODEL = 'qwen3.5-flash' if MODEL_VERSION == '35' else 'qwen3.7-plus'
RUNTIME = WORKSPACE / f'tests/{EXPERIMENT}{MODEL_VERSION}_runtime'
PREVIOUS = WORKSPACE / ('out/dino35_candidate_memory_full_20261115' if MODEL_VERSION == '35'
                        else 'out/dino37_candidate_memory_full_v2_20261115')
ROOT = WORKSPACE / f'out/{EXPERIMENT}_history{MODEL_VERSION}_full_20261116'
REPEAT = os.environ.get('HISTORY_REPEAT') == '1'
if REPEAT:
    assert EXPERIMENT == 'unified'
    ROOT = WORKSPACE / f'out/unified_history{MODEL_VERSION}_repeat_20261117'
VARIANTS = {
    'grounded': ('baseline', 'grounded_history', 'review_history', 'action_history'),
    'loop': ('baseline', 'loop_history'),
    'nohistory': ('baseline', 'no_history'),
    'unified': ('baseline', 'no_history', 'unified_history'),
}[EXPERIMENT]
SHARDS = 4 if EXPERIMENT == 'grounded' else 2
sys.path.insert(0, str(RUNTIME))
from AVDN.agent.io import load_json, save_json, read_jsonl, write_jsonl, digest


def prepare():
    audit = load_json(PREVIOUS / 'baseline_audit.json')
    assert len(audit['rows']) == 432
    if list(ROOT.glob('shard_*/*/run_manifest.json')):
        raise RuntimeError('Cannot prepare an experiment with started workers')
    ROOT.mkdir(exist_ok=True)
    save_json(ROOT / 'baseline_audit.json', audit)
    references = {}
    entries = []
    truth = {}
    for previous in sorted(PREVIOUS.glob('shard_*/baseline')):
        previous_entries = read_jsonl(previous / 'episodes.jsonl')
        entries.extend(previous_entries)
        truth.update({row['episode_id']: row for row in read_jsonl(previous / 'evaluator_only.jsonl')})
        for entry in previous_entries:
            references[entry['episode_id']] = str(previous / 'episodes' / entry['episode_id'] / 'requests')
    assert len(entries) == len(truth) == 432
    for index in range(SHARDS):
        selected = entries[index::SHARDS]
        for variant in VARIANTS:
            folder = ROOT / f'shard_{index}' / variant
            folder.mkdir(parents=True, exist_ok=True)
            write_jsonl(folder / 'episodes.jsonl', selected)
            write_jsonl(folder / 'evaluator_only.jsonl', [truth[row['episode_id']] for row in selected])
    assert len(references) == 432
    save_json(ROOT / 'historical_references.json', references)
    save_json(ROOT / 'protocol.json', dict(variants=VARIANTS, count=432, shards=SHARDS,
        decision_model=DECISION_MODEL, review_model='qwen3.8-flash', observation_grounder='dino',
        comparisons=[['baseline', variant] for variant in VARIANTS[1:]] + (
            [['no_history', 'unified_history']] if EXPERIMENT == 'unified' else []), threshold='IoU > 0.4',
        scope='Full-split cross-model shared memory configuration with component ablations',
        reproduction=('Fresh online baseline and whole-module-off runs; whole-module-on replays this baseline until input divergence'
                      if REPEAT else 'Historical control reproduced with identical-input replay; memory calls online after divergence')))


def worker(index):
    from AVDN.history_agent import HistoryAgent
    from AVDN.grounded_history import GroundedHistoryAgent
    memory_agent = GroundedHistoryAgent
    if EXPERIMENT in ('nohistory', 'unified'):
        from AVDN.no_history import NoHistoryAgent
        memory_agent = NoHistoryAgent
    if EXPERIMENT == 'unified':
        from AVDN.unified_history import UnifiedHistoryAgent
        memory_agent = UnifiedHistoryAgent
    if EXPERIMENT == 'loop':
        from AVDN.loop_history import LoopHistoryAgent
        memory_agent = LoopHistoryAgent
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
    expected = {row['episode_id']: row
                for path in PREVIOUS.glob('shard_*/baseline/evaluation.json')
                for row in load_json(path)['rows']}
    assert len(expected) == 432
    runtime_hash = digest({str(path.relative_to(RUNTIME)): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in sorted(RUNTIME.rglob('*.py'))})
    sam, dino = SAM3('http://127.0.0.1:8765'), GroundingDINO('http://127.0.0.1:8766')
    if not sam.available() or not dino.available():
        raise RuntimeError('Historical grounding services unavailable')
    selected_variants = os.environ.get('HISTORY_RUN_VARIANTS', '').split(',')
    selected_variants = [value.strip() for value in selected_variants if value.strip()] or VARIANTS
    if not set(selected_variants) <= set(VARIANTS):
        raise ValueError('Unknown requested history variant')
    for variant in selected_variants:
        folder = shard / variant
        entries = read_jsonl(folder / 'episodes.jsonl')
        manifest = dict(runtime_sha256=runtime_hash, public_sha256=digest(entries),
            decision_model=DECISION_MODEL, review_model='qwen3.8-flash', variant=variant,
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
            if EXPERIMENT == 'unified' and variant == 'no_history' and not REPEAT:
                matches = list((WORKSPACE / f'out/nohistory_history{MODEL_VERSION}_full_20261116').glob(
                    f'shard_*/no_history/episodes/{ident}/requests'))
                assert len(matches) == 1
                reference = matches[0]
            if REPEAT and variant in ('baseline', 'no_history'):
                reference = None
            env = Environment(entry['environment'], output / 'views')
            try:
                model = Model(output / 'requests', budget, 'qwen3.8-flash', os.environ['DASHSCOPE_API_KEY'],
                    enable_thinking=False, prefix_directory=reference, replay_historical_errors=True,
                    request_timeout=180, connect_timeout=90)
                agent_type = HistoryAgent if variant == 'baseline' else memory_agent
                if variant == 'no_history':
                    agent_type = NoHistoryAgent
                options = {} if variant in ('baseline', 'no_history') else dict(
                    remember_reviews=variant != 'action_history',
                    remember_actions=variant != 'review_history')
                agent = agent_type(entry, env, model, sam, output, history_mode='off',
                    normalize_review=variant not in ('baseline', 'no_history'), observation_grounder='dino',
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
        if variant == 'baseline' and not REPEAT:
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
