"""Paired online decision-model comparison on the frozen difficulty-stratified cohort."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import getpass
import os
from pathlib import Path
import shutil
import subprocess
import sys

WORKSPACE = Path(__file__).resolve().parents[1]
RUNTIME = WORKSPACE / 'tests/satnav_model_comparison_runtime'
ROOT = WORKSPACE / 'out/satnav_decision35_vs37_20261115'
SOURCE = WORKSPACE / 'out/evidence_memory_full_v1_20261113/satnav'
MODELS = ('qwen3.7-plus', 'qwen3.5-flash')
sys.path.insert(0, str(RUNTIME))
from AVDN.agent.io import load_json, save_json, read_jsonl


def prepare():
    ROOT.mkdir(exist_ok=False)
    manifest = load_json(SOURCE / 'sample_manifest.json')
    assert len(set(manifest['episode_ids'])) == 100
    manifest.pop('model', None)
    manifest['variants'] = list(MODELS)
    manifest['decision_models'] = list(MODELS)
    manifest['review_model'] = 'qwen3.8-max'
    manifest['purpose'] = 'Paired online model comparison on previously fixed stratified cohort'
    save_json(ROOT / 'sample_manifest.json', manifest)
    save_json(ROOT / 'protocol.json', dict(
        decision_models=MODELS, review_model='qwen3.8-max', initialization_model='qwen3.8-flash',
        planning_model='qwen3.8-flash', max_rounds=18, max_requests=72, grounder='sam3',
        count=100, sampling='Previously fixed LandmarkSet cohort, 25 per difficulty, 50 seen and 50 unseen',
        source_branch='navAgent-SatNav', source_commit=load_json(RUNTIME / 'provenance.json')['commit'],
        evaluation='Confirmed stop within 30m', reproduction='Both decision-model runs use online inference',
        scope='Paired development comparison on previously used cohort'))
    for index in range(2):
        shared = ROOT / f'shard_{index}/shared'
        shared.mkdir(parents=True)
        for name in ('inputs.jsonl', 'evaluator_only.jsonl', 'frozen_training_text_prior.json'):
            shutil.copy2(SOURCE / f'shard_{index}/shared' / name, shared / name)
        assert len(read_jsonl(shared / 'inputs.jsonl')) == 50


def worker(index):
    from SatNav.initialization.client import initialize
    from SatNav.semantic_plan import prepare_plans
    from SatNav.run import run
    from SatNav.evaluate import evaluate
    shard = ROOT / f'shard_{index}'
    shared = shard / 'shared'
    os.chdir(RUNTIME)
    save_json(shard / 'status.json', dict(stage='initialization'))
    outcomes = initialize(shared, model='qwen3.8-flash')
    assert len(outcomes) == 50 and all(x['status'] == 'ok' for x in outcomes)
    save_json(shard / 'status.json', dict(stage='semantic_planning'))
    prepare_plans(shared, model='qwen3.8-flash', allow_qualitative=True)
    plans = read_jsonl(shared / 'semantic_plans.jsonl')
    assert len(plans) == 50
    # The branch runner already handles missing valid plans through its baseline policy.
    # Keep the same planning outcomes for both decision models.
    # Reverse order on the second shard to reduce a systematic time-order difference.
    order = MODELS if index == 0 else tuple(reversed(MODELS))
    for model in order:
        folder = shard / model
        folder.mkdir(exist_ok=True)
        for name in ('episodes.jsonl', 'initialization_results.jsonl', 'semantic_plans.jsonl',
                     'evaluator_only.jsonl', 'frozen_training_text_prior.json'):
            shutil.copy2(shared / name, folder / name)
        save_json(shard / 'status.json', dict(stage='navigation', decision_model=model))
        run(folder, model='qwen3.8-max', decision_model=model, route_guidance=True,
            route_stop_gate=True, partial_route=True, search_prior=True,
            max_rounds=18, max_requests=72)
        evaluate(folder)
    save_json(shard / 'status.json', dict(stage='complete'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--worker', type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    if not (os.environ.get('DASHSCOPE_API_KEY') or os.environ.get('API_KEY')):
        os.environ['DASHSCOPE_API_KEY'] = getpass.getpass('API key: ')
    os.environ['SAM3_URL'] = 'http://127.0.0.1:8765'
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
    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(launch, range(2)))


if __name__ == '__main__':
    main()
