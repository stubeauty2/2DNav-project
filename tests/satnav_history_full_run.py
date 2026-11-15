"""Full fixed 100-trajectory SatNav ablation of transferred history modules."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import getpass
import os
from pathlib import Path
import shutil
import subprocess
import sys

WORKSPACE = Path(__file__).resolve().parents[1]
RUNTIME = WORKSPACE / 'tests/satnav_history_runtime'
ROOT = WORKSPACE / 'out/satnav_history_full_20261115'
SOURCE = WORKSPACE / 'out/satnav_decision35_vs37_20261115'
VARIANTS = ('off', 'direct_map', 'route_map', 'candidate_images')
sys.path.insert(0, str(RUNTIME))
from AVDN.agent.io import load_json, save_json


def prepare():
    ROOT.mkdir(exist_ok=False)
    sample = load_json(SOURCE / 'sample_manifest.json')
    sample['variants'] = list(VARIANTS)
    sample['decision_models'] = ['qwen3.7-plus']
    sample['purpose'] = 'Full fixed stratified cohort history ablation after model comparison'
    save_json(ROOT / 'sample_manifest.json', sample)
    save_json(ROOT / 'protocol.json', dict(
        variants=VARIANTS, count=100, shards=2, decision_model='qwen3.7-plus',
        review_model='qwen3.8-max', grounder='sam3', max_rounds=18, max_requests=72,
        evaluation='Confirmed stop within 30m', source=str(SOURCE),
        scope='Previously used LandmarkSet development cohort; 25 per difficulty and 50 per split',
        reproduction='Identical-prefix response replay, online inference after input divergence'))
    for index in range(2):
        shared = SOURCE / f'shard_{index}/shared'
        for variant in VARIANTS:
            folder = ROOT / f'shard_{index}' / variant
            folder.mkdir(parents=True)
            for name in ('episodes.jsonl', 'initialization_results.jsonl', 'semantic_plans.jsonl',
                         'evaluator_only.jsonl', 'frozen_training_text_prior.json'):
                shutil.copy2(shared / name, folder / name)


def worker(index):
    from SatNav.run import run
    from SatNav.evaluate import evaluate
    os.chdir(RUNTIME)
    shard = ROOT / f'shard_{index}'
    for variant in VARIANTS:
        save_json(shard / 'status.json', dict(stage='navigation', variant=variant))
        reference = SOURCE / f'shard_{index}/qwen3.7-plus' if variant == 'off' else shard / 'off'
        folder = shard / variant
        run(folder, model='qwen3.8-max', decision_model='qwen3.7-plus',
            route_guidance=True, route_stop_gate=True, partial_route=True, search_prior=True,
            max_rounds=18, max_requests=72, history_mode=variant, prefix_root=reference)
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
