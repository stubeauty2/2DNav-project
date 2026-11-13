"""Run frozen full-size ablations in isolated workers and aggregate every planned episode."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import getpass
import json
from math import comb
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from AVDN.agent.io import load_json, save_json
from evidence_memory_report import report


def worker(root, dataset, index):
    shard = root / dataset / f'shard_{index}'
    manifest = load_json(shard / 'sample_manifest.json')
    status = shard / 'worker_status.json'

    def update(stage, **details):
        save_json(status, dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(), **details))

    try:
        if dataset == 'satnav':
            from SatNav.initialization.client import initialize
            from SatNav.semantic_plan import prepare_plans
            shared = shard / 'shared'
            update('initialization')
            outcomes = initialize(shared, model='qwen3.7-flash')
            if len(outcomes) != len(manifest['episode_ids']) or any(r['status'] != 'ok' for r in outcomes):
                raise RuntimeError('Initialization requires recovery; all selected IDs remain frozen')
            update('semantic_planning')
            prepare_plans(shared, model='qwen3.7-flash', allow_qualitative=True)
            for variant in manifest['variants']:
                folder = shard / variant
                folder.mkdir(exist_ok=True)
                for name in ('episodes.jsonl', 'initialization_results.jsonl', 'semantic_plans.jsonl',
                             'evaluator_only.jsonl', 'frozen_training_text_prior.json'):
                    shutil.copy2(shared / name, folder / name)
        for variant in manifest['variants']:
            update('navigation', variant=variant)
            command = [sys.executable, '-B', 'tests/evidence_memory_run.py', str(shard),
                       '--dataset', dataset, '--variants', variant, '--model', 'qwen3.7-flash']
            if variant != 'off':
                baseline = shard / 'off' / ('avdn' if dataset == 'avdn' else '')
                command += ['--prefix-root', str(baseline)]
            subprocess.run(command, check=True)
        update('complete')
    except Exception as exc:
        update('failed', error=f'{type(exc).__name__}: {exc}')
        raise


def aggregate(root):
    summaries = {}
    for dataset in ('avdn', 'satnav'):
        folder = root / dataset
        manifest = load_json(folder / 'sample_manifest.json')
        shards = [folder / f'shard_{i}' for i in range(manifest['shards'])]
        ids = [ident for shard in shards for ident in load_json(shard / 'sample_manifest.json')['episode_ids']]
        if len(ids) != len(set(ids)) or set(ids) != set(manifest['episode_ids']):
            raise ValueError('Shards do not partition the frozen sample')
        summaries[dataset] = {}
        runtime_hashes = {load_json(shard / variant / ('avdn' if dataset == 'avdn' else '') /
                                   'run_manifest.json')['runtime_sha256']
                          for shard in shards for variant in manifest['variants']}
        if len(runtime_hashes) != 1:
            raise ValueError(f'Mixed runtime versions in {dataset} ablation')
        for variant in manifest['variants'][1:]:
            parts = [report(shard, dataset, ('off', variant)) for shard in shards]
            if not all(part['complete'] for part in parts):
                raise ValueError(f'Incomplete paired evaluation for {dataset}/{variant}')
            if any(part['models'] != parts[0]['models'] for part in parts):
                raise ValueError('Models differ between shards')
            metrics = []
            for index, first in enumerate(parts[0]['metrics']):
                combined = {key: sum(part['metrics'][index][key] for part in parts)
                            for key in ('baseline', 'module', 'gained', 'lost', 'count')}
                discordant = combined['gained'] + combined['lost']
                combined['exact_mcnemar_p'] = min(1., 2 * sum(comb(discordant, k) for k in range(
                    min(combined['gained'], combined['lost']) + 1)) / 2**discordant)
                combined['iou_threshold'] = first['iou_threshold']
                metrics.append(combined)
            costs = {name: {key: sum(part['costs'][name][key] for part in parts)
                            for key in parts[0]['costs'][name]} for name in ('off', variant)}
            continuous = {}
            for name in ('off', variant):
                count = sum(part['continuous_values'][name]['count'] for part in parts)
                total = sum((part['continuous_values'][name]['mean'] or 0.) *
                            part['continuous_values'][name]['count'] for part in parts)
                continuous[name] = dict(count=count, mean=total / count if count else None)
            result = dict(complete=True, dataset=dataset, variants=['off', variant],
                          models=parts[0]['models'], metrics=metrics, costs=costs,
                          continuous_metric=parts[0]['continuous_metric'], continuous_values=continuous,
                          sources=[part['sources'] for part in parts], scope=manifest['purpose'])
            save_json(folder / f'off_vs_{variant}.json', result)
            summaries[dataset][variant] = metrics
        if dataset == 'satnav':
            stratified = {}
            for variant in manifest['variants']:
                evaluations = {row['episode_id']: row for shard in shards
                               for row in load_json(shard / variant / 'evaluation.json')['episodes']}
                groups = {}
                for split in ('all', 'val_seen', 'val_unseen'):
                    for level in ('all', 0, 1, 2, 3):
                        selected = [ident for ident, meta in manifest['episode_metadata'].items()
                                    if (split == 'all' or meta['split'] == split)
                                    and (level == 'all' or meta['difficulty'] == level)]
                        values = [evaluations[ident] for ident in selected]
                        distances = [value['stop_distance_m'] for value in values
                                     if value.get('stop_distance_m') is not None]
                        groups[f'{split}/difficulty_{level}'] = dict(count=len(values),
                            successes=sum(bool(value['success']) for value in values),
                            distance_count=len(distances),
                            mean_stop_distance_m=sum(distances) / len(distances) if distances else None)
                stratified[variant] = groups
            save_json(folder / 'stratified_results.json', stratified)
    save_json(root / 'summary.json', summaries)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--dataset', choices=('avdn', 'satnav'))
    parser.add_argument('--shard', type=int)
    parser.add_argument('--aggregate-only', action='store_true')
    args = parser.parse_args()
    if args.aggregate_only:
        print(json.dumps(aggregate(args.root), indent=2))
        return
    if not (os.environ.get('DASHSCOPE_API_KEY') or os.environ.get('API_KEY')):
        os.environ['DASHSCOPE_API_KEY'] = getpass.getpass('API key: ')
    os.environ.setdefault('SAM3_URL', 'http://127.0.0.1:8765')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    if args.worker:
        worker(args.root, args.dataset, args.shard)
        return
    from AVDN.initialization.client import call_model, DEFAULT_URL
    from AVDN.tools.sam3 import SAM3
    if not SAM3(os.environ['SAM3_URL']).available():
        raise RuntimeError('SAM3 service unavailable')
    key = os.environ.get('DASHSCOPE_API_KEY') or os.environ['API_KEY']
    response = call_model(DEFAULT_URL, 'qwen3.7-flash', key,
                          [dict(role='user', content='Return one JSON object with ok set to true.')],
                          timeout=90, enable_thinking=False, max_tokens=64, response_format={'type': 'json_object'})
    save_json(args.root / 'model_preflight.json', response)
    if response['status'] != 200:
        raise RuntimeError('Flash model preflight failed')

    def launch(dataset, index):
        shard = args.root / dataset / f'shard_{index}'
        with (shard / 'worker.log').open('a', encoding='utf-8') as log:
            command = [sys.executable, '-B', __file__, str(args.root), '--worker',
                       '--dataset', dataset, '--shard', str(index)]
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        return dataset, index

    failures = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(launch, dataset, index): (dataset, index)
                   for dataset in ('avdn', 'satnav')
                   for index in range(load_json(args.root / dataset / 'sample_manifest.json')['shards'])}
        for future in as_completed(futures):
            try:
                print('completed', future.result(), flush=True)
            except Exception as exc:
                failures.append(dict(worker=futures[future], error=str(exc)))
                print('worker failed', futures[future], flush=True)
    if failures:
        save_json(args.root / 'worker_failures.json', failures)
        raise RuntimeError('Some workers require recovery; successful work is retained')
    print(json.dumps(aggregate(args.root), indent=2), flush=True)


if __name__ == '__main__':
    main()
