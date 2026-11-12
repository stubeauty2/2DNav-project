"""Freeze outcome-blind samples outside the memory module's development episodes."""
import argparse
import hashlib
import json
from pathlib import Path
import random


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def write_jsonl(path, rows):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), encoding='utf-8')


def prepare(destination, count=20, seed=20261114):
    destination = Path(destination)
    if destination.exists():
        raise ValueError('Use a fresh output directory to preserve the frozen selection')
    if count <= 0 or count % 2:
        raise ValueError('Use a positive even count for balanced SatNav splits')
    excluded = set()
    for prior_root in ('out/evidence_memory_development', 'out/evidence_memory_holdout'):
        for path in Path(prior_root).rglob('sample_manifest.json'):
            manifest = json.loads(path.read_text(encoding='utf-8'))
            excluded.update(manifest['episode_ids'])
            excluded.update(manifest.get('excluded', []))
    avdn_source = Path('out/18_avdn_full/20261030_cbd2df0')
    avdn_public = [json.loads(path.read_text(encoding='utf-8'))
                   for path in sorted((avdn_source / 'episodes').glob('*/public_episode.json'))]
    avdn_public = {row['episode_id']: row for row in avdn_public if 'initialization' in row}
    satnav_source = Path('out/satnav/validation100_search_prior_20261111')
    satnav_public = {}
    satnav_initialization = {}
    satnav_plans = {}
    for shard in sorted(satnav_source.glob('shard_*')):
        for filename, records in [('episodes.jsonl', satnav_public),
                                  ('initialization_results.jsonl', satnav_initialization),
                                  ('semantic_plans.jsonl', satnav_plans)]:
            records.update({row['episode_id']: row for row in read_jsonl(shard / filename)})
    rng = random.Random(seed)
    avdn_ids = rng.sample(sorted(set(avdn_public) - excluded), count)
    satnav_ids = []
    for split in ('val_seen', 'val_unseen'):
        pool = sorted(ident for ident in satnav_public if ident not in excluded and f'-{split}-' in ident)
        satnav_ids.extend(rng.sample(pool, count // 2))
    # Read evaluator-only annotations after freezing IDs. Selection uses public IDs only.
    avdn_private = json.loads((avdn_source / 'evaluator_only.json').read_text(encoding='utf-8'))
    satnav_private = {row['episode_id']: row for row in read_jsonl(satnav_source / 'evaluator_only.jsonl')}
    settings = [('avdn', avdn_ids, avdn_public, avdn_private,
                 ['off', 'history_evidence', 'instruction_graph']),
                ('satnav', satnav_ids, satnav_public, satnav_private,
                 ['off', 'visual_alternatives', 'visual_independent'])]
    for dataset, ids, public, private, variants in settings:
        root = destination / dataset
        root.mkdir(parents=True)
        manifest = dict(seed=seed, episode_ids=ids, excluded=sorted(excluded), variants=variants,
                        purpose='Held out from memory module development; historical project inputs and initialization reused; outcome-blind fixed sample',
                        initialization='Frozen existing public initialization shared by every variant',
                        public_sha256=hashlib.sha256(json.dumps([public[i] for i in ids], sort_keys=True).encode()).hexdigest())
        (root / 'sample_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        for variant in variants:
            folder = root / variant / 'avdn' if dataset == 'avdn' else root / variant
            folder.mkdir(parents=True)
            write_jsonl(folder / 'episodes.jsonl', [public[i] for i in ids])
            write_jsonl(folder / 'evaluator_only.jsonl', [dict(private[i], episode_id=i) for i in ids])
            if dataset == 'satnav':
                write_jsonl(folder / 'initialization_results.jsonl', [satnav_initialization[i] for i in ids])
                write_jsonl(folder / 'semantic_plans.jsonl', [satnav_plans[i] for i in ids])
                prior = satnav_source / 'shard_0' / 'frozen_training_text_prior.json'
                (folder / prior.name).write_bytes(prior.read_bytes())
    return {dataset: ids for dataset, ids, *_ in settings}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261114)
    args = parser.parse_args()
    print(json.dumps(prepare(args.destination, args.count, args.seed), indent=2))
