"""Freeze the full AVDN split and difficulty-balanced, trajectory-disjoint SatNav inputs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from AVDN.agent.io import digest, save_json, write_jsonl
from SatNav.adapter import local_xy, public_input, raster_spec


def prior_episode_ids():
    ids = set()
    for directory in ('out/satnav', 'out/evidence_memory_development', 'out/evidence_memory_holdout'):
        for path in Path(directory).rglob('sample_manifest.json'):
            value = json.loads(path.read_text(encoding='utf-8'))
            ids.update(value.get('episode_ids', []))
    return ids


def write_shards(root, public, truth, metadata, variants, seed, dataset, shards):
    manifest = dict(dataset=dataset, seed=seed, episode_ids=[r['episode_id'] for r in public],
                    variants=variants, public_sha256=digest(public), episode_metadata=metadata,
                    model='qwen3.7-flash', shards=shards,
                    purpose='Fixed full-split or difficulty-stratified ablation; policies frozen before inference')
    save_json(root / 'sample_manifest.json', manifest)
    for index in range(shards):
        selected = public[index::shards]
        ids = [r['episode_id'] for r in selected]
        shard = root / f'shard_{index}'
        save_json(shard / 'sample_manifest.json', dict(manifest, episode_ids=ids,
                  public_sha256=digest(selected), episode_metadata={i: metadata[i] for i in ids}))
        if dataset == 'satnav':
            (shard / 'shared').mkdir(parents=True, exist_ok=True)
            write_jsonl(shard / 'shared/inputs.jsonl', selected)
            write_jsonl(shard / 'shared/evaluator_only.jsonl', [truth[i] for i in ids])
            shutil.copy2('out/satnav/training_text_prior_20261110.json',
                         shard / 'shared/frozen_training_text_prior.json')
        else:
            for variant in variants:
                folder = shard / variant / 'avdn'
                folder.mkdir(parents=True, exist_ok=True)
                write_jsonl(folder / 'episodes.jsonl', selected)
                write_jsonl(folder / 'evaluator_only.jsonl', [dict(truth[i], episode_id=i) for i in ids])


def prepare(destination, seed=20261113, shards=2):
    destination = Path(destination)
    if not 1 <= shards <= 100:
        raise ValueError('shards must be between 1 and 100')
    if destination.exists():
        raise ValueError('Use a fresh experiment directory')
    annotation = Path('datasets/FULL/test_unseen_full_data.json')
    rows = json.loads(annotation.read_text(encoding='utf-8'))
    expected = ['avdn-' + hashlib.sha256((annotation.name + ':' + str(i)).encode()).hexdigest()[:16]
                for i in range(len(rows))]
    source = Path('out/18_avdn_full/20261030_cbd2df0')
    existing = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
    if len(rows) != 432 or set(existing['episode_ids']) != set(expected):
        raise ValueError('AVDN source does not cover the exact 432-row test_unseen_full split')
    public = [json.loads((source / 'episodes' / ident / 'public_episode.json').read_text(encoding='utf-8'))
              for ident in expected]
    for row, entry in zip(rows, public):
        if row['instructions'] != entry['agent_input']['instruction_raw']:
            raise ValueError('AVDN public instruction differs from the source annotation')
    previous = prior_episode_ids()
    metadata = {ident: dict(source_row=index, previous_memory_sample=ident in previous)
                for index, ident in enumerate(expected)}
    truth = json.loads((source / 'evaluator_only.json').read_text(encoding='utf-8'))
    write_shards(destination / 'avdn', public, truth, metadata,
                 ['off', 'history_evidence', 'review_evidence'], seed, 'avdn', shards)

    dataset = Path('datasets/SatNav')
    all_rows = []
    for split in ('val_seen', 'val_unseen'):
        raw = json.loads((dataset / 'episodes/eval' / split / 'all_episodes.json').read_text(encoding='utf-8'))
        for row in raw if isinstance(raw, list) else raw['episodes']:
            if row['trajectory_type'] == 'LandmarkSet':
                ident = f"satnav-{split}-{row['scene_id']}-{row['episode_id']}"
                key = (split, row['scene_id'], str(row['trajectory_id']))
                all_rows.append((split, ident, key, row))
    excluded = {key for _, ident, key, _ in all_rows if ident in previous}
    strata = defaultdict(lambda: defaultdict(list))
    for split, ident, key, row in all_rows:
        if key not in excluded:
            strata[(split, int(row['instruction']['difficulty_level']))][key].append((ident, row))
    chosen, used = [], set()
    quotas = {'val_seen': [13, 13, 12, 12], 'val_unseen': [12, 12, 13, 13]}
    for split in quotas:
        for difficulty in reversed(range(4)):
            rng = random.Random(f'{seed}:{split}:{difficulty}')
            pool = sorted(key for key in strata[(split, difficulty)] if key not in used)
            count = quotas[split][difficulty]
            if len(pool) < count:
                raise ValueError(f'Insufficient fresh trajectories in {split}, level {difficulty}')
            for key in rng.sample(pool, count):
                ident, row = rng.choice(strata[(split, difficulty)][key])
                chosen.append((split, difficulty, ident, key, row))
                used.add(key)
    random.Random(seed).shuffle(chosen)
    # IDs are fixed before copying goal coordinates into the offline scoring files.
    public, truth, metadata = [], {}, {}
    for split, difficulty, ident, key, row in chosen:
        image = dataset / 'scenes_release/scenes' / (row['scene_id'] + '.tif')
        public.append(dict(episode_id=ident, agent_input=public_input(row),
                           environment=raster_spec(image, row['start_position'])))
        truth[ident] = dict(episode_id=ident, split=split, scene_id=row['scene_id'],
                            trajectory_id=row['trajectory_id'], success_radius_m=30.,
                            goal_xy_m=local_xy(row['goals'][0]['position'], row['start_position']))
        metadata[ident] = dict(split=split, difficulty=difficulty, scene_id=row['scene_id'],
                               trajectory_id=row['trajectory_id'], trajectory_type='LandmarkSet')
    write_shards(destination / 'satnav', public, truth, metadata,
                 ['off', 'history_independent', 'review_evidence', 'review_independent'],
                 seed, 'satnav', shards)
    save_json(destination / 'selection_protocol.json', dict(seed=seed, avdn_annotation=str(annotation),
              avdn_count=432, avdn_initialization='Frozen historical public initialization shared across variants',
              satnav_count=100, satnav_difficulty_quotas=quotas,
              excluded_satnav_trajectories=[list(key) for key in sorted(excluded)],
              satnav_initialization='Fresh qwen3.7-flash initialization and semantic plans shared across variants',
              satnav_scope='LandmarkSet official difficulty levels 0-3; 50 seen and 50 unseen; 25 per difficulty'))
    return dict(root=str(destination.resolve()), avdn=432, satnav=100,
                excluded_satnav_trajectories=len(excluded), shards=shards)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination')
    parser.add_argument('--seed', type=int, default=20261113)
    parser.add_argument('--shards', type=int, default=2)
    args = parser.parse_args()
    print(json.dumps(prepare(args.destination, args.seed, args.shards), indent=2))
