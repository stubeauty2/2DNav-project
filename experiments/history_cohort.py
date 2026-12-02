"""Prepare a route-disjoint replication set. Freeze IDs before extracting offline scores."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import getpass
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import time

from jsonschema import ValidationError
from PIL import Image
import requests

import AVDN.adapter as avdn
from AVDN.initialization import model_messages
from navcore.transport import call_model, DEFAULT_URL
from AVDN.contracts import parse_blocks, parse_model_output, validate_result
from AVDN.adapter import latlon_to_xy
import SatNav.adapter as satnav
from SatNav.initialization import parse as parse_stages
from SatNav.prompts import STAGE_SYSTEM as STAGE_PROMPT
from SatNav.navigation import stopping_side
from SatNav.route_geometry import final_ray, numeric_route
from SatNav.route_geometry import search_region
from SatNav.semantic_plan import SYSTEM as PLAN_PROMPT, parse_plan
from experiments.history_ablation import MODEL, REPO, read
from navcore.io import digest, save_json

SEED = 'disjoint-history-replication-01'
DATASETS = REPO / 'datasets'
PRIMARY = REPO / 'out/history_components_flash/paired_components/protocol.json'


def raw_sat(split):
    part = 'train' if split == 'train' else 'eval/' + split
    data = read(DATASETS / 'SatNav/episodes' / part / 'all_episodes.json')
    return data if isinstance(data, list) else data['episodes']


def remaining_validation_maps(count, excluded, order):
    """Choose one instruction per new validation map, exhausting the scarce unseen maps first."""
    chosen, splits, used = {}, {}, set(excluded)
    for split in ('val_unseen', 'val_seen'):
        records = avdn.load_episodes(DATASETS / 'FULL' / (split + '_full_data.json'))
        for ident, agent, _, context in sorted(records, key=lambda r: order(r[0])):
            name = str(context['row']['map_name'])
            if name in used or not any((DATASETS/'AVDN'/part/(name+'.tif')).is_file()
                                       for part in ('train_images', 'val_images')):
                continue
            chosen[ident], splits[ident] = (agent, context), split
            used.add(name)
            if len(chosen) == count:
                return chosen, splits
    raise ValueError('Insufficient previously unused validation maps')


def unused_validation_instructions(count, excluded_ids, exposed_maps, order):
    """Choose new public instructions, spreading them across maps before revisiting any map."""
    groups = defaultdict(list)
    images = {p.stem for folder in ('train_images','val_images') for p in (DATASETS/'AVDN'/folder).glob('*.tif')}
    for split in ('val_unseen','val_seen'):
        for ident, agent, _, context in avdn.load_episodes(DATASETS/'FULL'/(split+'_full_data.json')):
            name = str(context['row']['map_name'])
            if ident not in excluded_ids and name in images:
                groups[name].append((ident, agent, context, split))
    for records in groups.values():
        records.sort(key=lambda row: order(row[0]), reverse=True)
    chosen, splits = {}, {}
    names = sorted(groups, key=lambda name: (name in exposed_maps, order(name)))
    while any(groups.values()):
        for name in names:
            if groups[name]:
                ident, agent, context, split = groups[name].pop()
                if ident in chosen:
                    continue
                chosen[ident], splits[ident] = (agent, context), split
                if len(chosen) == count:
                    return chosen, splits
    raise ValueError('Insufficient previously unused validation instructions')


def validation_quotas(groups, used, count):
    """Balance split totals and difficulty totals when a split has exhausted a difficulty stratum."""
    levels = sorted({level for _, level in groups})
    per_level = count // len(levels)
    limits = {(split, level): len(set(groups[split, level])-used)
              for split in ('val_seen','val_unseen') for level in levels}
    seen = {k:max(0, per_level-limits['val_unseen', k]) for k in levels}
    upper = {k:min(per_level, limits['val_seen', k]) for k in levels}
    if any(seen[k] > upper[k] for k in levels) or sum(seen.values()) > count//2:
        raise ValueError('Insufficient map-disjoint tracks for balanced difficulty totals')
    while sum(seen.values()) < count//2:
        eligible = [k for k in levels if seen[k] < upper[k]]
        if not eligible:
            raise ValueError('Insufficient seen-validation tracks')
        seen[min(eligible, key=lambda k: (seen[k], k))] += 1
    return {(split,k):seen[k] if split=='val_seen' else per_level-seen[k] for split,k in limits}


def choose(out, count, partition='replication', exclude_cohorts=(), selection_seed=None):
    if count <= 0 or count % 8:
        raise ValueError('Use a positive count divisible by eight for the SatNav strata')
    base = read(PRIMARY)['ids']
    old_maps = {str(r['map_name']) for r in read(DATASETS / 'FULL/test_unseen_full_data.json')}
    training = partition in ('training-development','independent-training-maps')
    avdn_training = training or partition == 'disjoint-train-avdn-val-satnav'
    fresh = partition != 'replication'
    avdn_split = 'train' if avdn_training else 'val_unseen'
    seed = selection_seed or ('landmark-history-' + partition + '-01' if fresh else SEED)
    def order(value):
        return hashlib.sha256((seed + str(value)).encode()).digest()
    old_supplement = read(PRIMARY.parent.parent / 'disjoint_routes/selection.json') if fresh else {}
    old_maps.update(old_supplement.get('avdn_maps', []))
    excluded = [read(Path(path) / 'selection.json') for path in exclude_cohorts]
    for extra in excluded:
        old_maps.update(extra['avdn_maps'])
    if avdn_training:
        for split in ('val_seen', 'val_unseen'):
            old_maps.update(str(r['map_name']) for r in read(DATASETS / 'FULL' / (split + '_full_data.json')))
    new_instructions = partition == 'unseen-instructions'
    remaining = partition == 'remaining-validation' or new_instructions
    if new_instructions:
        excluded_ids = set(base['AVDN'])
        for group in [old_supplement, *excluded]:
            excluded_ids.update(group['ids']['AVDN'])
        avdn_rows, validation_splits = unused_validation_instructions(count, excluded_ids, old_maps, order)
    elif remaining:
        avdn_rows, validation_splits = remaining_validation_maps(count, old_maps, order)
    else:
        avdn_rows = {i: (a, c) for i, a, _, c in avdn.load_episodes(DATASETS / 'FULL' / (avdn_split + '_full_data.json'))
                     if str(c['row']['map_name']) not in old_maps}
    if partition == 'independent-training-maps':
        selected = {}
        for ident in sorted(avdn_rows,key=order):
            name = str(avdn_rows[ident][1]['row']['map_name'])
            if name in selected or not any((DATASETS/'AVDN'/part/(name+'.tif')).is_file()
                                           for part in ('train_images','val_images')):
                continue
            selected[name] = ident
            if len(selected)==count:
                break
        a_ids = list(selected.values())
    else:
        a_ids = sorted(avdn_rows, key=order)[:count]
    if len(a_ids) != count or set(a_ids) & set(base['AVDN']):
        raise ValueError('Insufficient disjoint AVDN routes')
    sat_rows = {}
    keys, groups = {}, defaultdict(lambda: defaultdict(list))
    available_scenes = {p.stem for p in (DATASETS / 'SatNav/scenes_release/scenes').glob('*.tif')}
    for split in (('train',) if training else ('val_seen', 'val_unseen')):
        for row in raw_sat(split):
            if row['trajectory_type'] != 'LandmarkSet' or fresh and row['scene_id'] not in available_scenes:
                continue
            ident = f"satnav-{split}-{row['scene_id']}-{row['episode_id']}"
            key = (row['scene_id'], str(row['trajectory_id']))
            keys[ident], sat_rows[ident] = key, row
            difficulty = int(row['instruction']['difficulty_level'])
            groups[split, difficulty][key].append(ident)
    if training:
        used = {(r['scene_id'], str(r['trajectory_id'])) for part in ('val_seen','val_unseen') for r in raw_sat(part)}
    else:
        used = {keys[i] for i in base['SatNav']}
    used.update(tuple(k) for k in old_supplement.get('satnav_tracks', {}).values())
    for extra in excluded:
        used.update(tuple(k) for k in extra['satnav_tracks'].values())
    s_ids = []
    quota_by_group = validation_quotas(groups, used, count) if remaining else {}
    order_groups = (sorted(groups,key=lambda group:(len(set(groups[group])-used),group))
                    if remaining or partition=='disjoint-train-avdn-val-satnav' else sorted(groups))
    for group in order_groups:
        quota = quota_by_group.get(group, count // (4 if training else 8))
        choices = sorted(set(groups[group]) - used, key=lambda k: order((group, k)))[:quota]
        if len(choices) != quota:
            raise ValueError(f'Insufficient disjoint SatNav routes in {group}')
        used.update(choices)
        s_ids.extend(min(groups[group][k], key=order) for k in choices)
    if len(s_ids) != count or set(s_ids) & set(base['SatNav']):
        raise ValueError('Invalid SatNav cohort')
    ids = dict(AVDN=a_ids, SatNav=sorted(s_ids, key=order))
    plan = dict(seed=seed, dev_per_dataset=count if partition=='training-development' else 0, ids=ids, primary_ids_sha256=digest(base),
                avdn_maps=sorted({str(avdn_rows[i][1]['row']['map_name']) for i in a_ids}),
                satnav_tracks={i: list(keys[i]) for i in ids['SatNav']},
                selection='AVDN val_unseen maps absent from standard test. Equal SatNav quotas by split and difficulty '
                          'with globally distinct tracks, excluding the 100 standard tracks. All IDs locked before inference.')
    if fresh:
        plan.update(partition=partition, excluded_replication_sha256=digest(old_supplement),
                    selection=('Training maps absent from all official evaluation splits; unique training tracks absent from both evaluation splits, equally distributed across difficulty levels.'
                               if training else 'Unseen validation maps absent from primary and prior replication; equal quotas by split and difficulty over unused, globally distinct validation tracks.'))
    if partition=='disjoint-train-avdn-val-satnav':
        plan['selection']='AVDN held-out training maps exclude all official splits and all supplied cohorts. SatNav uses distinct unused validation tracks with equal quotas by split and difficulty; the scarcest strata are sampled first.'
    if partition=='independent-training-maps':
        plan['selection']='Previously unused training maps and tracks, excluding all official evaluation scenes/maps for AVDN and evaluation tracks for SatNav. One episode per AVDN map. One per SatNav track, balanced by difficulty. Held for prospective verification.'
    if remaining:
        plan.update(avdn_splits=validation_splits,
                    satnav_strata={f'{s}/{k}':n for (s,k),n in sorted(quota_by_group.items())},
                    selection='One instruction per previously unused AVDN validation map. Use remaining unseen '
                              'maps before seen maps. SatNav uses a new track per instruction with equal totals '
                              'per split and equal totals per difficulty across both splits.')
    if excluded:
        plan['additional_excluded_selections_sha256'] = sorted(digest(extra) for extra in excluded)
    if new_instructions:
        plan['selection'] = ('New AVDN validation instructions absent from all supplied cohorts and the primary test. '
                             'Cover unused maps first and cycle through available maps. SatNav has a new track per '
                             'instruction, with equal split and difficulty totals. AVDN map exposure is recorded.')
        plan['avdn_episode_maps'] = {i:str(avdn_rows[i][1]['row']['map_name']) for i in a_ids}
        plan['previously_unused_avdn_maps'] = sorted(set(plan['avdn_maps']) - old_maps)
    path = out / 'selection.json'
    if path.exists() and read(path) != plan:
        raise ValueError('The frozen selection differs')
    save_json(path, plan)
    return ids, avdn_rows, sat_rows


def training_prior():
    """Only numeric units in LandmarkSet training instructions contribute to these medians."""
    distances, angles = [], []
    complete = defaultdict(list)
    for row in raw_sat('train'):
        if row['trajectory_type'] != 'LandmarkSet':
            continue
        text = row['instruction']['instruction_text']
        d = [float(n) for n in re.findall(r'\b(\d+(?:\.\d+)?)\s*[- ]?\s*(?:meters?|metres?|m)\b', text, re.I)]
        a = [float(n) for n in re.findall(r'\b(\d+(?:\.\d+)?)\s*[- ]?\s*(?:degrees?\b|°)', text, re.I)]
        distances.extend(v for v in d if v > 0)
        angles.extend(v for v in a if 0 < v <= 180)
        if d and len(a) == len(d)-1 and all(v > 0 for v in d) and all(0 < v <= 180 for v in a):
            complete[len(d)].append((d, a))
    by_length = {str(k): dict(distance_medians_m=[median(d[j] for d, a in rows) for j in range(k)],
                              turn_medians_deg=[median(a[j] for d, a in rows) for j in range(k-1)])
                 for k, rows in complete.items()}
    return dict(distance_median_m=median(distances), angle_median_deg=median(angles), positional_priors=by_length)


def initialized(path, messages, parse, key, json_output, fallback=None, *, cached_only=False):
    original = messages
    for repair in range(5):
        file = path.with_name(path.name + f'-{repair}.json')
        signature = digest(dict(messages=messages, model=MODEL, json_output=json_output))
        if file.exists():
            record = read(file)
            if record['signature'] != signature:
                raise ValueError('Frozen initialization input differs')
        else:
            if cached_only:
                raise FileNotFoundError(file)
            for attempt in range(7):
                try:
                    response = call_model(DEFAULT_URL, MODEL, key, messages, 120, enable_thinking=False,
                                          max_tokens=2048, temperature=0,
                                          response_format={'type':'json_object'} if json_output else None)
                    if response['status'] == 200:
                        break
                    if response['status'] not in (429,500,502,503,504) or attempt == 6:
                        raise ValueError(f"Initialization HTTP {response['status']}")
                except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
                    if attempt == 6:
                        raise
                time.sleep(min(30, 2**attempt))
            record = dict(model=MODEL, signature=signature, response=response)
            save_json(file, record)
        text = record['response']['text']
        try:
            return parse(text)
        except (ValidationError, ValueError, TypeError, KeyError) as exc:
            if repair >= 2 and fallback is not None:
                try:
                    result, diagnostics = fallback(text)
                except (ValidationError, ValueError, TypeError, KeyError):
                    if repair == 4:
                        raise
                else:
                    save_json(path.with_name(path.name+'-format-recovery.json'), diagnostics)
                    return result, diagnostics
            if repair == 4:
                raise
            feedback = 'Correct the format using the original instruction. ' + str(exc).split('\n')[0][:350]
            if repair and not json_output:
                feedback += (' Return two separate blocks in this exact order: <plan>{"stages":[],'
                             '"assumptions":[]}</plan> then <answer> with direction, final_target and auxiliary '
                             'followed by </answer>. Fill in only the stages supported by the instruction.')
            history = original if repair >= 2 else messages
            messages = [*history, dict(role='assistant', content=text), dict(role='user', content=feedback)]


from AVDN.initialization import recovered_stages


def avdn_input(out, ident, data, key):
    agent, context = data
    row, origin = context['row'], context['start']
    filename = str(row['map_name']) + '.tif'
    image = next((DATASETS/'AVDN'/part/filename for part in ('train_images','val_images')
                  if (DATASETS/'AVDN'/part/filename).is_file()))
    photo = avdn.render_initial(context, image.parent, out/'initialization/images'/(ident+'.png'))
    messages, _ = model_messages(dict(agent, views=[photo]))
    init, _ = initialized(out/'initialization'/ident/'stages', messages,
                          lambda s: parse_model_output(s, agent, require_plan=True), key, False,
                          lambda s: recovered_stages(s, agent))
    with Image.open(image) as img:
        w, h = img.size
    low, high = row['gps_botm_left'], row['gps_top_right']
    west, north = latlon_to_xy([high[0], low[1]], origin)
    east, south = latlon_to_xy([low[0], high[1]], origin)
    sx, sy = w / (east-west), h / (south-north)
    env = dict(image_path=str(image.resolve()), image_size=[w,h], world_to_raster=[[sx,0,-west*sx],[0,sy,-north*sy],[0,0,1]],
               main_width_m=1120/abs(sx), main_height_m=1120/abs(sy))
    return dict(episode_id=ident, agent_input=agent, initialization=init, environment=env), {}


from SatNav.initialization import recovered_sat_stages


from SatNav.initialization import recovered_statistical_plan


def initialized_statistical_plan(path, messages, key, *, cached_only=False):
    def parse(text):
        return parse_plan(text, allow_qualitative=True), {}
    recorded_recovery = path.with_name(path.name+'-format-recovery.json').is_file()
    fallback = None
    if not cached_only or recorded_recovery:
        instruction = messages[-1]['content']
        fallback = lambda text: recovered_statistical_plan(text,instruction)
    plan, _ = initialized(path, messages, parse, key, True, fallback, cached_only=cached_only)
    return plan


def sat_input(out, ident, row, key, stats):
    agent = satnav.public_input(row)
    text, heading = agent['instruction_raw'], agent['initial_pose']['heading_deg']
    folder = out/'initialization'/ident
    init, diag = initialized(folder/'stages', [dict(role='system',content=STAGE_PROMPT),
                             dict(role='user',content=json.dumps(agent, ensure_ascii=False))],
                             lambda s: parse_stages(s, heading, text), key, True,
                             lambda s: recovered_sat_stages(s, heading, text))
    route, ray = numeric_route(diag), final_ray(diag)
    options = dict(prior=None)
    if route:
        options['route'] = route
    elif ray:
        options.update(ray=ray, side=stopping_side(diag.get('stop_condition','')))
    else:
        plan = initialized_statistical_plan(folder/'plan', [dict(role='system',content=PLAN_PROMPT),
                                            dict(role='user',content=text)], key)
        options['prior'] = search_region(heading, plan, stats)
    env = satnav.raster_spec(DATASETS/'SatNav/scenes_release/scenes'/(row['scene_id']+'.tif'), row['start_position'])
    return dict(episode_id=ident, agent_input=agent, initialization=init, environment=env), options


def main(args):
    out = args.out.resolve()
    ids, avdn_rows, sat_rows = choose(out, args.per_dataset, args.partition, args.exclude_cohort, args.selection_seed)
    if args.selection_only:
        return
    Image.MAX_IMAGE_PIXELS = None
    key = os.getenv('DASHSCOPE_API_KEY') or getpass.getpass('Qwen credential: ')
    stats_path = out/'initialization/training-text-prior.json'
    if not stats_path.exists():
        save_json(stats_path, training_prior())
    stats = read(stats_path)
    def one(item):
        ds, ident = item
        dest, truth = out/'inputs'/ds/(ident+'.json'), out/'scoring'/ds/(ident+'.json')
        if dest.exists() and truth.exists():
            return
        if ds == 'AVDN':
            data = avdn_rows[ident]
            ep, options = avdn_input(out, ident, data, key)
            context = data[1]
            gt = [latlon_to_xy(p, context['start']) for p in context['row']['gt_path_corners'][-1]]
        else:
            row = sat_rows[ident]
            ep, options = sat_input(out, ident, row, key, stats)
            gt = satnav.local_xy(row['goals'][0]['position'], row['start_position'])
        save_json(dest, dict(episode=ep, sat=options, catalog=False))
        save_json(truth, dict(episode_id=ident, truth=gt))
    items = [(ds, ident) for ds, rows in ids.items() for ident in rows]
    with ThreadPoolExecutor(args.workers) as pool:
        for index, _ in enumerate(pool.map(one, items), 1):
            if index % 8 == 0:
                print('Prepared', index, '/', len(items), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-dataset', type=int, default=32)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--selection-only', action='store_true')
    parser.add_argument('--partition', choices=('replication','training-development','fresh-validation','disjoint-train-avdn-val-satnav','remaining-validation','independent-training-maps','unseen-instructions'), default='replication')
    parser.add_argument('--exclude-cohort', type=Path, action='append', default=[],
                        help='exclude all AVDN maps and SatNav tracks in this selection')
    parser.add_argument('--selection-seed', help='predeclared deterministic sampling seed')
    main(parser.parse_args())
