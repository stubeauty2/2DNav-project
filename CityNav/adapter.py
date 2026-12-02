"""CityNav input records, public geometry and dataset defaults."""
import hashlib
import json
import math
import os
import re
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image

from navcore.geometry import homography
from navcore.io import digest, load_json, read_jsonl, save_json, write_jsonl
from navcore.runtime import (
    MAX_OUTPUT_TOKENS,
    MAX_REQUESTS,
    MAX_ROUNDS,
    MAX_TOOLS_PER_ROUND,
)


def bearing(start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    if math.hypot(dx, dy) < 1e-8:
        return None
    return math.degrees(math.atan2(dx, dy)) % 360


def angular_error(a, b):
    return abs((a - b + 180) % 360 - 180)


def city_heading(pose):
    if len(pose) == 6:
        if math.hypot(pose[3], pose[4]) < 1e-8:
            return None
        yaw = math.atan2(pose[4], pose[3])
    elif len(pose) == 5:
        yaw = pose[3]
    else:
        raise ValueError('Expected CityNav xyz+direction or xyz+yaw+pitch')
    return (90 - math.degrees(yaw)) % 360


MODEL = 'qwen3.5-flash'
ENABLE_THINKING = False
SAM3_URL = os.getenv('SAM3_URL') or os.getenv('VISION_TOOL_URL')
DINO_URL = os.getenv('DINO_URL')
LOCATE_ANYTHING_URL = os.getenv('LOCATE_ANYTHING_URL')


def named_catalog(objects):
    """Public named objects only. Never expose descriptions or target labels."""
    catalog = []
    for key, obj in sorted(objects.items()):
        if not obj.get('name'):
            continue
        contour = obj.get('contour', [])
        bbox = ([min(p[0] for p in contour), min(p[1] for p in contour),
                 max(p[0] for p in contour), max(p[1] for p in contour)] if contour else None)
        catalog.append({'id': 'lm-'+str(key), 'name': obj['name'], 'type': obj['object_type'],
                        'xy_m': obj['position'][:2], 'bbox_xy_m': bbox})
    return catalog


def load_episodes(annotation, objects_path, landmarks_path):
    rows = json.loads(Path(annotation).read_text(encoding='utf-8'))
    objects = json.loads(Path(objects_path).read_text(encoding='utf-8'))
    landmarks = json.loads(Path(landmarks_path).read_text(encoding='utf-8'))
    for i, row in enumerate(rows):
        if len(row['object_ids']) != 1 or len(row['descriptions']) != 1:
            raise ValueError('Multi-goal CityNav episode needs an explicit adapter; refusing silent first-goal selection')
        map_name = f"{row['area']}_block_{row['block']}"
        p = row['trajectory'][0]
        raw = row['descriptions'][0]
        ident = 'city-' + hashlib.sha256((Path(annotation).name+':'+str(i)).encode()).hexdigest()[:16]
        private = {'dataset': 'CityNav', 'source_row': i, 'map_name': map_name,
                   'start_xy_m': p[:2], 'initial_heading_deg': city_heading(p),
                   'goal_xy_m': objects[map_name][str(row['object_ids'][0])]['position'][:2],
                   'goal_definition': 'CityRefer target object position, not human marker'}
        catalog = named_catalog(landmarks.get(map_name, {}))
        for setting in ('landmark_assisted',):
            episode_id = ident+'-'+setting
            agent = {'dataset': 'CityNav', 'setting': setting, 'instruction_raw': raw,
                     'turns': [{'turn_id': 't0', 'role': 'INS', 'text': raw}],
                     'initial_pose': {'xy_m': p[:2], 'heading_deg': city_heading(p)},
                     'coordinate_frame': 'map world x=east y=north meters',
                     'named_landmarks': catalog if setting == 'landmark_assisted' else [], 'views': []}
            yield episode_id, agent, dict(private, episode_id=episode_id), {'map_name': map_name, 'pose': p}


def render_initial(context, image_dir, output, side_m=100):
    import tifffile

    from navcore.views import crop, heading_corners
    folder = Path(image_dir)
    with tifffile.TiffFile(folder/(context['map_name']+'.tif')) as tif:
        tags = tif.pages[0].tags
        sx, sy, _ = tags['ModelPixelScaleTag'].value
        ix, iy, _, wx, wy, _ = tags['ModelTiepointTag'].value
    pose = context['pose']
    world = heading_corners(pose[:2], city_heading(pose), side_m)
    raster = [[(x-wx)/sx+ix, (wy-y)/sy+iy] for x, y in world]
    view = crop(folder/(context['map_name']+'.png'), raster, world, output)
    view['fov_side_m'] = side_m
    view['observation_policy'] = 'fixed 100m default square, heading-up; altitude/pitch ignored in this 2D initialization experiment'
    return view


DATASET = 'CityNav'

def prepare(root, count=10):
    root = Path(root)
    folder = root / DATASET.lower()
    folder.mkdir(parents=True, exist_ok=True)
    base = Path('out/04_current_initialization/prompt_debug_20261013')
    selection = base / 'model_selection'
    inputs = selection / 'compact/dev/citynav/agent_inputs.jsonl'
    predictions = selection / 'qwen3.5-flash-compact/citynav/predictions.jsonl'
    dev = base / 'dev' / DATASET.lower()
    manifest = load_json(dev / 'manifest.json')
    rows = load_json(manifest['annotation'])
    private = {r['episode_id']: r for r in read_jsonl(dev / 'evaluator_only.jsonl')}
    cached = {r['episode_id']: r for r in read_jsonl(predictions)}
    selected = read_jsonl(inputs)[:count]
    import tifffile
    objects = load_json('D:/datasets/CityNav/data/refined_label/cityrefer/objects.json')
    public = []
    evaluators = []
    for entry in selected:
        ident = entry['episode_id']
        safe = entry['agent_input']
        gt = private[ident]
        row = rows[gt['source_row']]
        if cached[ident]['status'] != 'ok':
            raise ValueError('Fixed episode lacks valid initialization: ' + ident)
        safe['views'] = []
        name = gt['map_name']
        image = Path('D:/datasets/CityNav/data/rgbd') / (name + '.png')
        with tifffile.TiffFile(image.with_suffix('.tif')) as tif:
            tags = tif.pages[0].tags
            sx, sy, _ = tags['ModelPixelScaleTag'].value
            ix, iy, _, wx, wy, _ = tags['ModelTiepointTag'].value
        world_to_raster = [[1 / sx, 0, ix - wx / sx], [0, -1 / sy, iy + wy / sy], [0, 0, 1]]
        old = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None
        try:
            with Image.open(image) as im:
                w, h = im.size
        finally:
            Image.MAX_IMAGE_PIXELS = old
        width = height = 100.0
        obj = objects[name][str(row['object_ids'][0])]
        evaluator = dict(gt, goal_polygon_xy_m=[p[:2] for p in obj.get('contour', [])])
        env = dict(image_path=str(image.resolve()), image_size=[w, h], world_to_raster=world_to_raster, main_width_m=width, main_height_m=height)
        public.append(dict(episode_id=ident, agent_input=safe, initialization=cached[ident]['parsed'], environment=env))
        evaluators.append(evaluator)
    if (folder / 'episodes.jsonl').exists():
        if read_jsonl(folder / 'episodes.jsonl') != public:
            raise ValueError('Existing frozen sample differs; use a new experiment directory')
    write_jsonl(folder / 'episodes.jsonl', public)
    write_jsonl(folder / 'evaluator_only.jsonl', evaluators)
    save_json(folder / 'sample_manifest.json', dict(dataset=DATASET, episode_ids=[x['episode_id'] for x in public], selection='first 10 existing validation inputs in source order, no performance filter', annotation=manifest['annotation'], initialization_cache=str(predictions.resolve()), initialization_cache_sha256=digest(read_jsonl(predictions)), public_sha256=digest(public), pilot_ids=[x['episode_id'] for x in public[:2]], count=count))
    return dict(dataset=DATASET, episodes=len(public), out=str(folder))


def runtime_hash():
    from navcore.runtime import runtime_hash as hash_sources
    return hash_sources(DATASET)


GENERIC = set('the a an of and at in on road street lane avenue drive park hall building house church river north south east west saint st rd'.split())


def words(text):
    return re.findall(r'[a-z0-9]+', unicodedata.normalize('NFKD', text).casefold())


def select_catalog(instruction, catalog):
    tokens = words(instruction)
    text = ' '+' '.join(tokens)+' '
    vocabulary = set(tokens)
    matches = []
    for landmark in catalog:
        name = words(landmark['name'])
        distinctive = [t for t in name if t not in GENERIC and len(t) >= 3]
        exact = bool(name) and (' '+' '.join(name)+' ') in text
        overlap = bool(distinctive) and sum(t in vocabulary for t in distinctive)/len(distinctive) >= 0.75
        if exact or overlap:
            matches.append(landmark)
    # Retain every segment with a matched name; never select by goal geometry or proximity.
    return (matches, 'instruction_name_match') if matches else (catalog, 'unmatched_keep_all')


def compact(inputs, output, audit_path):
    rows = [json.loads(s) for s in Path(inputs).read_text(encoding='utf-8').splitlines() if s.strip()]
    audit=[]
    for row in rows:
        agent=row['agent_input'];old=agent['named_landmarks']
        selected,mode=select_catalog(agent['instruction_raw'],old)
        agent['named_landmarks']=selected
        audit.append({'episode_id':row['episode_id'],'original_count':len(old),'retained_count':len(selected),
                      'method':mode,'retained_ids':[x['id'] for x in selected]})
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    Path(audit_path).write_text(json.dumps({'gt_read':False,'selection':'public name lexical match; unmatched catalogs preserved',
                                         'episodes':audit},ensure_ascii=False,indent=2),encoding='utf-8')
    return audit
