"""AVDN input records, public geometry and dataset defaults."""
import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

from navcore.evidence_policy import (
    EVIDENCE_BASE_MODES,
    EVIDENCE_MODE_ALIASES,
    EVIDENCE_MODES,
)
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


def latlon_to_xy(point, origin):
    r = 6371000.0
    return [r * math.radians(point[1] - origin[1]) * math.cos(math.radians(origin[0])),
            r * math.radians(point[0] - origin[0])]


MODEL = 'qwen3.7-flash'
ENABLE_THINKING = False
SAM3_URL = os.getenv('SAM3_URL') or os.getenv('VISION_TOOL_URL')
DINO_URL = os.getenv('DINO_URL')
LOCATE_ANYTHING_URL = os.getenv('LOCATE_ANYTHING_URL')


def load_episodes(annotation, settings=('visual',), image_dir=None, image_output=None):
    rows = json.loads(Path(annotation).read_text(encoding='utf-8'))
    for i, row in enumerate(rows):
        first = row['gt_path_corners'][0]
        start = [sum(p[k] for p in first)/len(first) for k in (0, 1)]
        goal = [sum(p[k] for p in row['destination'])/len(row['destination']) for k in (0, 1)]
        raw = row['instructions']
        blocks = re.findall(r'\[(INS|QUE)\]\s*(.*?)(?=\[(?:INS|QUE)\]|$)', raw, re.S)
        turns = [{'turn_id': 't'+str(j), 'role': role, 'text': text.strip()}
                 for j, (role, text) in enumerate(blocks)]
        if not turns:
            turns = [{'turn_id': 't0', 'role': 'INS', 'text': raw}]
        episode_id = 'avdn-' + hashlib.sha256((Path(annotation).name+':'+str(i)).encode()).hexdigest()[:16]
        agent = {'dataset': 'AVDN', 'setting': 'visual', 'instruction_raw': raw, 'turns': turns,
                 'initial_pose': {'xy_m': [0., 0.], 'heading_deg': float(row['angle']) % 360},
                 'coordinate_frame': 'local east/north meters centered on initial pose',
                 'named_landmarks': [], 'views': []}
        private = {'episode_id': episode_id, 'dataset': 'AVDN', 'source_row': i,
                   'source_route': str(row['map_name'])+'__'+str(row['route_index']),
                   'start_xy_m': [0., 0.], 'goal_xy_m': latlon_to_xy(goal, start),
                   'goal_definition': 'destination polygon vertex mean; not final GT view center',
                   'initial_heading_deg': agent['initial_pose']['heading_deg']}
        # Lazy rendering is controlled by the CLI after sampling, avoiding a full raster scan.
        yield episode_id, agent, private, {'row': row, 'start': start}


def render_initial(context, image_dir, output):
    from PIL import Image

    from navcore.views import crop
    row, start = context['row'], context['start']
    source = Path(image_dir)/f"{row['map_name']}.tif"
    with Image.open(source) as img:
        w, h = img.size
    low, high = row['gps_botm_left'], row['gps_top_right']
    corners = row['gt_path_corners'][0]
    raster = [[(p[1]-low[1])/(high[1]-low[1])*w,
               (high[0]-p[0])/(high[0]-low[0])*h] for p in corners]
    return crop(source, raster, [latlon_to_xy(p, start) for p in corners], output)


DATASET = 'AVDN'

def prepare(root, count=10):
    root = Path(root)
    folder = root / DATASET.lower()
    folder.mkdir(parents=True, exist_ok=True)
    base = Path('out/04_current_initialization/prompt_debug_20261013')
    selection = base / 'model_selection'
    inputs = base / 'dev/avdn/agent_inputs.jsonl'
    predictions = selection / 'qwen3.8-flash/avdn/predictions.jsonl'
    dev = base / 'dev' / DATASET.lower()
    manifest = load_json(dev / 'manifest.json')
    rows = load_json(manifest['annotation'])
    private = {r['episode_id']: r for r in read_jsonl(dev / 'evaluator_only.jsonl')}
    cached = {r['episode_id']: r for r in read_jsonl(predictions)}
    selected = read_jsonl(inputs)[:count]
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
        origin = np.mean(row['gt_path_corners'][0], axis=0).tolist()
        image = Path('datasets/AVDN/train_images') / (str(row['map_name']) + '.tif')
        with Image.open(image) as im:
            w, h = im.size
        low, high = (row['gps_botm_left'], row['gps_top_right'])
        en0 = latlon_to_xy([high[0], low[1]], origin)
        en1 = latlon_to_xy([low[0], high[1]], origin)
        world_to_raster = [[w / (en1[0] - en0[0]), 0, -en0[0] * w / (en1[0] - en0[0])], [0, h / (en1[1] - en0[1]), -en0[1] * h / (en1[1] - en0[1])], [0, 0, 1]]
        width = 1120 * abs(en1[0] - en0[0]) / w
        height = 1120 * abs(en1[1] - en0[1]) / h
        goal_polygon = [latlon_to_xy(p, origin) for p in row['destination']]
        eval_polygon = [latlon_to_xy(p, origin) for p in row['gt_path_corners'][-1]]
        evaluator = dict(gt, goal_polygon_xy_m=goal_polygon, evaluation_polygon_xy_m=eval_polygon)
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
