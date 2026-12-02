"""Offline preparation. Public inputs and evaluator truth are kept separate."""
import json
import math
import random
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform
from rasterio.windows import Window

from navcore.io import digest, save_json, write_jsonl
from navcore.views import Environment as BaseEnvironment


def local_xy(position, origin):
    """Local ground meters using start-latitude Web Mercator scale."""
    x, y = transform('EPSG:4326', 'EPSG:3857',
                     [origin[0], position[0]], [origin[1], position[1]])
    scale = math.cos(math.radians(origin[1]))
    return [(x[1] - x[0]) * scale, (y[1] - y[0]) * scale]


def public_input(episode):
    text = episode['instruction']['instruction_text']
    return dict(dataset='SatNav', setting='visual', instruction_raw=text,
                turns=[dict(turn_id='t0', role='INS', text=text)],
                initial_pose=dict(xy_m=[0., 0.], heading_deg=float(episode['start_rotation']) % 360),
                coordinate_frame='local east/north ground meters centered on initial pose',
                named_landmarks=[], views=[])


def raster_spec(image, origin):
    with rasterio.open(image) as raster:
        if raster.crs.to_epsg() != 3857:
            raise ValueError('Expected EPSG:3857 scene; do not silently assume projection')
        x, y = transform('EPSG:4326', raster.crs, [origin[0]], [origin[1]])
        scale = 1 / math.cos(math.radians(origin[1]))
        inverse = ~raster.transform
        projected_to_pixel = np.array([[inverse.a, inverse.b, inverse.c],
                                       [inverse.d, inverse.e, inverse.f], [0, 0, 1]])
        local_to_projected = np.array([[scale, 0, x[0]], [0, scale, y[0]], [0, 0, 1]])
        return dict(image_path=str(Path(image).resolve()), image_size=[raster.width, raster.height],
                    world_to_raster=(projected_to_pixel @ local_to_projected).tolist(),
                    main_width_m=100., main_height_m=100.)


def load_episodes(root, split):
    if split not in ('val_seen', 'val_unseen', 'train'):
        raise ValueError('Unknown split')
    root = Path(root)
    relative = 'train' if split == 'train' else 'eval/' + split
    data = json.loads((root / 'episodes' / relative / 'all_episodes.json').read_text(encoding='utf-8'))
    for episode in data if isinstance(data, list) else data['episodes']:
        if episode['trajectory_type'] != 'LandmarkSet':
            continue
        ident = f"satnav-{split}-{episode['scene_id']}-{episode['episode_id']}"
        public = public_input(episode)
        private = dict(episode_id=ident, split=split, scene_id=episode['scene_id'],
                       trajectory_id=episode['trajectory_id'],
                       goal_xy_m=local_xy(episode['goals'][0]['position'], episode['start_position']),
                       success_radius_m=30.)
        image = root / 'scenes_release/scenes' / (episode['scene_id'] + '.tif')
        yield ident, public, private, dict(image=image, origin=episode['start_position'])


class RasterImage:
    def __init__(self, path):
        self.dataset = rasterio.open(path)
        self.size = (self.dataset.width, self.dataset.height)
        if self.dataset.count < 3:
            raise ValueError('Scene must provide RGB bands')

    def crop(self, box):
        left, top, right, bottom = box
        rgb = self.dataset.read([1, 2, 3], window=Window(left, top, right-left, bottom-top))
        if rgb.dtype != np.uint8:
            raise ValueError('Expected uint8 RGB scene')
        return Image.fromarray(np.moveaxis(rgb, 0, -1), 'RGB')

    def close(self):
        self.dataset.close()


class Environment(BaseEnvironment):
    def __init__(self, specification, output):
        self.spec = specification
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.image = RasterImage(specification['image_path'])
        if list(self.image.size) != specification['image_size']:
            self.image.close()
            raise ValueError('Raster dimensions changed')
        self.views = {}


def prepare(dataset, output, count=5, seed=20261109):
    output = Path(output)
    if count < 1:
        raise ValueError('count must be positive')
    if (output / 'sample_manifest.json').exists():
        raise ValueError('Sample already frozen; use a new output directory')
    public, truth = [], []
    for split in ('val_seen', 'val_unseen'):
        rows = list(load_episodes(dataset, split))
        # One language episode per trajectory; deterministic selection before inference.
        unique = {}
        for row in rows:
            private = row[2]
            unique.setdefault((private['scene_id'], str(private['trajectory_id'])), []).append(row)
        rng = random.Random(str(seed) + split)
        groups = rng.sample(sorted(unique), min(count, len(unique)))
        for group in groups:
            ident, agent, private, context = rng.choice(unique[group])
            public.append(dict(episode_id=ident, agent_input=agent, environment=raster_spec(**context)))
            truth.append(private)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / 'inputs.jsonl', public)
    write_jsonl(output / 'evaluator_only.jsonl', truth)
    save_json(output / 'sample_manifest.json', dict(seed=seed, count_per_split=count,
              selection='uniform distinct scene/trajectory pairs, then uniform instruction within pair',
              episode_ids=[p['episode_id'] for p in public], public_sha256=digest(public),
              observation_protocol='project continuous-action adapter; 100 m footprint, 768 px rendering; not native SatSim action parity'))
    return dict(count=len(public), output=str(output.resolve()))
