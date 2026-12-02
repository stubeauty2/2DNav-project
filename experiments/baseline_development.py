"""Prepare map-disjoint development and holdout inputs for the Flash history-off baseline."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
from importlib import import_module
from pathlib import Path

from PIL import Image
import rasterio

from navcore.io import digest, load_json, save_json
from navcore.runtime import ROOT


SPLITS = ('val_seen', 'val_unseen')
PANELS = ('development', 'holdout')
SALT = 'flash-baseline-map-split-20261201'
PER_SPLIT = 16
ARCHIVE = ROOT/'out/baseline_flash_stability/v1'
DATA = ROOT/'datasets'
CITY = DATA/'CityNav/data'


def immutable(path, item):
    if path.exists():
        if digest(load_json(path)) != digest(item):
            raise ValueError(f'Existing cohort differs at {path}')
    else:
        save_json(path, item)


def rank(*parts):
    return hashlib.sha256('\0'.join((SALT, *parts)).encode()).digest()


def text_key(text):
    return ' '.join(text.casefold().split())


def annotation(dataset, split):
    if dataset == 'AVDN':
        return DATA/'FULL'/(split+'_full_data.json')
    return CITY/'refined_label/processed_citynav'/('citynav_'+split+'.json')


def formal_exclusions(dataset):
    maps, texts, ids = set(), set(), set()
    for path in (ARCHIVE/'raw'/dataset).glob('*.json'):
        raw = load_json(path)
        maps.add(str(raw['context']['row']['map_name']) if dataset=='AVDN' else Path(raw['environment']['image_path']).stem)
        texts.add(text_key(raw['agent']['instruction_raw']))
        ids.add(path.stem)
    return maps, texts, ids


def pool_for_split(dataset, split, excluded_maps, excluded_texts):
    ann = annotation(dataset, split)
    groups = defaultdict(list)
    for index, row in enumerate(load_json(ann)):
        if dataset=='AVDN':
            name = str(row['map_name'])
            text = row['instructions']
            physical = str(row['route_index'])
            raster = any((DATA/'AVDN'/part/(name+'.tif')).is_file() for part in ('train_images','val_images'))
        else:
            name = f"{row['area']}_block_{row['block']}"
            if len(row['object_ids'])!=1 or len(row['descriptions'])!=1:
                continue
            text = row['descriptions'][0]
            physical = str(row['object_ids'][0])
            raster = all((CITY/'rgbd'/(name+ext)).is_file() for ext in ('.png','.tif'))
        if name in excluded_maps or text_key(text) in excluded_texts or not raster:
            continue
        suffix = hashlib.sha256(f'{ann.name}:{index}'.encode()).hexdigest()[:16]
        ident = 'avdn-'+suffix if dataset=='AVDN' else 'city-'+suffix+'-landmark_assisted'
        groups[name].append((ident,name,physical,text_key(text)))
    return groups


def select(dataset):
    forbidden_maps, used_text, forbidden_ids = formal_exclusions(dataset)
    chosen = {panel: {} for panel in PANELS}
    used_targets = set()
    map_owner = {}
    for split in SPLITS:
        groups = pool_for_split(dataset,split,forbidden_maps,used_text)
        maps = sorted(groups, key=lambda name: rank(dataset, split, 'map', name))
        for number, panel in enumerate(PANELS):
            streams = []
            for name in maps[number::2]:
                if name in map_owner and map_owner[name]!=panel:
                    raise ValueError('Validation splits share a map assigned to different panels')
                map_owner[name] = panel
                streams.append(iter(sorted(groups[name],key=lambda row: rank(dataset,split,'row',row[0]))))
            ids = {}
            while len(ids)<PER_SPLIT:
                count = len(ids)
                for stream in streams:
                    for ident,name,physical,instruction in stream:
                        if ident in forbidden_ids or instruction in used_text or (name,physical) in used_targets:
                            continue
                        ids[ident] = dict(split=split,map=name)
                        used_text.add(instruction)
                        used_targets.add((name,physical))
                        break
                    if len(ids)==PER_SPLIT:
                        break
                if len(ids)==count:
                    raise ValueError(f'Insufficient distinct {dataset} routes in {split}/{panel}')
            chosen[panel].update(ids)
    dev, hold = ({v['map'] for v in chosen[p].values()} for p in PANELS)
    assert dev.isdisjoint(hold) and (dev|hold).isdisjoint(forbidden_maps)
    assert all(len(samples)==len(SPLITS)*PER_SPLIT for samples in chosen.values())
    return chosen


@lru_cache(maxsize=None)
def city_environment(name):
    path = CITY/'rgbd'/(name+'.png')
    with rasterio.open(path.with_suffix('.tif')) as tif:
        affine=tif.transform
    if affine.b!=0 or affine.d!=0 or affine.a<=0 or affine.e>=0:
        raise ValueError(f'Unexpected CityNav calibration for {name}')
    sx,sy=affine.a,-affine.e
    with Image.open(path) as image:
        size=list(image.size)
    return dict(image_path=str(path.resolve()), image_size=size,
                world_to_raster=[[1/sx,0,-affine.c/sx],[0,-1/sy,affine.f/sy],[0,0,1]],
                main_width_m=100., main_height_m=100.)


def materialize(dataset, chosen, output):
    adapter = import_module(dataset+'.adapter')
    panels = {ident:panel for panel,ids in chosen.items() for ident in ids}
    files = {}
    for split in SPLITS:
        ann = annotation(dataset,split)
        if dataset=='AVDN':
            entries = adapter.load_episodes(ann)
        else:
            refs=CITY/'refined_label/cityrefer'
            entries = adapter.load_episodes(ann, refs/'objects.json', refs/'landmarks.json')
        for ident,agent,private,context in entries:
            if ident not in panels:
                continue
            if dataset=='AVDN':
                row = context['row']
                geo = {key:row[key] for key in ('map_name','gps_botm_left','gps_top_right')}
                geo['gt_path_corners'] = [row['gt_path_corners'][0]]
                public = dict(agent=agent,context=dict(start=context['start'],row=geo))
                truth = [adapter.latlon_to_xy(x,context['start']) for x in row['gt_path_corners'][-1]]
            else:
                catalog, _ = adapter.select_catalog(agent['instruction_raw'],agent['named_landmarks'])
                public = dict(agent=dict(agent,named_landmarks=catalog),environment=city_environment(context['map_name']),
                              catalog=len(catalog)>=128)
                truth = private['goal_xy_m']
            assert public['agent']['dataset']==dataset and not public['agent']['views']
            panel=panels[ident]
            immutable(output/panel/'raw'/dataset/(ident+'.json'),public)
            immutable(output/panel/'scoring'/dataset/(ident+'.json'),truth)
            files[ident] = dict(panel=panel,public_sha256=digest(public),truth_sha256=digest(truth))
    if files.keys()!=panels.keys():
        raise ValueError('Not all selected routes materialized')
    return files


def prepare(output):
    selections={}
    hashes={}
    original_limit=Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS=None
    try:
        for ds in ('AVDN','CityNav'):
            selections[ds]=select(ds)
            hashes[ds]=materialize(ds,selections[ds],output)
    finally:
        Image.MAX_IMAGE_PIXELS=original_limit
    summary={ds:{panel:dict(episodes=len(rows),maps=len({row['map'] for row in rows.values()}))
                 for panel,rows in panels.items()} for ds,panels in selections.items()}
    immutable(output/'manifest.json',dict(seed=SALT,per_split=PER_SPLIT,splits=SPLITS,panels=PANELS,
        selection='Rank maps before instructions. Balance maps within each split. Exclude formal test maps, instruction text and IDs; use distinct map/route or map/object and normalized instructions across panels.',
        city_catalog='Lexical public-name retrieval. Pack retained catalogs of at least 128 entries. This reproduces all 500 recorded formal-input encoding flags.',
        source_annotations={ds:{split:hashlib.sha256(annotation(ds,split).read_bytes()).hexdigest() for split in SPLITS}
                            for ds in selections},summary=summary,selection_by_id=selections,hashes=hashes))
    print(summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'out/baseline_flash_stability/development/cohort')
    prepare(parser.parse_args().output)
