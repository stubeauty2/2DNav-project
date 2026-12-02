"""Measure object proposals and ordinal selection on actually delivered full frames and overlapping crops."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re

from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

from experiments.ordinal_history_probe import BASE, COHORT, GROUPS, ORDER, OUT, ab, native
from experiments.ordinal_route_probe import identify, observed_pose_ids
from navcore.grounding import SAM3
from navcore.history_route_map import observed_box
from navcore.io import digest, save_json
from navcore.target_evidence import overlap


DEST = OUT/'observed-camera-tiles'


def category(target):
    match = re.search(r'\b(airplane|aeroplane|plane|ship|boat|building|longhouse|house|hut)s?\b',target,re.I)
    if not match:
        return None
    return {'airplane':'airplane','aeroplane':'airplane','plane':'airplane','ship':'boat','boat':'boat'}.get(
        match[1].lower(),'building')


def sensed_proposals(camera, query, folder, sensor):
    folder.mkdir(parents=True,exist_ok=True)
    w,h = camera['image_size']
    crop_w,crop_h = round(.60*w),round(.60*h)
    regions = [(0,0,w,h),*((x,y,x+crop_w,y+crop_h) for x in (0,w-crop_w) for y in (0,h-crop_h))]
    groups = [[],[]]
    original = Path(camera.get('unmarked_image_path', camera['image_path']))
    with Image.open(original) as opened:
        rgb = opened.convert('RGB')
    for index,(x,y,right,bottom) in enumerate(regions):
        size = (right-x,bottom-y)
        image_path = original if not index else folder / f'tile-{index}.png'
        if index and not image_path.exists():
            rgb.crop((x,y,right,bottom)).save(image_path)
        view = dict(view_id=f"{camera['view_id']}-archive-{index}", image_path=str(image_path),image_size=size)
        outcome = sensor.candidates(view,query,folder/f'sam3-{index}.json')
        if outcome['status'] != 'ok':
            raise RuntimeError(f"Unsuccessful SAM3 response on {view['view_id']}")
        for hit in outcome['candidates']:
            l,t,r,b = [hit['bbox'][k]*(size[k%2]-1)/1000 for k in range(4)]
            if x and l<=2 or y and t<=2 or right<w and r>=size[0]-3 or bottom<h and b>=size[1]-3:
                continue  # A seam-truncated proposal cannot define a whole object.
            box = [(l+x)*1000/(w-1),(t+y)*1000/(h-1),(r+x)*1000/(w-1),(b+y)*1000/(h-1)]
            if observed_box(camera,box):
                groups[bool(index)].append(native(camera,box))
    return groups


def acquire():
    design = dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  archived_inputs=digest(ab.read(OUT/'design.json')),
                  stages=['previous native proposals','add SAM3 on the full native RGB',
                          'also add four overlapping 60-percent crops of those same pixels'],
                  selection='All ordinal development cases at the already frozen decision prefix. '
                            'Score full-scene visibility, presence of a threshold-passing object and the '
                            'previously fixed ordinal selector separately. No coordinates outside a '
                            'previously delivered native main view may be requested.',
                  gate='Advance only if added measured coverage translates to higher selected-candidate accuracy '
                       'over both original drafts and full-frame sensing. An oracle pool is insufficient.')
    if (DEST/'design.json').exists() and ab.read(DEST/'design.json') != design:
        raise ValueError('Frozen archive sensing design changed')
    save_json(DEST/'design.json',design)
    sensor = SAM3('http://127.0.0.1:8765')
    if not sensor.available():
        raise RuntimeError('Local SAM3 is unavailable')
    for g in GROUPS:
        for row in ab.read(OUT/(g+'-AVDN.json')):
            if not row['submitted']:
                continue
            ident = row['id']
            result_path = DEST/g/ident/'proposals.json'
            if result_path.exists():
                continue
            episode = ab.read(COHORT[g]/'inputs/AVDN'/(ident+'.json'))['episode']
            source = ab.accepted(ab.arm_directory(BASE/g,ORDER[1])/'AVDN'/ident)
            trace = ab.read(source/'trace.json')
            views = {v['view_id']:v for v in trace['views']}
            camera,delivered = observed_pose_ids(trace,row,views)
            query = category(episode['initialization']['final_target'])
            if query is None:
                raise ValueError('A counted target did not resolve to one visible category')
            banks = [dict(current=list(row['current']),past=list(row['past'])) for _ in range(2)]
            for key in sorted(delivered):
                full,tiles = sensed_proposals(views[key],query,result_path.parent/key,sensor)
                where = 'current' if key==camera else 'past'
                banks[0][where].extend(full)
                banks[1][where].extend([*full,*tiles])
            versions = dict(native=dict(current=row['current'],past=row['past']),full=banks[0],tiles=banks[1])
            result = dict(id=ident,query=query,draft=row['draft'],view_areas=[views[k]['world_corners_xy_m']
                          for k in sorted(delivered)], version={})
            for key,bank in versions.items():
                choice = identify(dict(row,**bank),episode,trace)
                result['version'][key] = dict(bank=bank, selected=choice.get('history'),basis=choice.get('reason'))
            save_json(result_path,result)
            print(g,ident,'delivered cameras',len(delivered),flush=True)


def score():
    totals = Counter()
    for g in GROUPS:
        for row in ab.read(OUT/(g+'-AVDN.json')):
            if not row['submitted']:
                continue
            ident = row['id']
            record = ab.read(DEST/g/ident/'proposals.json')
            truth = Polygon(ab.read(COHORT[g]/'scoring/AVDN'/(ident+'.json'))['truth'])
            visible = unary_union([Polygon(v) for v in record['view_areas']])
            totals.update(episodes=1,visible_center=visible.covers(truth.centroid),
                          visible_full_region=visible.covers(truth))
            def good(item):
                return overlap(Polygon(item['square']),truth)>.4
            totals['draft'] += good(record['draft'])
            for key,v in record['version'].items():
                pool=v['bank']['current']+v['bank']['past']
                totals[key+'_contains_correct'] += any(map(good,pool))
                totals[key+'_selects_correct'] += good(v['selected'] or record['draft'])
    advance = (totals['tiles_contains_correct']>totals['native_contains_correct'] and
               totals['tiles_selects_correct']>max(totals['draft'],totals['full_selects_correct']))
    save_json(DEST/'result.json',dict(counts=totals,advance=advance))
    print(totals,'advance',advance)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['acquire','score'])
    args = parser.parse_args()
    (acquire if args.action == 'acquire' else score)()
