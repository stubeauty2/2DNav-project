"""Test whether a reachable new observation completes an object truncated by earlier camera footprints."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from navcore.views import Environment as AerialEnvironment
from SatNav.adapter import Environment as SatelliteEnvironment
from experiments.contextual_history_study import GROUPS, RECALL, ROOT, COHORT, ab
from experiments.history_scale_probe import target_category
from experiments.ordinal_history_probe import native
from navcore.geometry import bearing, box_points, normalized, project, rect_corners, world
from navcore.grounding import SAM3
from navcore.history_route_map import observed_box
from navcore.io import digest, save_json
from navcore.target_evidence import overlap


DEST = ROOT/'peripheral-observation'


def inspection_pose(region, source, seen, spec, position, heading):
    uv = np.asarray(normalized(source,list(region.exterior.coords)))
    extent = np.maximum(1,uv.max(axis=0)-uv.min(axis=0))
    margins = np.r_[uv.min(axis=0),1000-uv.max(axis=0)]
    if np.min(margins/np.tile(extent,2)) >= .2:
        return None
    bounds = Polygon(project(np.linalg.inv(spec['world_to_raster']),box_points([0,0,*spec['image_size']])))
    neighborhood = region.buffer(.5*math.sqrt(region.area)).intersection(bounds)
    unknown = neighborhood.difference(seen)
    if not neighborhood.area or unknown.area <= .05*neighborhood.area:
        return None
    center = np.array(region.centroid.coords[0])
    vector = center-position
    distance = np.linalg.norm(vector)
    height = spec['main_height_m']
    if distance < .12*height:
        return None
    xy = np.asarray(position)+min(1.,.65*height/distance)*vector
    yaw = bearing(position,xy,heading)
    camera = Polygon(rect_corners(xy,yaw,spec['main_width_m'],height))
    if (not bounds.covers(camera.centroid) or not camera.covers(region) or
            camera.intersection(unknown).area < .8*unknown.area or
            camera.intersection(bounds).area < .65*camera.area):
        return None
    return xy.tolist(),yaw


def completion(original, seen, fresh, detections):
    choices = []
    for hit in detections:
        if not observed_box(fresh,hit['bbox']):
            continue
        shape = Polygon(world(fresh,box_points(hit['bbox'])))
        old_part = shape.intersection(seen)
        if shape.area <= 0 or old_part.area <= 0 or shape.area > 4*original.area:
            continue
        shared = old_part.intersection(original).area
        recall, precision = shared/original.area, shared/old_part.area
        extension = 1 - old_part.area/shape.area
        if recall < .65 or precision < .55 or extension < .08:
            continue
        strength = math.sqrt(recall*precision*(hit.get('score') or 0.))
        choices.append((strength,shape,hit,extension))
    if not choices:
        return None
    value,shape,hit,extension = max(choices,key=lambda c:c[0])
    rival = max((v for v,s,_,_ in choices if overlap(s,shape)<.5),default=0.)
    if value <= 0 or value < 1.25*rival:
        return None
    return dict(**native(fresh,hit['bbox']),added_fraction=extension,agreement=value)


def acquire():
    design = dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), policy=RECALL,
                  sources={g:digest(ab.read(COHORT[g]/'selection.json')) for g in GROUPS},
                  observation='At the first real final confirmation of a free navigator, inspect its source '
                              'parent boundary. Require materially missing surrounding ground after all earlier '
                              'observations, a reachable new view that reveals it, and one remaining round. '
                              'Use category SAM3 on that prospective observation. Require agreement with the '
                              'observed part of the existing object and extension into previously unseen ground.',
                  criteria='Report proposal sufficiency separately from actual success. Positive net AVDN IoU '
                           'threshold crossings without a lost successful box and at least two distinct supported '
                           'extensions are required for a native reobservation/independent-review experiment.')
    if (DEST/'design.json').exists() and ab.read(DEST/'design.json')!=design:
        raise ValueError('Frozen peripheral-view diagnostic changed')
    save_json(DEST/'design.json',design)
    sensor = SAM3('http://127.0.0.1:8765')
    if not sensor.available():
        raise RuntimeError('Local SAM3 unavailable')
    for g in GROUPS:
        for ds,ids in ab.read(COHORT[g]/'selection.json')['ids'].items():
            for ident in ids:
                dest=DEST/g/ds/ident
                if (dest/'observation.json').exists():
                    continue
                item=ab.read(COHORT[g]/'inputs'/ds/(ident+'.json'))
                case=ab.accepted(ROOT/g/RECALL/ds/ident)
                trace=ab.read(case/'trace.json')
                result=ab.read(case/'result.json')
                final=trace['final']
                row=dict(id=ident,source=str(case),confirmed=bool(final),eligible=False,alternative=None)
                constrained=any(item['sat'].get(k) for k in ('prior','ray','route'))
                query=target_category(item['episode']['initialization']['final_target'])
                if final and not constrained and query and result['rounds']<(12 if ds=='AVDN' else 18):
                    views={v['view_id']:v for v in trace['views']}
                    source=views[final['view_id']]
                    while source.get('parent_id'):
                        source=views[source['parent_id']]
                    delivered=set()
                    for e in trace['events']:
                        if e['kind']=='model_response' and e['status']=='ok':
                            delivered.update(e['view_ids'])
                        if e['kind']=='review_result' and e['answer']['verdict']=='confirm' and e.get('refined') and (
                                e['refined']['view_id']==final['view_id'] and e['refined']['bbox']==final['bbox']):
                            break
                    seen=unary_union([Polygon(views[v]['world_corners_xy_m']) for v in delivered if v in views])
                    region=Polygon(final['polygon_xy_m'])
                    visit=trace['memory']['visits'][-1]
                    spec=item['episode']['environment']
                    pose=inspection_pose(region,source,seen,spec,visit['xy_m'],visit['heading_deg'])
                    if pose is not None:
                        row.update(eligible=True,query=query,xy_m=pose[0],heading_deg=pose[1])
                        env_type = AerialEnvironment if ds=='AVDN' else SatelliteEnvironment
                        env=env_type(spec,dest/'views')
                        try:
                            fresh=env.main(*pose,'peripheral-observation')
                            sensed=sensor.candidates(fresh,query,dest/'sam3.json')
                            if sensed['status']!='ok':
                                raise RuntimeError('Local SAM3 '+sensed['status'])
                            row['alternative']=completion(region,seen,fresh,sensed['candidates'])
                        finally:
                            env.close()
                save_json(dest/'observation.json',row)


def score():
    counts={}
    for ds in ab.ABLATION_DATASETS:
        c=Counter()
        for g in GROUPS:
            for i in ab.read(COHORT[g]/'selection.json')['ids'][ds]:
                r=ab.read(DEST/g/ds/i/'observation.json')
                c.update(samples=1,confirmed=r['confirmed'],eligible=r['eligible'],supported=bool(r['alternative']))
                if ds!='AVDN':
                    continue
                f=ab.read(Path(r['source'])/'result.json')['final']
                truth=Polygon(ab.read(COHORT[g]/'scoring'/ds/(i+'.json'))['truth'])
                old=bool(f and overlap(Polygon(f['evaluation_polygon_xy_m']),truth)>.4)
                new=overlap(Polygon(r['alternative']['square']),truth)>.4 if r['alternative'] else old
                c.update(original=old,hypothetical=new,gained=new and not old,lost=old and not new)
        counts[ds]=c
    a=counts['AVDN']
    save_json(DEST/'result.json',dict(groups=counts,advance=a['supported']>=2 and a['gained']>0 and a['lost']==0))
    print(counts)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['acquire','score'])
    (acquire if p.parse_args().action=='acquire' else score)()
