"""Test the sector geometry as a secondary, reachable observation after the native center is inspected."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon

from experiments import history_ablation as ab
from experiments.sector_geometry_probe import COHORTS, DEST, GROUPS, OUT
from navcore.geometry import project, rect_corners
from navcore.history_search import visibility
from navcore.io import digest, save_json


ROOT = DEST / 'second-camera'


def choose(native, alt, heading, width, height, cameras, spec):
    center = np.asarray(native)
    step = .5 * height
    axis = np.arange(-16,17) * (min(width,height)/12)
    x,y = np.meshgrid(axis+center[0],axis+center[1])
    points = np.column_stack([x.ravel(),y.ravel()])
    pixels = np.asarray(project(spec['world_to_raster'],points))
    points = points[((pixels >= 0) & (pixels < spec['image_size'])).all(axis=1)]
    options = [center+step*np.array([math.cos(a),math.sin(a)]) for a in np.radians(np.arange(0,360,45))]
    vector = np.asarray(alt) - center
    distance = float(np.linalg.norm(vector))
    if distance > .15*height:
        options.append(center + min(distance,.7*height)*vector/distance)
    xy = np.asarray(project(spec['world_to_raster'],options))
    valid = ((xy>=0) & (xy < spec['image_size'])).all(axis=1)
    if not valid[0] or not len(points):
        return options[0].tolist()
    def density(c):
        return np.exp(-.5*np.sum(((points-c)/(.65*height))**2,axis=1))
    mass = .5 * (density(center) + density(alt))
    for camera in cameras:
        mass *= 1 - .8 * visibility(points,*camera)
    gain = [float(mass @ visibility(points,pos,heading,width,height)) if ok else -1.
            for pos,ok in zip(options,valid)]
    i = int(np.argmax(gain))
    return options[i if gain[i] > 1.15*gain[0] else 0].tolist()


def proposals(group):
    rows = []
    for row in ab.read(DEST/(group+'-proposals.json'))['rows']:
        ident = row['id']
        trace = ab.read(ab.accepted(OUT/group/'witness_retrieval/SatNav'/ident)/'trace.json')
        events = trace['events']
        reached = [i for i,e in enumerate(events) if e['kind']=='uncertain_prior_search' and e['area_reached']]
        if len(reached)<2:
            continue
        prefix = events[:reached[1]]
        delivered = {v for e in prefix if e['kind']=='model_response' for v in e['view_ids']}
        cameras = {}
        for v in trace['views']:
            if v['view_id'] in delivered and v['source']=='main':
                corners = v['world_corners_xy_m']
                key = tuple(round(x,4) for p in corners for x in p)
                cameras[key] = [np.mean(corners,axis=0).tolist(),v['image_up_heading_deg'],v['width_m'],v['height_m']]
        center = row['native']['search_center_xy_m']
        width,height = row['width'],row['height']
        heading = row['native']['estimated_final_heading_deg']
        nominal = events[reached[1]]['next_xy_m']
        if math.dist(nominal, [center[0]+.5*height,center[1]])>1e-4:
            continue
        spec = ab.read(COHORTS[group]/'inputs/SatNav'/(ident+'.json'))['episode']['environment']
        values = list(cameras.values())
        alt = row['language']['search_center_xy_m']
        recent = row['history']['search_center_xy_m']
        args = heading,width,height
        rows.append(dict(id=ident, native=nominal, language=choose(center,alt,*args,[],spec),
                         memory=choose(center,recent,*args,values,spec), cameras=values,
                         width=width, height=height, heading=heading))
    return rows


def prepare():
    design = dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  parents={g:digest(ab.read(DEST/(g+'-proposals.json'))) for g in GROUPS},
                  trigger='First exploratory step after a delivered camera at the original statistical search center.',
                  gate='At least four real choices change. Require a pooled increase in previously uncovered true '
                  'stops compared with both native and geometry-only choices, no net decrease versus native in '
                  'either group, and more total next-view coverage than native.')
    if (ROOT/'design.json').is_file() and ab.read(ROOT/'design.json') != design:
        raise ValueError('Design already registered')
    save_json(ROOT/'design.json',design)
    for g in GROUPS:
        save_json(ROOT/(g+'.json'),proposals(g))


def score():
    if ab.read(ROOT/'design.json')['source'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('Frozen design differs')
    groups = {}
    for g in GROUPS:
        stats = Counter()
        for r in ab.read(ROOT/(g+'.json')):
            point = Point(ab.read(COHORTS[g]/'scoring/SatNav'/(r['id']+'.json'))['truth'])
            prior = any(Polygon(rect_corners(*camera)).covers(point) for camera in r['cameras'])
            stats.update(eligible=1,previously_covered=int(prior),changed=int(math.dist(r['native'],r['memory'])>1.))
            for key in ['native','language','memory']:
                covered = Polygon(rect_corners(r[key],r['heading'],r['width'],r['height'])).covers(point)
                stats[key+'_covered'] += covered
                stats[key+'_new'] += covered and not prior
        groups[g] = stats
    totals = sum((Counter(v) for v in groups.values()),Counter())
    advance = (totals['changed']>=4 and totals['memory_new']>max(totals['native_new'],totals['language_new']) and
               totals['memory_covered']>totals['native_covered'] and
               all(v['memory_new']>=v['native_new'] for v in groups.values()))
    save_json(ROOT/'score.json',dict(advance=advance,groups=groups,totals=totals))
    print('Secondary-scan diagnostic',advance,groups,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','score'])
    (prepare if parser.parse_args().action=='prepare' else score)()
