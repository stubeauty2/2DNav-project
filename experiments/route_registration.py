"""Test a two-view, language-constrained turning point on a fixed SatNav development cohort."""
import argparse
import hashlib
import math
from pathlib import Path
import re
from statistics import mean, median

import numpy as np
from shapely.geometry import Polygon

from experiments.history_ablation import read
from experiments.history_cohort import initialized
from navcore.grounding import SAM3
from navcore.io import digest, save_json
from SatNav.adapter import Environment
from SatNav.semantic_plan import REGIONS, SYSTEM, parse_plan


def category(description):
    patterns = (
        (r'solar(?:[- ](?:roofed|paneled))?|panels?', 'solar panel'),
        (r'(?:swimming )?pools?', 'swimming pool'),
        (r'(?:basketball|tennis|sports?) courts?|courts?', 'sports court'),
        (r'(?:goal ?posts?|soccer goals?)', 'goal post'),
        (r'(?:baseball|soccer|sports?) fields?|fields?', 'sports field'),
        (r'trees?', 'tree'), (r'(?:roofs?|houses?|buildings?|structures?|warehouse)', 'building'),
    )
    matches = [(m.start(), name) for pattern, name in patterns
               if (m := re.search(r'\b(?:' + pattern + r')\b', description, re.I))]
    # "rooftop solar panels" names a panel rather than the building that supports it.
    if re.search(r'\b(?:solar panels?|solar array|solar-roofed|rooftop solar)\b', description, re.I):
        return 'solar panel'
    return min(matches)[1] if matches else None


def vector(heading):
    angle = math.radians(heading)
    return np.array([math.sin(angle), math.cos(angle)])


def real_matches(first, second, height):
    pairs = []
    for i, left in enumerate(first):
        a = Polygon(left['polygon_xy_m'])
        for j, right in enumerate(second):
            b = Polygon(right['polygon_xy_m'])
            iou = a.intersection(b).area / a.union(b).area
            if iou >= .30 and math.dist(left['xy'], right['xy']) <= .15 * height:
                pairs.append((iou, i, j))
    taken_first, taken_second, matches = set(), set(), []
    for iou, i, j in sorted(pairs, reverse=True):
        if i in taken_first or j in taken_second:
            continue
        taken_first.add(i)
        taken_second.add(j)
        a, b = first[i], second[j]
        matches.append(dict(landmark_xy_m=np.mean([a['xy'], b['xy']], axis=0).tolist(),
                            overlap=iou, camera_scores=[a['score'], b['score']],
                            source_boxes=[a['bbox'], b['bbox']]))
    return matches


def in_sector(u, v, region):
    row, col = region.split('_')
    x, y = ('left','center','right').index(col), ('upper','middle','lower').index(row)
    return (u >= x/3) & (u <= (x+1)/3) & (v >= y/3) & (v <= (y+1)/3)


def register(leg, prior, origin, heading, width, height, matches):
    """Marginalize over observed landmark identity, forward travel and signed rotation."""
    missing = {v['field']: v['value'] for v in prior['imputed'] if v['leg'] == 0}
    d0 = missing.get('distance_m', leg['distance_m'])
    turn0 = missing.get('turn_deg', leg['turn_deg'])
    sign = 1 if leg['turn_direction'] == 'right' else -1
    distances = (np.unique(np.r_[np.arange(max(0., d0-height), d0+height+.01, .05*height), d0])
                 if 'distance_m' in missing else [d0])
    turns = np.unique(np.r_[np.arange(5., 181., 5.), turn0]) if 'turn_deg' in missing else [turn0]
    travel, turn = (v.ravel() for v in np.meshgrid(distances, turns))
    forward, right = vector(heading), vector(heading+90)
    center = np.asarray(prior['search_center_xy_m'])
    delta = np.radians(sign * (turn-turn0))
    rest = center - (origin + d0*forward)
    cx = origin[0] + travel*forward[0] + rest[0]*np.cos(delta) + rest[1]*np.sin(delta)
    cy = origin[1] + travel*forward[1] - rest[0]*np.sin(delta) + rest[1]*np.cos(delta)
    yaw = np.radians(turn*sign)
    weights = np.zeros_like(travel, dtype=float)
    before = np.asarray(REGIONS[leg['arrival_region']]) / 1000
    after = np.asarray(REGIONS[leg['align_region']]) / 1000
    for match in matches:
        relative = np.asarray(match['landmark_xy_m']) - origin
        f, r = relative @ forward - travel, relative @ right
        u, v = .5+r/width, .5-f/height
        u2 = .5+(r*np.cos(yaw)-f*np.sin(yaw))/width
        v2 = .5-(f*np.cos(yaw)+r*np.sin(yaw))/height
        feasible = in_sector(u,v,leg['arrival_region']) & in_sector(u2,v2,leg['align_region'])
        err = (u-before[0])**2+(v-before[1])**2+(u2-after[0])**2+(v2-after[1])**2
        weights += feasible * min(match['camera_scores']) * np.exp(-.5*err/.17**2)
    weights *= np.exp(-.5*(((travel-d0)/(.55*height))**2 + ((turn-turn0)/40)**2))
    count = int(np.count_nonzero(weights))
    result = dict(baseline_center_xy_m=center.tolist(), search_center_xy_m=center.tolist(),
                  supported_hypotheses=count, applied=False)
    if not count:
        return dict(result, reason='no turn satisfies both observed image sectors')
    weights /= weights.sum()
    dist = np.hypot(cx-np.dot(weights,cx), cy-np.dot(weights,cy))
    index = int(np.argmin(np.where(weights > 0, dist, np.inf)))
    estimate = np.array([cx[index], cy[index]])
    mass = float(weights[np.hypot(cx-estimate[0], cy-estimate[1]) <= .4*height].sum())
    shift = np.linalg.norm(estimate-center)
    result.update(concentration=mass, estimated_first_distance_m=float(travel[index]),
                  estimated_signed_turn_deg=float(sign*turn[index]), predicted_shift_m=float(shift))
    if mass < 2/3 or not .1*height <= shift <= 1.25*height:
        return dict(result, reason='insufficient concentration or unsupported shift')
    return dict(result, applied=True, search_center_xy_m=(center+.75*(estimate-center)).tolist(),
                reason='repeat detection with both specified sector constraints')


def prepare_one(cohort, ident, output, sensor):
    public = read(cohort/'inputs/SatNav'/(ident+'.json'))
    episode, options = public['episode'], public['sat']
    prior, source = options.get('prior'), episode['agent_input']
    record = dict(id=ident, public_sha256=digest(public), eligible=False, applied=False)
    if options.get('route') or options.get('ray') or not prior:
        return dict(record, reason='native explicit route or ray, or no statistical prior')
    record.update(baseline_center_xy_m=prior['search_center_xy_m'], search_center_xy_m=prior['search_center_xy_m'])
    missing = {v['field']: v['value'] for v in prior['imputed'] if v['leg'] == 0}
    if not missing:
        return dict(record, reason='explicit first distance and turn')
    msgs = [dict(role='system',content=SYSTEM),dict(role='user',content=source['instruction_raw'])]
    plan = initialized(cohort/'initialization'/ident/'plan', msgs,
                       lambda t: parse_plan(t, allow_qualitative=True), None, True, cached_only=True)
    leg = plan['legs'][0]
    query = category(leg['landmark'])
    if not query or not all(leg[k] for k in ('arrival_region','align_region','turn_direction')):
        return dict(record, reason='missing public turn, landmark category or region constraints')
    origin = np.asarray(source['initial_pose']['xy_m'])
    heading = source['initial_pose']['heading_deg']
    spec = episode['environment']
    width, height = spec['main_width_m'], spec['main_height_m']
    d0 = missing.get('distance_m', leg['distance_m'])
    views, path, detections = [], [origin.tolist()], []
    record.update(eligible=True, query=query, leg=leg, plan_sha256=digest(plan), path_xy_m=path, views=views)
    env = Environment(spec, output/ident/'views')
    try:
        for distance in [max(0., d0-.2*height), d0+.2*height]:
            next_xy = origin+distance*vector(heading)
            previous = np.asarray(path[-1])
            steps = max(1,math.ceil(math.dist(previous,next_xy)/(.7*height)))
            for i in range(1,steps+1):
                at = previous + i*(next_xy-previous)/steps
                try:
                    path.append(env.check_position(at.tolist()))
                except ValueError:
                    return dict(record,reason='survey corridor leaves valid map')
            view = env.main(next_xy.tolist(), heading, 'survey-'+str(len(views)))
            cache = output/ident/(view['view_id']+'-sam3.json')
            det = sensor.candidates(view, query, cache)
            if det['status'] != 'ok':
                raise RuntimeError(f'SAM3 {det["status"]} for {ident}, see {cache}')
            rows = []
            for item in det['candidates']:
                try:
                    box = env.locate(view,item['bbox'])
                except ValueError:
                    continue
                rows.append(dict(xy=box['center_xy_m'],polygon_xy_m=box['polygon_xy_m'],
                                 bbox=item['bbox'],score=float(item['score'] or 0)))
            detections.append(rows)
            views.append(dict(camera=view['view_id'],xy_m=path[-1],detections=len(rows),sensor_record=cache.name))
    finally:
        env.close()
    matches = real_matches(*detections,height)
    estimate = register(leg,prior,origin,heading,width,height,matches)
    return {**record, 'matches': matches, **estimate}


def acquire(cohort, out):
    manifest = read(cohort/'selection.json')
    if manifest.get('partition') != 'training-development' or len(manifest['ids']['SatNav']) != 32:
        raise ValueError('This diagnostic is predeclared for the original 32 training routes only')
    design = dict(cohort=str(cohort), selection_sha256=digest(manifest),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  primary='At least four registered routes, lower mean error over all uncertain-prior routes, '
                          'and positive median per-route reduction among activated routes.',
                  outcome='Distance from the proposed search center to the eventual evaluation stop. '
                          'This measures search geometry only. It does not measure navigation success.',
                  observations='Two actual simulated cameras at the imputed first distance +/- 0.2 field heights, '
                               'connected by displacements <= 0.7 field heights. Only their RGB is sensed. '
                               'The identical SAM3 category and two sector constraints apply to all routes.')
    if (out/'design.json').is_file() and design != read(out/'design.json'):
        raise ValueError('Frozen diagnostic differs')
    save_json(out/'design.json',design)
    sensor = SAM3('http://127.0.0.1:8765')
    if not sensor.available():
        raise RuntimeError('SAM3 is unavailable')
    for ident in manifest['ids']['SatNav']:
        dest = out/ident/'estimate.json'
        if not dest.is_file():
            save_json(dest,prepare_one(cohort,ident,out,sensor))
    print('Public estimates complete',len(manifest['ids']['SatNav']),flush=True)


def score(cohort, out):
    manifest = read(cohort/'selection.json')
    design = read(out/'design.json')
    if design['selection_sha256'] != digest(manifest) or design['source_sha256'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('Frozen diagnostic does not match')
    # Require all label-free estimates before opening any score.
    rows = [read(out/i/'estimate.json') for i in manifest['ids']['SatNav']]
    paired = []
    for r in rows:
        if 'baseline_center_xy_m' in r:
            truth = read(cohort/'scoring/SatNav'/(r['id']+'.json'))['truth']
            a, b = (math.dist(r[k],truth) for k in ('baseline_center_xy_m','search_center_xy_m'))
            paired.append(dict(id=r['id'], before_m=a, after_m=b, reduction_m=a-b, applied=r['applied']))
    selected = [p for p in paired if p['applied']]
    reductions = [p['reduction_m'] for p in selected]
    result = dict(cohort=len(rows), uncertain_priors=len(paired), eligible=sum(r['eligible'] for r in rows),
                  two_view_matches=sum(bool(r.get('matches')) for r in rows), applied=len(selected),
                  mean_before_m=mean(p['before_m'] for p in paired), mean_after_m=mean(p['after_m'] for p in paired),
                  median_before_m=median(p['before_m'] for p in paired), median_after_m=median(p['after_m'] for p in paired),
                  improved=sum(x>0 for x in reductions), worsened=sum(x<0 for x in reductions),
                  median_applied_reduction_m=median(reductions) if reductions else None)
    result['advance'] = len(selected)>=4 and result['mean_after_m']<result['mean_before_m'] and median(reductions)>0
    save_json(out/'score.json',dict(result,paired=paired))
    print(result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('acquire','score'))
    parser.add_argument('--cohort',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args = parser.parse_args()
    (acquire if args.action=='acquire' else score)(args.cohort.resolve(),args.out.resolve())
