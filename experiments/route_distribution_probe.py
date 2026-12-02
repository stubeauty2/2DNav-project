"""Evaluate the next reachable camera under a language-derived distribution of complete routes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import re

import numpy as np
from shapely.geometry import Point, Polygon

from experiments import history_ablation as ab
from experiments.history_cohort import initialized, raw_sat
from experiments.observed_motion_study import COHORTS, FRAME, OUT
from experiments.route_registration import category
from navcore.geometry import rect_corners, world
from navcore.history_search import visibility
from navcore.io import digest, save_json
from SatNav.route_geometry import spiral_offsets
from SatNav.semantic_plan import parse_plan, REGIONS, SYSTEM

DEST = OUT / 'route-distribution'


def text_bank():
    excluded = set()
    for cohort in COHORTS.values():
        excluded.update(tuple(k) for k in ab.read(cohort / 'selection.json')['satnav_tracks'].values())
    for part in ('val_seen', 'val_unseen'):
        excluded.update((r['scene_id'], str(r['trajectory_id'])) for r in raw_sat(part))
    scripts = defaultdict(dict)
    for row in raw_sat('train'):
        key = row['scene_id'], str(row['trajectory_id'])
        if key in excluded or row['trajectory_type'] != 'LandmarkSet':
            continue
        text = row['instruction']['instruction_text']
        d = [float(x) for x in re.findall(r'\b(\d+(?:\.\d+)?)\s*[- ]?\s*(?:meters?|metres?|m)\b', text, re.I)]
        a = [float(x) for x in re.findall(r'\b(\d+(?:\.\d+)?)\s*[- ]?\s*(?:degrees?\b|°)', text, re.I)]
        if not d or len(a) != len(d)-1 or min(d) <= 0 or any(not 0 < x <= 180 for x in a):
            continue
        scripts[len(d)].setdefault(key, (d, a))
    # One script per training track, with equal weighting for the sampled tracks.
    return {str(k): [group[i] for i in sorted(group, key=lambda v: digest(v))[:512]] for k, group in scripts.items()}


def sector_score(objects, camera, yaw, width, height, sector):
    dx, dy = (objects - camera).T
    u = .5 + (np.cos(yaw)*dx - np.sin(yaw)*dy)/width
    v = .5 - (np.sin(yaw)*dx + np.cos(yaw)*dy)/height
    u0, v0 = np.array(REGIONS[sector]) / 1000
    return np.exp(-.5 * (((u-u0)/.2)**2 + ((v-v0)/.2)**2))


def route_hypotheses(legs, scripts, public, hits):
    count = len(scripts)
    source, spec = public['agent_input'], public['environment']
    origin = source['initial_pose']
    camera = np.tile(origin['xy_m'], (count, 1)).astype(float)
    yaw = np.full(count, np.radians(origin['heading_deg']))
    width, height = spec['main_width_m'], spec['main_height_m']
    distances, turns = (np.asarray(x) for x in zip(*scripts))
    language, visual = np.ones(count), np.ones(count)
    for j, leg in enumerate(legs):
        d = distances[:, j]
        if leg['distance_m'] is not None:
            language *= np.exp(-.5*((d-leg['distance_m'])/(.5*height))**2)
            d = leg['distance_m']
        camera += (np.array([np.sin(yaw), np.cos(yaw)]) * d).T
        if j + 1 >= len(legs):
            break
        a = turns[:, j]
        if leg['turn_deg'] is not None:
            language *= np.exp(-.5*((a-leg['turn_deg'])/30)**2)
            a = leg['turn_deg']
        if leg['turn_direction'] not in ('left', 'right'):
            return None
        next_yaw = yaw + np.radians(a) * (1 if leg['turn_direction'] == 'right' else -1)
        association = np.zeros(count)
        for xy, score in hits.get(j, []):
            likelihood = np.ones(count)
            if leg['arrival_region']:
                likelihood *= sector_score(xy, camera, yaw, width, height, leg['arrival_region'])
            if leg['align_region']:
                likelihood *= sector_score(xy, camera, next_yaw, width, height, leg['align_region'])
            association = np.maximum(association, np.sqrt(likelihood) * min(1., 2*score))
        if hits.get(j):
            visual *= .2 + .8 * association
        yaw = next_yaw
    return camera, language, language * visual


def predict(group, ident, bank):
    cohort = COHORTS[group]
    prior_root = FRAME / ('verified_reference_diagnostic' if group == 'pilot32' else 'verified_reference_confirmation')
    path = ab.accepted(prior_root / 'landmark_retrieval' / 'SatNav' / ident)
    public = ab.read(cohort / 'inputs/SatNav' / (ident + '.json'))
    sat, episode = public['sat'], public['episode']
    row = dict(id=ident, public_sha256=digest(public), eligible=False)
    if sat.get('route') or sat.get('ray') or not sat.get('prior'):
        return row
    trace = ab.read(path / 'trace.json')
    events, views = trace['events'], {v['view_id']: v for v in trace['views']}
    reached = [i for i, e in enumerate(events) if e['kind'] == 'uncertain_prior_search' and e['area_reached']]
    if len(reached) < 2:
        return row
    # At the second such event, the first camera centered on the search area has been inspected.
    index = reached[1]
    prefix = events[:index]
    pose = next(e['xy_m'] for e in reversed(prefix) if e['kind'] == 'move')
    center = sat['prior']['search_center_xy_m']
    if math.dist(pose, center) > 1e-4:
        return dict(row, skipped='agent moved away before scan')
    msgs = [dict(role='system', content=SYSTEM), dict(role='user', content=episode['agent_input']['instruction_raw'])]
    plan = initialized(cohort/'initialization'/ident/'plan', msgs, lambda t: parse_plan(t, allow_qualitative=True),
                       None, True, cached_only=True)
    legs = plan['legs']
    if str(len(legs)) not in bank:
        return row
    categories = [category(leg['landmark']) for leg in legs[:-1]]
    delivered = {v for e in prefix if e['kind'] == 'model_response' for v in e['view_ids']}
    cameras = {v['view_id']: v for v in views.values() if v['view_id'] in delivered and v['source'] == 'main'}
    hits = defaultdict(list)
    for e in prefix:
        if e['kind'] != 'tool' or e.get('origin') != 'history_landmark' or e['output'].get('status') != 'ok':
            continue
        query = category(e['input']['query'])
        view = cameras.get(e['input']['view_id'])
        if not query or categories.count(query) != 1 or not view:
            continue
        for candidate in e['output']['candidates']:
            x1, y1, x2, y2 = candidate['bbox']
            xy = world(view, [[(x1+x2)/2, (y1+y2)/2]])[0]
            hits[categories.index(query)].append((np.array(xy), float(candidate['score'] or 0.)))
    particles = route_hypotheses(legs, bank[str(len(legs))], episode, hits)
    if particles is None:
        return row
    points, language, history = particles
    spec = episode['environment']
    width, height = spec['main_width_m'], spec['main_height_m']
    heading = sat['prior']['estimated_final_heading_deg']
    residual = np.ones(len(points))
    footprints = set()
    for camera in cameras.values():
        corners = camera['world_corners_xy_m']
        key = tuple(round(x, 4) for p in corners for x in p)
        if key not in footprints:
            footprints.add(key)
            residual *= 1 - .65 * visibility(points, np.mean(corners, axis=0), camera['image_up_heading_deg'],
                                             camera['width_m'], camera['height_m'])
    from navcore.geometry import project
    choices = []
    for offset in spiral_offsets(.5*height):
        xy = np.add(center, offset).tolist()
        if math.dist(pose, xy) > .7*height:
            continue
        pixel = project(spec['world_to_raster'], [xy])[0]
        if all(0 <= v < limit for v, limit in zip(pixel, spec['image_size'])):
            choices.append(xy)
    nominal = events[index]['next_xy_m']
    if not choices or math.dist(nominal, choices[0]) > 1e-5:
        return dict(row, skipped='native step falls outside candidate set')
    answer = {}
    for name, mass in [('language', language), ('history', history)]:
        scores = np.asarray([np.sum(mass * residual * visibility(points, xy, heading, width, height)) for xy in choices])
        best = int(np.argmax(scores))
        if scores[best] <= max(1e-9, 1.15*scores[0]):
            best = 0
        answer[name] = choices[best]
    return dict(row, eligible=True, heading=heading, width=width, height=height, poses=len(footprints),
                hypothesis_count=len(points), reference_observations=sum(map(len, hits.values())),
                native=nominal, **answer)


def acquire():
    design = dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), groups=['pilot32', 'pilot64'],
                  baseline='First executed native spiral step from the reached statistical search center.',
                  materials='Independent generic training instruction numerals; test cohort and validation tracks excluded. '
                            'Only previously delivered cameras and intermediate landmark detections before the scan.',
                  proxy='Next reachable camera covers the true stop; secondary metric is distance of camera to stop.',
                  gate='At least four physical alternatives, a positive pooled net coverage gain over native, '
                       'nonnegative coverage change in both pilots, and an additional pooled coverage gain from '
                       'observed landmarks over the empirical route distribution with coverage alone.')
    if (DEST/'design.json').exists() and ab.read(DEST/'design.json') != design:
        raise ValueError('Diagnostic already frozen')
    save_json(DEST/'design.json', design)
    bank = text_bank()
    save_json(DEST/'training-text-scripts.json', bank)
    for group in design['groups']:
        ids = ab.read(COHORTS[group]/'selection.json')['ids']['SatNav']
        rows = [predict(group, ident, bank) for ident in ids]
        save_json(DEST/(group+'-proposals.json'), dict(source=design['source'], bank=digest(bank), rows=rows))
        print(group, len(rows), 'frozen proposals', flush=True)


def score():
    result = {}
    for group in ('pilot32', 'pilot64'):
        proposals = ab.read(DEST/(group+'-proposals.json'))
        if proposals['source'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
            raise ValueError('Proposal code changed')
        stats, rows = Counter(), []
        for row in proposals['rows']:
            if not row['eligible']:
                continue
            gt = ab.read(COHORTS[group]/'scoring/SatNav'/(row['id']+'.json'))['truth']
            details = {}
            for mode in ('native', 'language', 'history'):
                poly = Polygon(rect_corners(row[mode], row['heading'], row['width'], row['height']))
                covered = poly.covers(Point(gt))
                error = math.dist(row[mode], gt)
                stats[mode + '_visible'] += covered
                stats[mode + '_distance_sum'] += error
                details[mode] = dict(covered=covered, distance_m=error)
            rows.append(dict(id=row['id'], **details))
            stats.update(eligible=1, moved=int(row['native'] != row['history']),
                         landmark_changes=int(row['history'] != row['language']),
                         saw_landmarks=int(row['reference_observations'] > 0))
        result[group] = dict(counts=stats, rows=rows)
    groups = [v['counts'] for v in result.values()]
    advance = (sum(v['moved'] for v in groups) >= 4 and
               all(v['history_visible'] >= v['native_visible'] for v in groups) and
               sum(v['history_visible'] for v in groups) > max(sum(v[m+'_visible'] for v in groups)
                                                               for m in ('native', 'language')))
    save_json(DEST/'score.json', dict(advance=advance, groups=result))
    print('Geometry only', advance, groups, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['acquire', 'score'])
    (acquire if parser.parse_args().operation == 'acquire' else score)()
