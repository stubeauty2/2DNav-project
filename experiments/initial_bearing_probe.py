"""Audit whether the operator's first clock bearing identifies a better observed first-pose candidate."""
from collections import Counter
import hashlib
import math
from pathlib import Path
import re
from statistics import median

from shapely.geometry import Polygon

from experiments import history_ablation as ab
from experiments.observed_motion_study import ARMS, COHORTS, OUT
from navcore.geometry import bearing, box_points, project, square_bbox, world
from navcore.history import angle_delta
from navcore.io import save_json
from navcore.target_evidence import category, overlap

DEST = OUT/'initial-bearing'
HOURS = 'one two three four five six seven eight nine ten eleven twelve'.split()
CLOCK = re.compile(r"\b(1[012]|[1-9]|" + '|'.join(HOURS) + r")\s*[- ]?o\s*['’\- ]?\s*clock\b", re.I)


def proposal(group, ident):
    cohort = COHORTS[group]
    entry = ab.read(cohort/'inputs/AVDN'/(ident+'.json'))['episode']
    public = entry['agent_input']
    quote = next((v['text'] for v in public['turns'] if v['role'] == 'INS'), '')
    hours = [int(v) if v.isdigit() else 1+HOURS.index(v.lower()) for v in CLOCK.findall(quote)]
    row = dict(id=ident, applied=False)
    if len(set(hours)) != 1 or public['initial_pose']['heading_deg'] is None:
        return row
    origin = public['initial_pose']['xy_m']
    course = (public['initial_pose']['heading_deg'] + hours[0]*30) % 360
    row.update(course=course, origin=origin, original_direction=entry['initialization'].get('direction'))
    case = ab.accepted(ab.arm_directory(OUT/group, ARMS[1])/'AVDN'/ident)
    trace = ab.read(case/'trace.json')
    views = {v['view_id']:v for v in trace['views']}
    detections, delivered = [], set()
    wanted = entry['initialization']['final_target']
    for event in trace['events']:
        if event['kind'] == 'move' and math.dist(event['xy_m'], origin) > .05*entry['environment']['main_height_m']:
            break
        if event['kind'] == 'model_response' and event['status'] == 'ok':
            delivered.update(event['view_ids'])
        if event['kind'] == 'tool' and event.get('origin') != 'history_landmark' and event['output'].get('status') == 'ok':
            query = event['input'].get('query', '')
            if query.casefold() == wanted.casefold() or (category(wanted) and category(query) == category(wanted)):
                detections.extend(event['output'].get('candidates', []))
        if event['kind'] != 'candidate' or event.get('target') != 'final':
            continue
        box = event['candidate']
        current = views[box['view_id']]
        original = Polygon(box['polygon_xy_m'])
        center = tuple(original.centroid.coords)[0]
        angle = abs(angle_delta(bearing(origin, center), course))
        row.update(draft_deviation=angle, first_pose_final_proposal=True)
        if angle < 90 or math.dist(origin, center) < .05*entry['environment']['main_height_m']:
            return row
        options = []
        for hit in detections:
            v = views[hit['view_id']]
            if v['view_id'] not in delivered or v['source'] != 'main' or float(hit['score'] or 0.) < .2:
                continue
            region = Polygon(world(v, box_points(hit['bbox'])))
            xy = tuple(region.centroid.coords)[0]
            error = abs(angle_delta(bearing(origin, xy), course))
            if error <= 45 and math.dist(origin, xy) >= .05*v['height_m'] and overlap(original, region) < .4:
                score = float(hit['score']) * (.5 + .5*math.cos(math.radians(error)))
                options.append((score, v, hit['bbox'], xy))
        if not options:
            return row
        _, view, coords, xy = max(options, key=lambda x:x[0])
        def square(v, coords):
            pixels = [u*(v['image_size'][k%2]-1)/1000 for k,u in enumerate(coords)]
            return project(v['pixel_to_world'], square_bbox(pixels))
        row.update(applied=True, old_center=center, new_center=xy, before=square(current,box['bbox']),
                   after=square(view,coords))
        return row
    return row


def run():
    design = dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  scope='First public operator clock phrase with a unique clock direction. Before any translation '
                  'beyond .05 view heights compare the first final draft against real target-query detections. '
                  'Only replace an opposite-half-plane draft with an observed target detection within 45 degrees.',
                  gate='At least four supported alternatives, positive pooled crossings and a lower mean candidate '
                  'center error in each development cohort to motivate a native online comparison.')
    if (DEST/'design.json').exists() and ab.read(DEST/'design.json') != design:
        raise ValueError('Initial-bearing probe changed')
    save_json(DEST/'design.json', design)
    groups = ('pilot32', 'pilot64')
    for g in groups:
        ids = ab.read(COHORTS[g]/'selection.json')['ids']['AVDN']
        save_json(DEST/(g+'-proposals.json'), [proposal(g,i) for i in ids])
    results = {}
    for g in groups:
        stats, errors, differences = Counter(), [], []
        for r in ab.read(DEST/(g+'-proposals.json')):
            if 'course' not in r:
                continue
            gt = Polygon(ab.read(COHORTS[g]/'scoring/AVDN'/(r['id']+'.json'))['truth'])
            xy = tuple(gt.centroid.coords)[0]
            errors.append(abs(angle_delta(bearing(r['origin'],xy), r['course'])))
            stats.update(referenced=1, in_forward_half=int(errors[-1] <= 90), within_45=int(errors[-1] <= 45),
                         first_pose_proposal=int(bool(r.get('first_pose_final_proposal'))))
            if r['applied']:
                a,b = (overlap(Polygon(r[k]), gt) > .4 for k in ('before','after'))
                stats.update(applied=1, gained=int(b and not a), lost=int(a and not b))
                differences.append(math.dist(r['old_center'],xy)-math.dist(r['new_center'],xy))
        results[g] = dict(stats=stats, median_course_error_deg=median(errors) if errors else None,
                          mean_center_improvement_m=sum(differences)/len(differences) if differences else None)
    passed = (sum(v['stats']['applied'] for v in results.values()) >= 4 and
              sum(v['stats']['gained']-v['stats']['lost'] for v in results.values()) > 0 and
              all((v['mean_center_improvement_m'] or 0) > 0 for v in results.values()))
    save_json(DEST/'score.json', dict(advance=passed, groups=results))
    print('First-pose geometry', passed, results)


if __name__ == '__main__':
    run()
