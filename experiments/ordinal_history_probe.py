"""Bound the value of historical native detections for explicitly counted destination objects."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import re

from shapely.geometry import Point, Polygon

from experiments.contextual_history_study import GROUPS
from experiments.coverage_component_study import COHORT, ORDER, ROOT as BASE, ab
from navcore.geometry import box_points, pixels, project, square_bbox, world
from navcore.io import digest, save_json
from navcore.target_evidence import overlap


OUT = BASE.parent / 'ordinal-instance-coverage'
ORDINAL = re.compile(r'^(?:the |a |an )?(?:first|second|third|fourth|fifth|middle)\b|'
                     r'\bidentified as the (?:first|second|third|fourth)\b|'
                     r'\b(?:between (?:the )?(?:two|2)|middle of (?:the )?(?:two|2) other)\b', re.I)


def native(view, box):
    polygon = world(view, box_points(box))
    corners = pixels(view, [[box[0],box[1]], [box[2],box[3]]])
    square = project(view['pixel_to_world'], square_bbox([*corners[0], *corners[1]]))
    return dict(view=view['view_id'], polygon=polygon, square=square)


def public_pool(case, episode, ident):
    target = episode['initialization']['final_target']
    row = dict(id=ident, ordinal=bool(ORDINAL.search(target)), submitted=False)
    if not row['ordinal']:
        return row
    trace = ab.read(case / 'trace.json')
    views = {v['view_id']:v for v in trace['views']}
    delivered, registry, reviews = set(), [], 0
    for e in trace['events']:
        if e['kind'] == 'model_response' and e['status'] == 'ok':
            delivered.update(e['view_ids'])
        elif e['kind'] == 'tool' and e.get('origin') == 'observation_policy' and e['output']['status'] == 'ok':
            source_id = e['input']['view_id']
            registry.extend(native(views[source_id], hit['bbox']) for hit in e['output']['candidates'])
        elif e['kind'] == 'review_result':
            reviews += e['answer']['verdict'] in ('reject','uncertain')
        elif e['kind'] == 'candidate' and e['target'] == 'final' and not e.get('origin'):
            draft = e['candidate']
            camera = views[draft['view_id']]
            parent = camera
            while parent.get('parent_id'):
                parent = views[parent['parent_id']]
            cameras = {i for i in delivered if i in views and views[i]['source'] == 'main'}
            if not reviews and len(cameras) < 2:
                continue
            current = [x for x in registry if x['view'] == parent['view_id'] and x['view'] in cameras]
            past = [x for x in registry if x['view'] != parent['view_id'] and x['view'] in cameras]
            unique = [x for x in past if all(overlap(Polygon(x['polygon']), Polygon(y['polygon'])) < .42 for y in current)]
            row.update(submitted=True, draft=native(camera,draft['bbox']), current=current, past=past,
                       extra_locations=len(unique), distinct_cameras=len(cameras), earlier_reviews=reviews)
            break
    return row


def acquire():
    design = dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  ids={g:digest(ab.read(COHORT[g]/'selection.json')) for g in GROUPS},
                  hypothesis='At the first native final proposal with an earlier camera or unresolved review, '
                             'do additional camera detections contain a correct destination or supply distinct '
                             'instances that can establish the order of a currently visible correct object? '
                             'An oracle proposal pool is a ceiling, not an agent result.')
    if (OUT/'design.json').exists() and ab.read(OUT/'design.json') != design:
        raise ValueError('Frozen ordinal feasibility probe changed')
    save_json(OUT/'design.json',design)
    for g in GROUPS:
        root, cohort = BASE/g, COHORT[g]
        for ds in ab.ABLATION_DATASETS:
            rows = []
            for ident in ab.read(cohort/'selection.json')['ids'][ds]:
                ep = ab.read(cohort/'inputs'/ds/(ident+'.json'))['episode']
                source = ab.accepted(ab.arm_directory(root, ORDER[1])/ds/ident)
                rows.append(public_pool(source,ep,ident))
            save_json(OUT/(g+'-'+ds+'.json'),rows)


def score():
    counts = {}
    for g in GROUPS:
        for ds in ab.ABLATION_DATASETS:
            rows = ab.read(OUT/(g+'-'+ds+'.json'))
            totals = Counter(n=len(rows))
            for r in rows:
                totals.update(ordinal=r['ordinal'], submitted=r['submitted'])
                if not r['submitted']:
                    continue
                truth = ab.read(COHORT[g]/'scoring'/ds/(r['id']+'.json'))['truth']
                def good(proposal):
                    if ds == 'AVDN':
                        return overlap(Polygon(proposal['square']), Polygon(truth)) > .4
                    return Polygon(proposal['polygon']).centroid.distance(Point(truth)) <= 30
                draft = good(r['draft'])
                current = any(map(good,r['current']))
                past = any(map(good,r['past']))
                totals.update(draft_pass=draft, current_contains_target=current, past_contains_target=past,
                              extra_only_contains_target=past and not current,
                              wrong_draft_with_recoverable_target=not draft and (current or past),
                              wrong_draft_and_extra_instances=not draft and (current or past) and r['extra_locations']>0,
                              multiple_cameras=r['distinct_cameras']>1)
            counts[g+'/'+ds] = totals
    save_json(OUT/'result.json',dict(groups=counts, metrics={
        'AVDN':'Native candidate enclosing-square IoU > 0.4',
        'SatNav':'Candidate center within 30 m; proposal diagnostic only, not actual stopping success'}))
    print(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['acquire','score'])
    args = parser.parse_args()
    if args.action == 'acquire':
        acquire()
    else:
        score()
