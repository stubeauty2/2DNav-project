"""Check whether a destination's ordinal rank is geometrically identifiable on registered observations."""
import argparse
from collections import Counter
from itertools import combinations
import hashlib
import math
from pathlib import Path
import re

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from experiments.ordinal_history_probe import BASE, COHORT, GROUPS, ORDER, OUT, ab
from navcore.geometry import project, box_points
from navcore.io import digest, save_json
from navcore.target_evidence import overlap


DEST = OUT/'rank-test'
NUMBER = {'first':1,'second':2,'third':3,'fourth':4,'fifth':5}


def instances(proposals):
    """A ground object can contribute at most one vote to an ordinal rank."""
    tracks = []
    for item in proposals:
        shape = Polygon(item['polygon'])
        if shape.area <= 0:
            continue
        for track in tracks:
            old = track['shape']
            if (overlap(shape,old) >= .42 or max(shape.area,old.area) < 3*min(shape.area,old.area) and
                    shape.centroid.distance(old.centroid) < .25*math.sqrt(min(shape.area,old.area))):
                track['poses'].add(item['view'])
                break
        else:
            tracks.append(dict(source=item, shape=shape, xy=np.array(shape.centroid.coords[0]), poses={item['view']}))
    return tracks


def between(tracks):
    ranked = []
    for i, track in enumerate(tracks):
        scores = []
        for left,right in combinations([t for j,t in enumerate(tracks) if j != i],2):
            a,b = left['xy'] - track['xy'], right['xy'] - track['xy']
            d,e = np.linalg.norm(a),np.linalg.norm(b)
            if min(d,e) == 0 or min(d,e) < .5*max(d,e):
                continue
            cosine = -float(a @ b)/(d*e)
            diameters = sum(math.sqrt(t['shape'].area) for t in (track,left,right))
            if cosine >= .8 and max(d,e) <= 1.5*diameters:
                scores.append(cosine*2*min(d,e)/(d+e)/(1+(d+e)/diameters))
        if scores:
            ranked.append((max(scores),i))
    ranked.sort(reverse=True)
    if not ranked or len(ranked)>1 and ranked[0][0] < 1.2*ranked[1][0]:
        return None
    return tracks[ranked[0][1]]['source']


def along_course(tracks, rank, origin, heading, visible, scale):
    if len(tracks) < rank:
        return None
    size = np.median([math.sqrt(t['shape'].area) for t in tracks])
    width = max(1.2*size,.12*scale)
    answers = set()
    for angle in (heading-10, heading, heading+10):
        yaw = math.radians(angle)
        direction = np.array([math.sin(yaw), math.cos(yaw)])
        right = np.array([direction[1],-direction[0]])
        for corridor in (width, 1.5*width):
            ordered = sorted((float((t['xy']-origin) @ direction),i) for i,t in enumerate(tracks)
                             if (t['xy']-origin) @ direction > 0 and abs((t['xy']-origin) @ right) <= corridor)
            if len(ordered) < rank:
                return None
            answers.add(ordered[rank-1][1])
    if len(answers) != 1:
        return None
    track = tracks[answers.pop()]
    prefix = LineString([origin,track['xy']]).buffer(.25*size)
    if visible.intersection(prefix).area < .9*prefix.area:
        return None
    return track['source']


def observed_pose_ids(trace, row, views):
    delivered = set()
    reviews = 0
    for event in trace['events']:
        if event['kind'] == 'model_response' and event['status'] == 'ok':
            delivered.update(event['view_ids'])
        elif event['kind'] == 'review_result':
            reviews += event['answer']['verdict'] in ('reject','uncertain')
        elif event['kind'] == 'candidate' and event['target'] == 'final' and not event.get('origin'):
            candidate = event['candidate']
            mains = {v for v in delivered if v in views and views[v]['source'] == 'main'}
            if (candidate['view_id'] == row['draft']['view'] and len(mains) == row['distinct_cameras']
                    and reviews == row['earlier_reviews']
                    and np.allclose(candidate['polygon_xy_m'],row['draft']['polygon'])):
                source = views[candidate['view_id']]
                while source.get('parent_id'):
                    source = views[source['parent_id']]
                return source['view_id'], mains
    raise ValueError('Could not reconstruct the measured decision prefix')


def identify(row, episode, trace):
    target = episode['initialization']['final_target'].lower()
    first = episode['agent_input']['turns'][0]['text'].lower()
    middle = (re.search(r'middle of (?:the )?(?:two|2) other|between (?:two|2) buildings', target)
              or re.search(r'middle .{0,28}row of three',target))
    rank = re.match(r'^(?:the )?(first|second|third|fourth|fifth)\b',target)
    # These instructions count from an intermediate anchor, along an image row/column,
    # or refer to blocks of objects. A launch-relative ordinal has a different meaning.
    ambiguous = re.search(r'\b(?:beyond|after the|after passing the|column|block|lot|from the bottom|from the top)\b',
                          target) or re.search(r'second[- ]to[- ]last|at the intersection',first)
    heading = episode['initialization'].get('direction')
    if not middle and (not rank or ambiguous or heading is None):
        return dict(reason='no grounded counting origin or one-dimensional object rank')
    views = {v['view_id']:v for v in trace['views']}
    camera, delivered = observed_pose_ids(trace,row,views)
    spec = episode['environment']
    bounds = Polygon(project(np.linalg.inv(spec['world_to_raster']),box_points([0,0,*spec['image_size']])))
    result = {}
    for name,bank in [('current',row['current']), ('history',[*row['current'],*row['past']])]:
        tracks = instances(bank)
        available = {camera} if name == 'current' else delivered
        visible = unary_union([Polygon(views[v]['world_corners_xy_m']) for v in available]).intersection(bounds)
        prediction = (between(tracks) if middle else along_course(tracks,NUMBER[rank[1]],
                      np.array(episode['agent_input']['initial_pose']['xy_m']),heading,visible,spec['main_height_m']))
        result[name] = prediction
    return result


def predict():
    design = dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), source=digest(ab.read(OUT/'design.json')),
                  approach='Deduplicate overlapping ground detections. Certify a forward rank across three '
                           'headings and two corridor widths only if its observed route prefix is covered. '
                           'For a middle object require a uniquely supported collinear triplet. Abstain on '
                           'unlocalized counting origins. Compare current-only detections with all history.',
                  admission='A historical retrieval must rescue a previously incorrect draft and add a success '
                            'over the same current-only matching rule before any live integration.')
    if (DEST/'design.json').exists() and design != ab.read(DEST/'design.json'):
        raise ValueError('Ordinal geometry study changed')
    save_json(DEST/'design.json',design)
    for g in GROUPS:
        proposals = []
        for row in ab.read(OUT/(g+'-AVDN.json')):
            answer = dict(id=row['id'],submitted=row['submitted'])
            if row['submitted']:
                ident = row['id']
                episode = ab.read(COHORT[g]/'inputs/AVDN'/(ident+'.json'))['episode']
                source = ab.accepted(ab.arm_directory(BASE/g,ORDER[1])/'AVDN'/ident)
                answer.update(draft=row['draft'], **identify(row,episode,ab.read(source/'trace.json')))
            proposals.append(answer)
        save_json(DEST/(g+'.json'),proposals)


def score():
    counts = Counter()
    for g in GROUPS:
        for row in ab.read(DEST/(g+'.json')):
            if not row['submitted']:
                continue
            truth = Polygon(ab.read(COHORT[g]/'scoring/AVDN'/(row['id']+'.json'))['truth'])
            def good(item):
                return overlap(Polygon(item['square']),truth) > .4
            values = {p:good(row.get(p) or row['draft']) for p in ('draft','current','history')}
            counts.update(submitted=1, current_reads=bool(row.get('current')),history_reads=bool(row.get('history')),
                          gained_over_draft=values['history'] and not values['draft'],
                          lost_from_draft=values['draft'] and not values['history'],
                          gained_over_current=values['history'] and not values['current'],
                          lost_from_current=values['current'] and not values['history'], **values)
    save_json(DEST/'result.json',dict(counts=counts,advance=counts['history']>max(counts['draft'],counts['current'])))
    print(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['predict','score'])
    args = parser.parse_args()
    (predict if args.action == 'predict' else score)()
