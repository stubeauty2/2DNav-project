"""Test whether a stated group cardinality can be grounded from delivered AVDN observations."""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import math
from pathlib import Path
import re

import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union

from experiments import history_ablation as ab
from experiments.observed_motion_study import COHORTS,OUT
from navcore.geometry import box_points,normalized,project,square_bbox,world
from navcore.grounding import SAM3
from navcore.history_route_map import observed_box
from navcore.io import digest,save_json
from navcore.target_evidence import overlap


DEST=OUT/'collective-referents'
GROUPS=('pilot32','pilot64')
NUMBERS={'two':2,'three':3,'four':4,'five':5,'six':6,'both':2}
MEMBERS=re.compile(r'\b(two|three|four|five|six|both|[2-6])\s+'
                   r'(?:(?:[\w-]+)\s+){0,5}?(buildings|houses|hangars|boats|ships|cylinders|tanks)\b',re.I)


def collective(text):
    head=re.split(r'\b(?:located|situated|next to|between|beyond|behind|near|after|beside|past)\b',text,1,flags=re.I)[0]
    candidate=MEMBERS.search(head)
    if not candidate:
        return None
    prefix=head[:candidate.start()].strip().lower()
    if prefix not in ('','the','the last','the set of','a set of','a group of','the group of') and not (
            re.match(r'(?:the|a) (?:\w+ )?block of buildings\b',prefix) and 'which has' in prefix):
        return None
    n,category=candidate[1].lower(),candidate[2].lower()
    return (int(n) if n.isdigit() else NUMBERS[n],
            'boat' if category in ('boats','ships') else 'storage tank' if category in ('cylinders','tanks') else 'building')


def proposal(atoms,original,n,main):
    pool=sorted(atoms,key=lambda a:a['poly'].distance(original)/math.sqrt(a['poly'].area))[:12]
    ranked=[]
    for group in combinations(pool,n):
        shapes=[a['poly'] for a in group]
        if not any(overlap(original,p)>=.12 or original.covers(p.centroid) for p in shapes):
            continue
        size=math.sqrt(float(np.median([p.area for p in shapes])))
        if min(p.area for p in shapes)<.12*max(p.area for p in shapes):
            continue
        # Connect all proposed members through physically nearby buildings/objects.
        visited={0}
        while True:
            neighbors={j for i in visited for j,p in enumerate(shapes) if p.distance(shapes[i])<=1.5*size}
            if neighbors<=visited:
                break
            visited.update(neighbors)
        if len(visited)!=n:
            continue
        merged=unary_union(shapes)
        coords=np.vstack([normalized(main,list(p.exterior.coords)[:-1]) for p in shapes])
        bbox=[*coords.min(axis=0),*coords.max(axis=0)]
        if not observed_box(main,bbox):
            continue
        frame=Polygon(world(main,box_points(bbox)))
        compactness=merged.area/frame.area
        offset=original.centroid.distance(merged.centroid)/max(size,1e-6)
        value=(sum(a['confidence']+.15*(len(a['poses'])>1) for a in group)/n
               +.5*compactness-.25*offset)
        ranked.append((value,bbox,[a['sources'] for a in group]))
    if not ranked:
        return None
    best=max(ranked,key=lambda r:r[0])
    return dict(view=main['view_id'],bbox=best[1],member_sources=best[2])


def predict(g,ident,sensor):
    cohort=COHORTS[g]
    ep=ab.read(cohort/'inputs/AVDN'/(ident+'.json'))['episode']
    target=collective(ep['initialization']['final_target'])
    row=dict(id=ident,explicit_group=bool(target))
    if not target:
        return row
    root=ab.accepted(OUT/g/'witness_retrieval/AVDN'/ident)
    trace=ab.read(root/'trace.json')
    order=next(((i,e['candidate']) for i,e in enumerate(trace['events']) if e['kind']=='candidate'
                and e['target']=='final' and not e.get('origin')),None)
    if not order:
        return row
    i,draft=order
    views={v['view_id']:v for v in trace['views']}
    main=views[draft['view_id']]
    while main.get('parent_id'):
        main=views[main['parent_id']]
    if main['source']!='main':
        return row
    prefix=trace['events'][:i]
    delivered={v for e in prefix if e['kind']=='model_response' for v in e['view_ids']}
    if main['view_id'] not in delivered:
        return row
    current=Polygon(main['world_corners_xy_m'])
    history=[v for v in views.values() if v['view_id'] in delivered and v['source'] in ('main','zoom')
             and v['view_id']!=main['view_id']]
    history=[v for v in history if current.intersection(Polygon(v['world_corners_xy_m'])).area>=.15*current.area]
    used=[main,*history[-1:]]
    atoms=[]
    for view in used:
        cache=DEST/g/ident/(view['view_id']+'.json')
        sensed=sensor.candidates(view,target[1],cache)
        if sensed['status']!='ok':
            raise RuntimeError('Collective category sensor: '+sensed['status'])
        pose=tuple(round(v,3) for xy in view['world_corners_xy_m'] for v in xy)
        for item in sorted(sensed['candidates'],key=lambda c:c['score'] or 0.,reverse=True):
            score=float(item['score'] or 0.)
            if score<.25 or not observed_box(view,item['bbox']):
                continue
            poly=Polygon(world(view,box_points(item['bbox'])))
            if not current.covers(poly.centroid):
                continue
            match=next((p for p in atoms if overlap(p['poly'],poly)>=.42),None)
            source=dict(view_id=view['view_id'],bbox=item['bbox'])
            if match:
                match['poses'].add(pose)
                match['sources'].append(source)
            else:
                atoms.append(dict(poly=poly,confidence=score,poses={pose},sources=[source]))
    candidate=proposal(atoms,Polygon(draft['polygon_xy_m']),target[0],main)
    return dict(row,source=str(root),draft=dict(view=draft['view_id'],bbox=draft['bbox']),proposal=candidate,
                counts=dict(atoms=len(atoms),cardinality=target[0],source_views=len(used)))


def prepare():
    design=dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),datasets=['AVDN'],
                cohorts={g:digest(ab.read(COHORTS[g]/'selection.json')) for g in GROUPS},
                method='Use only explicit group-as-destination cardinality. Register generic category detections '
                       'from the original source camera and up to one previously delivered overlapping view. '
                       'Anchor a connected group on the actual unreviewed draft. Never include an ordinal singleton.',
                gate='At least four proposed groups and new correct proposals in both pilots, with positive net '
                     'IoU threshold crossings in aggregate. Conditional proposal accuracy is not navigation SR.')
    if (DEST/'design.json').exists() and ab.read(DEST/'design.json')!=design:
        raise ValueError('Collective diagnostic already registered')
    save_json(DEST/'design.json',design)
    sensor=SAM3('http://127.0.0.1:8765')
    if not sensor.available():
        raise RuntimeError('SAM3 unavailable')
    for g in GROUPS:
        cases=[predict(g,ident,sensor) for ident in ab.read(COHORTS[g]/'selection.json')['ids']['AVDN']]
        save_json(DEST/(g+'-proposals.json'),cases)


def score():
    assert ab.read(DEST/'design.json')['source']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    groups={}
    for g in GROUPS:
        totals=Counter()
        for row in ab.read(DEST/(g+'-proposals.json')):
            totals['all']+=1
            totals['explicit_group']+=row['explicit_group']
            if not row.get('proposal'):
                continue
            totals['group_proposed']+=1
            views={v['view_id']:v for v in ab.read(Path(row['source'])/'trace.json')['views']}
            gt=Polygon(ab.read(COHORTS[g]/'scoring/AVDN'/(row['id']+'.json'))['truth'])
            def correct(proposed):
                box=[v*767/1000 for v in proposed['bbox']]
                return overlap(gt,Polygon(project(views[proposed['view']]['pixel_to_world'],square_bbox(box))))>.4
            a,b=correct(row['draft']),correct(row['proposal'])
            totals.update(original=int(a),group=int(b),gained=int(b and not a),lost=int(a and not b))
        groups[g]=totals
    pooled=sum(groups.values(),Counter())
    passed=pooled['group_proposed']>=4 and all(x['gained'] for x in groups.values()) and pooled['gained']>pooled['lost']
    save_json(DEST/'score.json',dict(advance=passed,groups=groups))
    print('Group-extent opportunities',passed,groups,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','score'])
    (prepare if parser.parse_args().action=='prepare' else score)()
