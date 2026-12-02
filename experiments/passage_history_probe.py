"""Check whether observed transverse road masks can resolve a stated crossing before a final proposal."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from experiments import route_phase_study as study
from experiments.history_scale_probe import target_category
from experiments.ordinal_history_probe import native
from navcore.geometry import project
from navcore.grounding import SAM3
from navcore.io import digest, save_json
from navcore.target_evidence import overlap


ROOT = study.ab.REPO / 'out/passage_probe'
PASSAGE = re.compile(r'\b(?:cross(?:ed|ing)?|pass(?:ed|ing)?(?: over)?|(?:go|fly) (?:over|past)|'
                     r'past|beyond|other side of)\s+(?:(?:a|an|the|this|that|small|wide|narrow|main|'
                     r'stone|large|first|paved)\s+){0,4}(road|street|highway|river|canal|railway)\b',re.I)
FAMILIES = dict(street='road',highway='road',canal='river')


def stated_passage(episode):
    operator = [t['text'] for t in episode['agent_input']['turns'] if t['role']=='INS']
    clauses = [c for text in [*operator,episode['initialization']['final_target']] for c in re.split(r'[.!?;]',text)]
    words = {m.group(1).lower() for c in clauses if not re.search(r"\b(?:not|never|don't)\b",c,re.I)
             for m in PASSAGE.finditer(c)}
    categories = {FAMILIES.get(w,w) for w in words}
    return categories.pop() if len(categories)==1 else None


def native_candidates(sensor, view, category, dest):
    source=dict(view,image_path=view.get('unmarked_image_path',view['image_path']))
    resp=sensor.candidates(source,category,dest)
    if resp['status']!='ok':
        raise RuntimeError(f'Category sensor failed at {dest}')
    return resp['candidates']


def passage_votes(view, proposals, cross_section):
    with Image.open(view['valid_mask_path']) as image:
        valid = np.asarray(image.convert('L')) > 127
    mask = np.zeros_like(valid)
    for p in proposals:
        if not p.get('mask_path') or (p.get('score') or 0) < .35:
            continue
        with Image.open(p['mask_path']) as image:
            segment = np.asarray(image.convert('L')) > 127
        if segment.shape != valid.shape:
            raise ValueError('Sensor mask dimensions differ from native RGB')
        if .001 <= segment.mean() <= .35:
            mask |= segment
    coords = np.rint(project(np.linalg.inv(view['pixel_to_world']),cross_section.reshape(-1,2))).astype(int)
    h,w = mask.shape
    x,y = coords.T
    inside = (x>=0)&(x<w)&(y>=0)&(y<h)
    x,y = x.clip(0,w-1),y.clip(0,h-1)
    seen = inside & valid[y,x]
    return seen.reshape(cross_section.shape[:2]), (seen & mask[y,x]).reshape(cross_section.shape[:2])


def transverse_band(visible, occupied, distances):
    """Require a fully observed approach and a transverse mask on three parallel ground transects."""
    known = visible.all(axis=0)
    end = next((i for i,x in enumerate(known) if not x),len(known))
    def runs(row):
        starts=np.flatnonzero(np.diff(np.r_[False,row[:end],False].astype(int))==1)
        ends=np.flatnonzero(np.diff(np.r_[False,row[:end],False].astype(int))==-1)
        return [(distances[a],distances[b-1]) for a,b in zip(starts,ends) if 0<a<b<end
                and distances[a]>=.04 and .01<=distances[b-1]-distances[a]<=.22]
    left,center,right = (runs(row) for row in occupied)
    for lo,hi in center:
        mid=(lo+hi)/2
        sides=[min(r,key=lambda v:abs(sum(v)/2-mid),default=None) for r in (left,right)]
        if all(v and abs(sum(v)/2-mid)<=.06 for v in sides):
            return float(min(lo,*(v[0] for v in sides))),float(max(hi,*(v[1] for v in sides)))
    return None


def first_proposal(trace):
    views={v['view_id']:v for v in trace['views']}
    seen, trajectory=[],[]
    for e in trace['events']:
        if e['kind']=='move':
            trajectory.append(e['xy_m'])
        if e['kind']=='model_response' and e['status']=='ok':
            for ident in e['view_ids']:
                view=views.get(ident)
                if view and view['source']=='main' and all(
                        view['world_corners_xy_m']!=v['world_corners_xy_m'] for v in seen):
                    seen.append(view)
        if e['kind']=='candidate' and e['target']=='final':
            c=e['candidate']
            return native(views[c['view_id']],c['bbox']), seen, trajectory
    return None, [], []


def observe(episode, trace, feature, dest, sensor):
    candidate, cameras, flown=first_proposal(trace)
    heading=episode['initialization']['direction']
    target=target_category(episode['initialization']['final_target'])
    row=dict(feature=feature,submitted=bool(candidate),original=candidate,band=None,contradiction=False,choices=[])
    if candidate is None or not cameras or heading is None or not target:
        return row
    scale=cameras[0]['height_m']
    origin=np.asarray(episode['agent_input']['initial_pose']['xy_m'])
    heading=math.radians(heading)
    axis=np.array([math.sin(heading),math.cos(heading)])
    lateral=np.array([axis[1],-axis[0]])
    stations=np.linspace(0,1.25,251)
    rays=origin+scale*(stations[None,:,None]*axis+np.array([-.035,0,.035])[:,None,None]*lateral)
    visible=np.zeros(rays.shape[:2],int)
    votes=np.zeros_like(visible)
    # Include each real camera at most once. Retain launch and the last two delivered poses.
    cameras=cameras[:1]+cameras[max(1,len(cameras)-2):]
    row['observed']=[v['view_id'] for v in cameras]
    for j,view in enumerate(cameras):
        seen,occupied=passage_votes(view,native_candidates(sensor,view,feature,dest/f'passage-{j}.json'),rays)
        visible+=seen
        votes+=occupied
    band=transverse_band(visible>0,2*votes>visible,stations)
    if not band:
        return row
    row['band']=band
    shape=np.asarray(candidate['polygon'])-origin
    row['contradiction']=bool((shape@axis).max()/scale < band[0]-.015 and
                              abs(shape.mean(axis=0)@lateral)/scale<=.2 and
                              all((np.asarray(p)-origin)@axis/scale < band[1] for p in flown))
    if not row['contradiction']:
        return row
    for j,view in enumerate(cameras):
        for p in native_candidates(sensor,view,target,dest/f'target-{j}.json'):
            obj=native(view,p['bbox'])
            vertices=np.asarray(obj['polygon'])-origin
            off_axis=abs(vertices.mean(axis=0)@lateral)/scale
            if (vertices@axis).min()/scale > band[1]+.015 and off_axis<=.22:
                row['choices'].append(dict(**obj, score=float(p.get('score') or 0)/(1+off_axis)))
    row['choices'].sort(key=lambda o:-o['score'])
    return row


def acquire():
    design=dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), arm=study.OLD[2],
                development={g:digest(study.ab.read(study.DEVELOPMENT[g]/'selection.json')) for g in study.GROUPS},
                gate='At the first native final proposal, use only delivered raw RGB and public crossing '
                     'language. A high-confidence feature must cross three observed parallel transects. '
                     'If the complete candidate is before the band and the executed route never passed it, '
                     'seek an observed same-category candidate wholly beyond the band. For an online '
                     'trial require at least two flagged proposals and a positive net strict AVDN IoU '
                     'crossing with no lost previously correct proposal. A development diagnostic only.')
    study.previous.immutable(ROOT/'design.json',design)
    sensor=SAM3('http://127.0.0.1:8765')
    if not sensor.available():
        raise RuntimeError('SAM3 is unavailable')
    for g in study.GROUPS:
        cohort=study.DEVELOPMENT[g]
        for ds,ids in study.ab.read(cohort/'selection.json')['ids'].items():
            for ident in ids:
                dest=ROOT/g/ds/ident
                if (dest/'observation.json').is_file():
                    continue
                ep=study.ab.read(cohort/'inputs'/ds/(ident+'.json'))['episode']
                feature=stated_passage(ep)
                row=dict(feature=None)
                if feature:
                    case=study.ab.accepted(study.ab.arm_directory(study.previous.ROOT/g,study.OLD[2])/ds/ident)
                    row=observe(ep,study.ab.read(case/'trace.json'),feature,dest,sensor)
                    row['source']=str(case)
                save_json(dest/'observation.json',row)


def score():
    groups={}
    for ds in study.ab.ABLATION_DATASETS:
        count=Counter()
        for g in study.GROUPS:
            cohort=study.DEVELOPMENT[g]
            for i in study.ab.read(cohort/'selection.json')['ids'][ds]:
                r=study.ab.read(ROOT/g/ds/i/'observation.json')
                count.update(samples=1,stated=bool(r['feature']),submitted=bool(r.get('submitted')),
                             supported_band=bool(r.get('band')),flagged=bool(r.get('contradiction')),
                             alternative=bool(r.get('choices')))
                if ds!='AVDN' or not r.get('contradiction'):
                    continue
                truth=Polygon(study.ab.read(cohort/'scoring'/ds/(i+'.json'))['truth'])
                correct=lambda v: overlap(Polygon(v['square']),truth)>.4
                old=correct(r['original'])
                new=correct(r['choices'][0]) if r['choices'] else old
                count.update(original_correct_flagged=old,any_correct_beyond=any(map(correct,r['choices'])),
                             gained=new and not old,lost=old and not new)
        groups[ds]=count
    a=groups['AVDN']
    save_json(ROOT/'result.json',dict(groups=groups,advance=a['flagged']>=2 and a['gained']>0 and not a['lost']))
    print(groups)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('acquire','score'))
    (acquire if parser.parse_args().action=='acquire' else score)()
