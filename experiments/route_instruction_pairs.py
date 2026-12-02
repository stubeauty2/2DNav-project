"""Check a camera-sector turn constraint against independent numerical wordings of the same training routes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
import re
from statistics import median

import numpy as np

from experiments import history_ablation as ab
from experiments.history_cohort import raw_sat
from experiments.observed_motion_study import COHORTS, OUT, ROOT
from navcore.io import digest, save_json
from SatNav.sector_search import angle_likelihood


DEST = OUT/'sector-geometry'/'independent-instructions'
NUMBER = r'\b(\d+(?:\.\d+)?)\s*[- ]?\s*'
ANGLE = re.compile(NUMBER + r'(?:degrees?\b|°)', re.I)
LENGTH = re.compile(NUMBER + r'(?:metres?|meters?|m)\b', re.I)
TURN = re.compile(
    r'\b(?:(?:turn(?:s|ing)?|rotat(?:e|es|ing)|angle|(?:adjust(?:ing)?\s+(?:your\s+|its\s+)?heading))'
    r'\s+(?:(?:\d+(?:\.\d+)?\s*[- ]?\s*(?:degrees?|°)|to|the|slightly|sharply)\s+)*'
    r'(left|right)(?:ward)?\b|(left|right)(?:ward|[- ]hand)?\s+turn\b)', re.I)
SECTOR = re.compile(r'\b(upper|lower|top|bottom|middle)[\s-]+(left|right|center|centre|middle)\b',re.I)
TRAVEL = re.compile(r'\b(?:forward|advanc\w*|proceed\w*|cruis\w*|travers\w*|onward|next leg)\b',re.I)


def turns(text):
    return [(m, (m.group(1) or m.group(2)).lower()) for m in TURN.finditer(text)]


def sectors(text):
    aliases = {'top':'upper','bottom':'lower','centre':'center','middle':'center'}
    return [(m.start(), m.end(), ('middle' if m[1].lower()=='middle' else aliases.get(m[1].lower(),m[1].lower()))
             +'_'+aliases.get(m[2].lower(),m[2].lower())) for m in SECTOR.finditer(text)]


def camera_pairs(text):
    found = turns(text)
    result = []
    for j,(turn,direction) in enumerate(found):
        prior = text[found[j-1][0].end() if j else 0:turn.start()]
        part = text[turn.end():found[j+1][0].start() if j+1<len(found) else len(text)]
        before = sectors(prior)
        part = TRAVEL.split(part, maxsplit=1)[0]
        after = sectors(part)
        if len(after)>=2 and re.search(r'\bfrom\b',part[:after[0][0]],re.I) and re.search(
                r'\bto\b',part[after[0][1]:after[1][0]],re.I):
            a,b = after[0][2],after[1][2]
        elif before and after and (not j or TRAVEL.search(prior[:before[-1][0]])):
            a,b = before[-1][2],after[0][2]
        else:
            a,b = None,None
        result.append((direction,a,b))
    return result


def canonical(direction, before, after):
    if direction=='left':
        def reflect(name):
            row,col=name.split('_')
            return row+'_'+{'right':'left','left':'right','center':'center'}[col]
        before,after=reflect(before),reflect(after)
    return before+'>'+after


def held_scene(scene):
    return int(digest(['sector-independent-scenes-v1',scene])[:8],16)%4==0


def paired_records():
    excluded = {(r['scene_id'],str(r['trajectory_id'])) for split in ('val_seen','val_unseen') for r in raw_sat(split)}
    for root in [*COHORTS.values(), ROOT/'landmark_progress/fresh-validation', ROOT/'disjoint_routes']:
        excluded.update(tuple(k) for k in ab.read(root/'selection.json')['satnav_tracks'].values())
    instructions=defaultdict(list)
    for r in raw_sat('train'):
        key = r['scene_id'],str(r['trajectory_id'])
        if r['trajectory_type']=='LandmarkSet' and key not in excluded:
            instructions[key].append(r['instruction']['instruction_text'])
    records=[]
    for (scene,track), descriptions in sorted(instructions.items()):
        numeric=set()
        for text in descriptions:
            angles=tuple(map(float,ANGLE.findall(text)))
            distances=tuple(map(float,LENGTH.findall(text)))
            signs=tuple(s for _,s in turns(text))
            if (len(angles) in (1,2) and len(signs)==len(angles) and len(distances)==len(angles)+1 and
                    all(0<a<=180 for a in angles) and all(d>0 for d in distances)):
                numeric.add((signs,angles,distances))
        if len(numeric)!=1:
            continue
        signs,angles,distances=numeric.pop()
        observations=defaultdict(set)
        for text in descriptions:
            # Keep the numerical answer out of the observation text.
            if ANGLE.search(text):
                continue
            pairs=camera_pairs(text)
            if tuple(p[0] for p in pairs)!=signs:
                continue
            for i,(s,a,b) in enumerate(pairs):
                if a and b and a!='middle_center' and b!='middle_center' and a!=b:
                    observations[i].add(canonical(s,a,b))
        conditions=[next(iter(observations[i])) if len(observations[i])==1 else None for i in range(len(signs))]
        if any(conditions):
            records.append(dict(scene=scene,track=track,signs=signs,angles=angles,distances=distances,
                                conditions=conditions))
    return records


def endpoint(distances, angles, signs):
    x=y=yaw=0.
    for i,d in enumerate(distances):
        x+=d*math.sin(yaw)
        y+=d*math.cos(yaw)
        if i<len(signs):
            yaw+=math.radians(angles[i])*(1 if signs[i]=='right' else -1)
    return x,y


def prepare():
    source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    design=dict(source=source, materials='Instruction texts only. One observation text contains sectors and no '
                'numerical angle. A different wording of the same track supplies explicit numerical route lengths '
                'and turn magnitudes. Validation splits and all named development/validation tracks are excluded.',
                split='Entire training scenes assigned by SHA-256(seed, scene) modulo four; bucket zero held aside.',
                endpoint='Held-scene angle absolute error and fraction within 15 degrees, then endpoint displacement '
                'from the numerical text using identical explicit distances. Every constrained track has one vote.',
                gate='At least 100 unseen tracks across at least 3 scenes, smaller mean angle and endpoint error '
                'than the positional median. A training-text conditional table must also beat analytic sector '
                'geometry on both errors before considering a separate calibrated variant.')
    if (DEST/'design.json').exists() and ab.read(DEST/'design.json')!=design:
        raise ValueError('Independent text design differs')
    save_json(DEST/'design.json',design)
    data=paired_records()
    train=[r for r in data if not held_scene(r['scene'])]
    held=[r for r in data if held_scene(r['scene'])]
    if {r['scene'] for r in train} & {r['scene'] for r in held}:
        raise ValueError('Scene leakage')
    base,templates=defaultdict(list),defaultdict(list)
    for r in train:
        k=len(r['angles'])
        for i,(angle,condition) in enumerate(zip(r['angles'],r['conditions'])):
            base[k,i].append(angle)
            if condition:
                templates[condition].append(angle)
    calibrated={c:dict(n=len(vals),angle=median(vals)) for c,vals in templates.items() if len(vals)>=25}
    predictions=[]; numeric=[]
    for r in held:
        k=len(r['angles'])
        methods={x:[] for x in ('native','analytic','paired_text')}
        for i,c in enumerate(r['conditions']):
            nominal=median(base[k,i])
            analytic=nominal
            if c:
                a,b=c.split('>')
                angles,likelihood=angle_likelihood(a,b,1,100.,100.)
                if likelihood.max()>.05 and np.ptp(likelihood)>.1:
                    mass=likelihood*np.exp(-.5*((angles-nominal)/60.)**2)
                    analytic=float(angles[np.searchsorted(np.cumsum(mass),mass.sum()/2)])
            methods['native'].append(nominal)
            methods['analytic'].append(analytic)
            methods['paired_text'].append(calibrated.get(c,{}).get('angle',analytic))
        ident=digest([r['scene'],r['track']])
        predictions.append(dict(id=ident,scene=r['scene'],conditions=r['conditions'],angles=methods))
        numeric.append(dict(id=ident,distances=r['distances'],signs=r['signs'],angles=r['angles']))
    save_json(DEST/'predictions.json',predictions)
    save_json(DEST/'numerical-wordings.json',numeric)
    save_json(DEST/'training-summary.json',dict(training_tracks=len(train),training_scenes=len({r['scene'] for r in train}),
              held_tracks=len(held),held_scenes=len({r['scene'] for r in held}),templates=calibrated,
              held_predictions_sha256=digest(predictions),numerical_sha256=digest(numeric)))
    print('Text predictions frozen',len(train),len(held),len(calibrated),flush=True)


def score():
    design,meta=ab.read(DEST/'design.json'),ab.read(DEST/'training-summary.json')
    if design['source']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('Frozen implementation changed')
    predicted,numeric=ab.read(DEST/'predictions.json'),ab.read(DEST/'numerical-wordings.json')
    if digest(predicted)!=meta['held_predictions_sha256'] or digest(numeric)!=meta['numerical_sha256']:
        raise ValueError('Frozen text records differ')
    sums=defaultdict(Counter)
    for r,truth in zip(predicted,numeric):
        assert r['id']==truth['id']
        selected=np.array([bool(c) for c in r['conditions']])
        target=endpoint(truth['distances'],truth['angles'],truth['signs'])
        for alg,angles in r['angles'].items():
            err=np.abs(np.subtract(angles,truth['angles']))[selected]
            pos=endpoint(truth['distances'],angles,truth['signs'])
            sums[alg].update(angle_mae_deg=float(np.mean(err)),within_15=float(np.mean(err<=15)),
                             route_endpoint_error_m=math.dist(target,pos))
    avg={k:{m:v/len(predicted) for m,v in vals.items()} for k,vals in sums.items()}
    reliable=len(predicted)>=100 and meta['held_scenes']>=3
    def better(a,b):
        return all(avg[b][m]<avg[a][m] for m in ('angle_mae_deg','route_endpoint_error_m'))
    save_json(DEST/'score.json',dict(train_tracks=meta['training_tracks'],held_tracks=len(predicted),
              held_scenes=meta['held_scenes'],methods=avg,advance_analytic=reliable and better('native','analytic'),
              advance_paired_text=reliable and better('native','paired_text') and better('analytic','paired_text')))
    print('Independent numerical instructions',meta['held_scenes'],len(predicted),avg,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['prepare','score'])
    (prepare if parser.parse_args().operation=='prepare' else score)()
