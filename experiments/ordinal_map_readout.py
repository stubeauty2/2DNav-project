"""Read registered instance IDs from the same map, with or without the actual route history."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import getpass
import hashlib
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from shapely.geometry import Polygon

import AVDN.navigation as llm
from experiments.keyframe_history import compact_transport
from experiments.ordinal_camera_coverage import DEST as SENSORS
from experiments.ordinal_history_probe import BASE, COHORT, GROUPS, ORDER, OUT, ab
from experiments.ordinal_route_probe import instances, observed_pose_ids
from navcore.geometry import normalized
from navcore.history_registration import read_vote
from navcore.history_route_map import envelope
from navcore.io import digest, save_json
from navcore.views import build_memory_view
from navcore.target_evidence import overlap


PREFLIGHT = OUT/'paired-map-readout'
ROOT = PREFLIGHT/'json-contract'
SYSTEM = ('Identify a counted destination from the actual observed overhead imagery and ordered dialogue. '
          'The two images show the same ground. The first is raw RGB and the second indexes observed '
          'object proposals. Check which objects belong in the counted row or sequence, the starting '
          'reference, direction and appearance. A detector may miss or duplicate instances. If the '
          'destination and its identity can be resolved, give its listed ID. Otherwise abstain. '
          'Return one JSON object with selected_id (a listed string or null) and reason (a short visual explanation).')


def prepare_item(g, row):
    ident = row['id']
    folder = ROOT/g/ident
    episode = ab.read(COHORT[g]/'inputs/AVDN'/(ident+'.json'))['episode']
    native = ab.accepted(ab.arm_directory(BASE/g,ORDER[1])/'AVDN'/ident)
    trace = ab.read(native/'trace.json')
    views = {v['view_id']:v for v in trace['views']}
    _, delivered = observed_pose_ids(trace,row,views)
    cameras = sorted((views[i] for i in delivered),key=lambda v:v['view_id'])
    initial = episode['agent_input']['initial_pose']
    overview = build_memory_view(cameras, [], folder, 'observed', query_heading=initial['heading_deg'])
    bank = ab.read(SENSORS/g/ident/'proposals.json')['version']['full']['bank']
    tracks = instances([*bank['current'],*bank['past']])
    for t in tracks:
        t['map_box'] = envelope(overview,t['shape'])
    tracks.sort(key=lambda t: (sum(t['map_box'][1::2]),sum(t['map_box'][::2])))
    with Image.open(overview['image_path']) as im:
        marked = im.convert('RGB')
    draw = ImageDraw.Draw(marked)
    font = ImageFont.truetype('arialbd.ttf',13)
    panel_rows, mapping, vectors = [], {}, []
    heading = episode['initialization'].get('direction')
    for index,t in enumerate(tracks,1):
        label = 'I'+str(index)
        box = t['map_box']
        x,y,r,b = [int(round(v*(marked.width-1)/1000)) for v in box]
        draw.rectangle((x,y,r,b),outline='#ffd45b',width=1)
        draw.text((x,max(0,y-15)),label,font=font,fill='white',stroke_width=1,stroke_fill='black')
        mapping[label] = t['source']
        panel_rows.append(dict(id=label,box=box))
        if heading is not None:
            yaw = math.radians(heading)
            xy = t['xy']-np.array(initial['xy_m'])
            vectors.append(dict(id=label,forward_m=round(float(xy @ [math.sin(yaw),math.cos(yaw)]),1),
                                right_m=round(float(xy @ [math.cos(yaw),-math.sin(yaw)]),1),
                                source_cameras=sorted(t['poses'])))
    path = folder/'indexed.png'
    marked.save(path)
    raw = dict(view_id='observed',image_path=overview['image_path'],image_size=list(marked.size),
               source='observed_map',parent_id=None,image_up_heading_deg=overview['image_up_heading_deg'])
    indexed = dict(raw,view_id='indexed',image_path=str(path),source='indexed_observed_map',parent_id='observed')
    public = episode['agent_input']
    context = dict(mode='decision',instruction_raw=public['instruction_raw'],turns=public['turns'],
                   final_description=episode['initialization']['final_target'],panels=panel_rows,
                   initial_heading_deg=initial['heading_deg'],map_up_heading_deg=overview['image_up_heading_deg'])
    seen, reviews = [], []
    path_poses = [dict(xy_m=initial['xy_m'],heading_deg=initial['heading_deg'],source='initial')]
    for e in trace['events']:
        if e['kind']=='model_response':
            for v in e['view_ids']:
                if e['status']=='ok' and v in delivered and v not in seen:
                    seen.append(v)
        elif e['kind']=='move':
            path_poses.append({k:e[k] for k in ('xy_m','heading_deg','source')})
        elif e['kind']=='review_result' and len(reviews) < row['earlier_reviews'] and e['answer']['verdict'] in ('reject','uncertain'):
            poly = Polygon(e['candidate']['polygon_xy_m'])
            linked = [k for k,item in mapping.items() if overlap(poly,Polygon(item['polygon']))>=.42]
            reviews.append(dict(overlapping_ids=linked,previous_observation=e['answer']['reason'][:440]))
        if e['kind']=='candidate' and e.get('target')=='final' and set(seen)==delivered and len(reviews)==row['earlier_reviews'] and (
                e['candidate']['view_id']==row['draft']['view'] and np.allclose(e['candidate']['polygon_xy_m'],row['draft']['polygon'])):
            break
    else:
        raise ValueError('Could not bind route history to the native proposal')
    route = dict(initial_xy_m=initial['xy_m'], estimated_initial_course_deg=heading,
                 launch_on_map=normalized(overview,[initial['xy_m']])[0],
                 executed_poses=path_poses,
                 observed_cameras=[dict(id=i,xy_m=np.mean(views[i]['world_corners_xy_m'],axis=0).round(2).tolist(),
                                      heading_deg=views[i]['image_up_heading_deg']) for i in seen],
                 object_coordinates_in_initial_course=vectors,earlier_reviews=reviews,
                 note='Forward and right are relative to the estimated launch course. Later speaker-relative '
                      'directions may have a different origin. Previous reviews are fallible observations.')
    save_json(folder/'input.json',dict(mapping=mapping,views=[raw,indexed],context=context,route=route))


def prepare():
    failed = [ab.read(p) for p in PREFLIGHT.glob('pilot*/*/*/*/000.json')]
    if failed and any(r['response']['status'] != 400 for r in failed):
        raise ValueError('The request-format repair requires zero successful responses in the prior revision')
    design = dict(code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),model=ab.MODEL,
                  sources=digest(ab.read(SENSORS/'design.json')),arms=['map','map_and_history'],
                  previous_format_errors=len(failed),
                  constraints='Use exactly the same native category proposal IDs, raw RGB, index overlay, '
                              'instruction and model call count. Only the second arm additionally sees '
                              'the real camera visits, estimated course coordinates and earlier objections. '
                              'Accept a listed native proposal or retain the original draft on abstention.',
                  gate='Require net gains over both the original draft and the geometry-free map control '
                       'before an end-to-end ordinal intervention. Test all eleven public eligible episodes '
                       'and report decision failures separately.')
    if (ROOT/'design.json').exists() and ab.read(ROOT/'design.json') != design:
        raise ValueError('Fixed map-reading protocol changed')
    save_json(ROOT/'design.json',design)
    for g in GROUPS:
        for row in ab.read(OUT/(g+'-AVDN.json')):
            if row['submitted']:
                prepare_item(g,row)


def query(folder, arm):
    data = ab.read(folder/'input.json')
    context = data['context']
    if arm=='map_and_history':
        context = dict(context,observed_route=data['route'])
    for attempt in range(4):
        folder_run = folder/arm/str(attempt)
        model = llm.Model(folder_run,ab.MODEL,os.environ['DASHSCOPE_API_KEY'],max_requests=1,
                          decision_prompt=SYSTEM,review_prompt=SYSTEM,decision_model=ab.MODEL,enable_thinking=False)
        model.transport = compact_transport(llm.call_model)
        record = model.request(context,data['views'])
        if record['status'] != 'ok':
            status = record.get('response',{}).get('status')
            if status is not None and status not in (429,500,502,503,504):
                raise RuntimeError(f'Non-retriable provider response {status}')
            continue
        vote = read_vote(record,context['panels'])
        save_json(folder/(arm+'.json'),dict(signature=record['signature'],model=record['model'],parsed=vote is not None,
                  choice=vote['selected_id'] if vote else None,attempt=attempt))
        return
    raise RuntimeError('No successful native response in '+str(folder))


def run():
    if not os.environ.get('DASHSCOPE_API_KEY'):
        os.environ['DASHSCOPE_API_KEY'] = getpass.getpass('Qwen credential: ')
    jobs = []
    for p in sorted(ROOT.glob('pilot*/*/input.json')):
        arms = ['map','map_and_history']
        if int(p.parent.name[-1],16)%2:
            arms.reverse()
        jobs.extend((p.parent,a) for a in arms if not (p.parent/(a+'.json')).exists())
    with ThreadPoolExecutor(max_workers=2) as pool:
        for task in [pool.submit(query,*j) for j in jobs]:
            task.result()


def score():
    counts = Counter()
    rows = []
    for g in GROUPS:
        for row in ab.read(OUT/(g+'-AVDN.json')):
            if not row['submitted']:
                continue
            ident = row['id']
            folder = ROOT/g/ident
            data = ab.read(folder/'input.json')
            truth = Polygon(ab.read(COHORT[g]/'scoring/AVDN'/(ident+'.json'))['truth'])
            values = {}
            for arm in ('draft','map','map_and_history'):
                item = row['draft']
                if arm != 'draft':
                    verdict = ab.read(folder/(arm+'.json'))
                    rec = ab.read(folder/arm/str(verdict['attempt'])/'000.json')
                    assert rec['model']==ab.MODEL and rec['response']['status']==200 and rec['signature']==verdict['signature']
                    vote = read_vote(rec,data['context']['panels'])
                    assert (vote is not None)==verdict['parsed']
                    assert (vote['selected_id'] if vote else None)==verdict['choice']
                    counts[arm+'_valid'] += verdict['parsed']
                    counts[arm+'_selected'] += verdict['choice'] is not None
                    item = data['mapping'].get(verdict['choice'],item)
                values[arm] = overlap(Polygon(item['square']),truth)>.4
            counts.update(values)
            rows.append(dict(id=ident,**values))
    save_json(ROOT/'result.json',dict(counts=counts,rows=rows,
              advance=counts['map_and_history']>max(counts['map'],counts['draft'])))
    print(counts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','score'])
    args=p.parse_args()
    {'prepare':prepare,'run':run,'score':score}[args.action]()
