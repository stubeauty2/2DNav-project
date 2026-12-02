"""Measure initial-camera evidence and a terminal-sector constraint on the original training routes."""
import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import median

import numpy as np
from shapely.geometry import Point, Polygon

import AVDN.adapter as avdn
from AVDN.initialization import model_messages
from AVDN.adapter import latlon_to_xy
from navcore.views import homography
from experiments import history_ablation as ab
from experiments.history_cohort import initialized
from navcore.geometry import bearing
from navcore.io import digest, save_json
from SatNav.semantic_plan import SYSTEM, parse_plan


def initial_view(cohort, ident, public, corners):
    """Recreate only the recorded public initializer metadata and authenticate the supplied RGB."""
    from PIL import Image
    image = cohort/'initialization/images'/(ident+'.png')
    mask = image.with_name(image.stem+'.valid.png')
    with Image.open(image) as rgb, Image.open(mask) as valid:
        w,h=rgb.size
        fraction=float(np.mean(np.asarray(valid)>0))
    uv=[[0,0],[w-1,0],[w-1,h-1],[0,h-1]]
    view=dict(view_id='initial', image_path=str(image),valid_mask_path=str(mask),valid_fraction=fraction,
              image_size=[w,h],world_corners_xy_m=corners,pixel_to_world=homography(uv,corners).tolist(),
              valid_mask_scope='raster bounds only; point-cloud holes and occlusion are not measured',
              source='initial_observation',outside_map_pixels='black, invalid')
    messages,_=model_messages(dict(public,views=[view]))
    expected=ab.read(cohort/'initialization'/ident/'stages-0.json')['signature']
    assert digest(dict(messages=messages,model=ab.MODEL,json_output=False))==expected
    return view


def sector_pose(trace, prior, sector, width, height):
    """Project an observed camera center onto the set of poses that satisfy the requested image sector."""
    obj=np.asarray(trace['final']['center_xy_m'])
    angle=math.radians(prior['estimated_final_heading_deg'])
    right=np.array([math.cos(angle),-math.sin(angle)])
    forward=np.array([math.sin(angle),math.cos(angle)])
    row,col=sector.split('_')
    index=np.array([('left','center','right').index(col),('upper','middle','lower').index(row)])
    low,high=index/3+.04,(index+1)/3-.04
    candidates=[]
    for visit in trace['memory']['visits']:
        if not Polygon(visit['world_corners_xy_m']).covers(Point(obj)):
            continue
        pose=np.asarray(visit['xy_m'])
        u,v=.5+(obj-pose)@right/width,.5-(obj-pose)@forward/height
        projected=np.clip([u,v],low,high)
        xy=obj-(projected[0]-.5)*width*right+(projected[1]-.5)*height*forward
        cost=math.dist(pose,xy)+.5*math.dist(xy,prior['search_center_xy_m'])
        candidates.append((cost,visit['view_id'],xy.tolist()))
    if not candidates:
        return None
    _,view,xy=min(candidates,key=lambda item:item[0])
    return dict(view=view,xy=xy)


def gather(cohort, root):
    manifest=ab.read(cohort/'selection.json')
    if manifest.get('partition')!='training-development' or len(manifest['ids']['SatNav'])!=32:
        raise ValueError('Use the original 32-route training cohort')
    out=root/'pose_diagnostic'
    basis=root/'native_reference_diagnostic'
    plan=ab.read(basis/'protocol.json')
    assert Path(plan['cohort'])==cohort
    design=dict(cohort=digest(manifest),policy='off',source='native_reference_diagnostic',
                avdn='Compare authenticated initializer camera with the first delivered navigation camera. '
                     'In the scoring phase compare their footprints with the final reference and annotated object.',
                satnav='For independently confirmed uncertain-prior routes with an explicit final region, '
                       'project observed cameras that covered the object onto the stated 3x3 sector using the '
                       'terminal heading. Choose minimal movement plus half the distance to the statistical '
                       'search center. All unconfirmed and ineligible routes retain their native outcome.',
                gate='Consider an online SatNav intervention only for at least five supported routes and '
                     'positive net threshold crossings with reduced median error among supported routes.')
    if (out/'design.json').exists() and ab.read(out/'design.json')!=design:
        raise ValueError('Diagnostic changed')
    save_json(out/'design.json',design)
    a_ids=set(manifest['ids']['AVDN'])
    # Only the public first observation is used during prediction.
    starts={i:[latlon_to_xy(p,c['start']) for p in c['row']['gt_path_corners'][0]]
            for i,_,_,c in avdn.load_episodes(ab.REPO/'datasets/FULL/train_full_data.json') if i in a_ids}
    estimates=[]
    for ds,ids in manifest['ids'].items():
        for ident in ids:
            public=ab.read(cohort/'inputs'/ds/(ident+'.json'))
            e,sat=public['episode'],public['sat']
            folder=ab.accepted(basis/'off'/ds/ident)
            if not folder:
                raise ValueError('Native baseline is incomplete for '+ident)
            trace=ab.read(folder/'trace.json')
            row=dict(ds=ds,id=ident,confirmed=trace['termination']=='confirmed_final')
            if ds=='AVDN':
                first=initial_view(cohort,ident,e['agent_input'],starts[ident])
                original=np.asarray(first['world_corners_xy_m'])
                true_up=bearing((original[2]+original[3])/2,(original[0]+original[1])/2)
                native=next(v for v in trace['views'] if v['source']=='main')
                a,b=Polygon(original),Polygon(native['world_corners_xy_m'])
                row.update(start=original.tolist(),main=native['world_corners_xy_m'],area_ratio=a.area/b.area,
                           added_visible_fraction=a.difference(b).area/a.area,
                           heading_error=abs((true_up-e['agent_input']['initial_pose']['heading_deg']+180)%360-180),
                           final=trace['final'])
            else:
                row['before']=trace['trajectory'][-1]['xy_m']
                if row['confirmed'] and sat.get('prior') and not sat.get('ray') and not sat.get('route'):
                    msgs=[dict(role='system',content=SYSTEM),dict(role='user',content=e['agent_input']['instruction_raw'])]
                    plan=initialized(cohort/'initialization'/ident/'plan',msgs,
                                     lambda t:parse_plan(t,allow_qualitative=True),None,True,cached_only=True)
                    sector=plan['legs'][-1]['arrival_region']
                    if sector:
                        spec=e['environment']
                        row['candidate']=sector_pose(trace,sat['prior'],sector,spec['main_width_m'],spec['main_height_m'])
            estimates.append(row)
    save_json(out/'observations.json',estimates)


def score(cohort,root):
    out=root/'pose_diagnostic'
    observations=ab.read(out/'observations.json')
    ids=ab.read(cohort/'selection.json')['ids']
    if {(r['ds'],r['id']) for r in observations}!={(ds,i) for ds,group in ids.items() for i in group}:
        raise ValueError('Incomplete prediction set')
    rows=[r for r in observations if r['ds']=='AVDN']
    counts=Counter()
    ratios=[]
    destination={i:Polygon([latlon_to_xy(p,c['start']) for p in c['row']['destination']])
                 for i,_,_,c in avdn.load_episodes(ab.REPO/'datasets/FULL/train_full_data.json') if i in set(ids['AVDN'])}
    for row in rows:
        truth=Polygon(ab.read(cohort/'scoring/AVDN'/(row['id']+'.json'))['truth'])
        obj=destination[row['id']]
        src=Polygon(row['start'])
        main=Polygon(row['main'])
        ratios.append(math.sqrt(truth.area/obj.area))
        counts['initial_covers_reference_center']+=src.covers(truth.centroid)
        counts['navigation_covers_reference_center']+=main.covers(truth.centroid)
        counts['exclusive_to_initializer']+=src.covers(truth.centroid) and not main.covers(truth.centroid)
        if row['final']:
            pred=Polygon(row['final']['evaluation_polygon_xy_m'])
            success=pred.intersection(truth).area/pred.union(truth).area>.4
            counts['confirmed']+=1
            counts['confirmed_below_threshold']+=not success
            counts['failure_but_predicted_box_covers_annotated_object_center']+=not success and pred.covers(obj.centroid)
    av=dict(counts,median_initial_to_main_area=median(r['area_ratio'] for r in rows),
            median_start_heading_error_deg=median(r['heading_error'] for r in rows),
            median_fraction_new_initializer_area=median(r['added_visible_fraction'] for r in rows),
            median_reference_to_annotated_object_linear_scale=median(ratios))
    diffs=[]
    changes=Counter()
    for r in observations:
        if r['ds']!='SatNav' or not r.get('candidate'):
            continue
        truth=ab.read(cohort/'scoring/SatNav'/(r['id']+'.json'))['truth']
        a,b=math.dist(r['before'],truth),math.dist(r['candidate']['xy'],truth)
        diffs.append(a-b)
        changes['gained']+=a>30>=b
        changes['lost']+=a<=30<b
    sat=dict(changes,supported=len(diffs),median_error_reduction_m=median(diffs) if diffs else None,
             advance=len(diffs)>=5 and changes['gained']>changes['lost'] and median(diffs)>0)
    save_json(out/'score.json',dict(avdn=av,satnav=sat))
    print(av,sat)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['gather','score'])
    parser.add_argument('--root',type=Path,default=Path('out/history_components_flash/route_frame_memory'))
    args=parser.parse_args()
    root=args.root.resolve()
    cohort=root.parent/'landmark_progress/training-development'
    (gather if args.operation=='gather' else score)(cohort,root)
