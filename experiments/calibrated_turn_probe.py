"""Project independently calibrated camera-sector turns onto the existing navigation pilots."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
from statistics import mean

from shapely.geometry import Point, Polygon

from experiments import history_ablation as ab
from experiments.route_instruction_pairs import DEST as PAIRS, canonical
from experiments.sector_geometry_probe import COHORTS, DEST, GROUPS, public_plan
from experiments.sector_scan_probe import choose, ROOT as CAMERA
from navcore.geometry import rect_corners
from navcore.io import digest,save_json
from SatNav.route_geometry import search_region


OUT = DEST/'calibrated'


def proposal(legs, prior, origin, bank):
    missing={(r['leg'],r['field']):r['value'] for r in prior['imputed']}
    k=len(legs)
    lengths=[missing.get((i,'distance_m'),1.) for i in range(k)]
    turns=[missing.get((i,'turn_deg'),90.) for i in range(k-1)]
    plan=dict(legs=legs,unsupported_reason=None)
    def project_route(angles):
        stats=dict(distance_median_m=1.,angle_median_deg=90.,
                   positional_priors={str(k):dict(distance_medians_m=lengths,turn_medians_deg=angles)})
        result=search_region(origin['heading_deg'],plan,stats)
        return [v+b for v,b in zip(result['search_center_xy_m'],origin['xy_m'])],result['estimated_final_heading_deg']
    xy,yaw=project_route(turns)
    if math.dist(xy,prior['search_center_xy_m'])>.1 or abs((yaw-prior['estimated_final_heading_deg']+180)%360-180)>.1:
        raise ValueError('Incompatible public route initialization')
    applied=0
    for i,leg in enumerate(legs[:-1]):
        a,b=leg['arrival_region'],leg['align_region']
        if not (a and b and leg['turn_direction'] and (i,'turn_deg') in missing):
            continue
        condition=canonical(leg['turn_direction'],a,b)
        if condition in bank:
            angle=bank[condition]['angle']
            applied+=int(angle!=turns[i])
            turns[i]=angle
    xy,yaw=project_route(turns)
    return dict(search_center_xy_m=xy,estimated_final_heading_deg=yaw,changes=applied)


def freeze():
    calibration=ab.read(PAIRS/'training-summary.json')
    bank=calibration['templates']
    if not ab.read(PAIRS/'score.json')['advance_paired_text']:
        raise ValueError('Independent numerical comparison has not passed')
    design=dict(source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),bank=digest(bank),
                primary='For initial approach require more covered stops in aggregate and lower mean center error '
                'in both pilots. For secondary search require at least four altered views, a pooled gain in '
                'newly covered stops above native and no losses in either pilot. Test additional footprint '
                'memory against the same calibrated distribution with equal action space.',
                role='Only missing turn magnitudes may be replaced, using independent training wordings; '
                'explicit parameters and the rule for actual confirmed stop remain fixed.')
    if (OUT/'design.json').exists() and ab.read(OUT/'design.json')!=design:
        raise ValueError('Calibrated diagnostic is already registered')
    save_json(OUT/'design.json',design)
    for g in GROUPS:
        rows=[]
        second={r['id']:r for r in ab.read(CAMERA/(g+'.json'))}
        for r in ab.read(DEST/(g+'-proposals.json'))['rows']:
            ident=r['id']
            public=ab.read(COHORTS[g]/'inputs/SatNav'/(ident+'.json'))
            ep=public['episode']
            inp=ep['agent_input']
            legs=public_plan(COHORTS[g],ident,inp['instruction_raw'])['legs']
            geometry=proposal(legs,public['sat']['prior'],inp['initial_pose'],bank)
            scene=dict(id=ident,native=r['native'],calibrated=geometry,width=r['width'],height=r['height'])
            if ident in second:
                s=second[ident]
                args=(r['native']['search_center_xy_m'],geometry['search_center_xy_m'],s['heading'],r['width'],r['height'])
                scene['scan']=dict(native=s['native'],text=choose(*args,[],ep['environment']),
                                   memory=choose(*args,s['cameras'],ep['environment']),cameras=s['cameras'])
            rows.append(scene)
        save_json(OUT/(g+'.json'),rows)


def score():
    if ab.read(OUT/'design.json')['source']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('Calibrated proposal code changed')
    groups={}
    for g in GROUPS:
        stats=Counter()
        errors={'native':[],'calibrated':[]}
        for r in ab.read(OUT/(g+'.json')):
            gt=ab.read(COHORTS[g]/'scoring/SatNav'/(r['id']+'.json'))['truth']
            pt=Point(gt)
            stats['routes']+=1
            for mode in errors:
                p=r[mode]
                xy,yaw=p['search_center_xy_m'],p['estimated_final_heading_deg']
                errors[mode].append(math.dist(xy,gt))
                stats[mode+'_initial_visible']+=Polygon(rect_corners(xy,yaw,r['width'],r['height'])).covers(pt)
            if 'scan' in r:
                s=r['scan']
                stats['scan_routes']+=1
                seen=any(Polygon(rect_corners(*v)).covers(pt) for v in s['cameras'])
                for mode in ('native','text','memory'):
                    xy=s[mode]
                    covered=Polygon(rect_corners(xy,r['native']['estimated_final_heading_deg'],r['width'],r['height'])).covers(pt)
                    stats[mode+'_new_coverage']+=covered and not seen
                    stats[mode+'_different_step']+=math.dist(s['native'],xy)>1.
        groups[g]=dict(counts=stats,mean_error_m={k:mean(v) for k,v in errors.items()})
    sums=sum((r['counts'] for r in groups.values()),Counter())
    direct=(all(r['mean_error_m']['calibrated']<r['mean_error_m']['native'] for r in groups.values()) and
            sums['calibrated_initial_visible']>sums['native_initial_visible'])
    def scan(mode):
        return (sums[mode+'_different_step']>=4 and sums[mode+'_new_coverage']>sums['native_new_coverage'] and
                all(r['counts'][mode+'_new_coverage']>=r['counts']['native_new_coverage'] for r in groups.values()))
    save_json(OUT/'score.json',dict(groups=groups,advance_initial=direct,advance_scan_text=scan('text'),
              advance_scan_memory=scan('memory'),additional_coverage_from_history=sums['memory_new_coverage']-sums['text_new_coverage']))
    print('Initial / secondary text / secondary memory',direct,scan('text'),scan('memory'),groups,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','score'])
    (freeze if parser.parse_args().action=='prepare' else score)()
