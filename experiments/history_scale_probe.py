"""Use registered main/crop observations to test cross-scale support for a previously reviewed box."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import re

from shapely.geometry import Polygon

from experiments.history_ablation import accepted, read
from experiments.route_registration import category
from navcore.geometry import box_points, project, square_bbox, world
from navcore.grounding import SAM3
from navcore.history_route_map import NEAR, OBJECT, noun
from navcore.history_route_map import observed_box
from navcore.io import digest, save_json
from navcore.target_evidence import overlap


def target_category(text):
    head=NEAR.split(text,maxsplit=1)[0]
    if re.search(r'\b(?:group|cluster|row|series|several|multiple|pair|two|three|four|five)\b',head,re.I):
        return None
    match=OBJECT.search(head)
    return category(head) or (noun(match.group()) if match else None)


def proposals(view, query, sensor, path):
    source=dict(view,image_path=view.get('unmarked_image_path',view['image_path']))
    result=sensor.candidates(source,query,path)
    if result['status']!='ok':
        raise RuntimeError(f'SAM3 {result["status"]} in {path}')
    return [(item,Polygon(world(view,box_points(item['bbox']))))
            for item in result['candidates'] if observed_box(view,item['bbox'])]


def corroborated(coarse, fine, original):
    candidates=[]
    for item,p in fine:
        coverage=p.intersection(original).area/p.area
        ratio=p.area/original.area
        if coverage<.5 or not .15<=ratio<=4. or overlap(p,original)>=.85:
            continue
        dist=p.centroid.distance(original.centroid)/math.sqrt(original.area)
        support=[]
        for other,q in coarse:
            agreement=overlap(q,p)
            if agreement>=.30:
                score=min(float(other['score'] or 0),float(item['score'] or 0))*math.sqrt(agreement)
                support.append((score*math.exp(-.5*(dist/.35)**2),agreement,other['bbox']))
        if support:
            score,agreement,source=max(support,key=lambda r:r[0])
            candidates.append((score,p,item['bbox'],source,agreement))
    if not candidates:
        return None
    candidates.sort(key=lambda c:c[0],reverse=True)
    best,p,fine_box,main_box,agreement=candidates[0]
    rival=max((v[0] for v in candidates[1:] if overlap(p,v[1])<.5),default=0)
    if best<=0 or best<1.3*rival:
        return None
    return dict(detail_bbox=fine_box,main_bbox=main_box,agreement=agreement,score=best,rival=rival,
                center=list(p.centroid.coords[0]))


def acquire(root):
    base=root/'verified_source_readout'
    out=root/'scale_diagnostic'
    plan=read(base/'protocol.json')
    cohort=Path(plan['cohort'])
    arm='map_retrieval+correction+recall'
    design=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                cohort_sha256=digest(read(cohort/'selection.json')),policy=arm,
                eligibility='Native confirmed single-category final. On SatNav require uncertain-prior object-center stopping. '
                            'Compare only the original observed main and underlying RGB of the acquired review crop. '
                            'All other trajectories retain their original outcome.',
                accuracy='Offline hypothetical localized box or object-centered stop before a further independent review. '
                         'Require at least four supported proposals and positive net threshold crossings on EACH dataset '
                         'before an end-to-end variant. No evaluation labels enter proposal construction.')
    if (out/'design.json').exists() and read(out/'design.json')!=design:
        raise ValueError('Frozen diagnostic changed')
    save_json(out/'design.json',design)
    sensor=SAM3('http://127.0.0.1:8765')
    if not sensor.available():
        raise ValueError('Local SAM3 unavailable')
    for ds,ids in plan['ids'].items():
        for ident in ids:
            dest=out/ds/ident
            if (dest/'proposal.json').is_file():
                continue
            public=read(cohort/'inputs'/ds/(ident+'.json'))
            case=accepted(base/arm/ds/ident)
            if not case or not read(case/'verified.json').get('loaded_runtime'):
                raise ValueError('Missing verified source '+ident)
            trace=read(case/'trace.json')
            final=trace['final'] if trace['termination']=='confirmed_final' else None
            query=target_category(public['episode']['initialization']['final_target'])
            record=dict(dataset=ds,id=ident,source=str(case),query=query,eligible=False,proposal=None)
            sat=public['sat']
            center_stop=bool(sat.get('prior') and not sat.get('ray') and not sat.get('route'))
            if ds=='SatNav' and final and center_stop:
                assert math.dist(final['center_xy_m'],trace['trajectory'][-1]['xy_m'])<1.e-5
            if final and query and (ds=='AVDN' or center_stop):
                views={v['view_id']:v for v in trace['views']}
                detail=views[final['view_id']]
                main=views.get(detail.get('parent_id'))
                if (main and main['source']=='main' and detail['source']=='mandatory_review'
                        and {main['view_id'],detail['view_id']}<=set(trace['delivered_view_ids'])):
                    coarse=proposals(main,query,sensor,dest/'main-sam3.json')
                    fine=proposals(detail,query,sensor,dest/'detail-sam3.json')
                    proposal=corroborated(coarse,fine,Polygon(final['polygon_xy_m']))
                    if proposal:
                        box=[v*(detail['image_size'][0]-1)/1000 for v in proposal['detail_bbox']]
                        proposal['evaluation_polygon_xy_m']=project(detail['pixel_to_world'],square_bbox(box))
                    record.update(eligible=True,main=main['view_id'],detail=detail['view_id'],
                                  main_candidates=len(coarse),detail_candidates=len(fine),proposal=proposal)
            save_json(dest/'proposal.json',record)
    print('All public two-scale proposals frozen',flush=True)


def score(root):
    base=root/'verified_source_readout'
    out=root/'scale_diagnostic'
    plan=read(base/'protocol.json')
    cohort=Path(plan['cohort'])
    if read(out/'design.json')['source_sha256']!=hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('Source differs')
    cases=[read(out/ds/i/'proposal.json') for ds,ids in plan['ids'].items() for i in ids]
    counts={ds:Counter() for ds in plan['ids']}
    rows=[]
    for case in cases:
        ds=case['dataset']
        res=read(Path(case['source'])/'result.json')
        truth=read(cohort/'scoring'/ds/(case['id']+'.json'))['truth']
        new=case['proposal']
        if ds=='AVDN':
            ref=Polygon(truth)
            before=overlap(Polygon(res['final']['evaluation_polygon_xy_m']),ref) if res['final'] else 0.
            after=overlap(Polygon(new['evaluation_polygon_xy_m']),ref) if new else before
            a,b=before>.4,after>.4
        else:
            before=math.dist(res['actual_stop_xy_m'],truth)
            after=math.dist(new['center'],truth) if new else before
            confirmed=res['termination']=='confirmed_final'
            a,b=confirmed and before<=30,confirmed and after<=30
        counts[ds].update(total=1,eligible=int(case['eligible']),supported=int(bool(new)),before=int(a),after=int(b),
                          gained=int(b and not a),lost=int(a and not b))
        rows.append(dict(dataset=ds,id=case['id'],before=before,after=after,supported=bool(new)))
    advance=all(c['supported']>=4 and c['gained']>c['lost'] for c in counts.values())
    save_json(out/'score.json',dict(advance=advance,groups=counts,paired=rows))
    print('Scale diagnostic',advance,counts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation',choices=['acquire','score'])
    parser.add_argument('--root',default='out/history_components_flash/route_frame_memory',type=Path)
    args=parser.parse_args()
    (acquire if args.operation=='acquire' else score)(args.root.resolve())
