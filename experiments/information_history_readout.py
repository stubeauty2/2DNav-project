"""Independent postflight scoring and a check that the new components reached the live loop."""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

import AVDN.adapter as avdn
import SatNav.adapter as satnav
from experiments import history_cohort as cohort
from experiments import information_history_study as study
from navcore.geometry import project, square_bbox


def official_targets(ids):
    targets = {ds:{} for ds in ids}
    for ident, _, _, ctx in avdn.load_episodes(cohort.DATASETS/'FULL/test_unseen_full_data.json'):
        if ident in ids['AVDN']:
            targets['AVDN'][ident] = Polygon([cohort.latlon_to_xy(p,ctx['start'])
                                              for p in ctx['row']['gt_path_corners'][-1]])
    for split in ('val_seen','val_unseen'):
        for row in cohort.raw_sat(split):
            ident = f"satnav-{split}-{row['scene_id']}-{row['episode_id']}"
            if ident in ids['SatNav']:
                targets['SatNav'][ident] = satnav.local_xy(row['goals'][0]['position'],row['start_position'])
    assert all(set(targets[ds])==set(selected) for ds,selected in ids.items())
    return targets


def recompute(ds, trace, truth):
    if ds=='SatNav':
        value=math.dist(trace['trajectory'][-1]['xy_m'],truth)
        return value, trace['termination']=='confirmed_final' and value<=30
    final=trace['final']
    if final is None:
        return 0., False
    view=next(v for v in trace['views'] if v['view_id']==final['view_id'])
    side=view['image_size'][0]
    assert view['image_size']==[side,side]
    pixels=np.asarray(final['bbox'])*(side-1)/1000
    square=Polygon(project(view['pixel_to_world'],square_bbox(pixels,side)))
    value=square.intersection(truth).area/square.union(truth).area
    return value, value>.4


def camera_events(nav, trace, counts):
    events=trace['events']
    for i,e in enumerate(events):
        if e['kind']=='history_information_probe':
            counts['proposed_views']+=1
            motions=[v for v in events[i+1:] if v['round']==e['round'] and v['kind']=='move']
            if motions:
                counts['executed_moves']+=1
                counts['executed_at_selected_position']+=math.dist(e['xy'],motions[0]['xy_m'])<1e-4
            else:
                counts['without_observed_move']+=1
        if e['kind']!='history_registered_observation':
            continue
        sheet=e['registered_sheet']
        request=study.ab.read(nav/'requests'/(sheet.rsplit('-',1)[1]+'.json'))
        packet=request['context']['paired_observation']
        assert request['context']['mode']=='decision' and packet['registered_sheet']==sheet
        assets={a['view_id']:a for a in request['assets']}
        assert all(k in assets for k in (packet['earlier_camera'],packet['current_camera'],sheet))
        for key in (sheet, *[a for a in assets if a.startswith('evidence-'+sheet)]):
            path=Path(assets[key]['image_path']).resolve()
            assert path.is_relative_to(nav.resolve())
            assert study.fresh.content_hash(path.read_bytes())==assets[key]['sha256']
        counts['registration_packets']+=1
        if 'panels' in packet:
            assert 'evidence-'+sheet+'-instances' in assets
            assert all(p['view_id'] in (packet['earlier_camera'],packet['current_camera']) for p in packet['panels'])
            counts['packets_with_native_crops']+=1
        counts.update(a['relation'] for a in packet.get('associations',[]))


def main(pilot):
    report=study.ab.read(study.ROOT/('pilot-audit.json' if pilot else 'result.json'))
    ids={ds:[case['id'] for case in rows] for ds,rows in report['episodes'].items()}
    targets=official_targets(ids)
    summary={}
    for ds, rows in report['episodes'].items():
        summary[ds]={}
        for arm in study.ARMS:
            counts=Counter()
            for case in rows:
                ident=case['id']
                outcome=case['arms'][arm]
                if outcome['terminal']=='initialization_failure':
                    assert not outcome['success'] and outcome['value'] is None
                    counts['initialization_failures']+=1
                else:
                    nav=study.directory(ds,ident,arm)/outcome['directory']/'nav'
                    trace=study.ab.read(nav/'trace.json')
                    assert trace['termination']==outcome['terminal']
                    value, ok=recompute(ds,trace,targets[ds][ident])
                    assert abs(value-outcome['value'])<1e-7 and bool(ok)==outcome['success'], (ds,ident,arm)
                    counts['successes']+=ok
                    camera_events(nav,trace,counts)
                counts['episodes']+=1
            summary[ds][arm]=dict(counts)
    study.fresh.write(study.ROOT/('pilot-readout.json' if pilot else 'verified-readout.json'),summary)
    print({ds:[r.get('successes',0) for r in arms.values()] for ds,arms in summary.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true')
    main(p.parse_args().pilot)
