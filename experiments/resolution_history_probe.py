"""Test whether an acquired close-up adds native spatial detail to a keyframe localization."""
import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path

from shapely.geometry import Polygon

from experiments import history_ablation as ab
from experiments.history_scale_probe import corroborated, proposals, target_category
from experiments.observed_motion_study import ARMS, COHORTS, OUT
from navcore.geometry import project, square_bbox
from navcore.grounding import SAM3
from navcore.io import digest, save_json
from navcore.target_evidence import overlap

DEST = OUT / 'resolution-diagnostic'


def raw_pixels_per_pixel(view, spec):
    raw = project(spec['world_to_raster'], view['world_corners_xy_m'])
    w, h = view['image_size']
    return math.sqrt(Polygon(raw).area / ((w-1)*(h-1)))


def acquire():
    version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    design = dict(source=version, policy=ARMS[1], source_runtime=ab.read(OUT/'design.json')['runtime'],
                  eligibility='Actual confirmed native main and review crop of a single named category. '
                              'The main must span more than 1.15 raster pixels per delivered pixel '
                              'and the actual crop must improve sampling by at least 20 percent. '
                              'SatNav must use its native uncertain-search object-center stop.',
                  expected='AVDN can gain native detail. SatNav usually already oversamples its scene raster.',
                  gate='At least four supported AVDN cases and a positive net AVDN threshold crossing in BOTH pilots; '
                       'no losses in SatNav. Only then assess an independent native model review online.',
                  scope='Hypothetical localization from the two acquired observations, scored after all proposals freeze.')
    if (DEST/'design.json').exists() and ab.read(DEST/'design.json') != design:
        raise ValueError('Frozen resolution probe differs')
    save_json(DEST/'design.json', design)
    sensor = SAM3('http://127.0.0.1:8765')
    if not sensor.available():
        raise ValueError('Local SAM3 service unavailable')
    for group in ('pilot32', 'pilot64'):
        out, cohort = OUT/group, COHORTS[group]
        plan = ab.protocol(out)
        for ds, ids in plan['ids'].items():
            for ident in ids:
                dest = DEST/group/ds/ident
                if (dest/'proposal.json').is_file():
                    continue
                path = ab.accepted(ab.arm_directory(out, ARMS[1])/ds/ident)
                trace = ab.read(path/'trace.json')
                public = ab.read(cohort/'inputs'/ds/(ident+'.json'))
                episode, sat = public['episode'], public['sat']
                center_stop = ds != 'SatNav' or (sat.get('prior') and not sat.get('route') and not sat.get('ray'))
                query = target_category(episode['initialization']['final_target'])
                views = {v['view_id']: v for v in trace['views']}
                final = trace['final']
                row = dict(id=ident, dataset=ds, base=str(path), eligible=False, proposal=None)
                detail = views.get(final['view_id']) if final else None
                main = views.get(detail.get('parent_id')) if detail else None
                if (query and main and main['source'] == 'main' and detail['source'] == 'mandatory_review'
                        and {main['view_id'],detail['view_id']} <= set(trace['delivered_view_ids'])):
                    coarse, fine = (raw_pixels_per_pixel(v, episode['environment']) for v in (main, detail))
                    row.update(main_sampling=coarse, detail_sampling=fine, query=query)
                    if center_stop and coarse > 1.15 and fine <= .8*coarse:
                        supports = [proposals(v, query, sensor, dest/file) for v, file in
                                    ((main, 'main.json'), (detail, 'crop.json'))]
                        new = corroborated(*supports, Polygon(final['polygon_xy_m']))
                        if new:
                            pixels = [x*(detail['image_size'][k%2]-1)/1000 for k,x in enumerate(new['detail_bbox'])]
                            new['evaluation_polygon_xy_m'] = project(detail['pixel_to_world'], square_bbox(pixels))
                        row.update(eligible=True, proposal=new)
                save_json(dest/'proposal.json', row)
            print(group, ds, len(ids), 'frozen', flush=True)


def score():
    design = ab.read(DEST/'design.json')
    if design['source'] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError('Runtime differs from prediction')
    summary, all_rows = {}, []
    for group in ('pilot32', 'pilot64'):
        out, cohort = OUT/group, COHORTS[group]
        plan = ab.protocol(out)
        for ds, ids in plan['ids'].items():
            counts = Counter()
            for ident in ids:
                row = ab.read(DEST/group/ds/ident/'proposal.json')
                gt = ab.read(cohort/'scoring'/ds/(ident+'.json'))['truth']
                base = ab.read(Path(row['base'])/'result.json')
                final, new = base['final'], row['proposal']
                if ds == 'AVDN':
                    original = overlap(Polygon(final['evaluation_polygon_xy_m']), Polygon(gt)) if final else 0.
                    predicted = overlap(Polygon(new['evaluation_polygon_xy_m']), Polygon(gt)) if new else original
                    a, b = original > .4, predicted > .4
                else:
                    original = math.dist(base['actual_stop_xy_m'], gt)
                    predicted = math.dist(new['center'], gt) if new else original
                    a, b = (base['termination'] == 'confirmed_final' and d <= 30 for d in (original, predicted))
                counts.update(total=1, eligible=int(row['eligible']), supported=int(bool(new)), before=int(a),
                              after=int(b), gained=int(b and not a), lost=int(a and not b))
                all_rows.append(dict(group=group, dataset=ds, id=ident, before=original, after=predicted))
            summary[group+'/'+ds] = counts
    groups = ('pilot32','pilot64')
    advance = (all(summary[g+'/AVDN']['supported'] >= 4 and summary[g+'/AVDN']['gained'] > summary[g+'/AVDN']['lost']
                   and not summary[g+'/SatNav']['lost'] for g in groups))
    save_json(DEST/'score.json', dict(advance=advance, groups=summary, rows=all_rows))
    print('Hypothetical new boxes', advance, summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['acquire', 'score'])
    (acquire if parser.parse_args().operation == 'acquire' else score)()
