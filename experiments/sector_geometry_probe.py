"""Freeze search-camera proposals before assessing their accuracy on the two existing SatNav pilots."""
import argparse
from collections import Counter, defaultdict
import hashlib
import math
from pathlib import Path
from statistics import mean, median

from shapely.geometry import Point, Polygon

from experiments import history_ablation as ab
from experiments.history_cohort import initialized
from experiments.observed_motion_study import COHORTS, OUT
from experiments.route_registration import category
from navcore.geometry import rect_corners, world
from navcore.io import digest, save_json
import SatNav.sector_search as sector_geometry
from SatNav.semantic_plan import SYSTEM, parse_plan


DEST = OUT / 'sector-geometry'
GROUPS = ('pilot32', 'pilot64')


def public_plan(cohort, ident, text):
    messages = [dict(role='system', content=SYSTEM), dict(role='user', content=text)]
    return initialized(cohort/'initialization'/ident/'plan', messages,
                       lambda t: parse_plan(t, allow_qualitative=True), None, True, cached_only=True)


def recorded_landmarks(group, ident, legs):
    trace = ab.read(ab.accepted(OUT/group/'witness_retrieval/SatNav'/ident)/'trace.json')
    categories = [category(leg['landmark']) for leg in legs[:-1]]
    cameras = {v['view_id']: v for v in trace['views'] if v['source'] == 'main'}
    events = trace['events']
    steps = [i for i, e in enumerate(events) if e['kind'] == 'uncertain_prior_search']
    if len(steps) < 2 or events[steps[0]]['area_reached']:
        return {}
    prefix = events[:steps[1]]
    delivered = {v for e in prefix if e['kind'] == 'model_response' for v in e['view_ids']}
    hits = defaultdict(list)
    for e in prefix:
        if e.get('origin') != 'history_landmark' or e['output']['status'] != 'ok':
            continue
        ident = e['input']['view_id']
        family = category(e['input']['query'])
        if ident not in delivered or ident not in cameras or not family or categories.count(family) != 1:
            continue
        for hit in sorted(e['output']['candidates'], key=lambda c: c.get('score') or 0, reverse=True)[:3]:
            x1, y1, x2, y2 = hit['bbox']
            xy = world(cameras[ident], [[(x1+x2)/2, (y1+y2)/2]])[0]
            hits[categories.index(family)].append((xy, float(hit['score'] or 0)))
    return hits


def signature():
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (Path(__file__), Path(sector_geometry.__file__))}


def prepare():
    design = dict(sources=signature(), selections={g:digest(ab.read(COHORTS[g]/'selection.json')) for g in GROUPS},
                  models=dict(decision=ab.MODEL, review=ab.MODEL), target_evidence='active',
                  decisions='Native and text-geometry before the approach; historical visual associations from '
                            'witness retrieval through its second search decision, before its first centered view.',
                  admission='Lower mean center error in each pilot; positive pooled net camera coverage with '
                            'nonnegative net coverage in each. Attribute a historical visual increment only '
                            'if its pooled visibility rises relative to text geometry or its mean error drops '
                            'in both pilots with at least four affected examples.',
                  outcome='Search-camera error and visibility only. These do not constitute navigation successes.')
    if (DEST/'design.json').exists() and ab.read(DEST/'design.json') != design:
        raise ValueError('A different proposal is already registered here')
    save_json(DEST/'design.json', design)
    for group in GROUPS:
        root = COHORTS[group]
        rows = []
        for ident in ab.read(root/'selection.json')['ids']['SatNav']:
            public = ab.read(root/'inputs/SatNav'/(ident+'.json'))
            sat, ep = public['sat'], public['episode']
            prior = sat.get('prior')
            if sat.get('route') or sat.get('ray') or not prior:
                continue
            inp, spec = ep['agent_input'], ep['environment']
            width, height = spec['main_width_m'], spec['main_height_m']
            legs = public_plan(root, ident, inp['instruction_raw'])['legs']
            hits = recorded_landmarks(group, ident, legs)
            args = (legs, prior, inp['initial_pose'], width, height)
            native = {k:prior[k] for k in ('search_center_xy_m','estimated_final_heading_deg')}
            text = sector_geometry.infer(*args)
            history = sector_geometry.infer(*args, hits) if text and hits else text
            rows.append(dict(id=ident, native=native, language=text or native, history=history or native,
                             constraints=text['constraints'] if text else 0, hits=sum(map(len, hits.values())),
                             width=width, height=height))
        save_json(DEST/(group+'-proposals.json'), dict(signature=signature(), rows=rows))
        print(group, len(rows), 'frozen public estimates', flush=True)


def score():
    result = {}
    for group in GROUPS:
        predictions = ab.read(DEST/(group+'-proposals.json'))
        if predictions['signature'] != signature():
            raise ValueError('Frozen public proposal mismatch')
        rows = []
        counts = Counter()
        for item in predictions['rows']:
            gt = ab.read(COHORTS[group]/'scoring/SatNav'/(item['id']+'.json'))['truth']
            row = {}
            for kind in ('native','language','history'):
                estimate = item[kind]
                xy, heading = estimate['search_center_xy_m'], estimate['estimated_final_heading_deg']
                row[kind] = math.dist(xy, gt)
                covered = Polygon(rect_corners(xy, heading, item['width'], item['height'])).covers(Point(gt))
                counts[kind+'_covers'] += covered
            counts['geometry_active'] += item['constraints'] > 0
            counts['visual_associations'] += item['hits'] > 0
            counts['visually_changed'] += math.dist(item['history']['search_center_xy_m'],
                                                    item['language']['search_center_xy_m']) > 1.
            rows.append(dict(id=item['id'], **row))
        result[group] = dict(n=len(rows), counts=counts,
                             mean_m={k: mean(r[k] for r in rows) for k in ('native', 'language', 'history')},
                             median_reduction_m=median(r['native']-r['history'] for r in rows), rows=rows)
    def improved(a,b):
        return (all(v['mean_m'][b] < v['mean_m'][a] for v in result.values()) and
                all(v['counts'][b+'_covers'] >= v['counts'][a+'_covers'] for v in result.values()) and
                sum(v['counts'][b+'_covers'] - v['counts'][a+'_covers'] for v in result.values()) > 0)
    history_effect = (sum(v['counts']['visually_changed'] for v in result.values()) >= 4 and
                      (sum(v['counts']['history_covers']-v['counts']['language_covers'] for v in result.values()) > 0
                       or all(v['mean_m']['history'] < v['mean_m']['language'] for v in result.values())))
    report = dict(advance_language=improved('native','language'), advance_history=improved('native','history')
                  and history_effect, groups=result)
    save_json(DEST/'score.json', report)
    print(report['advance_language'], report['advance_history'],
          {g:{k:v for k,v in s.items() if k!='rows'} for g,s in result.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','score'))
    (prepare if parser.parse_args().action == 'prepare' else score)()
