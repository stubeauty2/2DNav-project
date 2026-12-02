"""Inspect archived live camera comparisons. No model requests or performance simulation."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from shapely.geometry import Polygon

from experiments import fresh_history_study as fresh
from navcore.geometry import box_points, project, square_bbox, world
from navcore.history_registration import registered_pair


def candidate_readout(events, comparison, views, truth):
    proposals = []
    for event in events:
        if event['kind'] != 'candidate' or event['target'] != 'final' or event['round'] < comparison['round']:
            continue
        candidate = event['candidate']
        view = views[candidate['view_id']]
        square = Polygon(project(view['pixel_to_world'], square_bbox(candidate['bbox_pixels'])))
        iou = square.intersection(truth).area / square.union(truth).area
        proposals.append(dict(round=event['round'], view=view['view_id'], iou=iou))
    return proposals


def main():
    read = fresh.ab.read
    study = read(fresh.ROOT/'result.json')
    avdn = {r['id']: r for r in read(fresh.ROOT/'avdn-probe-readout.json')['rows']}
    cases = []
    summary = {}
    with TemporaryDirectory() as tmp:
        for dataset, episodes in study['episodes'].items():
            counts = Counter()
            for row in episodes:
                ident = row['id']
                final = row['arms'][fresh.ARMS[-1]]
                if final['terminal'] == 'initialization_failure':
                    continue
                folder = fresh.episode_directory(dataset, ident, fresh.ARMS[-1])/final['directory']/'nav'
                verified = read(folder/'verified.json')['interventions']
                if not any(verified.get(k) for k in ('history_forward_comparison', 'history_view_search')):
                    continue
                trace = read(folder/'trace.json')
                views = {v['view_id']: v for v in trace['views']}
                comparisons = []
                for request in sorted((folder/'requests').glob('[0-9]*.json')):
                    context = read(request)['context']
                    forward = next((f['forward_comparison'] for f in context.get('feedback', [])
                                    if 'forward_comparison' in f), None)
                    recall = context.get('historical_view_search')
                    if forward:
                        old_id, bbox = forward['previous_view'], forward['provisional_bbox']
                    elif recall:
                        old_id, bbox = recall['view_id'], recall['candidate_regions'][0]['bbox']
                    else:
                        continue
                    old, current = views[old_id], views[context['views'][0]['view_id']]
                    result = registered_pair(old, current, world(old, box_points(bbox)), Path(tmp)/'pair.png')
                    comparisons.append(dict(request=request.stem, old=old_id, current=current['view_id'],
                                            matched_pixel_fraction=result[1] if result else None))
                assert comparisons
                counts['episodes_with_explicit_comparison'] += 1
                counts['comparison_requests'] += len(comparisons)
                counts['episodes_with_usable_registration'] += any(r['matched_pixel_fraction'] is not None
                                                                   for r in comparisons)
                case = dict(dataset=dataset, id=ident, comparisons=comparisons)
                if ident in avdn:
                    entry = avdn[ident]
                    newly_framed = entry['old_footprint_coverage'] < .999 and entry['new_footprint_coverage'] >= .999
                    if newly_framed:
                        event = next(e for e in trace['events'] if e['kind'] == 'history_forward_comparison')
                        truth = Polygon(read(fresh.ab.REPO/'out/target_evidence_20261127/scoring/AVDN'/
                                             (ident+'.json'))['truth'])
                        proposals = candidate_readout(trace['events'], event, views, truth)
                        if final['success']:
                            outcome = 'success'
                        elif any(p['iou'] > .4 for p in proposals):
                            outcome = 'above_threshold_before_final_review'
                        elif proposals and all(p['view'] == event['earlier_view'] for p in proposals):
                            outcome = 'only_earlier_camera_proposals_all_below_threshold'
                        else:
                            outcome = 'no_above_threshold_proposal'
                        counts['newly_framed_'+outcome] += 1
                        case.update(proposals=proposals, final_iou=final['value'], outcome=outcome)
                cases.append(case)
            summary[dataset] = dict(counts)
    fresh.write(fresh.ROOT/'registered-view-diagnosis.json',
                dict(scope='Existing explicit comparison requests only. No changed decisions or new scores.',
                     summary=summary, cases=cases))
    print(summary)


if __name__ == '__main__':
    main()
