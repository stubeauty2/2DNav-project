"""Episode-local, observation-conditioned candidate evidence.

Inputs come from delivered views and visual reviews. Scores count distinct
observation groups and are deliberately uncalibrated.
"""
from copy import deepcopy
from math import dist

from shapely.geometry import Polygon
from .geometry import normalized


def overlap(first, second):
    a, b = Polygon(first), Polygon(second)
    if not a.is_valid or not b.is_valid or a.area <= 0 or b.area <= 0:
        return 0.0
    return a.intersection(b).area / a.union(b).area


class EvidenceMemory:
    def __init__(self, associate=True, conditional_negative=True):
        self.associate = associate
        self.conditional_negative = conditional_negative
        self.entities = []

    def record(self, candidate, view, target, phase, verdict, reason):
        """Record one review, retaining contradictory judgments for auditing."""
        if verdict not in ('proposed', 'confirm', 'reject', 'uncertain'):
            raise ValueError('Unsupported evidence verdict')
        polygon = candidate['polygon_xy_m']
        entity = None
        if self.associate:
            matches = [item for item in self.entities
                       if item['target'] == target and item['phase'] == phase
                       and overlap(item['polygon_xy_m'], polygon) >= 0.5]
            if matches:
                entity = max(matches, key=lambda item: overlap(item['polygon_xy_m'], polygon))
        if entity is None:
            entity = dict(entity_id=f'e{len(self.entities) + 1}', target=target,
                          phase=phase, polygon_xy_m=deepcopy(polygon),
                          center_xy_m=list(candidate['center_xy_m']), evidence=[])
            self.entities.append(entity)
        evidence = dict(view_id=view['view_id'],
                        footprint=deepcopy(view['world_corners_xy_m']),
                        verdict=verdict, reason=reason,
                        candidate=deepcopy(candidate))
        # A replayed judgment has the same identity and must be idempotent.
        if evidence not in entity['evidence']:
            entity['evidence'].append(evidence)
        return entity['entity_id']

    def summarize(self, current_view, position, target, phase=None, limit=6):
        rows = []
        for entity in self.entities:
            if entity['target'] != target or entity['phase'] != phase:
                continue
            groups = []
            for evidence in entity['evidence']:
                group = next((item for item in groups
                              if overlap(item[0]['footprint'], evidence['footprint']) >= 0.8), None)
                if group is None:
                    groups.append([evidence])
                else:
                    group.append(evidence)
            support = sum(any(e['verdict'] == 'confirm' for e in group) for group in groups)
            relevant_rejections = [e for e in entity['evidence'] if e['verdict'] == 'reject'
                                   and (not self.conditional_negative or overlap(
                                       e['footprint'], current_view['world_corners_xy_m']) >= 0.8)]
            rejected = any(e['verdict'] == 'reject' for e in entity['evidence'])
            state = 'conflicting' if support and relevant_rejections else (
                'rejected_in_similar_view' if relevant_rejections else (
                    'reobserve' if rejected else 'supported' if support else 'unverified'))
            projection = None
            if 'pixel_to_world' in current_view:
                points = normalized(current_view, entity['polygon_xy_m'])
                projection = dict(view_id=current_view['view_id'],
                                  bbox=[min(p[0] for p in points), min(p[1] for p in points),
                                        max(p[0] for p in points), max(p[1] for p in points)],
                                  coordinates='[0,1000]; may extend outside the current image')
            rows.append(dict(entity_id=entity['entity_id'], center_xy_m=entity['center_xy_m'],
                             current_projection=projection,
                             state=state, supporting_observation_groups=support,
                             evidence=[dict(view_id=e['view_id'], verdict=e['verdict'], reason=e['reason'])
                                       for e in entity['evidence'][-3:]],
                             distance_m=dist(position, entity['center_xy_m'])))
        rows.sort(key=lambda row: (row['state'] not in ('conflicting', 'reobserve'), row['distance_m']))
        return dict(entities=rows[:limit],
                    policy='Compare candidate projections against all distinguishing attributes and spatial relations in the instruction before selecting one. Unverified detections supply alternatives, with zero confirmation support. For a rejected_in_similar_view entity, choose a different candidate or obtain a changed viewpoint before proposing it again. Recheck conflicting evidence against RGB. A changed view permits reconsideration but does not confirm identity. Supporting groups are uncalibrated counts.')

    def serialize(self):
        return deepcopy(self.entities)
