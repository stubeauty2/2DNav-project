"""Decision-only memory of review evidence and observed action outcomes."""
from copy import deepcopy
from math import dist

from .history_agent import HistoryAgent
from .tools.evidence_memory import overlap
from .tools.geometry import normalized


class GroundedHistoryAgent(HistoryAgent):
    def __init__(self, *args, remember_reviews=True, remember_actions=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.remember_reviews = remember_reviews
        self.remember_actions = remember_actions
        self.review_history = []
        self.action_history = []
        self.history_context = None

    def event(self, kind, **details):
        if kind == 'invalid_action' and self.remember_actions:
            record = dict(position_xy_m=self.position[:], heading_deg=self.heading,
                          action=deepcopy(details['action']), error=details['error'])
            if record not in self.action_history:
                self.action_history.append(record)
        super().event(kind, **details)

    def review(self, proposal, main, candidate):
        start = len(self.events)
        super().review(proposal, main, candidate)
        if not self.remember_reviews or proposal['target'] != 'final':
            return
        created = None
        for event in self.events[start:]:
            if event['kind'] == 'review_created':
                created = event['view']
            if event['kind'] == 'review_result':
                geometry = event.get('refined', event['candidate'])
                self.review_history.append(dict(
                    candidate=deepcopy(geometry), answer=deepcopy(event['answer']),
                    observed_views=[deepcopy(main), deepcopy(created)]))

    def summarize(self, view):
        reviews = []
        # Each review retains its own geometry and actual review observation pair.
        for record in reversed(self.review_history):
            candidate = record['candidate']
            points = normalized(view, candidate['polygon_xy_m'])
            bbox = [min(p[0] for p in points), min(p[1] for p in points),
                    max(p[0] for p in points), max(p[1] for p in points)]
            visible = bbox[2] > 0 and bbox[3] > 0 and bbox[0] < 1000 and bbox[1] < 1000
            if not visible:
                continue
            if any(overlap(row['polygon_xy_m'], candidate['polygon_xy_m']) >= .5
                   for row in reviews):
                continue
            reviews.append(dict(
                polygon_xy_m=deepcopy(candidate['polygon_xy_m']),
                current_view_id=view['view_id'], current_projection_bbox=bbox,
                fully_in_current_image=all(0 <= point <= 1000 for point in bbox),
                verdict=record['answer']['verdict'], reason=record['answer']['reason'],
                observation_view_ids=[item['view_id'] for item in record['observed_views']],
                observation_overlap=[overlap(item['world_corners_xy_m'], view['world_corners_xy_m'])
                                     for item in record['observed_views']]))
            if len(reviews) == 4:
                break
        failures = [record for record in self.action_history
                    if dist(record['position_xy_m'], self.position) < 1e-6
                    and abs((record['heading_deg'] - self.heading + 180) % 360 - 180) < 1e-6][-6:]
        if not reviews and not failures:
            return None
        return dict(
            current_view_id=view['view_id'], reviewed_candidates=reviews,
            failed_actions_at_current_pose=deepcopy(failures),
            policy='Review judgments are fallible visual evidence. Compare their reasons with the '
                   'current image and instruction before accepting or rejecting a candidate. '
                   'A previous rejection alone does not require moving away. Projected boxes '
                   'refer to the current image and may be partly outside it; localize from visible RGB. '
                   'Failed actions record actual execution errors at this pose. Change the invalid '
                   'action parameters before retrying; movement requires a reason from observed evidence.')

    def context(self, mode, feedback, tools, candidate=None):
        context = super().context(mode, feedback, tools, candidate)
        if mode == 'decision' and self.history_context is not None:
            context['grounded_history'] = self.history_context
        return context

    def ask(self, mode, views, tools, candidate=None, feedback=None):
        self.history_context = self.summarize(views[0]) if mode == 'decision' else None
        try:
            return super().ask(mode, views, tools, candidate, feedback)
        finally:
            self.history_context = None
