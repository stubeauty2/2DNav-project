"""Read grounded history after an observed candidate or action loop."""
import json

from .grounded_history import GroundedHistoryAgent
from .tools.evidence_memory import overlap


class LoopHistoryAgent(GroundedHistoryAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loop_detected = False
        self.failed_at_pose = set()

    def event(self, kind, **details):
        if kind == 'move':
            self.failed_at_pose.clear()
        if kind == 'invalid_action':
            action = {key: value for key, value in details['action'].items() if key != 'reason'}
            signature = json.dumps(action, sort_keys=True)
            if signature in self.failed_at_pose:
                self.loop_detected = True
            self.failed_at_pose.add(signature)
        super().event(kind, **details)

    def review(self, proposal, main, candidate):
        previous_count = len(self.review_history)
        super().review(proposal, main, candidate)
        for record in self.review_history[previous_count:]:
            if record['answer']['verdict'] != 'reject':
                continue
            polygon = record['candidate']['polygon_xy_m']
            if any(previous['answer']['verdict'] == 'reject'
                   and overlap(polygon, previous['candidate']['polygon_xy_m']) >= .5
                   for previous in self.review_history[:previous_count]):
                self.loop_detected = True

    def summarize(self, view):
        return super().summarize(view) if self.loop_detected else None
