"""Remove cross-round model-visible history while retaining current execution feedback."""
from .history_agent import HistoryAgent


class NoHistoryAgent(HistoryAgent):
    def context(self, mode, feedback, tools, candidate=None):
        value = super().context(mode, feedback, tools, candidate)
        value['memory'] = dict(visits=[], confirmed_auxiliary=[], candidates=[], recent_decisions=[])
        value['feedback'] = [item for item in (feedback or []) if 'observation' not in item]
        return value

    def ask(self, mode, views, tools, candidate=None, feedback=None):
        # Only views supplied in the current round can be action references.
        current = {event['view_id'] for event in self.memory['visits'][-1:]}
        current.update(view['view_id'] for view in views)
        self.allowed.intersection_update(current)
        self.model.successful_views.intersection_update(current)
        return super().ask(mode, views, tools, candidate, feedback)
