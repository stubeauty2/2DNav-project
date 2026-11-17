"""Original episodic memory with loop-triggered spatial evidence and observed maps."""
from .loop_history import LoopHistoryAgent


class UnifiedHistoryAgent(LoopHistoryAgent):
    def ask(self, mode, views, tools, candidate=None, feedback=None):
        self.history_mode = 'map' if self.loop_detected else 'off'
        return super().ask(mode, views, tools, candidate, feedback)

    def context(self, mode, feedback, tools, candidate=None):
        context = super().context(mode, feedback, tools, candidate)
        if mode == 'decision' and self.history_contract is not None:
            context['visual_memory_contract']['evidence_reference'] = dict(
                candidate_field='grounded_history.reviewed_candidates',
                candidate_geometry='polygon_xy_m in the shared east/north world frame',
                observation_field='memory.visits',
                action_field='memory.recent_decisions',
                auxiliary_field='memory.confirmed_auxiliary',
                interpretation='The map joins observed regions and executed travel. Candidate review '
                               'judgments remain fallible and local to their recorded observation views.')
        return context
