"""Decision-only observed-map ablation over the frozen DINO navigation agent."""
from .navigation import Agent
from .tools.visual_memory import build_memory_view


class HistoryAgent(Agent):
    def __init__(self, *args, history_mode='off', normalize_review=False, **kwargs):
        if history_mode not in ('off', 'map', 'review_map'):
            raise ValueError('Unknown history mode')
        super().__init__(*args, **kwargs)
        self.history_mode = history_mode
        self.normalize_review = normalize_review
        self.history_views = set()
        self.history_active = False
        self.history_contract = None

    def context(self, mode, feedback, tools, candidate=None):
        context = super().context(mode, feedback, tools, candidate)
        if mode == 'decision' and self.history_contract is not None:
            context['visual_memory_contract'] = self.history_contract
        return context

    def ask(self, mode, views, tools, candidate=None, feedback=None):
        self.history_contract = None
        observed = [view for view in self.env.views.values()
                    if view['source'] == 'main' and view['view_id'] in self.allowed]
        if views[0]['source'] == 'main' and views[0]['view_id'] not in self.allowed:
            observed.append(views[0])
        enabled = self.history_mode == 'map' or (
            self.history_mode == 'review_map' and self.history_active)
        if mode == 'decision' and enabled and len(observed) > 1:
            memory = build_memory_view(observed, self.trajectory, self.output / 'history_maps',
                                       f'history-{self.model.cursor:03d}')
            self.history_views.add(memory['view_id'])
            self.history_contract = dict(
                read_only_view_id=memory['view_id'], current_camera_view_id=views[0]['view_id'],
                instruction='Use observed north-up RGB and executed travel to compare landmark relationships. '
                            'Gray regions are unknown. Ground action coordinates in current camera or tool views. '
                            'Historical rejection is an observation-dependent hypothesis.')
            views = list(views) + [memory]
        try:
            return super().ask(mode, views, tools, candidate, feedback)
        finally:
            self.allowed.difference_update(self.history_views)
            self.history_contract = None

    def review(self, proposal, main, candidate):
        super().review(proposal, main, candidate)
        if proposal['target'] == 'final' and self.final is None:
            self.history_active = True
