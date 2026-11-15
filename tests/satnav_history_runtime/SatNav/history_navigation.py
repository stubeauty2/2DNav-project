"""Decision-only history retrieval conditioned on SatNav route progress."""
from AVDN.tools.evidence_memory import EvidenceMemory
from AVDN.tools.visual_memory import build_memory_view
from .prior_navigation import PriorSearchAgent


class HistoryAgent(PriorSearchAgent):
    def __init__(self, *args, history_mode='off', **kwargs):
        if history_mode not in ('off', 'direct_map', 'route_map', 'candidate_images'):
            raise ValueError('Unknown history mode')
        super().__init__(*args, **kwargs)
        self.history_mode = history_mode
        self.history_active = False
        self.history_map_ids = set()
        self.history_context = None
        self.candidate_history = EvidenceMemory()

    def history_phase(self):
        if self.language_route is not None:
            return 'numeric_route'
        if self.ray:
            return 'final_ray' if self.ray_ready else 'prefix_approach'
        if self.search_prior:
            return 'local_search' if self.prior_area_reached else 'prior_approach'
        return 'unstructured_search'

    def context(self, mode, feedback, tools, candidate=None):
        value = super().context(mode, feedback, tools, candidate)
        if mode == 'decision' and self.history_context is not None:
            value['history_context'] = self.history_context
        return value

    def review(self, proposal, main, candidate):
        first_event = len(self.events)
        phase = self.history_phase()
        super().review(proposal, main, candidate)
        if self.history_mode == 'direct_map' and proposal['target'] == 'final' and self.final is None:
            self.history_active = True
        for event in self.events[first_event:]:
            if event['kind'] != 'review_result':
                continue
            answer = event['answer']
            observed = event.get('refined', event['candidate'])
            self.candidate_history.record(observed, self.env.views[observed['view_id']],
                                          proposal['target'], phase, answer['verdict'], answer['reason'])
            if proposal['target'] == 'final' and answer['verdict'] in ('reject', 'uncertain'):
                self.history_active = True

    def ask(self, mode, views, tools, candidate=None, feedback=None):
        self.history_context = None
        enabled = mode == 'decision' and self.history_active and self.history_mode != 'off'
        if self.history_mode != 'direct_map':
            enabled = enabled and self.final is None and self.history_phase() not in ('prefix_approach', 'prior_approach')
        if enabled and self.history_mode in ('direct_map', 'route_map'):
            observed = [view for view in self.env.views.values()
                        if view['source'] == 'main' and view['view_id'] in self.allowed]
            if views[0]['source'] == 'main' and views[0]['view_id'] not in self.allowed:
                observed.append(views[0])
            if len(observed) > 1:
                memory = build_memory_view(observed, self.trajectory, self.output / 'history_maps',
                                           f'history-{self.model.cursor:03d}')
                self.history_map_ids.add(memory['view_id'])
                self.history_context = dict(
                    phase=self.history_phase(), read_only_view_id=memory['view_id'],
                    current_camera_view_id=views[0]['view_id'],
                    instruction='Use observed north-up RGB and executed travel to compare landmark relationships. '
                                'Gray regions are unknown. Ground action coordinates in current camera or tool views. '
                                'Historical rejection is an observation-dependent hypothesis.')
                if self.history_mode == 'route_map':
                    self.history_context['route_policy'] = (
                        'Use history to distinguish the final destination from earlier auxiliary landmarks. '
                        'Interpret image-region conditions in the camera view at the corresponding route stage. '
                        'Executed exploration is observation history and does not replace the instructed route. '
                        'The existing route and stopping contracts govern movement and STOP.')
                views = list(views) + [memory]
        if enabled and self.history_mode == 'candidate_images':
            history = self.candidate_history.summarize(views[0], self.position, 'final', self.history_phase())
            if history['entities']:
                supplied = {view['view_id'] for view in views}
                retrieved = []
                for entity in history['entities']:
                    for evidence in reversed(entity['evidence']):
                        ident = evidence['view_id']
                        if ident in supplied or ident not in self.allowed:
                            continue
                        retrieved.append(self.env.views[ident])
                        supplied.add(ident)
                        break
                    if len(retrieved) == 2:
                        break
                history['phase'] = self.history_phase()
                history['retrieved_view_ids'] = [view['view_id'] for view in retrieved]
                history['route_policy'] = ('Evidence refers to final-target hypotheses in the same route phase. '
                                           'Historical judgments are fallible. Preserve original camera geometry '
                                           'and distinguish target identity from the required stopping position.')
                self.history_context = history
                views = list(views) + retrieved
        try:
            return super().ask(mode, views, tools, candidate, feedback)
        finally:
            self.allowed.difference_update(self.history_map_ids)
            self.history_context = None
