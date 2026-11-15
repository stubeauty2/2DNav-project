"""Retrieve observation-conditioned candidate histories after unsuccessful review."""
from .history_agent import HistoryAgent
from .tools.evidence_memory import EvidenceMemory


class CandidateHistoryAgent(HistoryAgent):
    def __init__(self, *args, retrieve_images=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.candidate_history = EvidenceMemory()
        self.retrieve_images = retrieve_images
        self.retrieved_history = None

    def review(self, proposal, main, candidate):
        first_event = len(self.events)
        super().review(proposal, main, candidate)
        for event in self.events[first_event:]:
            if event['kind'] != 'review_result':
                continue
            observed_candidate = event.get('refined', event['candidate'])
            observed_view = self.env.views[observed_candidate['view_id']]
            answer = event['answer']
            self.candidate_history.record(observed_candidate, observed_view,
                                          proposal['target'], None, answer['verdict'], answer['reason'])

    def context(self, mode, feedback, tools, candidate=None):
        value = super().context(mode, feedback, tools, candidate)
        if mode == 'decision' and self.retrieved_history is not None:
            value['candidate_history'] = self.retrieved_history
        return value

    def ask(self, mode, views, tools, candidate=None, feedback=None):
        self.retrieved_history = None
        if mode == 'decision' and self.candidate_history.entities:
            history = self.candidate_history.summarize(views[0], self.position, 'final')
            if history['entities']:
                self.retrieved_history = history
                if self.retrieve_images:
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
                    views = list(views) + retrieved
                    history['retrieved_view_ids'] = [view['view_id'] for view in retrieved]
                    history['image_policy'] = (
                        'Retrieved views are past observations with their original view IDs and geometry. '
                        'Compare candidate identity and distinguishing relationships across observations. '
                        'Use the geometry of the chosen view for any action. Review statements are '
                        'fallible observation-specific evidence; a repeated statement adds no independent support.')
        try:
            return super().ask(mode, views, tools, candidate, feedback)
        finally:
            self.retrieved_history = None
