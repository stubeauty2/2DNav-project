"""Store instruction and visual evidence and apply the configured memory policy."""
from copy import deepcopy
from math import dist

import numpy as np
from shapely.geometry import Polygon

from .geometry import normalized, offset
from .io import save_json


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

# Frozen history experiments use these mode names in saved manifests.
EVIDENCE_BASE_MODES = (
    'off', 'full', 'no_association', 'no_conditional_negative', 'no_proposals',
    'active', 'consensus', 'visual', 'visual_evidence', 'visual_alternatives',
    'alternatives_no_write', 'visual_independent', 'independent_no_write',
    'history_evidence', 'instruction_graph', 'instruction_no_temporal', 'instruction_isolated',
)
EVIDENCE_MODE_ALIASES = {
    'deferred_instruction': 'instruction_graph',
    'adaptive_instruction': 'instruction_graph',
    'history_independent': 'independent_no_write',
    'review_instruction': 'instruction_graph',
    'review_evidence': 'history_evidence',
    'review_decision_only': 'history_evidence',
    'review_independent': 'independent_no_write',
}
EVIDENCE_MODES = (*EVIDENCE_BASE_MODES, *EVIDENCE_MODE_ALIASES)


SYSTEM = '''Extract a compact constraint memory from the supplied dialogue.
Return one JSON object with exactly {"action":"instruction_memory","reason":"brief extraction rationale",
"nodes":[{"id":"c1","turn_id":"t0","quote":"exact contiguous source text",
"kind":"target_attribute|spatial_relation|motion|progress",
"frame":"world|speaker|object|none","supersedes":["earlier node ID"]}]}.
Use at most 16 nodes. Every quote must be copied exactly from its named turn.
Retain target appearance, distinguishing landmark relations, direction/turn frames,
and reports that a movement or arrival already occurred. A reported event is a
language claim requiring visual interpretation. Distinguish the destination from
intermediate landmarks. Use source text rather than inventing positions or objects.
Add a supersedes edge ONLY when a later statement explicitly corrects an earlier
constraint. A new direction alone does not erase consistent target attributes or
landmark relationships. Speaker-relative directions belong to the viewpoint of
that utterance; their world bearing can remain unknown. Preserve uncertain or
apparently conflicting source clauses when no explicit correction resolves them.
Use an empty supersedes list when there is no explicit correction. Nodes must
follow source turn order. A single-turn instruction can still contain multiple
target, relational, and motion constraints. Return nodes=[] if no constraints exist.
Do not use maps, evaluator annotations, or outside knowledge.'''


def validate_memory(value, turns):
    if set(value) != {'action', 'reason', 'nodes'} or value['action'] != 'instruction_memory':
        raise ValueError('Expected instruction_memory action, reason and nodes')
    if not isinstance(value['nodes'], list) or len(value['nodes']) > 16:
        raise ValueError('Instruction memory requires at most 16 nodes')
    sources = {turn['turn_id']: (index, turn['text']) for index, turn in enumerate(turns)}
    seen = {}
    previous_index = -1
    for node in value['nodes']:
        if not isinstance(node, dict) or set(node) != {'id', 'turn_id', 'quote', 'kind', 'frame', 'supersedes'}:
            raise ValueError('Invalid constraint node fields')
        if not isinstance(node['id'], str) or not node['id'] or node['id'] in seen:
            raise ValueError('Constraint IDs must be unique nonempty strings')
        if node['turn_id'] not in sources:
            raise ValueError('Unknown source turn')
        index, source = sources[node['turn_id']]
        if index < previous_index:
            raise ValueError('Constraint nodes must follow turn order')
        if not isinstance(node['quote'], str) or not node['quote'].strip() or node['quote'] not in source:
            raise ValueError(f"Constraint {node['id']} quote {node['quote']!r} must be an exact source span in {node['turn_id']}")
        kinds = node['kind'].split('|') if isinstance(node['kind'], str) else []
        if not kinds or any(kind not in ('target_attribute', 'spatial_relation', 'motion', 'progress')
                            for kind in kinds):
            raise ValueError('Unknown constraint kind')
        if node['frame'] not in ('world', 'speaker', 'object', 'none'):
            raise ValueError('Unknown coordinate frame')
        if not isinstance(node['supersedes'], list) or any(
                not isinstance(ident, str) or ident not in seen or seen[ident] >= index
                for ident in node['supersedes']):
            raise ValueError('Corrections must reference constraints from earlier turns')
        seen[node['id']] = index
        previous_index = index
    return value


def retrieve_memory(memory, temporal=True):
    superseded = {ident for node in memory['nodes'] for ident in node['supersedes']} if temporal else set()
    nodes = [dict(node, state='superseded' if node['id'] in superseded else 'retained')
             for node in memory['nodes']]
    if not temporal:
        nodes = [dict(node, supersedes=[]) for node in nodes]
    return dict(nodes=nodes, policy=(
        'Use retained constraints to distinguish the final destination and intermediate landmarks. '
        'Superseded constraints remain as provenance. Reported completed actions describe dialogue history. '
        'Preserve each speaker-relative frame and use observed RGB to resolve referents. '
        'These language claims provide constraints, not visual confirmation.'))


class EvidencePolicy:
    def configure_evidence(self, evidence_memory):
        self.adaptive_instruction = evidence_memory == 'adaptive_instruction'
        self.decision_only_memory = evidence_memory == 'review_decision_only'
        self.review_triggered = evidence_memory in (
            'review_instruction',
            'review_independent',
            'review_evidence',
            'review_decision_only',
        )
        self.review_memory_active = False
        self.deferred_instruction = (
            evidence_memory in ('deferred_instruction', 'review_instruction') or self.adaptive_instruction
        )
        self.history_independent = evidence_memory in ('history_independent', 'review_independent')
        evidence_memory = EVIDENCE_MODE_ALIASES.get(evidence_memory, evidence_memory)
        if evidence_memory not in EVIDENCE_BASE_MODES:
            raise ValueError('Unknown evidence memory variant')
        self.evidence_memory = None
        self.active_memory = evidence_memory == 'active'
        self.consensus_memory = evidence_memory == 'consensus'
        self.alternative_memory = evidence_memory in (
            'visual_alternatives',
            'alternatives_no_write',
            'visual_independent',
            'independent_no_write',
        )
        self.retain_alternatives = evidence_memory in ('visual_alternatives', 'visual_independent')
        self.independent_review = evidence_memory in (
            'visual_independent',
            'independent_no_write',
            'instruction_isolated',
        )
        self.instruction_memory = None
        self.compile_instruction = evidence_memory in (
            'instruction_graph',
            'instruction_no_temporal',
            'instruction_isolated',
        )
        self.history_memory = (
            self.history_independent or self.compile_instruction or evidence_memory == 'history_evidence'
        )
        self.visual_evidence = (
            self.alternative_memory
            or self.compile_instruction
            or evidence_memory in ('visual_evidence', 'history_evidence')
        )
        self.visual_memory = self.visual_evidence or evidence_memory == 'visual'
        self.temporal_instruction = evidence_memory not in ('instruction_no_temporal', 'instruction_isolated')
        self.alternative_edges = []
        self.memory_view_ids = set()
        self.unresolved_observations = []
        self.remember_proposals = evidence_memory in ('full', 'no_association', 'no_conditional_negative')
        if evidence_memory not in ('off', 'visual'):
            self.evidence_memory = EvidenceMemory(
                associate=evidence_memory != 'no_association',
                conditional_negative=evidence_memory != 'no_conditional_negative',
            )

    def memory_inputs(self, mode, views):
        memory_ready = (not self.review_triggered or self.review_memory_active) and not (
            self.decision_only_memory and mode == 'review'
        )
        map_evidence = []
        if self.visual_evidence and not (self.independent_review and mode == 'review'):
            summary = self.evidence_memory.summarize(
                views[0], self.position, self.observation_target(), phase=getattr(self, 'phase', None)
            )
            polygons = {e['entity_id']: e['polygon_xy_m'] for e in self.evidence_memory.entities}
            map_evidence = [dict(row, polygon_xy_m=polygons[row['entity_id']]) for row in summary['entities']]
        use_visual_memory = self.visual_memory
        if self.visual_memory:
            from navcore.views import build_memory_view

            observed = {
                v['view_id']: v
                for v in self.env.views.values()
                if v['source'] == 'main' and v['view_id'] in self.allowed
            }
            observed[views[0]['view_id']] = views[0]
            use_visual_memory = memory_ready and (
                not self.history_memory or len(observed) > 1 or bool(map_evidence)
            )
            if use_visual_memory:
                memory_view = build_memory_view(
                    list(observed.values()),
                    self.trajectory,
                    self.output / 'memory_maps',
                    f'memory-{self.model.cursor:03d}',
                    evidence=map_evidence,
                )
                self.env.views[memory_view['view_id']] = memory_view
                self.memory_view_ids.add(memory_view['view_id'])
                views = list(views) + [memory_view]
        context = {}
        if self.instruction_memory is not None:

            context['instruction_constraints'] = retrieve_memory(
                self.instruction_memory, temporal=self.temporal_instruction
            )
        if self.alternative_memory and memory_ready and (not self.history_independent or self.round > 0):
            if mode == 'review':
                context['alternative_candidate_contract'] = True
            elif self.alternative_edges:
                context['candidate_alternatives'] = dict(
                    edges=[
                        edge
                        for edge in self.alternative_edges
                        if edge['phase'] == getattr(self, 'phase', None)
                        and edge['target'] == self.observation_target()
                    ][-6:],
                    instruction='Compare these unverified alternatives against the rejected or uncertain source candidate. Use the current camera projection to propose a distinct candidate for review. Historical suggestions require visual checking.',
                )
        if use_visual_memory:
            context['visual_memory_contract'] = dict(
                read_only_view_id=memory_view['view_id'],
                current_camera_view_id=views[0]['view_id'],
                instruction='Use the north-up mosaic to compare observed landmark relationships and executed travel. Gray areas are unknown. Select action coordinates only from supplied camera or tool views.',
            )
            if map_evidence:
                context['visual_memory_contract']['evidence'] = summary
        if self.evidence_memory is not None and not (
            self.active_memory or self.consensus_memory or self.visual_evidence
        ):
            evidence = self.evidence_memory.summarize(
                views[0], self.position, self.observation_target(), phase=getattr(self, 'phase', None)
            )
            if evidence['entities']:
                context['spatial_evidence'] = evidence
        return views, context

    def record_alternatives(self, answer, candidate, main, detail, target_role):
        if not self.retain_alternatives or target_role != 'final':
            return
        target = self.observation_target()
        phase = getattr(self, 'phase', None)
        for alternative in answer.get('alternatives', []):
            try:
                view = self.env.view(alternative['view_id'], {main['view_id'], detail['view_id']})
                located = self.env.locate(view, alternative['bbox'])
            except ValueError as exc:
                self.event('invalid_alternative', alternative=alternative, error=str(exc))
                continue
            if overlap(candidate['polygon_xy_m'], located['polygon_xy_m']) >= 0.5:
                self.event('duplicate_alternative', alternative=alternative)
                continue
            entity_id = self.evidence_memory.record(
                located, main, target, phase, 'proposed', alternative['reason']
            )
            edge = dict(
                source_polygon_xy_m=candidate['polygon_xy_m'],
                alternative_entity_id=entity_id,
                source_verdict=answer['verdict'],
                reason=alternative['reason'],
                observation_view_id=view['view_id'],
                phase=phase,
                target=target,
            )
            if edge not in self.alternative_edges:
                self.alternative_edges.append(edge)
            self.event('alternative_recorded', edge=edge, candidate=located)
        save_json(self.output / 'candidate_alternatives.json', self.alternative_edges)
        save_json(self.output / 'spatial_evidence.json', self.evidence_memory.serialize())

    def confirmation_consistent(self, candidate, main):
        if not self.consensus_memory:
            return True
        previous = self.memory.get('tentative_final')
        if previous and overlap(previous['candidate']['polygon_xy_m'], candidate['polygon_xy_m']) >= 0.5:
            if overlap(previous['footprint'], main['world_corners_xy_m']) < 0.8:
                self.event('cross_view_confirmation', previous=previous['candidate'], current=candidate)
                self.memory.pop('tentative_final', None)
                return True
        self.memory['tentative_final'] = dict(
            candidate=candidate,
            footprint=main['world_corners_xy_m'],
            instruction='Tentative target identity. Reobserve this world-space entity and verify all destination relations from the next RGB view. Choose a different entity if contradicted.',
        )
        xy, heading = self.memory_reobservation_pose(candidate, main)
        self.event(
            'confirmation_reobservation', candidate=candidate, proposed_xy_m=xy, proposed_heading_deg=heading
        )
        self.move(xy, heading, 'explore_memory_reobserve')
        return False

    def reobserve_if_stalled(self, candidate, main, target_role):
        if not self.active_memory or target_role != 'final':
            return
        observation = dict(
            polygon=candidate['polygon_xy_m'],
            footprint=main['world_corners_xy_m'],
            phase=getattr(self, 'phase', None),
        )
        previous = self.unresolved_observations[-1] if self.unresolved_observations else None
        self.unresolved_observations.append(observation)
        if previous is None or previous['phase'] != observation['phase']:
            return
        if (
            overlap(previous['polygon'], observation['polygon']) < 0.5
            or overlap(previous['footprint'], observation['footprint']) < 0.8
        ):
            return
        xy, heading = self.memory_reobservation_pose(candidate, main)
        self.event(
            'memory_reobservation',
            candidate=candidate,
            reason='Repeated unresolved entity under overlapping observations',
            proposed_xy_m=xy,
            proposed_heading_deg=heading,
        )
        self.move(xy, heading, 'explore_memory_reobserve')
        self.unresolved_observations.clear()

    def memory_reobservation_pose(self, candidate, main):
        delta = np.asarray(candidate['center_xy_m']) - self.position
        distance = float(np.linalg.norm(delta))
        step = 0.25 * main['height_m']
        if distance > step:
            xy = (np.asarray(self.position) + delta * step / distance).tolist()
        else:
            xy, _ = offset(self.position, self.heading, 90.0, 0.25, main['height_m'])
        return xy, self.heading

    def record_evidence(self, candidate, main, answer, target_role):
        if self.evidence_memory is None or target_role != 'final':
            return
        self.evidence_memory.record(
            candidate,
            main,
            self.observation_target(),
            getattr(self, 'phase', None),
            answer['verdict'],
            answer['reason'],
        )
        save_json(self.output / 'spatial_evidence.json', self.evidence_memory.serialize())

    def initialize_instruction_memory(self):

        turns = self.episode['agent_input']['turns']
        feedback = []
        for attempt in range(3):
            record = self.model.request(dict(mode='instruction_memory', turns=turns, feedback=feedback), [])
            if record['status'] != 'ok':
                feedback.append(dict(error='Memory extraction request failed'))
                continue
            try:
                self.instruction_memory = validate_memory(
                    self.parse_action(record['response']['text']), turns
                )
            except (ValueError, KeyError, TypeError) as exc:
                feedback.append(dict(error=str(exc)))
                continue
            save_json(self.output / 'instruction_memory.json', self.instruction_memory)
            self.event('instruction_memory_created', memory=self.instruction_memory)
            return
        self.instruction_memory = dict(
            action='instruction_memory',
            nodes=[],
            reason='Extraction failed validation; use the original dialogue in navigation context',
        )
        save_json(self.output / 'instruction_memory.json', self.instruction_memory)
        self.event('instruction_memory_unavailable', feedback=feedback)
