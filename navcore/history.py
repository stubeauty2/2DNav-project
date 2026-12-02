"""Instruction-conditioned retrieval over delivered views and executed poses."""
import json
import math
import re
from dataclasses import dataclass
from importlib import import_module

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from navcore.views import build_memory_view, pack_history

from .geometry import bearing, box_points, normalized, offset, project, rect_corners

RETRIEVAL_VARIANTS = ('retrieval', 'landmark_retrieval', 'conditional_landmark_retrieval', 'map_retrieval',
                      'witness_retrieval', 'transition_retrieval', 'corroborated_retrieval', 'route_phase_retrieval',
                      'bearing_retrieval', 'referent_retrieval', 'referent_sham', 'reference_extent_retrieval')
COVERAGE_CORRECTIONS = ('coverage_correction', 'action_conditioned_correction', 'retained_scan_correction')
CORRECTION_VARIANTS = ('correction', 'motion_correction', 'route_correction', *COVERAGE_CORRECTIONS,
                       'branch_correction', 'ongoing_correction')
SECTOR_VARIANTS = ('sector_text_scan', 'sector_scan')
RECALL_VARIANTS = ('recall', 'temporal_recall', 'context_recall', 'dispute_recall')
FRONTIER_VARIANTS = ('frontier', 'lookahead_frontier', 'reviewed_frontier', 'course_frontier', 'mapped_course_frontier',
                     'information_frontier')
REGISTRATION_VARIANTS = ('view_registration', 'instance_registration')
HISTORY_COMPONENTS = (*RETRIEVAL_VARIANTS, *CORRECTION_VARIANTS, *SECTOR_VARIANTS, *RECALL_VARIANTS,
                      *FRONTIER_VARIANTS, 'resume_search', *REGISTRATION_VARIANTS)


def history_policy(value):
    if value in ('off', 'keyframe'):
        return value
    parts = value.split('+')
    if len(set(parts)) != len(parts) or any(p not in HISTORY_COMPONENTS for p in parts):
        raise ValueError('Use off, keyframe or a + combination of ' + ', '.join(HISTORY_COMPONENTS))
    if len(set(parts).intersection(RETRIEVAL_VARIANTS)) > 1:
        raise ValueError('Select one keyframe retrieval variant')
    if len(set(parts).intersection(CORRECTION_VARIANTS)) > 1:
        raise ValueError('Select one correction variant')
    if len(set(parts).intersection(SECTOR_VARIANTS)) > 1:
        raise ValueError('Select one secondary sector scan')
    if set(parts).intersection(COVERAGE_CORRECTIONS) and set(parts).intersection(SECTOR_VARIANTS):
        raise ValueError('Coverage correction already configures the secondary sector scan')
    if 'branch_correction' in parts and 'resume_search' in parts:
        raise ValueError('Branch correction includes resumption')
    if 'ongoing_correction' in parts and set(parts).intersection(FRONTIER_VARIANTS):
        raise ValueError('Ongoing correction includes the active viewpoint search')
    if len(set(parts).intersection(RECALL_VARIANTS)) > 1:
        raise ValueError('Select one review recall variant')
    if len(set(parts).intersection(FRONTIER_VARIANTS)) > 1:
        raise ValueError('Select one frontier variant')
    if len(set(parts).intersection(REGISTRATION_VARIANTS)) > 1:
        raise ValueError('Select one cross-view registration variant')
    return '+'.join(p for p in HISTORY_COMPONENTS if p in parts)


def uses_sector_plan(policy):
    return bool(set(policy.split('+')).intersection((*SECTOR_VARIANTS, *COVERAGE_CORRECTIONS)))


def angle_delta(a, b):
    return (a - b + 180) % 360 - 180


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {
        "the", "and", "with", "from", "that", "this", "then", "towards", "near",
        "to", "of", "in", "on", "a", "at", "it", "is", "you", "your", "there"}


def same_pose(main, prior):
    return np.allclose(main['world_corners_xy_m'], prior['world_corners_xy_m'], rtol=0, atol=1e-5)


def review_visits(agent):
    """Bind past final reviews to their ground region, main camera and inspected close-up."""
    visits = []
    target = closeup = None
    for i, event in enumerate(agent.events):
        kind = event['kind']
        if kind == 'candidate':
            target = event.get('target')
            closeup = None
        elif kind == 'review_created':
            closeup = event['view']['view_id']
        elif kind == 'review_result' and target == 'final':
            candidate = event['candidate']
            verdict = event['answer']['verdict']
            view = agent.env.views.get(candidate['view_id'])
            if view and verdict in ('reject', 'uncertain'):
                polygon = Polygon(candidate['polygon_xy_m'])
                if polygon.is_valid and polygon.area > 0:
                    visits.append(dict(index=i, round=event['round'], polygon=polygon, pose=agent.main_parent(view),
                                       closeup=closeup, verdict=verdict, reason=event['answer']['reason']))
            target = None
    return visits


@dataclass
class Frame:
    view: dict
    xy: list
    heading: float
    area: object
    terms: set
    anchors: set
    index: int

    @property
    def pose(self):
        # Multiple renderers can assign new view IDs to identical observations.
        return tuple(round(x,4) for corner in self.view['world_corners_xy_m'] for x in corner)


def frame_graph(agent, current):
    """Chronological visits keep returns to a prior immutable view as distinct events."""
    bounds = Polygon(project(np.linalg.inv(agent.env.spec['world_to_raster']),
                             box_points([0, 0, *agent.env.spec['image_size']])))
    facts = {}
    for event in agent.events:
        if event['kind'] == 'tool':
            result = event['output']
            if result.get('status') == 'ok':
                for box in result.get('candidates', []):
                    view = agent.env.views.get(box['view_id'])
                    if view:
                        parent = agent.main_parent(view)['view_id']
                        terms, _ = facts.setdefault(parent, (set(), set()))
                        terms.update(words(box.get('label') or ''))
        if event['kind'] != 'review_result':
            continue
        candidate = event.get('refined', event['candidate'])
        view = agent.env.views.get(candidate['view_id'])
        if not view:
            continue
        parent = agent.main_parent(view)['view_id']
        terms, anchors = facts.setdefault(parent, (set(), set()))
        terms.update(words(event['answer']['reason']))
        if event['answer']['verdict'] == 'confirm':
            anchors.add(tuple(candidate['center_xy_m']))
    frames = []
    anchors = [tuple(c['center_xy_m']) for c in agent.memory['confirmed_auxiliary']]
    for visit in agent.memory['visits']:
        ident = visit['view_id']
        if ident != current['view_id'] and ident not in agent.allowed:
            continue
        view = agent.env.views[ident]
        area = Polygon(view['world_corners_xy_m']).intersection(bounds)
        if area.is_empty or not area.area:
            continue
        terms, associated = facts.get(ident, (set(), set()))
        # Geometric visibility of a known anchor is only a cue to inspect its RGB.
        visible = {xy for xy in anchors if area.covers(Point(xy))}
        frame = Frame(view, visit['xy_m'], visit['heading_deg'], area, set(terms),
                      visible | associated, len(frames))
        if frames and frame.pose == frames[-1].pose:
            frame.terms.update(frames[-1].terms)
            frame.anchors.update(frames[-1].anchors)
            frame.index = frames[-1].index
            frames[-1] = frame
        else:
            frames.append(frame)
    return frames


def retrieve(frames, query, limit=2, local_continuity=True):
    """Greedy marginal coverage over single frames and ordered turn pairs."""
    current = frames[-1]
    terms = words(query)
    selected = []
    covered = current.area
    seen_terms = set()
    # In overlapping flight, reserve a camera view from before the last move.
    # It anchors the direction of travel; the remaining slot can look farther back.
    prev = next((f for f in reversed(frames[:-1]) if f.pose != current.pose),None)
    anchor_turn = any(a.anchors & b.anchors and (a.terms | b.terms) & terms
                      and abs(angle_delta(b.heading,a.heading))>=25
                      for a,b in zip(frames[:-2],frames[1:-1]))
    if (local_continuity and limit and prev is not None and not anchor_turn and
            prev.area.intersection(current.area).area >= .25*current.area.area):
        selected.append(prev)
        covered = covered.union(prev.area)
        seen_terms.update(prev.terms)
    while len(selected) < limit:
        best, best_score = (), 0.
        for i, f in enumerate(frames[:-1]):
            units = [(f,)]
            if i + 1 < len(frames) - 1:
                nxt = frames[i + 1]
                if abs(angle_delta(nxt.heading, f.heading)) >= 25:
                    units.append((f, nxt))
            for unit in units:
                ids = [row.pose for row in unit]
                excluded = {current.pose, *(r.pose for r in selected)}
                if len(set(ids)) < len(ids) or set(ids) & excluded or len(unit) > limit-len(selected):
                    continue
                region = unary_union([row.area for row in unit])
                novelty = region.difference(covered).area / current.area.area
                matched = set.union(*(r.terms for r in unit)) & terms
                relevance = len(matched - seen_terms) / max(1, len(terms))
                shared_anchor = any(row.anchors for row in unit)
                turn_pair = len(unit) == 2 and bool(unit[0].anchors & unit[1].anchors)
                if len(unit)==1 and selected:
                    turn_pair = any(abs(f.index-r.index)==1 and abs(angle_delta(f.heading,r.heading))>=25
                                    and f.anchors & r.anchors for r in selected)
                proximity = 1 / (1 + math.dist(f.xy, current.xy) / current.view['height_m'])
                score = (novelty + 2*relevance + .5*shared_anchor + 2*turn_pair + .15*proximity) / len(unit)
                if score > best_score:
                    best, best_score = unit, score
        if not best:
            break
        selected.extend(best)
        covered = unary_union([covered, *(r.area for r in best)])
        seen_terms.update(set.union(*(r.terms for r in best)))
    return sorted(selected, key=lambda f: f.index)


def geometry_suggestion(agent, frames, selected, context):
    """One bounded legal offset. Existing route controllers retain movement authority."""
    now = frames[-1]
    scale = now.view['height_m']
    target = None
    branch = {}
    route = context.get('semantic_route') or {}
    ray = context.get('partial_language_route') or {}
    if route and not route.get('explicit_distance_reached'):
        origin, axis_heading = route['phase_start_xy_m'], route['phase_heading_deg']
    elif ray.get('prefix_reached'):
        origin, axis_heading = ray['anchor_xy_m'], ray['heading_deg']
    else:
        origin, axis_heading = None, None
    if origin is not None:
        theta = math.radians(axis_heading)
        axis = np.array([math.sin(theta), math.cos(theta)])
        # Lateral displacement must persist in the same direction on consecutive visits.
        right = np.array([axis[1], -axis[0]])
        lateral = [np.dot(np.asarray(f.xy)-origin, right) for f in frames[-2:]]
        if len(lateral) == 2 and lateral[0]*lateral[1] > 0 and min(map(abs, lateral)) > .15*scale:
            along = max(0., np.dot(np.asarray(now.xy)-origin, axis))
            target = np.asarray(origin) + (along + .25*scale)*axis
            purpose = 'correct_to_instruction_leg'
            branch = dict(leg_origin_xy_m=origin, axis_heading_deg=axis_heading,
                          lateral_error_m=round(float(lateral[-1]),3))
    constrained = route or ray or context.get('language_route_guidance') or context.get('uncertain_search_prior')
    if target is None and not constrained:
        # Backtrack only after repeated failed attempts, to access a distinct unobserved branch.
        recent = [e for e in agent.events if e['round'] >= agent.round-2]
        stalls = sum(e['kind'] == 'review_result' and e['answer']['verdict'] != 'confirm'
                     or e['kind'] == 'invalid_action' for e in recent)
        if stalls >= 2:
            bounds = Polygon(project(np.linalg.inv(agent.env.spec['world_to_raster']),
                                     box_points([0,0,*agent.env.spec['image_size']])))
            coverage = unary_union([f.area for f in frames])
            best_score = 0.
            for f in selected:
                d = math.dist(f.xy, now.xy)
                if d < .25*scale or any(math.dist(f.xy, v.xy) < .1*scale for v in frames[f.index+1:]):
                    continue
                for turn in (-90, 90, 0):
                    ahead, h = offset(f.xy, f.heading, turn, .45, scale)
                    try:
                        agent.env.check_position(ahead)
                    except ValueError:
                        continue
                    area = Polygon(rect_corners(ahead, h, now.view['width_m'], scale))
                    gain = area.intersection(bounds).difference(coverage).area / area.area
                    score = gain / (1 + d/scale)
                    if gain >= .25 and score > best_score:
                        best_score, target = score, f.xy
                        purpose = 'return_toward_observed_branch'
                        branch = dict(via_xy_m=f.xy, inspect_xy_m=ahead,
                                      estimated_new_coverage=round(gain, 3))
    if target is None:
        return None
    heading = bearing(now.xy, target, now.heading)
    turn = round(angle_delta(heading, now.heading), 3)
    step = round(min(.45, math.dist(now.xy, target)/scale), 4)
    if step <= 0:
        return None
    xy, _ = offset(now.xy, now.heading, turn, step, scale)
    try:
        agent.env.check_position(xy)
    except ValueError:
        return None
    return dict(purpose=purpose, **branch, optional_action=dict(action='explore', mode='offset',
                turn_deg=turn, step_scale=step, reason=purpose))


def corresponding_frame(frames, region, had_unresolved):
    """Find an earlier camera that exposes the same physical region with a complementary bearing or margin."""
    now = frames[-1]
    center = region.centroid
    if not now.area.covers(center):
        return None
    margin = center.distance(now.area.boundary) / now.view['height_m']
    best = None
    for ref in frames[:-1]:
        if ref.pose == now.pose or not ref.area.covers(center):
            continue
        visibility = ref.area.intersection(region).area / region.area
        if visibility < .8:
            continue
        gain = center.distance(ref.area.boundary) / ref.view['height_m'] - margin
        rotation = abs(angle_delta(ref.heading, now.heading))
        if not ((margin < .12 and gain > .08) or (had_unresolved and rotation >= 35)):
            continue
        utility = visibility * (max(0., gain) + .4 * min(1., rotation / 90) + .15 * bool(ref.anchors))
        if best is None or utility > best[0]:
            best = utility, ref
    return best[1] if best else None


def proposed_position(agent, frame, action):
    """Project the draft with the same public geometry as the environment."""
    mode = action.get('mode')
    if mode == 'offset':
        xy, _ = offset(frame.xy, frame.heading, action['turn_deg'], action['step_scale'], frame.view['height_m'])
    elif mode == 'point':
        view = agent.env.view(action['view_id'], agent.model.successful_views)
        xy = agent.env.check_point(view, action['point'])
    elif mode == 'landmark':
        landmarks = agent.episode['agent_input']['named_landmarks']
        xy = next((lm['xy_m'] for lm in landmarks if lm['id'] == action['landmark_id']), None)
        if xy is None:
            raise ValueError('Unknown landmark')
    else:
        raise ValueError('Unknown explore mode')
    return agent.env.check_position(xy)


def project_invalid_offset(agent, main, action):
    """Project an out-of-bounds request onto a reachable direction with observed route continuity."""
    if action.get('mode') != 'offset':
        return None
    height, width = main['height_m'], main['width_m']
    turn, requested = action['turn_deg'], action['step_scale']
    original, _ = offset(agent.position, agent.heading, turn, requested, height)
    try:
        agent.env.check_position(original)
        return None
    except ValueError:
        pass
    bounds = Polygon(project(np.linalg.inv(agent.env.spec['world_to_raster']),
                             box_points([0, 0, *agent.env.spec['image_size']])))
    seen = unary_union([Polygon(v['world_corners_xy_m']) for v in agent.memory['visits']])
    best = None
    # First preserve the requested bearing. Near a corner, search along the two boundary tangents.
    for deviation in (0, -30, 30, -60, 60, -85, 85):
        candidate_turn = angle_delta(turn + deviation, 0)
        low, high = 0., min(requested, .8)
        for _ in range(14):
            step = (low + high) / 2
            xy, _ = offset(agent.position, agent.heading, candidate_turn, step, height)
            try:
                agent.env.check_position(xy)
                low = step
            except ValueError:
                high = step
        step = math.floor(.9 * low * 1000) / 1000
        if step < .12:
            continue
        xy, heading = offset(agent.position, agent.heading, candidate_turn, step, height)
        field = Polygon(rect_corners(xy, heading, width, height))
        valid = field.intersection(bounds)
        coverage = valid.difference(seen).area / field.area
        if valid.area < .4 * field.area:
            continue
        progress = step * math.cos(math.radians(deviation))
        score = progress + .5 * coverage - .2 * abs(deviation) / 90
        if best is None or score > best[0]:
            repair = dict(action='explore', mode='offset', turn_deg=candidate_turn, step_scale=step,
                          reason='Preserve the intended travel direction within the observed map boundary.')
            best = score, dict(action=repair, requested_xy_m=original, proposed_xy_m=xy,
                               new_fraction=round(coverage, 4), heading_change_deg=deviation)
    return best[1] if best else None


def untraveled_leg(agent, context, main):
    """Recover the world bearing of a spoken travel instruction when repeated inspections made no progress."""
    init = context['initialization']
    origin = context['initial_pose']['xy_m']
    heading = init.get('direction')
    route = context.get('semantic_route') or {}
    if route:
        if route.get('explicit_distance_reached'):
            return None
        origin, heading = route['phase_start_xy_m'], route['phase_heading_deg']
    if heading is None or (context.get('uncertain_search_prior') or {}).get('area_reached'):
        return None
    if (context.get('partial_language_route') or {}).get('prefix_reached'):
        return None
    if not route and agent.memory.get('confirmed_auxiliary'):
        return None
    text = ' '.join(t['text'] for t in context.get('turns', [])) or context.get('instruction_raw', '')
    if not re.search(r'\b(move|go|fly|proceed|continue|head|travel|advance|cross|pass|turn|follow|passing|crossing)\b', text, re.I):
        return None
    recent = {v['round'] for v in review_visits(agent) if v['round'] >= agent.round - 4 and same_pose(main, v['pose'])}
    if len(recent) < 2:
        return None
    height = main['height_m']
    axis = np.array([math.sin(math.radians(heading)), math.cos(math.radians(heading))])
    origin = np.asarray(origin)
    positions = [np.asarray(v['xy_m']) - origin for v in agent.trajectory]
    # Crossing the leg once is sufficient, including when a later view returns to its origin.
    projected = [float(x @ axis) for x in positions]
    if max(projected) >= .35 * height or np.linalg.norm(positions[-1]) > .8 * height:
        return None
    turn = round(angle_delta(heading, agent.heading), 3)
    for step in (.45, .3, .18):
        xy, _ = offset(agent.position, agent.heading, turn, step, height)
        try:
            agent.env.check_position(xy)
        except ValueError:
            continue
        return dict(origin_xy_m=origin.tolist(), instruction_heading_deg=heading,
                    traveled_along_leg_m=round(max(projected), 3), failed_rounds=sorted(recent),
                    action=dict(action='explore', mode='offset', turn_deg=turn, step_scale=step,
                                reason='Follow the directed instruction leg before reinspecting this neighborhood.'))
    return None


def passage_in_first_instruction(turns):
    """A leg can disambiguate a fresh candidate when the operator placed another object before it."""
    text = next((t['text'] for t in turns if t['role'] == 'INS'), '')
    statements = ' '.join(m[1] for m in re.finditer(r'([^.!?]+)([.!?]|$)', text) if m[2] != '?')
    for movement in re.finditer(r'\b(?:pass(?:ing)?(?:\s+over)?|cross(?:ing)?|(?:fly|flying|go|going)\s+over)\s+', statements, re.I):
        before = statements[max(0,movement.start()-28):movement.start()]
        after = statements[movement.end():]
        if re.search(r"(?:\bnot|\bnever|n't)\s*$",before,re.I) or re.match(r'(?:your |the )?(?:target|destination)\b',after,re.I):
            continue
        if re.search(r'\bafter\s*$',before,re.I) or re.search(
                r'\b(?:then|next|first|second|third|fourth|destination|look for|you will (?:find|reach))\b', after, re.I):
            return True
    return False


def revision_reason(agent, context, frames, draft, suggestion):
    if draft.get('action') == 'give_up':
        return 'planned_abandonment'
    if draft.get('action') != 'explore':
        return None
    if context['rounds_remaining'] == 1:
        return 'no_observation_after_planned_move'
    now = frames[-1]
    try:
        destination = proposed_position(agent, now, draft)
    except (KeyError, TypeError, ValueError):
        rejected = sum(item.get('rejected_action', {}).get('action') == 'explore'
                       for item in context.get('feedback', []))
        if rejected >= 2:
            return 'retry_after_invalid_move'
        return None
    if suggestion and suggestion['purpose'] == 'correct_to_instruction_leg':
        theta = math.radians(suggestion['axis_heading_deg'])
        right = np.array([math.cos(theta), -math.sin(theta)])
        predicted = np.dot(np.asarray(destination)-suggestion['leg_origin_xy_m'], right)
        if abs(predicted) >= abs(suggestion['lateral_error_m']):
            return suggestion['purpose']
    tolerance = .1 * now.view['height_m']
    for start, end in zip(frames[:-2], frames[1:-1]):
        if math.dist(start.xy, now.xy) < tolerance and math.dist(end.xy, destination) < tolerance:
            return 'repeated_directed_edge'
    if (suggestion and suggestion['purpose'] == 'return_toward_observed_branch'
            and math.dist(now.xy, destination) < tolerance):
        return suggestion['purpose']
    return None


class KeyframeHistory:
    """Decision-side client decorator, also usable with frozen evaluation runtimes."""
    def __init__(self, agent, client, retrieval=True, correction=True, project_boundary=False, compare_poses=False,
                 condition_on_action=False):
        self.agent = agent
        self.client = client
        self.retrieval = retrieval
        self.correction = correction
        self.project_boundary = project_boundary
        self.condition_on_action = condition_on_action
        self.compare_poses = compare_poses
        self.aligned_legs = set()
        self.inspected_pairs = []
        self.map_ids = set()
        self.revised_rounds = set()
        dataset = 'CityNav' if agent.episode['agent_input']['dataset'] == 'CityNav' else 'AVDN'
        self.parse = import_module(dataset + '.navigation').parse_action
        self.validate = import_module(dataset + '.contracts').validate_action

    def read_action(self, record, validate=False):
        if record.get('status') == 'ok':
            try:
                action = self.parse(record['response']['text'])
                return self.validate(action) if validate else action
            except (KeyError, TypeError, ValueError):
                pass
        return {}

    def __getattr__(self, name):
        return getattr(self.client, name)

    @property
    def successful_views(self):
        return self.client.successful_views - self.map_ids

    def compare_earlier(self, context, views, original, draft):
        a = self.agent
        try:
            source = a.env.view(draft['view_id'], self.successful_views)
            region = Polygon(a.env.locate(source, draft['bbox'])['polygon_xy_m'])
        except (KeyError, TypeError, ValueError):
            return original
        frames = frame_graph(a, views[0])
        if len(frames) < 2 or not same_pose(a.main_parent(source), views[0]):
            return original
        ref = corresponding_frame(frames, region, bool(review_visits(a)))
        if ref is None:
            return original
        pair = (ref.pose, frames[-1].pose)
        if any(p == pair and r.intersection(region).area >= .65*r.union(region).area for p,r in self.inspected_pairs):
            return original
        self.inspected_pairs.append((pair, region))
        self.revised_rounds.add(a.round)
        points = list(region.exterior.coords)[:-1]
        evidence = []
        for frame in (frames[-1], ref):
            xy = np.asarray(normalized(frame.view, points))
            box = np.clip([*xy.min(axis=0), *xy.max(axis=0)], 0, 1000)
            evidence.append(dict(view_id=frame.view['view_id'], projected_box=np.round(box,1).tolist(),
                                 heading_deg=frame.heading, visit=frame.index))
        packet = dict(projections=evidence, draft=draft, instruction='The boxes reference the same ground area in '
                      'two delivered camera views. Check its identity, extent and neighboring landmarks in both. '
                      'Keep the proposed box if the second view agrees. You may zoom or refine the same physical '
                      'object from a real view; unresolved identity still requires independent review.')
        inputs = list(views)
        if ref.view['view_id'] not in {v['view_id'] for v in inputs}:
            inputs.append(ref.view)
        revised = self.client.request(dict(context, cross_view_history=packet), inputs)
        choice = self.read_action(revised, validate=True)
        accept = False
        view_id = choice.get('view_id')
        if view_id in self.successful_views and view_id in a.env.views and view_id not in a.memory_view_ids:
            if choice.get('action') == 'tool':
                accept = choice.get('tool') == 'zoom' and context['optional_tools_remaining'] > 0
            elif choice.get('action') == 'locate' and choice.get('target') == 'final':
                try:
                    proposal = Polygon(a.env.locate(a.env.views[view_id], choice['bbox'])['polygon_xy_m'])
                    iou = region.intersection(proposal).area / region.union(proposal).area
                    accept = .2 <= iou < .98 and .25 <= proposal.area / region.area <= 4
                except (KeyError, TypeError, ValueError):
                    pass
        a.event('history_cross_view', source_view=ref.view['view_id'], accepted=accept, alternative=choice.get('action'))
        return revised if accept else original

    def request(self, context, views):
        a = self.agent
        original = self.client.request(context, views)
        if self.project_boundary and context['mode'] == 'decision' and context['rounds_remaining'] > 1:
            draft = self.read_action(original, validate=True)
            if draft.get('action') == 'locate' and draft.get('target') == 'final':
                directed = untraveled_leg(a, context, views[0])
                if (directed and self.condition_on_action and not context.get('semantic_route')
                        and not passage_in_first_instruction(context.get('turns') or [])):
                    a.event('history_preserved_candidate_review', view_id=draft['view_id'])
                elif directed:
                    key = (tuple(directed['origin_xy_m']), directed['instruction_heading_deg'])
                    if key not in self.aligned_legs:
                        self.aligned_legs.add(key)
                        a.event('history_leg_progress', draft_request=self.cursor - 1, **directed)
                        return dict(original, action_source='history_geometry',
                                    response=dict(original['response'], text=json.dumps(directed['action'])))
        if (self.project_boundary and context['mode'] == 'decision' and context['rounds_remaining'] > 1
                and not any(context.get(k) for k in ('uncertain_search_prior', 'language_route_guidance',
                                                      'partial_language_route', 'semantic_route'))):
            draft = self.read_action(original, validate=True)
            if draft.get('action') == 'explore' and draft.get('mode') == 'offset':
                bounded = project_invalid_offset(a, views[0], draft)
                if bounded:
                    a.event('history_boundary_projection', draft_request=self.cursor - 1, **bounded)
                    return dict(original, action_source='history_geometry',
                                response=dict(original['response'], text=json.dumps(bounded['action'])))
        if (context['mode'] != 'decision' or len(a.memory['visits']) < 2
                or a.round in self.revised_rounds or self.cursor + 2 > self.max_requests):
            return original
        draft = self.read_action(original)
        if self.compare_poses and draft.get('action') == 'locate' and draft.get('target') == 'final':
            return self.compare_earlier(context, views, original, draft)
        if draft.get('action') not in ('explore', 'give_up'):
            return original
        main = views[0]
        frames = frame_graph(a, main)
        if len(frames) < 2:
            return original
        leg = context.get('semantic_route', {}).get('current_leg', {})
        if leg:
            query = leg['landmark']
        else:
            # Keep the last speaker-relative correction together with the destination.
            turns = context.get('turns') or []
            latest = turns[-1].get('text','') if turns else ''
            query = ' '.join(filter(None, (context['initialization']['final_target'], latest)))
        selected = retrieve(frames, query) if self.retrieval else frames[-3:-1]
        if not selected:
            return original
        suggestion = geometry_suggestion(a, frames, selected, context) if self.correction else None
        trigger = revision_reason(a, context, frames, draft, suggestion)
        if trigger is None:
            return original
        if not self.retrieval:
            if suggestion and trigger in ('retry_after_invalid_move', suggestion['purpose']):
                self.revised_rounds.add(a.round)
                repair = suggestion['optional_action']
                a.event('history_motion_repair', trigger=trigger, draft_request=self.cursor-1,
                        executed_proposal=repair)
                return dict(original, action_source='history_geometry',
                            response=dict(original['response'], text=json.dumps(repair)))
            return original
        if trigger == 'retry_after_invalid_move':
            # A catalog jump can leave the previous photo hundreds of metres away.
            # Require a visible bridge before using that old neighborhood to resolve
            # a local rejection. Class labels such as "building" alone are too broad.
            specific = words(query) - {'building','buildings','roof','pool','road','house','area','target'}
            now = frames[-1]
            refs = [Point(lm['xy_m']) for lm in context.get('named_landmarks',[])
                    if lm.get('xy_m') and words(lm.get('name','')) & specific]
            linked = any(f.area.intersection(now.area).area >= .1*now.area.area
                         or f.anchors & now.anchors or len(f.terms & specific)>=2
                         or any(now.area.covers(pt) and f.area.covers(pt) for pt in refs)
                         for f in selected)
            if not linked:
                return original
        # Keep spatial coverage across the route, including selected event frames.
        key_indices = {0, frames[-1].index, *(row.index for row in selected)}
        coverage = frames[0].area
        for prev, row in zip(frames, frames[1:]):
            if (row.area.difference(coverage).area >= .15*row.area.area or
                    abs(angle_delta(row.heading, prev.heading)) >= 25 or row.terms):
                key_indices.add(row.index)
                coverage = coverage.union(row.area)
        keys = [row for row in frames if row.index in key_indices]
        unique = {row.view['view_id']: row.view for row in keys}
        previous_map = next((v for v in views if v['source'] == 'memory_map'), None)
        map_id = previous_map['view_id'] if previous_map else f'keyframes-{self.cursor:03d}'
        overview = build_memory_view(list(unique.values()), a.trajectory, a.output/'keyframe_maps',
                                     map_id, keyframes=selected + [frames[-1]])
        self.map_ids.add(map_id)
        edges = []
        for row in selected:
            prev = frames[max(0,row.index-1)]
            edges.append(dict(view_id=row.view['view_id'], visit=row.index, xy_m=row.xy,
                              incoming_distance_m=round(math.dist(prev.xy,row.xy),2),
                              heading_deg=row.heading, incoming_turn_deg=round(angle_delta(row.heading,prev.heading),2)))
        evidence = dict(query=query, selected=edges, map_view_id=map_id, trigger=trigger,
                        draft=draft, geometry_suggestion=suggestion,
                        instruction='Reconsider the draft only if the retrieved observations support a better action. '
                        'Otherwise return the draft unchanged. If no further observation is possible, look for '
                        'an already visible destination in a delivered camera view. '
                        'Use numbered historical photos and the north-up map for route reasoning. '
                        'Gray areas have no mapped RGB. Recheck object identity in the camera. '
                        'Use current camera/tool coordinates for actions; a suggested offset is optional.')
        augmented = dict(context, keyframe_history=evidence)
        # Older views have already been delivered. The synthetic map has no action rights.
        camera_views = [v for v in views if v is not previous_map]
        self.revised_rounds.add(a.round)
        draft_index = self.cursor - 1
        revision = self.client.request(augmented, [*camera_views, pack_history(overview, selected)])
        choice = self.read_action(revision, validate=True)
        use_revision = bool(choice) and (not choice.get('view_id') or choice['view_id'] in self.successful_views)
        if draft['action'] == 'explore' and context['rounds_remaining'] > 1:
            use_revision = use_revision and choice['action'] == 'explore'
        if use_revision and choice['action'] == 'explore':
            try:
                proposed_position(a, frames[-1], choice)
            except (KeyError, TypeError, ValueError):
                use_revision = False
        if use_revision:
            # Keep the original text when the model selected the same operation.
            use_revision = ({k:v for k,v in choice.items() if k!='reason'} !=
                            {k:v for k,v in draft.items() if k!='reason'})
        if not use_revision and trigger == 'retry_after_invalid_move' and suggestion:
            repair = suggestion['optional_action']
            a.event('history_motion_repair', trigger=trigger, draft_request=draft_index,
                    revision_request=self.cursor-1, executed_proposal=repair)
            return dict(original, action_source='history_geometry',
                        response=dict(original['response'], text=json.dumps(repair)))
        a.event('history_revision', trigger=trigger, draft_request=draft_index, revision_request=self.cursor-1,
                selected_request=self.cursor-1 if use_revision else draft_index)
        return revision if use_revision else original


def enable_history(agent, mode):
    mode = history_policy(mode)
    if mode == 'off':
        return agent
    components = {'retrieval', 'correction'} if mode == 'keyframe' else set(mode.split('+'))
    if 'reference_extent_retrieval' in components:
        if not hasattr(agent, 'reference_history'):
            raise ValueError('Reference-extent retrieval requires the CityNav public landmark catalog')
        agent.reference_history = True
        agent.reference_recovery = 'branch_correction' in components
    if components.intersection(RETRIEVAL_VARIANTS[1:]):
        from navcore.history_route_map import LandmarkMemory, source_constraint
        phase_sensitive = 'route_phase_retrieval' in components
        require_support = 'corroborated_retrieval' in components
        deferred = phase_sensitive or require_support or bool(components & {'transition_retrieval','reference_extent_retrieval'})
        landmarks = LandmarkMemory(agent, defer_until_history=deferred,
                                   wait_for_route_search=phase_sensitive, require_support=require_support)
        if 'conditional_landmark_retrieval' not in components or source_constraint(landmarks.cues, agent.episode['agent_input']['turns']):
            agent.history_landmarks = landmarks
        components.add('retrieval')
    raw_client = agent.model
    if 'view_registration' in components:
        from .history_registration import RegisteredHistory
        raw_client = agent.model = RegisteredHistory(agent, raw_client)
    if 'instance_registration' in components:
        from navcore.history_registration import CorrespondenceHistory
        raw_client = agent.model = CorrespondenceHistory(agent, raw_client)
    conditioned = bool(components.intersection({'action_conditioned_correction', 'retained_scan_correction',
                                                'branch_correction', 'ongoing_correction'}))
    course_search = bool(components.intersection({'course_frontier', 'mapped_course_frontier', 'ongoing_correction'}))
    if components.intersection({'branch_correction','resume_search'}) or course_search:
        from .history_course import (
            CourseProbe,
            MappedCourseProbe,
            resume_abandoned,
            route_controller,
        )
        if components.intersection({'branch_correction','resume_search'}):
            agent.history_resume = lambda: resume_abandoned(agent)
        if components.intersection({'branch_correction','ongoing_correction'}) and not route_controller(agent):
            components.add('motion_correction')
        if course_search and route_controller(agent):
            components.add('reviewed_frontier')
    if components.intersection(SECTOR_VARIANTS) and hasattr(agent, 'enable_sector_search'):
        agent.enable_sector_search(use_coverage='sector_scan' in components)
    if components.intersection(COVERAGE_CORRECTIONS):
        # Geometry-defined controllers already enforce the public route. Only their
        # uncertain search phase admits an alternate camera. Unguided exploration
        # can revise its next physical movement directly from the observed trajectory.
        constrained = any(getattr(agent, key, None) for key in ('language_route','ray','search_prior','legs'))
        if constrained:
            if getattr(agent, 'search_prior', None) and hasattr(agent, 'enable_sector_search'):
                if 'retained_scan_correction' in components:
                    agent.enable_sector_search(use_coverage=True, exploration_only=True, retain_first=True)
                elif conditioned:
                    agent.enable_sector_search(use_coverage=True, exploration_only=True)
                else:
                    agent.enable_sector_search(use_coverage=True)
        else:
            components.add('motion_correction')
    if 'motion_correction' in components:
        from navcore.history_search import ObservationMotion
        components.add('correction')
        agent.history_motion = ObservationMotion(agent)
    if 'route_correction' in components:
        components.add('correction')
        if hasattr(agent, 'make_route_motion'):
            agent.history_motion = agent.make_route_motion()
    if mode != 'keyframe' and 'retrieval' in components:
        from navcore.history_search import revisit
        agent.history_revisit = lambda: revisit(agent, raw_client)
    if components & {'retrieval', 'correction'}:
        agent.model = KeyframeHistory(agent, raw_client, 'retrieval' in components, 'correction' in components,
                                      project_boundary=mode != 'keyframe' and 'correction' in components,
                                      compare_poses=mode != 'keyframe' and 'retrieval' in components,
                                      condition_on_action=conditioned)
    witnessed_map = components & {'witness_retrieval', 'transition_retrieval', 'corroborated_retrieval', 'route_phase_retrieval',
                                 'bearing_retrieval', 'referent_retrieval', 'referent_sham', 'reference_extent_retrieval'}
    if 'map_retrieval' in components or witnessed_map:
        from .history_route_map import RouteMapHistory
        agent.model = RouteMapHistory(agent, agent.model, raw_client, require_witness=bool(witnessed_map))
    if 'bearing_retrieval' in components:
        from navcore.history_course import BearingHistory
        agent.model = BearingHistory(agent, agent.model)
    if components & {'referent_retrieval', 'referent_sham'}:
        from navcore.history_registration import ReferentHistory
        agent.model = ReferentHistory(agent, agent.model, raw_client, apply_choices='referent_sham' not in components)
    if components.intersection({'lookahead_frontier', 'reviewed_frontier'}):
        components.add('frontier')
    if components & {'temporal_recall', 'context_recall', 'dispute_recall'}:
        components.add('recall')
    if components & {'recall', 'frontier'}:
        from .history_search import SearchHistory
        agent.model = SearchHistory(agent, agent.model, raw_client, components)
    if 'lookahead_frontier' in components:
        from navcore.history_course import LookaheadHistory
        agent.model = agent.history_lookahead = LookaheadHistory(agent, agent.model, raw_client)
    if course_search and 'reviewed_frontier' not in components:
        probe = MappedCourseProbe if 'mapped_course_frontier' in components else CourseProbe
        agent.model = agent.history_lookahead = probe(agent, agent.model, raw_client)
    if 'information_frontier' in components:
        from navcore.history_course import InformationProbe
        agent.model = agent.history_lookahead = InformationProbe(agent, agent.model, raw_client)
    return agent
