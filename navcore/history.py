"""Instruction-conditioned retrieval over delivered views and executed poses."""
import math
import json
from importlib import import_module
import re
from dataclasses import dataclass

import numpy as np
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from .geometry import bearing, box_points, offset, project, rect_corners
from .mosaic import build_memory_view, pack_history


def angle_delta(a, b):
    return (a - b + 180) % 360 - 180


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - {
        "the", "and", "with", "from", "that", "this", "then", "towards", "near",
        "to", "of", "in", "on", "a", "at", "it", "is", "you", "your", "there"}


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
    def __init__(self, agent, client):
        self.agent = agent
        self.client = client
        self.map_ids = set()
        self.revised_rounds = set()
        dataset = 'CityNav' if agent.episode['agent_input']['dataset'] == 'CityNav' else 'AVDN'
        self.parse = import_module(dataset + '.tools.llm').parse_action
        self.validate = import_module(dataset + '.agent.contracts').validate_action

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

    def request(self, context, views):
        a = self.agent
        original = self.client.request(context, views)
        if (context['mode'] != 'decision' or len(a.memory['visits']) < 2
                or a.round in self.revised_rounds or self.cursor + 2 > self.max_requests):
            return original
        draft = self.read_action(original)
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
        selected = retrieve(frames, query)
        if not selected:
            return original
        suggestion = geometry_suggestion(a, frames, selected, context)
        trigger = revision_reason(a, context, frames, draft, suggestion)
        if trigger is None:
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
        try:
            revision = self.client.request(augmented, [*camera_views, pack_history(overview, selected)])
        except RuntimeError as exc:
            if str(exc) not in ('budget_limit', 'pricing_configuration_limit'):
                raise
            a.event('history_revision_skipped', trigger=trigger, reason=str(exc), draft_request=draft_index)
            return original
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
    if mode == 'keyframe':
        agent.model = KeyframeHistory(agent, agent.model)
    elif mode != 'off':
        raise ValueError('Unknown history policy: ' + str(mode))
    return agent
