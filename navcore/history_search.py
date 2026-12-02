"""Recall observed regions, recover branches and select a search pose."""
import json
import math
import re

import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .geometry import (
    bearing,
    box_points,
    normalized,
    offset,
    project,
    rect_corners,
    world,
)
from .history import (
    angle_delta,
    frame_graph,
    proposed_position,
    retrieve,
    review_visits,
    same_pose,
    words,
)
from .target_evidence import COLORS, collect, overlap, search_tiles


def visibility(points, xy, heading, width, height):
    """Central observations receive more weight than observations at the edge of a camera."""
    yaw = math.radians(heading)
    dx, dy = (points - xy).T
    u = 2 * (math.cos(yaw) * dx - math.sin(yaw) * dy) / width
    v = 2 * (math.sin(yaw) * dx + math.cos(yaw) * dy) / height
    radius = np.maximum(np.abs(u), np.abs(v))
    return np.where(radius <= 1, 1 - .5 * radius**2, 0.)


def observed_cameras(agent):
    cameras = {}
    for visit in agent.memory['visits']:
        view = agent.env.views[visit['view_id']]
        if view['view_id'] in agent.allowed and view['source'] == 'main':
            pose = tuple(round(x, 4) for corner in view['world_corners_xy_m'] for x in corner)
            cameras[pose] = (visit['xy_m'], visit['heading_deg'], view['width_m'], view['height_m'])
    return list(cameras.values())


class ObservationMotion:
    def __init__(self, agent):
        self.agent = agent
        self.changes = 0
        self.completed_slots = set()

    def choose(self, choices, center, source, require_review=False):
        """Index zero is the controller's nominal executable step; only compare reachable cameras."""
        a = self.agent
        if self.changes >= 2 or len(choices) < 2 or a.round + 1 >= a.max_rounds:
            return 0
        visits = review_visits(a)
        if require_review and not visits:
            return 0
        cameras = observed_cameras(a)
        if len(cameras) < 2:
            return 0
        width, height = a.env.spec['main_width_m'], a.env.spec['main_height_m']
        # Integrate over the same physical quadrature points for every action.
        radius = max(math.dist(xy, a.position) for xy, _ in choices) + math.hypot(width, height) / 2
        n = math.ceil(radius / (min(width, height) / 12))
        axis = np.arange(-n, n + 1) * (min(width, height) / 12)
        x, y = np.meshgrid(axis + a.position[0], axis + a.position[1])
        points = np.column_stack((x.ravel(), y.ravel()))
        raster = np.asarray(project(a.env.spec['world_to_raster'], points))
        points = points[((raster >= 0) & (raster < a.env.spec['image_size'])).all(axis=1)]
        if not len(points):
            return 0
        mass = np.exp(-.5 * np.sum(((points - center) / height)**2, axis=1))
        for camera in cameras:
            mass *= 1 - .65 * visibility(points, *camera)
        # Reject only the reviewed object's neighborhood. Uncertain regions retain value for reobservation.
        reviewed = set()
        for visit in reversed(visits):
            region = visit['polygon']
            xy = list(region.centroid.coords)[0]
            key = tuple(round(v / (.1 * height)) for v in xy)
            if key in reviewed:
                continue
            reviewed.add(key)
            scale = max(.1 * height, math.sqrt(region.area) / 2)
            local = np.exp(-.5 * np.sum(((points - xy) / scale)**2, axis=1))
            mass *= 1 + (-.9 if visit['verdict'] == 'reject' else .5) * local
        gains = []
        for xy, heading in choices:
            try:
                a.env.check_position(xy)
            except ValueError:
                gains.append(-1.)
                continue
            gains.append(float(mass @ visibility(points, xy, heading, width, height)))
        best = int(np.argmax(gains))
        if not best or gains[best] <= max(1e-9, 1.15 * gains[0]):
            return 0
        self.changes += 1
        a.event('history_executable_motion', controller=source, observed_poses=len(cameras),
                reviewed_regions=len(reviewed), nominal_xy_m=list(choices[0][0]), selected_xy_m=list(choices[best][0]),
                nominal_visible_mass=round(gains[0], 4), selected_visible_mass=round(gains[best], 4))
        return best

    def free_step(self, xy, heading, height):
        a = self.agent
        distance = math.dist(a.position, xy)
        if distance > height or distance < .1 * height:
            return xy, heading
        choices = [(xy, heading)]
        for turn in (-45, 45, -90, 90, 180):
            choices.append(offset(a.position, heading, turn, min(.65, distance / height), height))
        return choices[self.choose(choices, xy, 'free_exploration', require_review=True)]

    def spiral_slot(self, center, offsets, index, maximum, heading):
        a = self.agent
        default = [center[k] + offsets[index % len(offsets)][k] for k in (0, 1)]
        distance = math.dist(a.position, default)
        fraction = min(1., maximum / distance) if distance else 1.
        nominal = [a.position[k] + fraction * (default[k] - a.position[k]) for k in (0, 1)]
        choices, slots = [(nominal, heading)], [index]
        for slot in range(index + 1, index + len(offsets)):
            if slot in self.completed_slots:
                continue
            xy = [center[k] + offsets[slot % len(offsets)][k] for k in (0, 1)]
            if .1 * maximum < math.dist(a.position, xy) <= maximum:
                choices.append((xy, heading))
                slots.append(slot)
        return slots[self.choose(choices, center, 'uncertain_search')]

    def reached(self, slot, index):
        self.completed_slots.add(slot)
        while index in self.completed_slots:
            self.completed_slots.remove(index)
            index += 1
        return index


def image_box(view, region):
    points = np.asarray(normalized(view, list(region.exterior.coords)[:-1]))
    return np.round(np.clip([*points.min(axis=0), *points.max(axis=0)], 0, 1000), 1).tolist()


def archived_windows(agent, frames, reviews):
    """Favor registered objects and unexamined ground, then choose spatially complementary views."""
    target = agent.observation_target()
    query = target + ' ' + agent.episode['agent_input']['instruction_raw']
    colors = words(target.lower().replace('grey', 'gray')) & COLORS.keys()
    chosen = retrieve(frames, query, limit=3) if len(frames) > 1 else []
    unique = {f.pose: f for f in [frames[0], *chosen, frames[-1]]}
    inspected = unary_union([r['polygon'] for r in reviews])
    proposals = []
    for frame in unique.values():
        view = frame.view
        if view['view_id'] not in agent.allowed:
            continue
        options = []
        for row in collect(agent, scene=view):
            if row['backend'] != 'visual_proposal':
                options.append((row['footprint'], 'registered_object', 1. + max(0., row['weight'])))
        for tile in search_tiles(view, colors, {}):
            region = Polygon(world(view, box_points(tile['box'])))
            options.append((region, 'search_area', .65))
        for region, kind, prior in options:
            if region.area <= 0:
                continue
            visible = frame.area.intersection(region)
            remaining = visible.difference(inspected).area / region.area
            if remaining < (.65 if kind == 'registered_object' else .5):
                continue
            proposals.append((prior * remaining, frame, region, kind))
    selected = []
    views = set()
    while proposals and len(selected) < 5:
        def gain(item):
            score, frame, region, _ = item
            overlap = max((region.intersection(r).area / region.union(r).area for _, _, r, _ in selected), default=0.)
            return score * (1 - overlap) * (1 if frame.pose not in views else .7)
        available = [p for p in proposals if p[1].pose in views or len(views) < 2]
        if not available:
            break
        best = max(available, key=gain)
        if gain(best) < .2:
            break
        selected.append(best)
        views.add(best[1].pose)
        proposals.remove(best)
    return selected


def revisit(agent, client):
    """Read the residual archive once, before an unresolved run closes, within the native request allowance."""
    fallback = agent.termination
    if (agent.final is not None or fallback not in ('give_up','step_limit','interface_error','invalid_review_limit')
            or client.cursor + 4 > client.max_requests or agent.current_main is None):
        return
    if (getattr(agent, 'legs', None) and agent.phase != len(agent.legs)-1
            or getattr(agent, 'search_prior', None) and not agent.prior_area_reached
            or getattr(agent, 'ray', None) and not agent.ray_ready):
        return
    if any(e['kind'] == 'model_response' and e['status'] != 'ok' for e in agent.events[-6:]):
        return
    frames = frame_graph(agent, agent.current_main)
    reviews = review_visits(agent)
    if not frames or len(frames) == 1 and not reviews:
        return
    regions = archived_windows(agent, frames, reviews)
    if not regions:
        return
    scenes = {f.view['view_id']: f for _, f, _, _ in regions}
    evidence = []
    for ident, f in scenes.items():
        regions_here = [dict(type=kind, bbox=image_box(f.view, area)) for _, frm, area, kind in regions if frm is f]
        earlier = [v for v in reviews if f.area.covers(v['polygon'].centroid)]
        evidence.append(dict(view_id=ident, visit=f.index, heading_deg=f.heading, xy_m=f.xy, windows=regions_here,
                             previously_inspected=[image_box(f.view,v['polygon']) for v in earlier[-4:]]))
    feedback = [dict(keyframe_archive=evidence, instruction=
        'Compare the saved camera images with the complete route and final referring expression. The search areas '
        'show ground that earlier checks did not resolve. A window is not the target box. Look for a different '
        'visually grounded candidate, using shape and nearby landmarks. Propose locate final in one supplied '
        'camera with a box fitted to the described target, or give_up if the evidence does not support a new candidate.')]
    context = agent.request_context('decision', feedback, agent.max_tools, None, agent.current_main)
    response = client.request(context, [f.view for f in scenes.values()])
    agent.event('history_archive_read', request=client.cursor-1, views=list(scenes), regions=len(regions),
                status=response['status'])
    if response['status'] != 'ok':
        return
    try:
        action = agent.validate_action(agent.parse_action(response['response']['text']))
        if action['action'] != 'locate' or action.get('target') != 'final':
            return
        frame = scenes[action['view_id']]
        candidate = agent.env.locate(frame.view, action['bbox'])
        region = Polygon(candidate['polygon_xy_m'])
    except (ValueError, TypeError, KeyError):
        return
    if not any(area.covers(region.centroid) for _, frm, area, _ in regions if frm is frame):
        return
    if any(region.intersection(v['polygon']).area / region.union(v['polygon']).area >= .65 for v in reviews):
        return
    agent.event('candidate', target='final', candidate=candidate, reason=action['reason'], origin='history_archive')
    agent.termination = None
    agent.archive_review = True
    try:
        agent.review(action, frame.view, candidate)
    finally:
        agent.archive_review = False
        if agent.termination is None:
            agent.termination = fallback


SPATIAL_RELATION = re.compile(
    r'\b(?:next to|adjacent to|across from|in front of|left of|right of|close to|'
    r'near|beside|between|opposite|behind|beyond|after|before|past)\s+\S+', re.I
)


def needs_surroundings(target):
    """A wider crop can resolve a referring relation to the surroundings named in the goal."""
    return bool(SPATIAL_RELATION.search(target))


def pixel_bounds(source, points):
    xy = np.asarray(project(np.linalg.inv(source['pixel_to_world']), points))
    return np.r_[xy.min(axis=0), xy.max(axis=0)]


def context_window(source, region, closeup, neighbors):
    """Bracket the old closeup and its parent, retaining nearby observed reference objects."""
    size = np.asarray(source['image_size'])
    native = min(size)
    box = pixel_bounds(source, list(region.exterior.coords))
    if (box[:2] < 0).any() or (box[2:] > size - 1).any():
        return None
    detail = pixel_bounds(source, closeup['world_corners_xy_m'])
    fine = max(detail[2:] - detail[:2])
    side = math.ceil(max(math.sqrt(fine * native), 1.4 * max(box[2:] - box[:2])))
    limit = math.floor(.85 * native)
    if side > limit or side < 1.2 * fine:
        return None
    extent = box.copy()
    retained = []
    for name, shape in neighbors:
        bounds = pixel_bounds(source, list(shape.exterior.coords))
        if (bounds[:2] < 0).any() or (bounds[2:] > size - 1).any():
            continue
        span = np.r_[np.minimum(extent[:2], bounds[:2]), np.maximum(extent[2:], bounds[2:])]
        needed = math.ceil(1.12 * max(span[2:] - span[:2]))
        if needed <= limit:
            extent, side = span, max(side, needed)
            retained.append(name)
            if len(retained) == 2:
                break
    origin = np.clip(np.floor((extent[:2] + extent[2:] - side) / 2), 0, size - side).astype(int)
    crop = [*origin.tolist(), *(origin + side).tolist()]
    with Image.open(source['valid_mask_path']) as mask:
        if mask.convert('L').crop(crop).getextrema()[0] < 128:
            return None
    projected = np.round((box - np.tile(origin, 2)) / (side - 1) * 1000, 1).tolist()
    return dict(crop_pixels=crop, candidate_box=projected, references=retained)


def observed_neighbors(agent, visit, region):
    """Use detector observations that predate the original review."""
    source = visit['pose']
    pool = []
    for event in reversed(agent.events[:visit['index']]):
        if (event['kind'] != 'tool' or event['input'].get('view_id') != source['view_id']
                or event['output'].get('status') != 'ok'):
            continue
        reference = event.get('origin') == 'history_landmark'
        name = event['input'].get('query') or 'neighbor'
        for item in event['output'].get('candidates', []):
            shape = Polygon(world(source, box_points(item['bbox'])))
            if shape.area and region.intersection(shape).area < .25 * min(region.area, shape.area):
                pool.append((not reference, region.distance(shape), name, shape))
    distinct = []
    for _, _, name, shape in sorted(pool, key=lambda x: x[:2]):
        if all(overlap(shape, old) < .4 for _, old in distinct):
            distinct.append((name, shape))
    return distinct


class ReviewContext:
    def __init__(self, agent):
        self.agent = agent
        self.used = []

    def retrieve(self, context, views):
        a = self.agent
        candidate = context.get('candidate') or {}
        if (candidate.get('target') != 'final' or len(views) != 2 or len(self.used) >= 2 or
                views[0]['source'] != 'main' or views[1]['source'] != 'mandatory_review'):
            return context, views
        region = Polygon(candidate['polygon_xy_m'])
        if any(overlap(region, previous) >= .5 for previous in self.used):
            return context, views
        choices = []
        for visit in review_visits(a):
            source = visit['pose']
            if (overlap(region, visit['polygon']) < .5 or source['view_id'] not in a.allowed or
                    visit['closeup'] not in a.allowed):
                continue
            closeup = a.env.views[visit['closeup']]
            window = context_window(source, region, closeup, observed_neighbors(a, visit, region))
            if window:
                side = window['crop_pixels'][2] - window['crop_pixels'][0]
                score = (len(window['references']), not same_pose(source, views[0]), -side, visit['index'])
                choices.append((score, visit, window))
        if not choices:
            return context, views
        _, visit, window = max(choices, key=lambda x: x[0])
        self.used.append(region)
        source = visit['pose']
        ident = f'historical-surroundings-{len(self.used):02d}'
        path = a.output / 'history_context' / (ident + '.png')
        path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source.get('unmarked_image_path', source['image_path'])) as original:
            crop = original.convert('RGB').crop(window['crop_pixels'])
        crop.save(path)
        memory = dict(view_id=ident, image_path=str(path), image_size=list(crop.size),
                      source='historical_context', parent_id=source['view_id'],
                      image_up_heading_deg=source['image_up_heading_deg'])
        a.memory_view_ids.add(ident)
        packet = dict(view_id=ident, observed_camera=source['view_id'], candidate_box=window['candidate_box'],
                      instruction='The extra image shows the previously observed surroundings at an intermediate '
                      'scale. Check the proposed object and its relation to nearby features in these pixels. '
                      'Give your own verdict. A confirmed box must use one of the two current review views.')
        a.event('history_review_context', historical_camera=source['view_id'], historical_review=visit['closeup'],
                historical_round=visit['round'], memory_view=ident, **window)
        return dict(context, feedback=[*context.get('feedback', []), dict(historical_surroundings=packet)]), [*views, memory]


def past_view(agent, main, visits, already_read):
    """Select a delivered camera with unresolved hypotheses that it frames better than the current camera."""
    from .target_evidence import collect
    current = Polygon(main['world_corners_xy_m'])
    groups = {}
    for row in collect(agent):
        view, region = row['view'], row['footprint']
        if view['view_id'] in already_read or same_pose(view, main):
            continue
        prior = matching_reviews(region, visits)
        if prior and max((v for _, v in prior), key=lambda v: v['index'])['verdict'] == 'reject':
            continue
        if row['backend'] == 'visual_proposal' and not prior:
            continue
        center = region.centroid
        footprint = Polygon(view['world_corners_xy_m'])
        old_margin = center.distance(footprint.boundary) / view['height_m']
        if not footprint.covers(center):
            continue
        if current.covers(center):
            gain = old_margin - center.distance(current.boundary) / main['height_m']
            if gain < .12:
                continue
        else:
            gain = .5 + old_margin
        utility = (.4 + max(0., row['weight'])) * (1 + gain) + .3 * bool(prior)
        entry = dict(bbox=[round(x, 2) for x in row['box']], distinct_poses=row['observations'],
                     previous_uncertainty=bool(prior))
        groups.setdefault(view['view_id'], []).append((utility, entry))
    if not groups:
        return None
    for rows in groups.values():
        rows.sort(key=lambda pair: pair[0], reverse=True)
    key = max(groups, key=lambda k: sum(val / (i+1) for i, (val, _) in enumerate(groups[k][:3])))
    return agent.env.views[key], [v for _, v in groups[key][:3]]


def similar_region(a, b):
    return a.intersection(b).area / a.union(b).area


def matching_reviews(region, visits):
    """A strict threshold on uncertainty allows a freshly tightened box to be reviewed."""
    matches = []
    for visit in visits:
        iou = similar_region(region, visit['polygon'])
        if iou >= (.55 if visit['verdict'] == 'reject' else .7):
            matches.append((iou, visit))
    return sorted(matches, key=lambda v: (v[0], v[1]['index']), reverse=True)


def informative_recall(main, matches, trajectory):
    if not matches:
        return False
    overlap, strongest = matches[0]
    if not same_pose(main, strongest['pose']):
        # A new pose is itself new evidence. Only repeated objections from independent cameras transfer.
        poses = {v['pose']['view_id'] for _, v in matches}
        return len(poses) >= 2 and any(not same_pose(strongest['pose'], v['pose']) for _, v in matches)
    moved = any(math.dist(p['xy_m'], trajectory[0]['xy_m']) >= .25 * main['height_m'] for p in trajectory[1:])
    repeated = len({v['round'] for _, v in matches}) >= 2
    # A near-identical box at the initial pose after a single review adds no spatial comparison.
    return overlap < .9 or moved or repeated


def dispute_changed(main, matches, events):
    """Measure motion after the matched objection, including a departure and return to the same view."""
    if not matches:
        return False
    matched = matches[0][1]
    origin = Polygon(matched['pose']['world_corners_xy_m']).centroid.coords[0]
    since_review = [dict(xy_m=origin), *(e for e in events[matched['index'] + 1:] if e['kind'] == 'move')]
    return informative_recall(main, matches, since_review)


def next_view(agent, main, local):
    """Trade new coverage against retention of unresolved regions and repeated exposure to rejected regions."""
    frames = frame_graph(agent, main)
    if not frames:
        return None
    bounds = Polygon(project(np.linalg.inv(agent.env.spec['world_to_raster']),
                             box_points([0, 0, *agent.env.spec['image_size']])))
    seen = unary_union([f.area for f in frames])
    recent = []
    for visit in reversed(local):
        if not any(similar_region(visit['polygon'], newer['polygon']) >= .65 for newer in recent):
            recent.append(visit)
        if len(recent) == 4:
            break
    disputed = unary_union([v['polygon'] for v in recent])
    uncertain = unary_union([v['polygon'] for v in recent if v['verdict'] == 'uncertain'])
    rejected = unary_union([v['polygon'] for v in recent if v['verdict'] == 'reject'])
    height, width = main['height_m'], main['width_m']
    current = frames[-1]
    forward = agent.episode['initialization'].get('direction')
    turns = [0, -45, 45, -90, 90, -135, 135, 180]
    if forward is not None:
        turns.insert(0, angle_delta(forward, current.heading))
    center = disputed.centroid
    turns.insert(0, angle_delta(bearing(current.xy, [center.x, center.y], current.heading), current.heading))
    best = None
    for turn in dict.fromkeys(round(v, 3) for v in turns):
        for step in (.35, .55, .75):
            xy, heading = offset(current.xy, current.heading, turn, step, height)
            try:
                agent.env.check_position(xy)
            except ValueError:
                continue
            window = Polygon(rect_corners(xy, heading, width, height))
            valid = window.intersection(bounds)
            novelty = valid.difference(seen).area / window.area
            retention = valid.intersection(uncertain).area / uncertain.area if uncertain.area else 0.
            repeated = valid.intersection(rejected).area / rejected.area if rejected.area else 0.
            if novelty < .12 or valid.area < .5 * window.area or uncertain.area and retention < .25:
                continue
            alignment = math.cos(math.radians(angle_delta(heading, forward))) if forward is not None else 0
            utility = novelty + .6 * retention - .45 * repeated + .25 * alignment - .1 * step
            if best is None or utility > best[0]:
                action = dict(action='explore', mode='offset', turn_deg=turn, step_scale=step,
                              reason='Reobserve the unresolved neighborhood with new surrounding ground in view.')
                best = utility, dict(action=action, new_fraction=round(novelty, 4),
                                     retained_fraction=round(retention, 4), rejected_fraction=round(repeated, 4),
                                     has_uncertain_region=bool(uncertain.area), proposed_xy_m=xy)
    return best[1] if best else None


class SearchHistory:
    def __init__(self, agent, policy, raw_client, components):
        self.agent, self.policy, self.raw = agent, policy, raw_client
        self.components = components
        self.recalled = set()
        self.read_reviews = set()
        self.recalled_regions = []
        self.moved = set()
        self.archives_read = set()
        self.pending_frontier_review = None
        self.review_context = None
        if components & {'context_recall', 'dispute_recall'}:
            if 'context_recall' in components or needs_surroundings(agent.episode['initialization']['final_target']):
                self.review_context = ReviewContext(agent)

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def action(self, record):
        if record.get('status') == 'ok':
            try:
                return self.agent.validate_action(self.agent.parse_action(record['response']['text']))
            except (TypeError, KeyError, ValueError):
                pass
        return {}

    def region(self, draft):
        if draft.get('action') != 'locate' or draft.get('target') != 'final':
            return None
        try:
            env = self.agent.env
            view = env.view(draft['view_id'], self.successful_views)
            return Polygon(env.locate(view, draft['bbox'])['polygon_xy_m'])
        except (TypeError, KeyError, ValueError):
            return None

    def recall_context(self, main, region, matches, visits):
        a = self.agent
        if 'dispute_recall' in self.components:
            return {} if dispute_changed(main, matches, a.events) else None
        if 'temporal_recall' not in self.components:
            return {} if informative_recall(main, matches, a.trajectory) else None
        from .target_evidence import collect
        if len(self.recalled_regions) >= 2:
            return None
        last = max((v for _, v in matches), key=lambda v: v['index'])
        def new_motion(start, pose):
            xy = np.mean(pose['world_corners_xy_m'], axis=0)
            heading = pose['image_up_heading_deg']
            return any(e['kind'] == 'move' and (math.dist(e['xy_m'], xy) >= .25*main['height_m'] or
                       abs(angle_delta(e['heading_deg'], heading)) >= 35) for e in a.events[start + 1:])
        for old_region, pose, index in self.recalled_regions:
            if similar_region(old_region, region) >= .65 and same_pose(pose, main) and not new_motion(index, pose):
                return None
        moved = new_motion(last['index'], last['pose'])
        repeated = len({v['round'] for _, v in matches}) >= 2
        rivals = []
        for row in collect(a, main):
            if row['backend'] == 'visual_proposal' or similar_region(region, row['footprint']) >= .4:
                continue
            if matching_reviews(row['footprint'], visits):
                continue
            rivals.append(dict(view_id=main['view_id'], bbox=row['box'], observed_poses=row['observations']))
            if len(rivals) == 2:
                break
        if not moved and not repeated and (not rivals or matches[0][0] >= .9):
            return None
        self.recalled_regions.append((region, main, len(a.events)-1))
        return dict(moved_since_matching_review=moved, other_observed_instances=rivals,
                    comparison='Compare the visual objection in the old close-up against observable features of '
                    'the draft and any listed alternatives. Keep the draft if the earlier objection is unresolved '
                    'or request a new zoom. A different final proposal requires native independent review.')

    def needs_frontier_review(self, main, region, visits):
        if 'reviewed_frontier' not in self.components or region is None:
            return False
        a = self.agent
        pending = self.pending_frontier_review
        if (pending and a.round == pending['round']+1 and same_pose(main,pending['main'])
                and similar_region(region,pending['region']) >= .7):
            for _, review in matching_reviews(region, visits):
                if (review['index'] <= pending['event'] or review['round'] != pending['round'] or
                        similar_region(review['polygon'],pending['region']) < .9):
                    continue
                new_evidence = any(e['kind']=='target_comparison' or e['kind']=='tool' and
                                   e.get('input',{}).get('tool')=='zoom' for e in a.events[review['index']+1:])
                if not new_evidence:
                    a.event('history_frontier_review_reused', reservation=pending['event'],
                            review=review['index'], verdict=review['verdict'], footprint=list(region.exterior.coords)[:-1])
                    return False
        self.pending_frontier_review = dict(round=a.round, main=main, region=region, event=len(a.events))
        a.event('history_frontier_review_first', camera=main['view_id'], footprint=list(region.exterior.coords)[:-1])
        return True

    def reread(self, context, views, draft, visits, original, region):
        choice = past_view(self.agent, views[0], visits, self.archives_read)
        if choice is None:
            return None
        if self.needs_frontier_review(views[0],region,visits):
            return original
        historical, regions = choice
        ident = historical['view_id']
        self.archives_read.add(ident)
        evidence = dict(view_id=ident, candidate_regions=regions, draft=draft['action'],
                        instruction='Compare the original earlier camera view with the current view. '
                                    'It contains ground regions no longer clearly visible here. '
                                    'Verify the full referring description including neighboring landmarks. '
                                    'A region is a search cue only. You may zoom the earlier camera, or propose a '
                                    'final box in a real camera for independent review. Keep exploring if unresolved.')
        inputs = list(views)
        if ident not in {v['view_id'] for v in inputs}:
            inputs.append(historical)
        revision = self.raw.request(dict(context, historical_view_search=evidence), inputs)
        action = self.action(revision)
        view_id = action.get('view_id')
        valid = (view_id in self.successful_views and view_id in self.agent.env.views
                 and view_id not in self.agent.memory_view_ids)
        accept = valid and ((action.get('action') == 'locate' and action.get('target') == 'final')
                            or (action.get('action') == 'tool' and action.get('tool') == 'zoom'
                                and view_id == ident and context['optional_tools_remaining'] > 0))
        self.agent.event('history_view_search', historical_view=ident, regions=len(regions),
                         alternative=action.get('action'), accepted=accept)
        return revision if accept else None

    def request(self, context, views):
        if self.review_context is not None and context['mode'] == 'review':
            context, views = self.review_context.retrieve(context, views)
        original = self.policy.request(context, views)
        a = self.agent
        if (context['mode'] != 'decision' or self.cursor + 2 > self.max_requests
                or getattr(a, 'legs', None) and a.phase != len(a.legs) - 1):
            return original
        draft = self.action(original)
        if draft.get('action') not in ('locate', 'give_up', 'explore'):
            return original
        visits = review_visits(a)
        main = views[0]
        region = self.region(draft)
        matches = matching_reviews(region, visits) if region is not None else []
        late_search = context['rounds_remaining'] <= 3 and (draft.get('action') == 'explore' or bool(matches))
        if ('frontier' in self.components and len(self.archives_read) < 2 and len(a.memory['visits']) >= 2
                and (draft.get('action') == 'give_up' or late_search)):
            revised = self.reread(context, views, draft, visits, original, region)
            if revised is not None:
                return revised
        if not visits or self.cursor + 2 > self.max_requests:
            return original
        # Let a real new crop or comparison inform an independent review before intervening.
        new_crop = matches and any(e['kind'] == 'target_comparison' or e['kind'] == 'tool'
                                   and e.get('input', {}).get('tool') == 'zoom'
                                   for e in a.events[max(v['index'] for _, v in matches)+1:])
        if (matches and 'recall' in self.components and not new_crop and a.round not in self.recalled
                and (main['view_id'], matches[0][1]['index']) not in self.read_reviews
                and (extra := self.recall_context(main, region, matches, visits)) is not None):
            self.recalled.add(a.round)
            iou, ref = matches[0]
            self.read_reviews.add((main['view_id'], ref['index']))
            notes = dict(previous_verdict=ref['verdict'], previous_round=ref['round'] + 1,
                         previous_reason=ref['reason'], ground_iou=round(iou, 3),
                         proposed_action=draft, **extra,
                         instruction='This ground region was reviewed before. Inspect the recorded objection. '
                                     'Seek a different observation or a different region if it still applies. '
                                     'Keep the proposal if new visible evidence resolves it. Use real view coordinates.')
            inputs = list(views)
            closeup = a.env.views.get(ref['closeup'])
            if closeup and closeup['view_id'] not in {v['view_id'] for v in inputs}:
                notes['prior_closeup'] = closeup['view_id']
                inputs.append(closeup)
            revised = self.raw.request(dict(context, spatial_review_history=notes), inputs)
            choice = self.action(revised)
            view_id = choice.get('view_id')
            valid = bool(choice) and choice['action'] != 'give_up' and (not view_id or (
                view_id in self.successful_views and view_id in a.env.views and view_id not in a.memory_view_ids))
            if choice.get('action') == 'tool':
                valid = valid and context['optional_tools_remaining'] > 0
            if 'temporal_recall' in self.components:
                alternative = self.region(choice)
                valid = valid and ((alternative is not None and similar_region(region, alternative) < .9)
                                   or (choice.get('action') == 'tool' and choice.get('tool') == 'zoom'))
            a.event('history_review_recall', source_round=ref['round'], ground_iou=round(iou, 3),
                    previous_verdict=ref['verdict'], alternative=choice.get('action'), accepted=valid,
                    **({'moved_since_matching_review':extra['moved_since_matching_review'],
                        'other_observed_instances':len(extra['other_observed_instances'])} if extra else {}))
            if valid:
                original, draft = revised, choice
                region = self.region(draft)
                matches = matching_reviews(region, visits) if region is not None else []
        if ('frontier' not in self.components or a.round in self.moved or context['rounds_remaining'] <= 1):
            return original
        current_area = Polygon(main['world_corners_xy_m'])
        local = [v for v in visits if v['round'] >= a.round - 4
                 and (same_pose(main, v['pose']) or
                      (current_area.covers(v['polygon'].centroid) and
                       similar_region(current_area, Polygon(v['pose']['world_corners_xy_m'])) >= .45))]
        failures = len({v['round'] for v in local})
        if failures < 2 or new_crop and failures < 3:
            return original
        stalled = bool(matches) or draft.get('action') == 'give_up'
        if region is not None and failures >= 3:
            nearby = sum(region.centroid.distance(v['polygon'].centroid) <= .2 * main['height_m'] for v in local)
            stalled = stalled or nearby >= 2
        if draft.get('action') == 'explore':
            frames = frame_graph(a, main)
            if frames:
                try:
                    destination = proposed_position(a, frames[-1], draft)
                    stalled = math.dist(destination, a.position) < .1 * main['height_m']
                except (KeyError, TypeError, ValueError):
                    stalled = True
        if not stalled:
            return original
        proposal = next_view(a, main, local)
        if not proposal:
            return original
        if self.needs_frontier_review(main,region,visits):
            return original
        self.moved.add(a.round)
        a.event('history_frontier', replaced=draft['action'], reviews=len(local), **proposal)
        return dict(original, action_source='history_frontier', response=dict(original['response'],
                                                                             text=json.dumps(proposal['action'])))
