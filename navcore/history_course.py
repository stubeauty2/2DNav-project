"""Heading evidence and viewpoint selection along the executed course."""
import json
import math
import re

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from navcore.history_search import visibility
from navcore.views import build_memory_view

from .geometry import (
    bearing,
    box_points,
    normalized,
    offset,
    project,
    rect_corners,
    world,
)
from .history import angle_delta, review_visits, same_pose
from .history_route_map import envelope, observed_box, reference_heading
from .target_evidence import category, observations, overlap

TRAVERSAL = re.compile(r'\b(?:after|towards?|past|pass(?:ing|ed)?|cross(?:ing|ed)?|until|proceed|turn|meters?|metres?)\b', re.I)


def forward_view(agent, main):
    prior_position = next((p['xy_m'] for p in reversed(agent.trajectory)
                           if math.dist(p['xy_m'], agent.position) > 1.), None)
    direction = (bearing(prior_position, agent.position) if prior_position is not None
                 else agent.episode['initialization']['direction'])
    if direction is None:
        return None
    turn = angle_delta(direction, agent.heading)
    xy, heading = offset(agent.position, agent.heading, turn, .5, main['height_m'])
    try:
        agent.env.check_position(xy)
    except ValueError:
        return None
    window = Polygon(rect_corners(xy, heading, main['width_m'], main['height_m']))
    map_area = Polygon(project(np.linalg.inv(agent.env.spec['world_to_raster']),
                               box_points([0, 0, *agent.env.spec['image_size']])))
    valid = window.intersection(map_area)
    seen = unary_union([Polygon(v['world_corners_xy_m']) for v in agent.memory['visits']])
    novelty = valid.difference(seen).area / window.area
    if novelty < .2 or valid.area < .75 * window.area or not window.intersection(Polygon(main['world_corners_xy_m'])).area:
        return None
    action = dict(action='explore', mode='offset', turn_deg=turn, step_scale=.5,
                  reason='Retain the provisional candidate and inspect the next overlapping view along the observed course.')
    return action, xy, novelty


def proposal_support(agent, main, region):
    distinct, corroborated = [], False
    for e in agent.events:
        if e['kind'] != 'tool' or e.get('origin') != 'observation_policy':
            continue
        view = agent.env.views.get(e['input']['view_id'])
        if not view or e['output'].get('status') != 'ok':
            continue
        center = Polygon(view['world_corners_xy_m']).centroid.coords[0]
        translated = math.dist(center, agent.position) >= .12 * main['height_m']
        for candidate in e['output'].get('candidates', []):
            footprint = Polygon(world(view, box_points(candidate['bbox'])))
            if translated and overlap(region, footprint) >= .4:
                corroborated = True
            elif view['view_id'] == main['view_id'] and all(overlap(footprint,p) < .45 for p in distinct):
                distinct.append(footprint)
    return corroborated, len(distinct)


class LookaheadHistory:
    def __init__(self, agent, policy, raw):
        self.agent, self.policy, self.raw = agent, policy, raw
        self.used = False
        self.pending = self.move_action = None

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def action(self, record):
        if record.get('status') == 'ok':
            try:
                return self.agent.validate_action(self.agent.parse_action(record['response']['text']))
            except (TypeError, KeyError, ValueError):
                pass
        return {}

    def consume_move(self, action):
        if self.move_action != action:
            return False
        self.move_action = None
        return True

    def compare(self, context, views):
        a = self.agent
        saved = self.pending
        self.pending = None
        self.move_action = None
        if math.dist(a.position, saved['xy']) < .12 * views[0]['height_m']:
            return self.policy.request(context, views)
        camera = saved['camera']
        if camera['view_id'] not in {v['view_id'] for v in views}:
            views = [*views, camera]
        item = dict(previous_view=camera['view_id'], provisional_bbox=saved['bbox'],
                    earlier_candidate_reason=saved['draft']['reason'],
                    displacement_east_north_m=np.round(np.subtract(a.position,saved['xy']),1).tolist(),
                    instruction='Compare the earlier proposed location and the newly observed ground against the route. You may locate in either original camera. A detection or the extra movement cannot confirm the destination; any proposal still requires local review.')
        request = dict(context, feedback=[*context.get('feedback', []), dict(forward_comparison=item)])
        decision = self.raw.request(request, views)
        result = self.action(decision)
        a.event('history_forward_comparison', earlier_view=camera['view_id'], new_view=views[0]['view_id'],
                decision=result.get('action'))
        if result.get('action') == 'give_up':
            return dict(decision, action_source='history_forward_return',
                        response=dict(decision['response'], text=json.dumps(saved['draft'])))
        return decision

    def request(self, context, views):
        a = self.agent
        if context['mode'] != 'decision':
            return self.policy.request(context, views)
        if self.pending is not None and a.round > self.pending['round']:
            return self.compare(context, views)
        original = self.policy.request(context, views)
        if (self.used or context['rounds_remaining'] < 2 or self.cursor + 2 > self.max_requests
                or getattr(a,'language_route',None) or getattr(a,'ray',None) or getattr(a,'legs',None)
                or getattr(a,'search_prior',None) and not a.prior_area_reached):
            return original
        draft = self.action(original)
        region = self.policy.region(draft)
        if region is None or any(overlap(region,v['polygon']) >= .5 for v in review_visits(a)):
            return original
        main = views[0]
        source = a.env.view(draft['view_id'], self.successful_views)
        camera = a.main_parent(source)
        if camera['view_id'] != main['view_id']:
            return original
        support, rivals = proposal_support(a, main, region)
        if support or rivals < 2 and not TRAVERSAL.search(a.episode['agent_input']['instruction_raw']):
            return original
        proposal = forward_view(a, main)
        if proposal is None:
            return original
        action, xy, novelty = proposal
        points = np.asarray(normalized(camera, list(region.exterior.coords)[:4]))
        bbox = np.round([*points.min(axis=0), *points.max(axis=0)],1).tolist()
        self.used = True
        self.pending = dict(round=a.round, xy=a.position[:], camera=camera, draft=draft, bbox=bbox)
        self.move_action = action
        a.event('history_forward_probe', previous_view=camera['view_id'], bbox=bbox, planned_xy_m=xy,
                new_map_fraction=round(novelty,3), distinct_target_regions=rivals)
        return dict(original, action_source='history_forward_probe', response=dict(original['response'],text=json.dumps(action)))


HOURS = 'one two three four five six seven eight nine ten eleven twelve'.split()
CLOCK = re.compile(r"\b(1[012]|[1-9]|" + '|'.join(HOURS) + r")\s*[- ]?o\s*['’\- ]?\s*clock\b", re.I)


def launch_reference(public):
    quote = next((v['text'] for v in public['turns'] if v['role'] == 'INS'), '')
    hours = {int(v) if v.isdigit() else 1 + HOURS.index(v.lower()) for v in CLOCK.findall(quote)}
    heading = public['initial_pose']['heading_deg']
    if len(hours) == 1 and heading is not None:
        hour = hours.pop()
        return (heading + hour*30) % 360, hour
    return None


class BearingHistory:
    def __init__(self, agent, policy):
        self.agent, self.policy = agent, policy
        self.reference = launch_reference(agent.episode['agent_input'])
        self.checked = False
        self.retained = None

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def request(self, context, views):
        a = self.agent
        if not self.reference or context['mode'] != 'decision':
            return self.policy.request(context, views)
        if self.retained and a.round > self.retained['round']:
            saved, self.retained = self.retained, None
            if any(v['round'] == saved['round'] and overlap(v['polygon'],saved['alternative']) >= .4
                   for v in review_visits(a)):
                packet = dict(previous_native_proposal=saved['draft'], instruction='The bearing-compatible '
                              'alternative was not confirmed. Reconsider the original instance using its native RGB.')
                context = dict(context, feedback=[*context.get('feedback', []), dict(launch_candidate_memory=packet)])
                if saved['view']['view_id'] not in {v['view_id'] for v in views}:
                    views = [*views, saved['view']]
        original = self.policy.request(context, views)
        if self.checked or self.cursor + 1 > self.max_requests:
            return original
        draft = self.policy.read_action(original, validate=True)
        if draft.get('action') != 'locate' or draft.get('target') != 'final':
            return original
        self.checked = True
        origin = a.episode['agent_input']['initial_pose']['xy_m']
        height = views[0]['height_m']
        if any(math.dist(row['xy_m'], origin) > .05*height for row in a.trajectory):
            return original
        heading, hour = self.reference
        try:
            source = a.env.view(draft['view_id'], self.successful_views)
            old = a.env.locate(source, draft['bbox'])
        except (KeyError, ValueError):
            return original
        delta = abs(angle_delta(bearing(origin, old['center_xy_m']), heading))
        if delta < 90 or math.dist(origin, old['center_xy_m']) < .05*height:
            return original
        target = a.observation_target()
        previous = Polygon(old['polygon_xy_m'])
        best = None
        for _, backend, ident, hits in observations(a, target, category(target)):
            view = a.env.views.get(ident)
            if backend == 'visual_proposal' or ident not in self.successful_views or not view or view['source'] != 'main':
                continue
            for hit in hits:
                score = float(hit.get('score') or 0.)
                if score < .2 or not observed_box(view,hit['bbox']):
                    continue
                try:
                    location = a.env.locate(view, hit['bbox'])
                except ValueError:
                    continue
                xy = location['center_xy_m']
                error = abs(angle_delta(bearing(origin, xy), heading))
                region = Polygon(location['polygon_xy_m'])
                if error > 45 or math.dist(origin, xy) < .05*height or overlap(previous, region) >= .4:
                    continue
                utility = score*(.5 + .5*math.cos(math.radians(error)))
                if best is None or utility > best[0]:
                    best = utility, error, ident, hit['bbox'], region
        if best is None:
            return original
        _, error, ident, bbox, region = best
        self.retained = dict(round=a.round, draft=draft, view=source, alternative=region)
        a.event('history_launch_bearing', clock_hour=hour, course_deg=heading, draft_error_deg=round(delta,2),
                alternative_error_deg=round(error,2), source_view=ident, native_bbox=bbox)
        choice = dict(action='locate', target='final', view_id=ident, bbox=bbox,
                      reason='Inspect a competing observed instance along the operator\'s initial clock bearing.')
        return dict(original, action_source='history_launch_bearing',
                    response=dict(original['response'], text=json.dumps(choice)))


def route_controller(agent):
    return any(getattr(agent, name, None) for name in ('language_route', 'ray', 'search_prior', 'legs'))


def observed_ground(agent, main):
    seen = [Polygon(main['world_corners_xy_m'])]
    for visit in agent.memory['visits']:
        if visit['view_id'] in agent.allowed:
            seen.append(Polygon(visit['world_corners_xy_m']))
    width, height = agent.env.spec['image_size']
    raster = box_points([0, 0, width-1, height-1])
    bounds = Polygon(project(np.linalg.inv(agent.env.spec['world_to_raster']), raster))
    return unary_union(seen), bounds


def view_gain(agent, main, seen, bounds, xy, heading):
    try:
        agent.env.check_position(xy)
    except ValueError:
        return None
    footprint = Polygon(rect_corners(xy, heading, main['width_m'], main['height_m']))
    visible = footprint.intersection(bounds)
    if visible.area < .65 * footprint.area:
        return None
    fresh = visible.difference(seen)
    return fresh, fresh.area / footprint.area


def directional_view(agent, main, origin, direction, *, endpoint=None):
    """Rank reachable cameras by previously unseen ground inside the specified forward sector."""
    height = main['height_m']
    seen, bounds = observed_ground(agent, main)
    extent = math.dist(origin, agent.position) + 3*height
    arc = [offset(origin, direction, turn, 1, extent)[0] for turn in range(-45, 46, 15)]
    sector = Polygon([origin, *arc])
    best_score, best = 0., None
    for turn in (0, -30, 30, -60, 60):
        for stride in (.45, .65):
            xy, heading = offset(agent.position, direction, turn, stride, height)
            gain = view_gain(agent, main, seen, bounds, xy, heading)
            if not gain:
                continue
            fresh, fraction = gain
            supported = fresh.intersection(sector).area / (main['width_m'] * height)
            if fraction < .12 or supported < .12:
                continue
            if endpoint is not None:
                footprint = Polygon(rect_corners(xy, heading, main['width_m'], height))
                if not footprint.covers(Point(endpoint)):
                    continue
            score = supported + .15*fraction - .1*stride
            if score > best_score:
                best_score = score
                best = dict(xy=xy, heading=heading, new_fraction=fraction,
                            sector_fraction=supported, turn=angle_delta(heading, agent.heading), stride=stride)
    return best


def resume_camera(agent):
    main = agent.current_main
    height = main['height_m']
    if getattr(agent, 'legs', None):
        return None
    if getattr(agent, 'ray', None):
        xy, heading, _ = agent.next_ray_camera()
        controller = 'ray'
    elif getattr(agent, 'search_prior', None):
        xy, heading = agent.nominal_search_camera()
        controller = 'statistical_route'
    elif getattr(agent, 'language_route', None):
        endpoint = agent.language_route['endpoint_xy_m']
        remaining = math.dist(agent.position, endpoint)
        if remaining <= .2*height:
            proposal = directional_view(agent, main, agent.position, agent.language_route['final_heading_deg'],
                                        endpoint=endpoint)
            return ('endpoint_neighborhood', proposal) if proposal else None
        step = min(.65*height, remaining)
        xy = [p + (v-p)*step/remaining for p,v in zip(agent.position,endpoint)]
        heading = agent.language_route['final_heading_deg']
        controller = 'numeric_route'
    else:
        public = agent.episode['agent_input']
        reference = launch_reference(public)
        heading = reference[0] if reference else agent.episode['initialization']['direction']
        if heading is None:
            return None
        proposal = directional_view(agent,main,public['initial_pose']['xy_m'],heading)
        return ('open_course', proposal) if proposal else None
    seen, bounds = observed_ground(agent, main)
    gain = view_gain(agent, main, seen, bounds, xy, heading)
    if not gain or math.dist(xy, agent.position) <= .05*height:
        return None
    # A numerical endpoint can merit an observation at its terminal heading even
    # inside an earlier footprint, provided the camera pose itself has not been visited.
    if gain[1] < .08 and controller != 'numeric_route':
        return None
    if any(math.dist(v['xy_m'],xy) < .05*height and abs(angle_delta(v['heading_deg'],heading)) < 10
           for v in agent.memory['visits'] if v['view_id'] in agent.allowed):
        return None
    return controller, dict(xy=xy, heading=heading, new_fraction=gain[1])


def resume_abandoned(agent):
    """Spend one remaining round on each physical correction and reserve a subsequent decision and review."""
    while (agent.termination == 'give_up' and agent.final is None and agent.current_main is not None
           and agent.round+2 < agent.max_rounds and agent.model.cursor+2 <= agent.model.max_requests):
        result = resume_camera(agent)
        if not result:
            return
        controller, proposal = result
        before = agent.position[:]
        agent.round += 1
        agent.termination = None
        agent.event('history_branch_resume', controller=controller, previous_xy_m=before,
                    scheduled_xy_m=proposal['xy'], new_fraction=proposal['new_fraction'],
                    prior_request_count=agent.model.cursor, previous_round=agent.round-1)
        # Use the native controller and charge the movement to this unused round.
        agent.move(proposal['xy'], proposal['heading'], 'explore_history_resume')
        agent.run_remaining_rounds(agent.round+1)


class CourseProbe(LookaheadHistory):
    """Retain a first-pose proposal while examining a contradiction with an explicit launch bearing."""
    def request(self, context, views):
        if context['mode'] != 'decision':
            return self.policy.request(context, views)
        agent = self.agent
        if self.pending and agent.round > self.pending['round']:
            return self.compare(context, views)
        original = self.policy.request(context, views)
        reference = launch_reference(agent.episode['agent_input'])
        if self.used or not reference or context['rounds_remaining'] < 2 or self.cursor+2 > self.max_requests:
            return original
        draft = self.action(original)
        if draft.get('action') != 'locate' or draft.get('target') != 'final':
            return original
        main = views[0]
        origin = agent.episode['agent_input']['initial_pose']['xy_m']
        if any(math.dist(p['xy_m'],origin) > .05*main['height_m'] for p in agent.trajectory):
            return original
        try:
            source = agent.env.view(draft['view_id'], self.successful_views)
            candidate = agent.env.locate(source, draft['bbox'])
            camera = agent.main_parent(source)
        except (KeyError, ValueError):
            return original
        if not same_pose(main, camera):
            return original
        direction, hour = reference
        rad = math.radians(direction)
        points = np.asarray(candidate['polygon_xy_m'])
        along = (points-origin) @ [math.sin(rad), math.cos(rad)]
        if along.max() >= 0 or np.mean(along) > -.05*main['height_m']:
            return original
        proposal = directional_view(agent, main, origin, direction)
        if proposal is None:
            return original
        bbox = np.asarray(normalized(camera,points))
        self.pending = dict(round=agent.round, xy=agent.position[:], camera=camera, draft=draft,
                            bbox=[*bbox.min(axis=0).tolist(), *bbox.max(axis=0).tolist()])
        action = dict(action='explore', mode='offset', turn_deg=proposal['turn'], step_scale=proposal['stride'],
                      reason='Compare the provisional instance with an unobserved part of the indicated course.')
        self.used = True
        self.move_action = action
        agent.event('history_course_probe', clock_hour=hour, course_deg=direction,
                    provisional_view=source['view_id'], provisional_bbox=draft['bbox'],
                    forward_extent_m=along.tolist(), new_fraction=proposal['new_fraction'],
                    sector_fraction=proposal['sector_fraction'], scheduled_xy_m=proposal['xy'])
        return dict(original, action_source='history_course_probe',
                    response=dict(original['response'], text=json.dumps(action)))


class MappedCourseProbe(CourseProbe):
    def compare(self, context, views):
        agent, saved, current = self.agent, self.pending, views[0]
        if math.dist(agent.position, saved['xy']) < .12*current['height_m']:
            return super().compare(context, views)
        direction, hour = launch_reference(agent.episode['agent_input'])
        origin = agent.episode['agent_input']['initial_pose']['xy_m']
        old = saved['camera']
        footprint = world(old, box_points(saved['bbox']))
        ident = f'course-comparison-{agent.round:02d}'
        overview = build_memory_view([old,current], agent.trajectory, agent.output/'history_course',ident,
                                     evidence=[dict(entity_id='earlier', state='unverified', polygon_xy_m=footprint)],
                                     query_heading=direction, initial_xy=origin)
        inverse = np.linalg.inv(overview['pixel_to_world'])
        radius = 3 * overview['height_m']
        far = [offset(origin,direction,turn,1,radius)[0] for turn in (-30,0,30)]
        with Image.open(overview['image_path']) as source:
            annotated = source.convert('RGB')
        draw = ImageDraw.Draw(annotated)
        start = tuple(project(inverse,[origin])[0])
        for turn, end in zip((-30,0,30), project(inverse,far)):
            draw.line([start,tuple(end)],fill='#d6f5ff' if turn else '#ffbb55',width=1 if turn else 2)
        annotated.save(overview['image_path'])
        overview['annotation'] = 'Read-only map from the earlier and current RGB. Top is the first indicated travel direction.'
        agent.memory_view_ids.add(ident)
        packet = dict(map_view=ident, contributing_cameras=[old['view_id'],current['view_id']],
                      launch_clock_hour=hour, course_deg=direction, side_lines_deg=30,
                      instruction='The orange ray starts at the original pose and follows the initial clock instruction. '
                                  'The pale lines are one clock hour to either side. The white outline marks the '
                                  'original proposal. Use the two raw camera images to check the object and nearby '
                                  'references. Later turns may leave the sector. Give any box in a raw camera.')
        agent.event('history_course_map', map_view=ident, sources=packet['contributing_cameras'],
                    launch_xy_m=origin, course_deg=direction)
        return super().compare(dict(context, feedback=[*context.get('feedback',[]),dict(course_map=packet)]),
                               [*views, overview])


def instances(agent, view, limit=6):
    """Keep distinct source-image detector boxes for the instructed category."""
    target = agent.observation_target()
    candidates = []
    for _, backend, ident, boxes in observations(agent, target, category(target)):
        if ident != view['view_id'] or backend == 'visual_proposal':
            continue
        for item in boxes:
            confidence = float(item.get('score') or 0)
            if confidence <= 0:
                continue
            region = Polygon(world(view, box_points(item['bbox'])))
            if region.is_valid and region.area > 0:
                candidates.append((confidence, list(item['bbox']), region))
    result = []
    for row in sorted(candidates, key=lambda v: -v[0]):
        if all(overlap(row[2], other[2]) < .42 for other in result):
            result.append(row)
            if len(result) == limit:
                break
    return result


def visibility_information(probabilities, prior):
    """Mutual information with a binary visible/not-visible observation, in bits."""
    p = np.clip(np.asarray(probabilities), .01, .99)
    weights = np.asarray(prior, dtype=float)
    weights = weights / weights.sum()
    def entropy(x):
        return -x*np.log2(x) - (1-x)*np.log2(1-x)
    return max(0., float(entropy(weights @ p) - weights @ entropy(p)))


def available_poses(agent, main, direction):
    if getattr(agent, 'ray', None):
        xy, heading, _ = agent.next_ray_camera()
        return [(xy, heading)]
    if getattr(agent, 'search_prior', None):
        return [agent.nominal_search_camera()]
    if getattr(agent, 'legs', None):
        return []
    size = main['height_m']
    return [offset(agent.position, direction, turn, stride, size)
            for turn in (0, -30, 30, -60, 60) for stride in (.35, .5, .65)]


def informative_pose(agent, main, region, rivals, direction):
    height, width = main['height_m'], main['width_m']
    seen, bounds = observed_ground(agent, main)
    # The unobserved hypothesis is integrated over a forward band. Known instances
    # are averaged over their center and corners so clipped objects carry less evidence.
    footprints = [region, *[r[2] for r in rivals]]
    sites = [np.array([p.centroid.coords[0], *list(p.exterior.coords)[:-1]]) for p in footprints]
    future = [offset(agent.position, direction, turn, stride, height)[0]
              for turn in (-30, 0, 30) for stride in (.5, 1.)]
    sites.append(np.asarray(future))
    prior = [1., *[.5 + min(1., r[0]) for r in rivals], 1.]
    def information(xy, yaw):
        return visibility_information([visibility(points, xy, yaw, width, height).mean()
                                       for points in sites], prior)
    incumbent = information(agent.position, main['image_up_heading_deg'])
    current = Polygon(main['world_corners_xy_m'])
    best = None
    for xy, yaw in available_poses(agent, main, direction):
        distance = math.dist(agent.position, xy)
        if distance < .12 * height:
            continue
        try:
            agent.env.check_position(xy)
        except ValueError:
            continue
        surface = Polygon(rect_corners(xy, yaw, width, height))
        valid = surface.intersection(bounds)
        new = valid.difference(seen).area / surface.area
        shared = valid.intersection(current).area / surface.area
        if valid.area < .65 * surface.area or new < .12 or shared < .10:
            continue
        if getattr(agent, 'language_route', None):
            from shapely.geometry import Point
            if not valid.covers(Point(agent.language_route['endpoint_xy_m'])):
                continue
        bits = information(xy, yaw)
        gain = bits - incumbent + .45 * new - .12 * distance/height
        if gain > .05 and (best is None or gain > best['utility']):
            best = dict(xy=xy, heading=yaw, utility=gain, information_bits=bits,
                        stay_bits=incumbent, new_fraction=new, shared_fraction=shared)
    return best


class InformationProbe(LookaheadHistory):
    """Withhold one ambiguous proposal just long enough to obtain a discriminating observation."""
    def consume_move(self, action):
        matched = super().consume_move(action)
        # These agents realize a proposed explore through their own route/scan controller.
        return matched and not any(getattr(self.agent, k, None) for k in ('ray','search_prior','language_route','legs'))

    def request(self, context, views):
        a = self.agent
        if context['mode'] != 'decision':
            return self.policy.request(context, views)
        if self.pending and a.round > self.pending['round']:
            return self.compare(context, views)
        original = self.policy.request(context, views)
        if self.used or context['rounds_remaining'] < 2 or self.cursor+2 > self.max_requests:
            return original
        draft = self.action(original)
        if draft.get('action') != 'locate' or draft.get('target') != 'final' or not reference_heading(a):
            return original
        main = views[0]
        try:
            source = a.env.view(draft['view_id'], self.successful_views)
            region = Polygon(a.env.locate(source, draft['bbox'])['polygon_xy_m'])
        except (KeyError, ValueError):
            return original
        if not same_pose(main, a.main_parent(source)):
            return original
        qualified, _ = proposal_support(a, main, region)
        if qualified:
            return original
        launch = launch_reference(a.episode['agent_input'])
        start = a.episode['agent_input']['initial_pose']['xy_m']
        near_start = all(math.dist(p['xy_m'], start) <= .05 * main['height_m'] for p in a.trajectory)
        constrained = any(getattr(a, k, None) for k in ('ray','search_prior','language_route','legs'))
        direction = reference_heading(a)[0] if constrained else a.episode['initialization'].get('direction')
        conflict = False
        if launch and near_start and not constrained:
            direction = launch[0]
            vector = np.array([math.sin(math.radians(direction)), math.cos(math.radians(direction))])
            along = (np.asarray(region.exterior.coords)[:-1] - start) @ vector
            conflict = along.max() < 0 and along.mean() < -.05 * main['height_m']
        if direction is None:
            direction = bearing(start, a.position, a.heading)
        boxes = instances(a, main)
        objections = review_visits(a)
        rivals = [r for r in boxes if overlap(region, r[2]) < .30 and not any(
            v['verdict']=='reject' and overlap(r[2],v['polygon']) >= .55 for v in objections)][:3]
        repeated = any(overlap(region,v['polygon']) >= .55 for v in objections)
        # For unconstrained proposals a disagreement needs evidence of two alternatives,
        # or an existing unresolved objection, in addition to the original hypothesis.
        if not conflict and not (rivals and (len(rivals) >= 2 or repeated)):
            return original
        chosen = informative_pose(a, main, region, rivals, direction)
        if chosen is None:
            return original
        self.pending = dict(round=a.round, xy=a.position[:], camera=main, draft=draft, bbox=envelope(main,region))
        action = dict(action='explore', mode='offset', turn_deg=angle_delta(chosen['heading'],a.heading),
                      step_scale=math.dist(a.position,chosen['xy'])/main['height_m'],
                      reason='Keep the earlier proposal and compare its visible surroundings from a new camera.')
        self.used, self.move_action = True, action
        a.event('history_information_probe', provisional_view=source['view_id'], provisional_bbox=draft['bbox'],
                competing_instances=len(rivals), launch_conflict=bool(conflict), repeated_objection=repeated, **chosen)
        return dict(original, action_source='history_information_probe',
                    response=dict(original['response'], text=json.dumps(action)))
