"""Match instruction landmarks to observed boxes in a world-coordinate route map."""
import json
import math
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image
from shapely.geometry import Polygon

from navcore.views import build_memory_view

from .geometry import bearing, box_points, normalized, world
from .history import angle_delta, frame_graph, retrieve, review_visits
from .target_evidence import category, observations, overlap

OBJECT = re.compile(
    r'\b(parking (?:lot|area)|tennis court|basketball court|running track|swimming pool|solar panels?|'
    r'roundabouts?|intersections?|crossroads?|bridges?|roads?|streets?|highways?|railways?|'
    r'gardens?|parks?|trees?|forests?|fields?|ponds?|lakes?|pools?|rivers?|canals?|'
    r'airplanes?|aeroplanes?|motorboats?|boats?|piers?|docks?|cars?|trucks?|bus(?:es)?|'
    r'warehouses?|buildings?|houses?|roofs?|towers?|church(?:es)?|courtyards?|'
    r'stadiums?|courts?|playgrounds?|fountains?|tanks?|helipads?|driveways?)\b', re.I)
MODIFIERS = set('red orange yellow green blue brown beige gray grey white black pink purple silver dark bright '
                'circular round square rectangular triangular curved long narrow large small l-shaped '
                't-shaped glass metal tiled solar radial'.split())
GENERIC = {'building', 'road', 'tree', 'field', 'car'}
NEAR = re.compile(r'\b(?:next to|close to|adjacent to|beside|across from|opposite|between|near|behind|in front of)\b', re.I)
TRAVEL = re.compile(r'\b(?:pass(?:ed|ing)?|cross(?:ed|ing)?|past|along|until|beyond|landmark|turn at)\b', re.I)
DISTANCE = re.compile(r'\b(\d+(?:\.\d+)?)\s*[- ]?\s*(?:meters?|metres?|m)\b', re.I)
REPORT = re.compile(r"\bI\s+(?:(?:can\s+)?see|(?:have\s+)?(?:passed|crossed|reached)|am\s+(?:over|above|near))\b", re.I)
IMAGE_SECTOR = re.compile(r'\b(upper|top|middle|center|centre|lower|bottom)[\s-]+(left|right|middle|center|centre)\b', re.I)


def noun(phrase):
    value = phrase.lower()
    if value in ('bus', 'buses', 'churches'):
        return {'bus':'bus', 'buses':'bus', 'churches':'church'}[value]
    value = value.rstrip('s')
    return {'roof':'building', 'house':'building', 'warehouse':'building', 'street':'road',
            'highway':'road', 'aeroplane':'airplane', 'parking area':'parking lot',
            'swimming pool':'pool', 'basketball court':'court', 'tennis court':'court'}.get(value, value)


def description(text, match):
    modifiers = []
    for token in reversed(re.findall(r"[\w-]+|[^\w\s]", text[:match.start()].lower())[-6:]):
        if token in ('colored','coloured','color','colour'):
            continue
        if token not in MODIFIERS:
            break
        modifiers.append(token.replace('grey','gray'))
    return ' '.join([*reversed(modifiers), match.group().lower()]), set(modifiers)


@dataclass(frozen=True)
class Cue:
    query: str
    role: str
    source: str
    quote: str
    specific: bool


def route_cues(initialization, turns):
    final = initialization['final_target']
    relation = NEAR.search(final)
    target_text = final[:relation.start()] if relation else final
    target = next(OBJECT.finditer(target_text), None)
    family = noun(target.group()) if target else None
    target_words = set(re.findall(r'[\w-]+', target_text.lower().replace('grey','gray')))
    sources = []
    for turn in turns:
        for statement in re.finditer(r'([^.!?;]+)([.!?;]|$)', turn['text']):
            clause, punctuation = statement.groups()
            if punctuation == '?':
                continue
            if turn['role'] == 'INS':
                motion = TRAVEL.search(clause)
                if motion:
                    sources.append((clause[motion.start():].strip(), 'route', turn['turn_id']))
            elif turn['role'] == 'QUE':
                report = REPORT.match(clause.strip())
                if report:
                    sources.append((re.split(r"\b(?:but|although)\b", clause, maxsplit=1, flags=re.I)[0].strip(),
                                    'pilot_report', turn['turn_id']))
    sources.extend((str(t), 'route', 'initialization') for t in initialization.get('auxiliary', []))
    if relation:
        sources.append((final[relation.start():], 'near_goal', 'final description'))
    found = {}
    for text, role, source in sources:
        for match in OBJECT.finditer(text):
            family_here = noun(match.group())
            query, attributes = description(text, match)
            if family_here == family and not (attributes - target_words):
                continue
            specific = bool(attributes) or family_here not in GENERIC
            if not specific and role == 'route' and not TRAVEL.search(text):
                continue
            key = family_here, tuple(sorted(attributes))
            if key not in found or role == 'near_goal' or role == 'pilot_report' and found[key].role == 'route':
                if role == 'near_goal':
                    found.pop(key, None)
                found[key] = Cue(query, role, source, text.strip(), specific)
    # Reserve space for a terminal spatial relation while retaining the original route order.
    values = list(found.values())
    selected = sorted(range(len(values)), key=lambda i: (values[i].role != 'near_goal', not values[i].specific, i))[:3]
    return [values[i] for i in sorted(selected)]


def source_constraint(cues, turns):
    """Check for an explicit spatial relation or ordered, publicly named references."""
    for cue in cues:
        if cue.role == 'near_goal':
            return True
        if cue.role == 'pilot_report' and not re.search(r'\bsee\s+(?:no|nothing|neither)\b', cue.quote, re.I):
            return True
    specific = set()
    for cue in cues:
        match = OBJECT.search(cue.query)
        if cue.specific and cue.role == 'route' and match:
            key = (noun(match.group()), frozenset(description(cue.query, match)[1]))
            specific.add(key)
    matched = set()
    aliases = {'top':'upper', 'bottom':'lower', 'middle':'center', 'centre':'center'}
    for turn in turns:
        if turn['role'] != 'INS':
            continue
        for clause in re.split(r'[.!?;]', turn['text'].lower()):
            objects = list(OBJECT.finditer(clause))
            for index, match in enumerate(objects):
                family = noun(match.group())
                prior_words = set(re.findall(r'[\w-]+', clause[:match.start()].replace('grey','gray'))[-5:])
                compatible = {key for key in specific if key[0] == family and key[1] <= prior_words}
                matched.update(compatible)
                if not compatible:
                    continue
                end = objects[index+1].start() if index+1 < len(objects) else len(clause)
                sectors = {tuple(aliases.get(word, word) for word in sector)
                           for sector in IMAGE_SECTOR.findall(clause[match.end():end])}
                if len(matched) >= 2 or len(sectors) >= 2:
                    return True
    return False


@dataclass
class Hit:
    stage: int
    visit: int
    camera: dict
    pose: tuple
    xy: tuple
    region: object
    confidence: float


def landmark_box(hit):
    points = np.asarray(normalized(hit.camera, list(hit.region.exterior.coords)[:4]))
    return np.round([*points.min(axis=0), *points.max(axis=0)], 1).tolist()


def align_observations(hits, scale):
    """Maximum-weight time-ordered path through observations of distinct instruction references."""
    if not hits:
        return []
    ordered = sorted(hits, key=lambda h: (h.stage,h.visit))
    scores, parents = [], []
    for i, hit in enumerate(ordered):
        supporting = {other.xy for other in ordered if other.stage == hit.stage and
                      math.dist(other.xy, hit.xy) >= .12 * scale and overlap(other.region,hit.region) >= .4}
        node = hit.confidence + .35 * math.log1p(len(supporting))
        best, parent = node, None
        for j, prior in enumerate(ordered[:i]):
            if prior.stage >= hit.stage or prior.visit >= hit.visit or overlap(prior.region,hit.region) >= .4:
                continue
            travel = np.subtract(hit.xy, prior.xy)
            distance = np.linalg.norm(travel)
            vector = np.subtract(hit.region.centroid.coords[0], prior.region.centroid.coords[0])
            if distance < .12 * scale or np.linalg.norm(vector) < 1e-6:
                continue
            cosine = float(np.dot(travel,vector) / (distance * np.linalg.norm(vector)))
            value = scores[j] + node + .2*cosine
            if value > best:
                best, parent = value, j
        scores.append(best)
        parents.append(parent)
    index = max(range(len(ordered)), key=lambda i: scores[i])
    path = []
    while index is not None:
        path.append(ordered[index])
        index = parents[index]
    return path[::-1]


def corroborated_hits(hits, scale):
    """Admit a reference supported by a second camera or a consistent pair of distinct landmarks."""
    rivals = [
        any(other.stage == hit.stage and other.pose == hit.pose and
            other.confidence >= hit.confidence - .12 and overlap(other.region, hit.region) < .4
            for other in hits)
        for hit in hits
    ]
    supported = set()
    for i, first in enumerate(hits):
        for j in range(i + 1, len(hits)):
            second = hits[j]
            if first.visit == second.visit or math.dist(first.xy, second.xy) < .12 * scale:
                continue
            intersection = overlap(first.region, second.region)
            if first.stage == second.stage:
                agrees = intersection >= .4
            else:
                if rivals[i] or rivals[j] or intersection >= .4:
                    continue
                if (first.stage - second.stage) * (first.visit - second.visit) <= 0:
                    continue
                travel = np.subtract(second.xy, first.xy)
                landmark_displacement = np.subtract(second.region.centroid.coords[0], first.region.centroid.coords[0])
                agrees = np.dot(travel, landmark_displacement) > 0
            if agrees:
                supported.update((i, j))
    return [hit for i, hit in enumerate(hits) if i in supported]


class LandmarkMemory:
    def __init__(self, agent, *, defer_until_history=False, wait_for_route_search=False, require_support=False):
        self.agent = agent
        self.require_support = require_support
        source = agent.episode['agent_input']
        self.cues = route_cues(agent.episode['initialization'], source['turns'])
        text = source['instruction_raw']
        first = re.split(r'\b(?:turn|rotate|veer)\b', text, maxsplit=1, flags=re.I)[0]
        meters = DISTANCE.search(first)
        self.first_leg_m = float(meters.group(1)) if meters else None
        self.hits = []
        self.probed = {}
        self.packets = set()
        self.awaiting_history = defer_until_history or wait_for_route_search
        self.awaiting_route = wait_for_route_search and (
            getattr(agent, 'language_route', None) is not None or getattr(agent, 'ray', None) is not None
        )

    def alignment(self, scale):
        hits = corroborated_hits(self.hits, scale) if self.require_support else self.hits
        return align_observations(hits, scale)

    def route_search_visible(self, main):
        """Use the same public endpoint and native valid pixels as the route's stopping controller."""
        agent = self.agent
        route = getattr(agent, 'language_route', None)
        if route is None:
            return agent.ray_ready
        point = normalized(main, [route['endpoint_xy_m']])[0]
        try:
            agent.env.check_point(main, point)
        except ValueError:
            return False
        return True

    def history_available(self, main):
        """A registered trajectory needs an earlier delivered camera or a completed local review."""
        from .history import review_visits

        a = self.agent
        return any(v['view_id'] in a.allowed and
                   math.dist(v['xy_m'], a.position) >= .12 * main['height_m']
                   for v in a.memory['visits']) or bool(review_visits(a))

    def select_query(self, main, pose):
        if sum(map(len,self.probed.values())) >= 4:
            return None
        height = main['height_m']
        a = self.agent
        travelled = math.dist(a.position,a.episode['agent_input']['initial_pose']['xy_m'])
        footprint = Polygon(main['world_corners_xy_m'])
        candidates = []
        for i,cue in enumerate(self.cues):
            previous = self.probed.get(i, {})
            if pose in previous or len(previous) >= 2:
                continue
            if previous and min(math.dist(a.position,xy) for xy in previous.values()) < .35*height:
                continue
            if i == 0 and cue.role == 'route' and self.first_leg_m is not None and travelled + .7*height < self.first_leg_m:
                continue
            observed = [h for h in self.hits if h.stage == i]
            if observed and not any(footprint.covers(h.region.centroid) for h in observed):
                continue
            # Prefer a new reference. A separate overlapping camera may corroborate an earlier detection.
            candidates.append((bool(observed), cue.role != 'near_goal', len(previous), i))
        return min(candidates)[-1] if candidates else None

    def packet(self, main, path, targets):
        a = self.agent
        landmarks, references, comparisons = [], [], []
        for hit in path:
            cue = self.cues[hit.stage]
            xy = hit.region.centroid.coords[0]
            point = np.asarray(normalized(main,[xy]))[0]
            support = {h.xy for h in self.hits if h.stage == hit.stage and overlap(h.region,hit.region) >= .4}
            rivals = [h for h in self.hits if h.stage == hit.stage and h.pose == hit.pose
                      and overlap(h.region,hit.region) < .4 and h.confidence >= hit.confidence - .12]
            landmarks.append(dict(instruction_order=hit.stage+1, reference=cue.query, role=cue.role,
                    source=cue.source, clause=cue.quote[:220], observed_camera=hit.camera['view_id'],
                    observed_visit=hit.visit, ground_xy_m=[round(v,1) for v in xy],
                    bbox_in_observed_camera=landmark_box(hit), detector_score=round(hit.confidence,3),
                    competing_boxes=[landmark_box(h) for h in rivals[:2]],
                    camera_displacement_east_north_m=np.round(np.subtract(a.position,hit.xy),1).tolist(),
                    projection_in_current=np.round(point,1).tolist(), distinct_supporting_poses=len(support),
                    competing_boxes_in_observation=len(rivals)))
            if (hit.camera['view_id'] in a.allowed and hit.camera['view_id'] != main['view_id']
                    and math.dist(hit.xy,a.position) >= .12 * main['height_m']):
                outside = not all(0 <= n <= 1000 for n in point)
                references.append((outside, len(support), hit.confidence, hit.visit, hit.camera))
            if cue.role == 'near_goal' and not rivals:
                for target in targets[:6]:
                    try:
                        location = a.env.locate(main,target['bbox'])
                    except ValueError:
                        continue
                    separation = Polygon(location['polygon_xy_m']).distance(hit.region)
                    comparisons.append(dict(candidate_id=target.get('candidate_id'), reference=cue.query,
                                            separation_m=round(separation,1)))
        camera = max(references,key=lambda r:r[:4])[-1] if references else None
        return dict(landmarks=landmarks, terminal_reference_distances=comparisons,
                    instruction='These are reference hypotheses from cameras actually observed. A pilot_report describes the historical speaker. Use the original image, actual camera displacement, and any stated final spatial relation to distinguish the destination. A visible landmark alone cannot establish flight progress. Competing boxes indicate ambiguous identity. The original-camera target requires its own independent review.'), camera

    def observe(self, main, views, tools, feedback):
        a = self.agent
        if not self.cues or getattr(a, 'legs', None) and a.phase < len(a.legs)-1:
            return views, tools, feedback
        if self.awaiting_history:
            if not self.history_available(main):
                return views, tools, feedback
            if self.awaiting_route:
                if not self.route_search_visible(main):
                    a.event('history_landmark_transit', camera=main['view_id'])
                    return views, tools, feedback
                self.awaiting_route = False
                a.event('history_landmark_search_phase', camera=main['view_id'],
                        constraint='endpoint' if getattr(a, 'language_route', None) is not None else 'ray')
            self.awaiting_history = False
            a.event('history_landmark_activated', camera=main['view_id'])
        pose = tuple(round(x,3) for point in main['world_corners_xy_m'] for x in point)
        visit = len(a.memory['visits'])-1
        index = self.select_query(main,pose)
        sensor = a.observation_grounder
        targets = next((f['tool_result'].get('candidates',[]) for f in feedback if 'tool_result' in f),[])
        if index is not None and tools < a.max_tools and a.tool_status.get(sensor) == 'available':
            cue = self.cues[index]
            self.probed.setdefault(index,{})[pose] = tuple(a.position)
            tools += 1
            result, _ = a.target_search.ground(main,sensor,cue.query,tools,auxiliary=True)
            action = dict(action='tool',tool=sensor,view_id=main['view_id'],query=cue.query,
                          reason='Register an instruction reference in this camera.')
            a.event('tool', input=action,output=result,origin='history_landmark')
            for item in sorted(result.get('candidates',[]),key=lambda c:c.get('score') or 0,reverse=True)[:3]:
                candidate = a.env.locate(main,item['bbox'])
                region = Polygon(candidate['polygon_xy_m'])
                self.hits.append(Hit(index,visit,main,pose,tuple(a.position),region,float(item.get('score') or 0)))
            a.event('history_landmark_probe', stage=index, camera=main['view_id'], query=cue.query,
                    hypotheses=len(result.get('candidates',[])))
        key = (pose,len(self.hits))
        if not self.hits or key in self.packets:
            return views, tools, feedback
        self.packets.add(key)
        path = self.alignment(main['height_m'])
        if not path:
            a.event('history_landmark_withheld', camera=main['view_id'], observed_hypotheses=len(self.hits))
            return views, tools, feedback
        packet, prior = self.packet(main,path,targets)
        if prior is not None and prior['view_id'] not in {v['view_id'] for v in views}:
            views = [*views,prior]
        a.event('history_landmark_alignment',stages=[h.stage for h in path],visits=[h.visit for h in path],
                earlier_camera=prior['view_id'] if prior else None)
        return views, tools, [*feedback,dict(route_landmark_memory=packet)]


DIRECTION_WORDS = re.compile(r"\b(?:o['’\s-]*clock|clockwise|left|right|north|south|east|west|ahead|forward|behind|upper|lower|front)\b", re.I)


def reference_heading(agent):
    if getattr(agent, 'legs', None) and agent.phase < len(agent.legs) - 1:
        return None
    if getattr(agent, 'language_route', None):
        if not agent.route_area_visited:
            return None
        return agent.language_route['final_heading_deg'], 'terminal course derived from explicit instruction'
    if getattr(agent, 'ray', None):
        return (agent.ray['heading_deg'], 'explicit final course') if agent.ray_ready else None
    if getattr(agent, 'search_prior', None):
        if not agent.prior_area_reached:
            return None
        return agent.search_prior['estimated_final_heading_deg'], 'estimated final course; heading is uncertain'
    heading = agent.episode['agent_input']['initial_pose']['heading_deg']
    return (heading, 'heading of the supplied initial pose') if heading is not None else None


def observed_box(view, bbox):
    """Require the entire proposed rectangle to consist of observed pixels."""
    values = np.asarray(bbox, dtype=float)
    if (values.shape != (4,) or not np.isfinite(values).all() or values.min() < 0
            or values.max() > 1000 or values[0] >= values[2] or values[1] >= values[3]):
        return False
    w, h = view['image_size']
    x1, y1, x2, y2 = values * np.array([w-1, h-1, w-1, h-1]) / 1000
    pixels = (math.floor(x1), math.floor(y1), math.ceil(x2)+1, math.ceil(y2)+1)
    with Image.open(view['valid_mask_path']) as mask:
        return mask.convert('L').crop(pixels).getextrema()[0] >= 128


def envelope(view, polygon):
    p = np.asarray(normalized(view, list(polygon.exterior.coords)[:-1]))
    return np.round([*p.min(axis=0), *p.max(axis=0)], 3).tolist()


def resolve_region(env, overview, bbox, sources):
    if not observed_box(overview, bbox):
        return None
    region = Polygon(world(overview, box_points(bbox)))
    choices = []
    for view in sources:
        native = envelope(view, region)
        if not observed_box(view, native):
            continue
        try:
            env.locate(view, native)
        except ValueError:
            continue
        area_per_pixel = Polygon(view['world_corners_xy_m']).area / math.prod(view['image_size'])
        margin = min(native[0],native[1],1000-native[2],1000-native[3])
        choices.append((-area_per_pixel,margin,view['view_id'],native))
    if not choices:
        return None
    _, _, ident, native = max(choices, key=lambda c:c[:3])
    return dict(view_id=ident, bbox=native), region


def native_support(agent, region, delivered, visits):
    """Measure agreement against target detections in geometrically distinct native observations."""
    if region is None:
        return (0, 0.)
    if any(v['verdict'] == 'reject' and overlap(region, v['polygon']) >= .55 for v in visits):
        return (0, 0.)
    target = agent.observation_target()
    witnesses = {}
    for _, backend, ident, candidates in observations(agent, target, category(target)):
        if backend == 'visual_proposal' or ident not in delivered:
            continue
        view = agent.env.views.get(ident)
        if not view or view['source'] not in ('main', 'zoom', 'mandatory_review'):
            continue
        pose = tuple(round(x, 4) for point in view['world_corners_xy_m'] for x in point)
        for item in candidates:
            footprint = Polygon(world(view, box_points(item['bbox'])))
            score = overlap(region, footprint)
            if score >= .42:
                witnesses[pose] = max(score, witnesses.get(pose, 0.))
    return min(2, len(witnesses)), max(witnesses.values(), default=0.)


class RouteMapHistory:
    def __init__(self, agent, policy, raw, *, require_witness=False):
        self.agent, self.policy, self.raw = agent, policy, raw
        self.require_witness = require_witness
        self.queries = []
        self.virtual_ids = set()
        self.retained = None

    def __getattr__(self, name):
        return getattr(self.policy, name)

    @property
    def successful_views(self):
        return self.policy.successful_views - self.virtual_ids

    def cameras(self, frames, query, alignment):
        a = self.agent
        current = frames[-1]
        selected = retrieve(frames, query, limit=2)
        by_id = {f.view['view_id']:f for f in frames[:-1]}
        witnessed = [by_id[h.camera['view_id']] for h in reversed(alignment) if h.camera['view_id'] in by_id]
        nearby = {}
        for f in [*witnessed,*selected]:
            if f.pose != current.pose and math.dist(f.xy,current.xy) <= 1.5 * current.view['height_m']:
                nearby.setdefault(f.pose,f)
        frames = [*sorted(list(nearby.values())[:2],key=lambda f:f.index),current]
        parents = {f.view['view_id'] for f in frames}
        detail = [v for v in a.env.views.values() if v['view_id'] in self.successful_views
                  and v['source'] in ('zoom','mandatory_review') and a.main_parent(v)['view_id'] in parents]
        # The finest observations are composited last; native source selection uses their actual scale.
        detail.sort(key=lambda v: (v['width_m']*v['height_m'], v['view_id']))
        return frames, [*(f.view for f in frames), *reversed(detail[:2])]

    def request(self, context, views):
        a = self.agent
        if context['mode'] != 'decision' or not views or views[0]['source'] != 'main':
            return self.policy.request(context, views)
        if self.retained is not None and a.round > self.retained['round']:
            saved, self.retained = self.retained, None
            if any(v['round'] == saved['round'] and overlap(v['polygon'],saved['alternative']) >= .4
                   for v in review_visits(a)):
                packet = dict(previous_candidate=saved['draft'], instruction='The map alternative was not confirmed. The earlier camera proposal is still available for independent inspection.')
                context = dict(context,feedback=[*context.get('feedback',[]),dict(retained_map_candidate=packet)])
                if saved['source']['view_id'] not in {v['view_id'] for v in views}:
                    views = [*views, saved['source']]
                a.event('history_map_candidate_retained', view=saved['source']['view_id'])
        original = self.policy.request(context, views)
        if self.cursor + 2 > self.max_requests or len(self.queries) >= 2:
            return original
        draft = self.policy.read_action(original, validate=True)
        action = draft.get('action')
        if action not in ('locate','give_up','explore') or action == 'locate' and draft.get('target') != 'final':
            return original
        reference = reference_heading(a)
        main = views[0]
        frames = frame_graph(a, main)
        if reference is None or not frames:
            return original
        heading, label = reference
        if any(math.dist(p,a.position) < .25*main['height_m'] for p in self.queries):
            return original
        text = a.episode['agent_input']['instruction_raw']
        rotated = abs(angle_delta(main['image_up_heading_deg'],heading)) >= 20 and DIRECTION_WORDS.search(text)
        if (not rotated and len(frames) < 2 or action == 'explore' and
                (len(frames) < 2 or not review_visits(a))):
            return original
        memory = a.history_landmarks
        alignment = memory.alignment(main['height_m']) if memory is not None else []
        selected, sources = self.cameras(frames, text, alignment)
        if not rotated and len(selected) < 2:
            return original
        if self.require_witness and len({tuple(round(x, 4) for p in v['world_corners_xy_m'] for x in p)
                                         for v in sources}) < 2:
            return original
        self.queries.append(tuple(a.position))
        view_id = f'route-map-{self.cursor:03d}'
        self.virtual_ids.add(view_id)
        origin = a.episode['agent_input']['initial_pose']['xy_m']
        overview = build_memory_view(sources, a.trajectory, a.output/'route_maps', view_id,
                                     query_heading=heading, initial_xy=origin)
        packet = dict(view_id=view_id, map_up_heading_deg=round(heading,1), heading_basis=label,
                      start_in_map=np.round(normalized(overview,[origin])[0],1).tolist(),
                      current_in_map=np.round(normalized(overview,[a.position])[0],1).tolist(),
                      sources=[dict(view_id=f.view['view_id'],visit=f.index,heading_deg=f.heading,
                               camera_center_on_map=np.round(normalized(overview,[f.xy])[0],1).tolist()) for f in selected],
                      prior_action=draft, instruction='Check the ordered landmark and directional description against the observed RGB map. Clock directions from the start apply at the white ring when the map is in the initial heading. Later dialogue may describe a different speaker pose. Use locate final on the map with a tight box around the described object or group if it gives a more accurate location. A map box retrieves a real source camera for separate close-up review. Gray areas are unknown. You can retain the prior action. For unresolved exploration you may select an observed point on the map.')
        for link,f in zip(packet['sources'],selected):
            prior = frames[max(0,f.index-1)]
            link.update(incoming_travel_m=round(math.dist(f.xy,prior.xy),1),
                        incoming_turn_deg=round(angle_delta(f.heading,prior.heading),1))
        registered = []
        for hit in alignment:
            cue = memory.cues[hit.stage]
            bbox = envelope(overview, hit.region)
            if observed_box(overview,bbox):
                registered.append(dict(reference=cue.query,role=cue.role,source_turn=cue.source,
                                       map_bbox=bbox,observed_camera=hit.camera['view_id'],
                                       detection_score=round(hit.confidence,3)))
        if registered:
            packet['provisional_reference_boxes'] = registered
        previous_region = source = None
        if action == 'locate':
            try:
                source = a.env.view(draft['view_id'],self.successful_views)
                previous_region = Polygon(a.env.locate(source,draft['bbox'])['polygon_xy_m'])
                packet['prior_box_on_map'] = envelope(overview, previous_region)
            except (ValueError,KeyError):
                pass
        revision = self.raw.request(dict(context,feedback=[*context.get('feedback',[]),
                                            dict(registered_route_map=packet)]), [main,overview])
        choice = self.policy.read_action(revision,validate=True)
        transferred = None
        witness = {}
        selected_view = choice.get('view_id')
        if choice.get('action') == 'locate' and choice.get('target') == 'final':
            mapped = None
            if selected_view == view_id:
                mapped = resolve_region(a.env,overview,choice['bbox'],sources)
            elif (selected_view == main['view_id'] and selected_view in self.successful_views
                    and observed_box(main,choice['bbox'])):
                try:
                    localized = a.env.locate(main,choice['bbox'])
                except ValueError:
                    pass
                else:
                    mapped = dict(view_id=selected_view,bbox=choice['bbox']), Polygon(localized['polygon_xy_m'])
            if mapped:
                native, region = mapped
                admissible = previous_region is None or overlap(previous_region,region) < .85
                if admissible and self.require_witness:
                    visits = review_visits(a)
                    before = native_support(a, previous_region, self.successful_views, visits)
                    after = native_support(a, region, self.successful_views, visits)
                    admissible = after[0] > 0 and (after[0] > before[0] or
                        after[0] == before[0] and after[1] > before[1] + .05)
                    witness = dict(draft_native_support=before, alternative_native_support=after,
                                   native_witness_accepted=admissible)
                if admissible:
                    transferred = dict(choice,**native)
                    if previous_region is not None:
                        self.retained = dict(round=a.round,draft=draft,source=source,alternative=region)
        elif (selected_view == view_id and choice.get('action') == 'explore'
                and choice.get('mode') == 'point' and action != 'locate'):
            x,y = choice['point']
            # A positive-area pixel patch forces the same observable support and provenance checks.
            mapped = resolve_region(a.env,overview,[x-.5,y-.5,x+.5,y+.5],sources)
            if mapped:
                xy = world(overview,[[x,y]])[0]
                length = math.dist(xy,a.position) / main['height_m']
                if length >= .12:
                    turn = angle_delta(bearing(a.position,xy),a.heading)
                    transferred = dict(action='explore',mode='offset',turn_deg=turn,
                                       step_scale=min(length,.65),reason=choice['reason'])
        a.event('history_route_map', map_view_id=view_id,
                sources=[v['view_id'] for v in sources], heading_basis=label,
                query_action=action, model_action=choice.get('action'), selected_view=choice.get('view_id'),
                transferred=transferred, query_status=revision.get('status'), **witness)
        if transferred is None:
            return original
        return dict(revision,action_source='history_route_map',response=dict(revision['response'],
                                                                            text=json.dumps(transferred)))
