"""Target proposals, comparative crops and independent review in the navigation loop."""

import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from .geometry import box_points, normalized, world
from .grounding import observation_query
from .runtime import Halt

SYSTEM = """Inspect the original aerial scene and the enlarged, numbered RGB panels.
Identify the requested destination instance. A named road or other reference is a clue,
not the destination unless the instruction asks for it. For EACH labeled candidate
return identity (object category), appearance (requested shape, material or color),
and relation (requested placement relative to surrounding landmarks) as one of
"supports", "contradicts", "unknown". Use unknown when a detail is not visible.
Give a short reason citing the discriminating visible detail. The panels contain
context around the candidate: assess the indicated box, not its neighbors.
If an unlisted object is a stronger visible match, use "discovery" to propose its
box in an ORIGINAL scene, not in the sheet. This is an evidence report, not a stop.
Panels labeled T are search regions, not object proposals. Inspect their contents
and map a discovery into its original scene. Only assess IDs labeled C.
Return JSON {"assessments":[{"id":"C1","identity":"supports","appearance":"unknown",
"relation":"unknown","reason":"..."}],"discovery":null}. A discovery has view_id,
bbox [x1,y1,x2,y2] in [0,1000], identity, appearance, relation and reason."""

COLORS = {
    'red': (172, 58, 51),
    'orange': (207, 128, 58),
    'yellow': (205, 184, 85),
    'green': (72, 116, 60),
    'blue': (68, 123, 173),
    'brown': (126, 91, 65),
    'beige': (189, 170, 143),
    'gray': (131, 131, 131),
    'white': (213, 213, 213),
    'black': (53, 53, 53),
}
FACETS = ('identity', 'appearance', 'relation')
STATUS = {'supports': 1, 'unknown': 0, 'contradicts': -1}


def category(text):
    category_name = observation_query(text, 'category')
    if category_name.lower() in ('roof', 'house', 'warehouse'):
        return 'building'
    if category_name != text or ' ' not in category_name:
        return category_name.lower()
    match = re.search(
        r'\b(dock|boat|tower|playground|roundabout|intersection|fountain|tank|helipad)s?\b', text, re.I
    )
    return match.group(1).lower() if match else None


def overlap(a, b):
    if not a.intersects(b):
        return 0.0
    area = a.intersection(b).area
    return area / max(1e-9, a.area + b.area - area)


def pixels(box, size):
    w, h = size
    return (
        max(0, int(box[0] * w / 1000)),
        max(0, int(box[1] * h / 1000)),
        min(w, math.ceil(box[2] * w / 1000)),
        min(h, math.ceil(box[3] * h / 1000)),
    )


def window(box, scale, minimum=0):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    side = min(1000, max(minimum, scale * max(box[2] - box[0], box[3] - box[1])))
    x = max(0, min(cx - side / 2, 1000 - side))
    y = max(0, min(cy - side / 2, 1000 - side))
    return [x, y, x + side, y + side]


def landmarks(agent, text):
    text = ' ' + re.sub(r'[^\w]+', ' ', text.casefold()).strip() + ' '
    return [
        v
        for v in agent.episode['agent_input']['named_landmarks']
        if v.get('name') and ' ' + re.sub(r'[^\w]+', ' ', v['name'].casefold()).strip() + ' ' in text
    ]


def observations(agent, target, wanted):
    for event in agent.events:
        if event.get('origin') == 'history_landmark':
            continue
        if event['kind'] == 'tool' and event['output'].get('status') == 'ok':
            action = event['input']
            query = action.get('query', '')
            if query.casefold() == target.casefold() or (wanted and category(query) == wanted):
                yield event['round'], action['tool'], action.get('view_id'), event['output'].get(
                    'candidates', []
                )
        elif event['kind'] == 'candidate' and event.get('target') == 'final':
            candidate = event['candidate']
            view = agent.env.views.get(candidate['view_id'])
            if not view or view['view_id'] not in agent.allowed:
                continue
            main = agent.main_parent(view)
            points = np.asarray(normalized(main, candidate['polygon_xy_m']))
            box = np.clip([*points.min(axis=0), *points.max(axis=0)], 0, 1000).tolist()
            if box[0] < box[2] and box[1] < box[3]:
                yield event['round'], 'visual_proposal', main['view_id'], [dict(bbox=box)]


def collect(agent, scene=None):
    """Group world footprints. With a scene, return instances observed at that camera pose."""
    entities = []
    target = agent.observation_target()
    wanted = category(target)
    scene_pose = tuple(round(t, 2) for p in scene['world_corners_xy_m'] for t in p) if scene else None
    references = landmarks(agent, agent.episode['agent_input']['instruction_raw'])
    rejected = []
    for row in agent.memory['candidates']:
        if row.get('target') == 'final' and row.get('status') == 'reject' and row.get('polygon_xy_m'):
            rejected.append(Polygon(row['polygon_xy_m']))
    for visit, backend, view_id, proposals in observations(agent, target, wanted):
        v = agent.env.views.get(view_id)
        if not v or (view_id not in agent.allowed and (scene is None or view_id != scene['view_id'])):
            continue
        parent = agent.main_parent(v) if scene else v
        if parent['source'] != 'main':
            continue
        pose = tuple(round(t, 2) for p in parent['world_corners_xy_m'] for t in p)
        for c in proposals:
            box = c['bbox']
            footprint = Polygon(world(v, box_points(box)))
            if footprint.is_empty or footprint.area <= 0:
                continue
            if parent is not v:
                points = np.asarray(normalized(parent, list(footprint.exterior.coords)[:-1]))
                box = np.clip([*points.min(axis=0), *points.max(axis=0)], 0, 1000).tolist()
            xy = footprint.centroid
            # A named street can be a long extent. Use distance to its footprint.
            distance = math.inf
            for ref in references:
                extent = ref.get('bbox_xy_m')
                if extent:
                    d = math.hypot(
                        max(extent[0] - xy.x, 0, xy.x - extent[2]),
                        max(extent[1] - xy.y, 0, xy.y - extent[3]),
                    )
                else:
                    d = math.dist((xy.x, xy.y), ref['xy_m'])
                distance = min(distance, d)
            prior = 0.6 * float(c.get('score') or 0) + math.exp(-distance / max(1.0, parent['height_m'] / 4))
            contradiction = max((overlap(footprint, p) for p in rejected), default=0)
            prior -= 1.4 * contradiction
            item = dict(
                view=parent,
                box=box,
                mask=c.get('mask_path') if parent is v else None,
                prior=prior,
                footprint=footprint,
                pose=pose,
                backend=backend,
                round=visit,
            )
            best = max(
                ((overlap(footprint, x['polygon']), i) for i, x in enumerate(entities)), default=(0, -1)
            )
            if best[0] >= 0.42:
                group = entities[best[1]]
                group['poses'].add(pose)
                group['backends'].add(backend)
                # Use the clearest registered representation, retaining distinct sensors and poses.
                if (prior, visit) > (group['item']['prior'], group['item']['round']):
                    group['item'] = item
            else:
                group = dict(polygon=footprint, item=item, poses={pose}, backends={backend})
                entities.append(group)
            if scene_pose == pose:
                local = group.get('local')
                if local is None or (prior, visit) > (local['prior'], local['round']):
                    group['local'] = dict(item, view=scene)
    candidates = []
    for group in entities:
        item = group.get('local') if scene else group['item']
        if item is None:
            continue
        candidates.append(
            dict(
                item,
                weight=group['item']['prior']
                + 0.25 * math.log(min(4, len(group['poses'])))
                + 0.25 * math.log(len(group['backends'])),
                observations=len(group['poses']),
            )
        )
    return sorted(candidates, key=lambda row: row['weight'], reverse=True)


def visual_features(row, images, colors):
    view = row['view']
    ident = view['view_id']
    if ident not in images:
        with Image.open(view['image_path']) as im:
            images[ident] = im.convert('RGB')
    crop = pixels(row['box'], images[ident].size)
    rgb = np.asarray(images[ident].crop(crop).resize((24, 24)), dtype=float)
    selected = rgb.reshape(-1, 3)
    mask = row.get('mask')
    if mask and Path(mask).is_file():
        with Image.open(mask) as im:
            if im.size == images[ident].size:
                inside = (
                    np.asarray(im.convert('L').crop(crop).resize((24, 24), Image.Resampling.NEAREST)) > 0
                )
                if inside.any():
                    selected = rgb[inside]
    median = np.median(selected, axis=0)
    aspect = (row['box'][2] - row['box'][0]) / max(1, row['box'][3] - row['box'][1])
    nearest = min(COLORS, key=lambda name: np.linalg.norm(median - COLORS[name]))
    if colors:
        dist = min(float(np.linalg.norm(median - COLORS[name])) for name in colors)
        row['weight'] += 0.65 * math.exp(-(dist**2) / (2 * 55**2))
    row['signature'] = (nearest, round(math.log2(max(0.1, aspect))), row['pose'])


def panel_selection(candidates, limit=4):
    """Greedy weighted coverage of unresolved pairs using observable differences."""
    if not candidates:
        return []
    scores = np.array([r['weight'] for r in candidates])
    prob = np.exp(scores - scores.max())
    prob /= prob.sum()
    pairs = {}
    for i, a in enumerate(candidates):
        for j in range(i):
            b = candidates[j]
            differences = sum(x != y for x, y in zip(a['signature'], b['signature']))
            pairs[j, i] = float(prob[j] * prob[i]) * (1 + differences / 3)
    selected = []
    remaining = set(range(len(candidates)))
    while remaining and len(selected) < limit:

        def gain(i):
            return prob[i] + sum(w for pair, w in pairs.items() if i in pair)

        scenes = {candidates[i]['view']['view_id'] for i in selected}
        eligible = [
            i for i in sorted(remaining) if len(scenes) < 2 or candidates[i]['view']['view_id'] in scenes
        ]
        if not eligible:
            break
        i = max(eligible, key=gain)
        selected.append(i)
        remaining.remove(i)
        pairs = {p: w for p, w in pairs.items() if i not in p}
    return [candidates[i] for i in selected]


def search_tiles(view, colors, images):
    """Cover complementary areas with color/texture salience when detectors miss."""
    with Image.open(view['image_path']) as im:
        images[view['view_id']] = im.convert('RGB')
    with Image.open(view['valid_mask_path']) as im:
        valid = np.asarray(im.convert('L').resize((96, 96))) > 128
    rgb = np.asarray(images[view['view_id']].resize((96, 96)), dtype=float)
    gray = rgb.mean(axis=2)
    strength = np.hypot(*np.gradient(gray))
    if colors:
        strength = strength / 64 + max_color_match(rgb, colors)
    covered = np.zeros_like(valid)
    options = [window([x, y, x, y], 1, 440) for x in (220, 500, 780) for y in (220, 500, 780)]
    selected = []
    for _ in range(4):

        def gain(box):
            x, y, u, v = pixels(box, (96, 96))
            fresh = valid[y:v, x:u] & ~covered[y:v, x:u]
            return float(((0.05 + strength[y:v, x:u]) * fresh).sum())

        best = max(options, key=gain)
        if gain(best) <= 0:
            break
        options.remove(best)
        x, y, u, v = pixels(best, (96, 96))
        covered[y:v, x:u] = True
        selected.append(dict(view=view, box=best, observations=1))
    return selected


def max_color_match(rgb, colors):
    nearest = np.minimum.reduce([np.square(rgb - COLORS[name]).sum(axis=2) for name in colors])
    return np.exp(-nearest / (2 * 55**2))


def make_sheet(rows, images, output, tiles=False, scale=2.3):
    sheet = Image.new('RGB', (640, 640), (28, 28, 28))
    panels = []
    for i, row in enumerate(rows):
        view = row['view']
        image = images[view['view_id']]
        box = row['box']
        crop = box if tiles else window(box, scale, 55 if scale >= 2 else 20)
        patch = image.crop(pixels(crop, image.size)).resize((288, 288), Image.Resampling.LANCZOS)
        a, b, c, d = pixels(crop, image.size)
        x1, y1, x2, y2 = pixels(box, image.size)
        outline = [
            (x1 - a) * 288 / max(1, c - a),
            (y1 - b) * 288 / max(1, d - b),
            (x2 - a) * 288 / max(1, c - a),
            (y2 - b) * 288 / max(1, d - b),
        ]
        if not tiles:
            ImageDraw.Draw(patch).rectangle(outline, outline='yellow', width=1)
        x, y = (i % 2) * 320, (i // 2) * 320
        sheet.paste(patch, (x + 16, y + 24))
        name = ('T' if tiles else 'C') + str(i + 1)
        ImageDraw.Draw(sheet).text((x + 5, y + 6), name + '  ' + view['view_id'], fill='white')
        panels.append(dict(id=name, view_id=view['view_id'], bbox=box, observations=row['observations']))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    return (
        dict(
            view_id='evidence-' + output.stem,
            image_path=str(output.resolve()),
            image_size=[640, 640],
            source='evidence_sheet',
            image_up_heading_deg=0,
            annotation='Read-only chips; each retains its source camera orientation.',
        ),
        panels,
    )


def credibility(report):
    if (
        not isinstance(report, dict)
        or not isinstance(report.get('reason'), str)
        or not report['reason'].strip()
    ):
        return None
    try:
        values = [STATUS[report[k]] for k in FACETS]
    except (KeyError, TypeError):
        return None
    if values[0] != 1 or min(values) < 0 or sum(values) < 2:
        return None
    return sum(w * v for w, v in zip((1.0, 1.0, 1.2), values))


def valid_report(report, panels):
    if not isinstance(report, dict) or not isinstance(report.get('assessments'), list):
        return False
    items = report['assessments']
    if any(not isinstance(r, dict) or not isinstance(r.get('id'), str) for r in items):
        return False
    if sorted(r['id'] for r in items) != sorted(p['id'] for p in panels):
        return False
    discovery = report.get('discovery')
    evidence = items if discovery is None else [*items, discovery]
    return all(
        isinstance(r, dict)
        and isinstance(r.get('reason'), str)
        and r['reason'].strip()
        and all(isinstance(r.get(k), str) and r[k] in STATUS for k in FACETS)
        for r in evidence
    )


def select_report(report, rows, scenes):
    if not isinstance(report, dict) or not isinstance(report.get('assessments'), list):
        return None
    by_id = {f'C{i+1}': r for i, r in enumerate(rows)}
    assessments = report['assessments']
    if any(not isinstance(a, dict) or not isinstance(a.get('id'), str) for a in assessments):
        return None
    ids = [a['id'] for a in assessments]
    if sorted(ids) != sorted(by_id):
        return None
    choices = []
    for a in assessments:
        value = credibility(a)
        if value is not None:
            row = by_id[a['id']]
            choices.append((value + 0.25 * math.tanh(row['weight']), row['view'], row['box'], a['reason']))
    extra = report.get('discovery')
    value = credibility(extra)
    if value is not None and isinstance(extra.get('view_id'), str) and extra['view_id'] in scenes:
        box = extra.get('bbox')
        if (
            isinstance(box, list)
            and len(box) == 4
            and all(type(t) in (int, float) and 0 <= t <= 1000 for t in box)
            and box[0] < box[2]
            and box[1] < box[3]
        ):
            choices.append((value, scenes[extra['view_id']], box, extra['reason']))
    choices.sort(key=lambda c: c[0], reverse=True)
    if choices:
        first = Polygon(world(choices[0][1], box_points(choices[0][2])))
        choices = [
            choices[0],
            *(c for c in choices[1:] if overlap(first, Polygon(world(c[1], box_points(c[2])))) < 0.55),
        ]
    if not choices or (len(choices) > 1 and choices[0][0] - choices[1][0] < 0.18):
        return None
    return choices[0][1:]


class TargetEvidence:
    """Collect source-bound proposals and close-ups for the ordinary navigation decision."""

    def __init__(self, agent):
        if agent.target_evidence not in ('off', 'terminal', 'active'):
            raise ValueError('Unknown target evidence policy: ' + str(agent.target_evidence))
        self.agent = agent
        self.inspected_regions = {}

    def compare_zoom(self, focus, views, feedback):
        """Compare unresolved instances when the agent requests another local inspection."""
        agent = self.agent
        if getattr(agent, 'legs', None) and agent.phase != len(agent.legs) - 1:
            return
        scene = agent.main_parent(focus)
        region = Polygon(focus['world_corners_xy_m'])
        target = agent.observation_target()
        scope = (target, getattr(agent, 'phase', None))
        previous = self.inspected_regions.get(scope, ())
        self.inspected_regions[scope] = (*previous, region)
        unresolved = [
            Polygon(c['polygon_xy_m']) for c in agent.memory['candidates']
            if c.get('target') == 'final' and c.get('status') == 'uncertain' and c.get('polygon_xy_m')
        ]
        if not previous and not unresolved:
            return
        pool = [r for r in collect(agent, scene) if region.covers(r['footprint'].centroid)][:20]
        if len(pool) < 2:
            return
        centers = [r['footprint'].centroid for r in pool]
        repeated = any(sum(area.covers(point) for point in centers) >= 2 for area in previous)
        uncertain = any(overlap(candidate, r['footprint']) >= 0.42 for candidate in unresolved for r in pool)
        if not repeated and not uncertain:
            return
        images = {}
        colors = set(re.findall(r'\b\w+\b', target.lower().replace('grey', 'gray'))) & COLORS.keys()
        for row in pool:
            visual_features(row, images, colors)
        # Rank to choose what to inspect, then label in image order so C1 carries no priority.
        selected = sorted(panel_selection(pool), key=lambda r: (r['box'][0]+r['box'][2], r['box'][1]+r['box'][3]))
        similar_appearance = len({r['signature'][:2] for r in selected}) == 1
        scale = 4.5 if similar_appearance else 1.45
        path = agent.output / 'evidence' / (focus['view_id'] + '-comparison.png')
        sheet, panels = make_sheet(selected, images, path, scale=scale)
        agent.memory_view_ids.add(sheet['view_id'])
        if all(v['view_id'] != scene['view_id'] for v in views):
            views.append(scene)
        views.append(sheet)
        packet = dict(
            target=target, candidates=panels, read_only_sheet=sheet['view_id'], crop_scale=scale,
            instruction='Inspect the requested zoom and compare appearance and landmark relations. '
                        'Numbers follow image position. Consider other visible objects as well. '
                        'Use the original camera or zoom coordinates for a locate proposal.',
        )
        feedback[:] = [item for item in feedback if 'target_comparison' not in item]
        feedback.append(dict(target_comparison=packet))
        agent.event('target_comparison', source='requested_zoom',
                    basis='uncertain_review' if uncertain else 'repeated_inspection', **packet)

    def observe(self, main):
        agent = self.agent
        views = [main]
        tools = 0
        feedback = []
        if agent.reuse_observations and main['view_id'] in agent.allowed:
            feedback.append(
                dict(
                    observation='This is an already delivered main view, not a new observation. Pose and raster content are unchanged; compare prior candidate rejections in this same view.'
                )
            )
        # Optional experimental policy: inspect the current observation with a
        # local grounder before deciding to leave it. Counts toward tool limit.
        if (
            agent.observation_grounder
            and agent.max_tools > 0
            and agent.tool_status.get(agent.observation_grounder) == 'available'
        ):
            observation_key = agent.observation_cache_key(main)
            cached = agent.observation_cache.get(observation_key)
            if cached is not None:
                result, overlay = cached
                if overlay:
                    views = [main, overlay]
                feedback.append(dict(tool_result=result, reused_observation=True))
                agent.event(
                    'tool_reused',
                    backend=agent.observation_grounder,
                    view_id=main['view_id'],
                    note='Cached successful proposal result for the identical main observation; no new tool call',
                )
            else:
                tools = 1
                action = dict(
                    action='tool',
                    tool=agent.observation_grounder,
                    view_id=main['view_id'],
                    query=observation_query(agent.observation_target(), agent.observation_query_mode),
                    reason='Observation proposal policy; full instruction retained for candidate selection',
                )
                result, overlay = agent.ground(main, action['tool'], action['query'], tools)
                if overlay:
                    views = [main, overlay]
                feedback.append(dict(tool_result=result))
                agent.event('tool', input=action, output=result, origin='observation_policy')
                if agent.reuse_observations and result['status'] == 'ok':
                    agent.observation_cache[observation_key] = (result, overlay)
        return views, tools, feedback

    def use_tool(self, action, main, view, views, feedback, tool_index):
        agent = self.agent
        if action['tool'] == 'zoom':
            zoom = agent.env.zoom(view, action['bbox'], f'r{agent.round:02d}-zoom{tool_index}')
            result = dict(status='ok', tool='zoom', view_id=zoom['view_id'])
            views = [main, zoom]
        else:
            result, overlay = agent.ground(view, action['tool'], action['query'], tool_index)
            if overlay:
                views = [main, overlay]
        feedback.append(dict(tool_result=result))
        agent.event('tool', input=action, output=result)
        if agent.target_evidence == 'active' and action['tool'] == 'zoom':
            self.compare_zoom(zoom, views, feedback)
        return views

    def submit(self, action):
        agent = self.agent
        view = agent.env.view(action['view_id'], agent.allowed)
        candidate = agent.env.locate(view, action['bbox'])
        agent.event('candidate', candidate=candidate, target=action['target'], reason=action['reason'])
        agent.review(action, agent.main_parent(view), candidate)

    def review(self, proposal, main, candidate):
        agent = self.agent
        tag = 'evidence-review' if agent.evidence_review else 'review'
        if getattr(agent, 'archive_review', False):
            tag = 'history-review'
        detail = agent.env.review(candidate, main, f'r{agent.round:02d}-{tag}')
        detail = agent.env.mark_review(detail, candidate)
        agent.event('review_created', candidate=candidate, view=agent.safe_view(detail))
        footprint = np.asarray(normalized(detail, candidate['polygon_xy_m']))
        review_candidate = dict(
            candidate,
            target=proposal['target'],
            public_geometry=agent.candidate_context(
                candidate['center_xy_m'], agent.episode, agent.position, agent.heading
            ),
            projection_in_review=dict(
                view_id=detail['view_id'],
                bbox=[*footprint.min(axis=0).tolist(), *footprint.max(axis=0).tolist()],
                note='Geometric projection of the unconfirmed proposal; refine or reject from RGB',
            ),
        )
        feedback = []
        for invalid in range(3):
            answer = agent.ask('review', [main, detail], 0, candidate=review_candidate, feedback=feedback)
            agent.remember(answer)
            if answer['verdict'] != 'confirm':
                if agent.review_triggered and proposal['target'] == 'final':
                    agent.review_memory_active = True
                if agent.consensus_memory:
                    agent.memory.pop('tentative_final', None)
                agent.record_evidence(candidate, main, answer, proposal['target'])
                agent.record_alternatives(answer, candidate, main, detail, proposal['target'])
                agent.memory['candidates'].append(
                    dict(
                        candidate,
                        target=proposal['target'],
                        status=answer['verdict'],
                        reason=answer['reason'],
                    )
                )
                agent.event('review_result', answer=answer, candidate=candidate)
                agent.reobserve_if_stalled(candidate, main, proposal['target'])
                return
            try:
                view = agent.env.view(answer['view_id'], {main['view_id'], detail['view_id']})
                refined = agent.env.locate(view, answer['bbox'])
            except ValueError as exc:
                feedback.append(dict(error=str(exc)))
                agent.event('invalid_review', error=str(exc))
                continue
            agent.record_evidence(refined, main, answer, proposal['target'])
            agent.event('review_result', answer=answer, candidate=candidate, refined=refined)
            if proposal['target'] == 'auxiliary':
                agent.auxiliary_confirmed(refined, answer['reason'])
            else:
                if agent.confirmation_consistent(refined, main):
                    agent.final_confirmed(refined, answer['reason'], view)
            return
        raise Halt('invalid_review_limit')

    def ground(self, view, name, query, tool_index, *, auxiliary=False):
        agent = self.agent
        grounder = agent.grounders.get(name)
        if grounder is None:
            return (
                dict(
                    status='unavailable',
                    backend=name,
                    candidates=[],
                    error='Service not configured; this is not evidence of absence',
                ),
                None,
            )
        result = grounder.candidates(
            view, query, agent.output / 'tools' / f'r{agent.round:02d}-{tool_index}.json'
        )
        result = {k: v for k, v in result.items() if k not in ('raw', 'input', 'signature')}
        overlay = None
        if result['status'] == 'ok':
            valid = []
            rejected = []
            for candidate in result['candidates']:
                try:
                    located = agent.env.locate(view, candidate['bbox'])
                except ValueError as exc:
                    rejected.append(dict(candidate_id=candidate['candidate_id'], error=str(exc)))
                else:
                    valid.append(
                        dict(
                            candidate,
                            public_geometry=agent.candidate_context(
                                located['center_xy_m'], agent.episode, agent.position, agent.heading
                            ),
                        )
                    )
                    if agent.remember_proposals and not auxiliary:
                        agent.evidence_memory.record(
                            located,
                            view,
                            agent.observation_target(),
                            getattr(self, 'phase', None),
                            'proposed',
                            'Detector proposal for query: ' + query,
                        )
            result['candidates'] = valid
            result['rejected_candidates'] = rejected
            if valid and not auxiliary:
                overlay = agent.env.tool_overlay(view, valid, f'r{agent.round:02d}-{name}{tool_index}')
        return result, overlay

    def recover(self, used):
        if self.agent.target_evidence != 'off':
            search(self.agent, used)


def assess(agent, context, views):
    record = agent.model.request(context, views)
    if record['status'] != 'ok':
        agent.event('target_evidence_abstain', reason='request_failed')
        return None, None
    raw = record['response']['text']
    try:
        report = json.loads(raw)
    except (TypeError, ValueError):
        report = None
    return report, raw


def search(agent, used):
    """One bounded evidence acquisition, followed by the native independent review."""
    fallback = agent.termination
    if (
        fallback not in ('give_up', 'step_limit', 'interface_error', 'invalid_review_limit')
        or agent.final is not None
    ):
        return
    if agent.model.cursor + 3 > agent.model.max_requests or used >= agent.max_tools:
        return
    main = agent.current_main
    if main is None or main['view_id'] not in agent.allowed:
        return
    if getattr(agent, 'legs', None) and agent.phase != len(agent.legs) - 1:
        return
    # An interrupted API call cannot supply evidence.
    if agent.events and any(
        e['kind'] == 'model_response' and e['status'] != 'ok' for e in agent.events[-6:]
    ):
        return
    target = agent.observation_target()
    candidates = collect(agent)
    query = category(target)
    agent.event('target_evidence_started', trigger=fallback, candidates=len(candidates), query=query)
    if len(candidates) < 2 and query:
        tried = {
            (e['input'].get('tool'), e['input'].get('query', '').casefold())
            for e in agent.events
            if e['kind'] == 'tool' and e['input'].get('view_id') == main['view_id']
        }
        backend = next(
            (
                b
                for b in ('sam3', 'dino')
                if agent.tool_status.get(b) == 'available' and (b, query) not in tried
            ),
            None,
        )
        if backend:
            used += 1
            result, _ = agent.ground(main, backend, query, used)
            action = dict(
                action='tool',
                tool=backend,
                view_id=main['view_id'],
                query=query,
                reason='Independent target category proposals',
            )
            agent.event('tool', input=action, output=result, origin='target_evidence')
            candidates = collect(agent)
    # A contact sheet is one batch crop from delivered RGB. If only the sensor fit,
    # inspect its original scene and boxes without generating another tool output.
    images = {}
    colors = set(re.findall(r'\b\w+\b', target.lower().replace('grey', 'gray'))) & COLORS.keys()
    pool = candidates[:20]
    if used >= agent.max_tools:
        pool = [r for r in pool if r['view']['view_id'] == main['view_id']]
    for row in pool:
        visual_features(row, images, colors)
    selected = panel_selection(pool)
    scenes = {r['view']['view_id']: r['view'] for r in selected} or {main['view_id']: main}
    views = list(scenes.values())
    tiles = []
    if used < agent.max_tools and not selected:
        tiles = search_tiles(main, colors, images)
    if used < agent.max_tools and (selected or tiles):
        sheet, panels = make_sheet(
            selected or tiles, images, agent.output / 'evidence' / 'panels.png', tiles=bool(tiles)
        )
        views.append(sheet)
        used += 1
        agent.memory_view_ids.add(sheet['view_id'])
        agent.event(
            'tool',
            input=dict(action='tool', tool='contrast_crop', view_id=views[0]['view_id']),
            output=dict(status='ok', panel_count=len(panels)),
            origin='target_evidence',
        )
    else:
        panels = [
            dict(id=f'C{i+1}', view_id=r['view']['view_id'], bbox=r['box'], observations=r['observations'])
            for i, r in enumerate(selected)
        ]
    source = agent.episode['agent_input']
    context = dict(
        mode='target_evidence',
        instruction_raw=source['instruction_raw'],
        turns=source['turns'],
        target=target,
        panels=[] if tiles else panels,
        search_tiles=panels if tiles else [],
        named_references=landmarks(agent, source['instruction_raw']),
        coordinate_frame=source['coordinate_frame'],
        initial_pose=source['initial_pose'],
    )
    report, raw = assess(agent, context, views)
    if raw is None:
        return
    valid = valid_report(report, context['panels'])
    choice = select_report(report, selected, scenes) if valid else None
    if choice is None and agent.model.cursor + 3 <= agent.model.max_requests:
        followup = None
        if not valid:
            followup = 'Repair the JSON. Each facet MUST be exactly supports, contradicts, or unknown. Move descriptions and object names into reason.'
        elif selected and used < agent.max_tools:
            viable = [r for r in report['assessments'] if r['identity'] != 'contradicts']
            if viable:
                relation_missing = sum(r['relation'] == 'unknown' for r in viable)
                appearance_missing = sum(r['appearance'] == 'unknown' for r in viable)
                scale = 4.5 if relation_missing > appearance_missing else 1.45
                sheet, _ = make_sheet(
                    selected, images, agent.output / 'evidence' / 'second-look.png', scale=scale
                )
                agent.memory_view_ids.add(sheet['view_id'])
                views = [*scenes.values(), sheet]
                agent.event(
                    'tool',
                    input=dict(action='tool', tool='contrast_crop', view_id=views[0]['view_id']),
                    output=dict(status='ok', scale=scale, panel_count=len(selected)),
                    origin='target_evidence',
                )
                followup = 'Use the new crop scale to resolve the uncertain facet. Retain unknown when the new pixels are insufficient.'
        if followup:
            agent.event('target_evidence_followup', reason=followup, initial_report=report)
            report, raw = assess(agent, dict(context, previous_report=raw[:5000], followup=followup), views)
            if raw is None:
                return
            choice = (
                select_report(report, selected, scenes) if valid_report(report, context['panels']) else None
            )
    agent.event('target_evidence_assessment', report=report, selected=bool(choice))
    if not choice:
        return
    view, box, reason = choice
    try:
        candidate = agent.env.locate(view, box)
    except ValueError:
        return
    agent.event('candidate', candidate=candidate, target='final', reason=reason, origin='target_evidence')
    agent.termination = None
    agent.evidence_review = True
    try:
        agent.review(dict(target='final', reason=reason), view, candidate)
    finally:
        agent.evidence_review = False
        if agent.termination is None:
            agent.termination = fallback
