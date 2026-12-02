"""Register past visual evidence and associate candidate instances across views."""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import Polygon

from navcore.history_course import instances, launch_reference

from .geometry import bearing, box_points, normalized, project, world
from .history import angle_delta, review_visits, same_pose
from .history_route_map import envelope, reference_heading
from .target_evidence import (
    category,
    credibility,
    make_sheet,
    observations,
    overlap,
    pixels,
    valid_report,
)


def registered_pair(old, current, region, path):
    """Warp both observed masks into current-camera coordinates before comparing RGB."""
    size = tuple(current['image_size'])
    transform = np.linalg.inv(old['pixel_to_world']) @ current['pixel_to_world']
    # Camera matrices index pixel centers at integers. Pillow indexes their corners.
    half_pixel = np.array([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
    transform = half_pixel @ transform @ np.linalg.inv(half_pixel)
    coefficients = tuple((transform / transform[2, 2]).flatten()[:8])
    with Image.open(old['valid_mask_path']) as mask:
        warped = mask.convert('L').transform(size, Image.Transform.PERSPECTIVE, coefficients,
                                             resample=Image.Resampling.NEAREST)
    with Image.open(current['valid_mask_path']) as mask:
        valid = np.asarray(mask.convert('L')) >= 128
    common = valid & (np.asarray(warped) >= 128)
    if not valid.any():
        return None
    shared = common.sum() / valid.sum()
    # An almost identical or disjoint pair supplies little visual correspondence.
    if not .05 <= shared <= .95:
        return None
    with Image.open(old.get('unmarked_image_path', old['image_path'])) as image:
        previous = image.convert('RGB').transform(size, Image.Transform.PERSPECTIVE, coefficients,
                                                  resample=Image.Resampling.BILINEAR)
    with Image.open(current.get('unmarked_image_path', current['image_path'])) as image:
        present = image.convert('RGB')
    neutral = (55, 60, 66)
    previous.paste(neutral, mask=Image.fromarray(~common))
    present.paste(neutral, mask=Image.fromarray(~valid))
    # Mark the boundary inside the shared area, only where it borders newly seen pixels.
    new_ground = Image.fromarray((valid & ~common).astype('uint8') * 255)
    border = common & (np.asarray(new_ground.filter(ImageFilter.MaxFilter(5))) > 0)
    present.paste((70, 210, 235), mask=Image.fromarray(border))
    points = [tuple(p) for p in project(np.linalg.inv(current['pixel_to_world']), region)]
    for image, mask in ((previous, common), (present, valid)):
        outline = Image.new('L', size)
        ImageDraw.Draw(outline).line([*points, points[0]], fill=255, width=3)
        image.paste((255, 186, 62), mask=Image.fromarray((np.asarray(outline) > 0) & mask))
    w, h = size
    sheet = Image.new('RGB', (2*w, h))
    sheet.paste(previous)
    sheet.paste(present, (w, 0))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return dict(view_id=path.stem, image_path=str(path.resolve()), image_size=list(sheet.size),
                source='history_sheet', parent_id=None, image_up_heading_deg=current['image_up_heading_deg'],
                annotation='Left: earlier RGB registered to the current camera. Gray: no paired observation. '
                           'Right: current RGB. Cyan marks the edge of shared ground. Amber marks the earlier '
                           'candidate where visible. Both panels have identical ground coordinates. Read only.'), float(shared)


class RegisteredHistory:
    def __init__(self, agent, client):
        self.agent, self.client = agent, client
        self.shown = set()
        self.sheet_ids = set()

    def __getattr__(self, name):
        return getattr(self.client, name)

    @property
    def successful_views(self):
        return self.client.successful_views - self.sheet_ids

    def comparison_details(self, old, current, region, packet):
        return []

    def anchor(self, context, current):
        a = self.agent
        pair = next((f['forward_comparison'] for f in reversed(context.get('feedback', []))
                     if 'forward_comparison' in f), None)
        recall = context.get('historical_view_search')
        if pair:
            ident, bbox = pair['previous_view'], pair['provisional_bbox']
        elif recall and recall['candidate_regions']:
            ident, bbox = recall['view_id'], recall['candidate_regions'][0]['bbox']
        else:
            if reference_heading(a) is None:
                return None
            # Only transfer an objection across the very next physical observation.
            for visit in reversed(review_visits(a)):
                old = visit['pose']
                if (visit['round'] == a.round-1 and old['view_id'] in self.successful_views
                        and not same_pose(old, current)):
                    return old, list(visit['polygon'].exterior.coords)[:-1], visit['verdict']
            return None
        old = a.env.views.get(ident)
        if old and ident in self.successful_views and old['source'] == 'main':
            return old, world(old, box_points(bbox)), 'unverified'
        return None

    def request(self, context, views):
        if context.get('mode') != 'decision' or not views or views[0]['source'] != 'main':
            return self.client.request(context, views)
        current = views[0]
        anchor = self.anchor(context, current)
        if not anchor or same_pose(anchor[0], current):
            return self.client.request(context, views)
        old, region, status = anchor
        key = (old['view_id'], current['view_id'])
        if key in self.shown:
            return self.client.request(context, views)
        ident = f'paired-observation-{self.cursor:03d}'
        result = registered_pair(old, current, region, self.agent.output/'history_registration'/(ident+'.png'))
        if result is None:
            return self.client.request(context, views)
        sheet, shared = result
        inputs = list(views)
        if old['view_id'] not in {v['view_id'] for v in views}:
            inputs.append(old)
        packet = dict(earlier_camera=key[0], current_camera=key[1], shared_fraction=round(shared, 3),
                      earlier_candidate_status=status, registered_sheet=ident,
                      instruction='Compare the same ground on both sides and inspect newly revealed ground. '
                                  'Use the instruction to distinguish instances. Give action coordinates in an '
                                  'original camera. Prior visibility and an outline are not identity evidence.')
        supplementary = self.comparison_details(old, current, region, packet)
        readonly = {v['view_id'] for v in (sheet, *supplementary)}
        self.agent.memory_view_ids.update(readonly)
        self.sheet_ids.update(readonly)
        record = self.client.request(dict(context, paired_observation=packet), [*inputs, sheet, *supplementary])
        if record.get('status') == 'ok':
            self.shown.add(key)
            self.agent.event('history_registered_observation', **packet)
        return record


def stable_assignment(scores, minimum=.38, margin=.08):
    """Maximum-weight bipartite assignment and leave-one-edge-out ambiguity test."""
    def solve(forbidden=None):
        @lru_cache(None)
        def best(i, used):
            if i == len(scores):
                return 0., ()
            winner = best(i+1, used)
            for j, strength in enumerate(scores[i]):
                if strength <= minimum or used & (1 << j) or (i,j) == forbidden:
                    continue
                value, rest = best(i+1, used | (1 << j))
                value += strength - minimum
                if value > winner[0]:
                    winner = value, ((i,j), *rest)
            return winner
        return best(0,0)
    total, pairs = solve()
    return {j: i for i,j in pairs if total - solve((i,j))[0] >= margin}


def histogram(image, bbox):
    patch = image.crop(pixels(bbox, image.size)).resize((24,24), Image.Resampling.BILINEAR)
    bins = np.asarray(patch, dtype=np.int32) // 64
    index = bins[:,:,0]*16 + bins[:,:,1]*4 + bins[:,:,2]
    return np.bincount(index.ravel(), minlength=64)/index.size


def association_score(a, b, appearance):
    iou = overlap(a,b)
    scale = min(a.area,b.area)/max(a.area,b.area)
    if iou < .18 or scale < .25:
        return 0.
    center = a.centroid.distance(b.centroid)/math.sqrt(max(a.area,b.area))
    return .55*iou + .20*math.exp(-2*center) + .10*scale + .15*appearance


def earlier_visibility(view, region, mask):
    """Estimate observed coverage at the center and four corners, including map padding."""
    points = [region.centroid.coords[0], *list(region.exterior.coords)[:-1]]
    uv = np.asarray(normalized(view,points)) / 1000
    inside = ((uv>=0) & (uv<=1)).all(axis=1)
    ij = np.rint(uv[inside]*(np.array(mask.size)-1)).astype(int)
    return sum(mask.getpixel(tuple(p)) >= 128 for p in ij)/len(points)


class CorrespondenceHistory(RegisteredHistory):
    def anchor(self, context, current):
        a = self.agent
        if len(self.shown) >= 2:
            return None
        cue = super().anchor(context,current)
        if cue or not reference_heading(a):
            return cue
        # Retrieve a real prior observation when at least two current detections compete
        # and one of them can be checked in a translated earlier camera.
        local = instances(a,current)
        if len(local) < 2:
            return None
        best = None
        for visit in reversed(a.memory['visits'][:-1]):
            ident = visit['view_id']
            if ident not in self.successful_views or (ident,current['view_id']) in self.shown:
                continue
            old = a.env.views[ident]
            if same_pose(old,current) or math.dist(visit['xy_m'],a.position) < .12*current['height_m']:
                continue
            for conf, _, region in instances(a,old):
                fit = max(overlap(region,r[2]) for r in local)
                if fit >= .30 and (best is None or fit*conf > best[0]):
                    best = fit*conf, old, region
        if best:
            return best[1], list(best[2].exterior.coords)[:-1], 'earlier detection'
        return None

    def comparison_details(self, old, current, region, packet):
        agent = self.agent
        anchor = Polygon(region)
        previous = instances(agent,old)
        present = instances(agent,current)
        if not present:
            packet['correspondence_note'] = 'No current detector box to associate. Inspect the newly visible RGB directly.'
            return []
        # Keep the actual earlier proposal, even if the detector missed it.
        previous = [(1.,envelope(old,anchor),anchor),
                    *[r for r in previous if overlap(r[2],anchor)<.42]][:6]
        images = {}
        for view in (old,current):
            with Image.open(view.get('unmarked_image_path',view['image_path'])) as image:
                images[view['view_id']] = image.convert('RGB')
        before = [histogram(images[old['view_id']],r[1]) for r in previous]
        after = [histogram(images[current['view_id']],r[1]) for r in present]
        scores = [[association_score(a[2],b[2],np.minimum(before[i],after[j]).sum())
                   for j,b in enumerate(present)] for i,a in enumerate(previous)]
        matches = stable_assignment(scores)
        items = []
        with Image.open(old['valid_mask_path']) as source:
            mask = source.convert('L')
        for j, (conf, bbox, footprint) in enumerate(present):
            visible = earlier_visibility(old,footprint,mask)
            row = dict(view_id=current['view_id'], bbox=bbox, sampled_prior_coverage=visible)
            if j in matches:
                i = matches[j]
                row.update(relation='same ground region', earlier_bbox=previous[i][1],
                           earlier_anchor=(i==0), association=round(scores[i][j],3))
            else:
                row['relation'] = 'newly visible' if visible == 0 else 'cross-view identity unresolved'
            items.append(row)
        # Compare the anchor, its best supported counterpart and distinct rivals in native RGB.
        order = sorted(range(len(items)),key=lambda j:(0 if items[j].get('earlier_anchor') else
                       1 if items[j]['relation']=='newly visible' else 2, -present[j][0]))[:3]
        rows = [dict(view=old,box=previous[0][1],observations=1)]
        rows.extend(dict(view=current,box=present[j][1],observations=1) for j in order)
        sheet, panels = make_sheet(rows,images,agent.output/'history_registration'/
                                   (packet['registered_sheet']+'-instances.png'),scale=2.5)
        sheet['source'] = 'history_sheet'
        sheet['annotation'] = 'C1: earlier anchor. Other panels: current-camera proposals with surrounding context. Read only.'
        packet.update(associations=items, panels=[dict(id=p['id'],view_id=p['view_id'],bbox=p['bbox']) for p in panels],
                      correspondence_note='Association estimates physical overlap, not destination identity. Use the '
                                          'instruction and neighboring objects to compare the old anchor with distinct '
                                          'instances. A missing detector match is not evidence that ground was empty.')
        return [sheet]


VOTE_SYSTEM = """Compare the previously inspected boxed objects against the final destination in the ordered
navigation instruction. The visual report records observations about each box. A cue used to turn or pass
a landmark can refer to a different object. Select one listed panel only if its observed appearance and
placement together distinguish it from the competing instances. If several remain plausible, an object
is absent, or its identity depends on an unobserved detail, abstain. Return only a JSON object with exactly
two keys, selected_id (a listed panel ID, or null), and reason (a short sentence citing the distinguishing
observation or the missing evidence). Example abstention: {"selected_id":null,"reason":"Both roofs match."}."""


def visual_descriptions(report, panels):
    """Keep the reader's actual observations, including descriptive values used in place of facet labels."""
    rows = report.get('assessments') if isinstance(report,dict) else None
    if not isinstance(rows,list) or len(rows)!=len(panels):
        return None
    items = {}
    for r in rows:
        if not isinstance(r,dict) or not isinstance(r.get('id'),str):
            return None
        if not isinstance(r.get('reason'),str) or not r['reason'].strip() or r['id'] in items:
            return None
        items[r['id']] = {k:r[k][:1500] for k in ('identity','appearance','relation','reason')
                          if isinstance(r.get(k),str)}
    return items if set(items)=={p['id'] for p in panels} else None


def read_vote(response, panels):
    if response['status'] != 'ok':
        return None
    try:
        vote = json.loads(response['response']['text'])
    except (TypeError,ValueError):
        return None
    if (not isinstance(vote,dict) or set(vote) != {'selected_id','reason'} or
            not isinstance(vote['reason'],str) or not vote['reason'].strip()):
        return None
    ident = vote['selected_id']
    return vote if ident is None or isinstance(ident,str) and ident in {p['id'] for p in panels} else None


def distinct_winner(report, panels, draft_id):
    if not valid_report(report, panels):
        return None
    scores = {row['id']: credibility(row) for row in report['assessments']}
    alternatives = sorted(((v, k) for k, v in scores.items() if k != draft_id and v is not None), reverse=True)
    if not alternatives:
        return None
    best, ident = alternatives[0]
    rivals = [s for i, s in scores.items() if i != ident and s is not None]
    if rivals and best < max(rivals) + .7:
        return None
    return ident


def source_hypotheses(agent, delivered, draft, origin, launch):
    target = agent.observation_target()
    views = agent.env.views
    region = draft['footprint']
    rejected = [row['polygon'] for row in review_visits(agent) if row['verdict'] == 'reject']
    choices = []
    for visit, backend, ident, boxes in observations(agent, target, category(target)):
        if backend == 'visual_proposal' or ident not in delivered:
            continue
        view = views.get(ident)
        if not view or view['source'] not in ('main', 'zoom'):
            continue
        for item in boxes:
            confidence = float(item.get('score') or 0)
            if confidence < .2:
                continue
            footprint = Polygon(world(view, box_points(item['bbox'])))
            if (overlap(region, footprint) >= .42 or
                    any(overlap(p, footprint) >= .55 for p in rejected)):
                continue
            center = footprint.centroid.coords[0]
            course = bearing(origin, center)
            relevance = confidence
            if launch:
                relevance += .5 * math.cos(math.radians(angle_delta(course, launch[0])))
            choices.append(dict(view=view, box=item['bbox'], footprint=footprint, visit=visit,
                                priority=relevance, observations=1))
    selected = [draft]
    for row in sorted(choices, key=lambda r:r['priority'], reverse=True):
        if all(overlap(r['footprint'], row['footprint']) < .42 for r in selected):
            selected.append(row)
            if len(selected) == 4:
                break
    return selected


class ReferentHistory:
    def __init__(self, agent, policy, raw, apply_choices=True):
        self.agent, self.policy, self.raw = agent, policy, raw
        self.launch = launch_reference(agent.episode['agent_input'])
        self.checked = False
        self.apply_choices = apply_choices

    def __getattr__(self, name):
        return getattr(self.policy, name)

    def request(self, context, views):
        original = self.policy.request(context, views)
        a = self.agent
        if (self.checked or context['mode'] != 'decision' or self.cursor + 3 > self.max_requests or
                getattr(a, 'legs', None) and a.phase != len(a.legs)-1 or
                getattr(a, 'search_prior', None) and not a.prior_area_reached or
                getattr(a, 'ray', None) and not a.ray_ready or
                getattr(a, 'language_route', None) and not a.route_area_visited):
            return original
        action = self.policy.read_action(original, validate=True)
        if action.get('action') != 'locate' or action.get('target') != 'final':
            return original
        try:
            view = a.env.view(action['view_id'], self.successful_views)
            location = a.env.locate(view, action['bbox'])
        except (ValueError, KeyError):
            return original
        if view['source'] not in ('main', 'zoom', 'mandatory_review'):
            return original
        public = a.episode['agent_input']
        origin = public['initial_pose']['xy_m']
        draft = dict(view=view, box=action['bbox'], footprint=Polygon(location['polygon_xy_m']),
                     visit=a.round, observations=1)
        alternatives = source_hypotheses(a, self.successful_views, draft, origin, self.launch)
        if len(alternatives) < 2:
            return original
        poses = {tuple(round(n, 4) for p in a.main_parent(r['view'])['world_corners_xy_m'] for n in p)
                 for r in alternatives}
        memory = getattr(a, 'history_landmarks', None)
        hits = [h for h in memory.hits if h.camera['view_id'] in self.successful_views] if memory else []
        if not self.launch and len(poses) < 2 and not hits:
            return original
        self.checked = True
        rows = sorted(alternatives, key=lambda r:(r['view']['view_id'], sum(r['box'][::2]), sum(r['box'][1::2])))
        images = {}
        for row in rows:
            scene = row['view']
            if scene['view_id'] not in images:
                with Image.open(scene.get('unmarked_image_path', scene['image_path'])) as im:
                    images[scene['view_id']] = im.convert('RGB')
        sheet, panels = make_sheet(rows, images, a.output/'history_referents'/f'r{a.round:02d}.png', scale=3.2)
        a.memory_view_ids.add(sheet['view_id'])
        scenes = {}
        for row, panel in zip(rows, panels):
            main = a.main_parent(row['view'])
            scenes[main['view_id']] = main
            xy = row['footprint'].centroid.coords[0]
            panel.update(camera=main['view_id'], observation_round=row['visit'],
                         bearing_from_launch_deg=round(bearing(origin, xy), 1),
                         distance_from_launch_m=round(math.dist(origin, xy), 1))
            near = sorted(hits, key=lambda h:h.region.distance(row['footprint']))[:2]
            if near:
                panel['observed_references'] = [
                    dict(query=memory.cues[h.stage].query, camera=h.camera['view_id'],
                         separation_m=round(h.region.distance(row['footprint']), 1)) for h in near]
        packet = dict(mode='target_evidence', instruction_raw=public['instruction_raw'], turns=public['turns'],
                      initial_pose=public['initial_pose'], target=a.observation_target(), panels=panels,
                      coordinate_frame=public['coordinate_frame'],
                      historical_reference='Use the ordered dialogue to determine which bearings refer to '
                      'intermediate landmarks and which refer to the final object. Detector labels are provisional. '
                      'Each chip follows its source camera orientation. Assess each boxed object in the wider scene.')
        if self.launch:
            packet['first_operator_reference'] = dict(heading_deg=self.launch[0], clock_hour=self.launch[1])
        response = self.raw.request(packet, [*scenes.values(), sheet])
        report = None
        if response['status'] == 'ok':
            try:
                report = json.loads(response['response']['text'])
            except (ValueError, TypeError):
                pass
        index = next(i for i,row in enumerate(rows) if row is draft)
        draft_id = panels[index]['id']
        vote = None
        descriptions = visual_descriptions(report, panels)
        if valid_report(report, panels):
            chosen = distinct_winner(report, panels, draft_id)
            reason = next((r['reason'] for r in report['assessments'] if r['id']==chosen), '')
            decision = 'facets'
        elif descriptions:
            followup = dict(mode='history_referent_vote', target=packet['target'], turns=public['turns'],
                            panels=panels, visual_observations=descriptions)
            if self.launch:
                followup['first_operator_reference'] = packet['first_operator_reference']
            vote = read_vote(self.raw.request(followup, []), panels)
            chosen = vote['selected_id'] if vote else None
            reason = vote['reason'] if vote else ''
            decision = 'valid_vote' if vote else 'invalid_vote'
        else:
            chosen, reason, decision = None, '', 'incomplete_visual_report'
        rival = chosen if chosen != draft_id else None
        selected = rival if self.apply_choices else None
        a.event('history_referent_comparison', panels=panels, draft=draft_id, selected=selected,
                proposed_rival=rival, judgment=decision, vote=vote,
                delivered_poses=len(poses), observed_landmarks=len(hits), launch_reference=bool(self.launch),
                report=report, request=self.cursor-1)
        if selected is None:
            return original
        idx = next(i for i,p in enumerate(panels) if p['id'] == selected)
        row = rows[idx]
        try:
            a.env.locate(row['view'],row['box'])
        except ValueError:
            return original
        action = dict(action='locate', target='final', view_id=row['view']['view_id'], bbox=row['box'],
                      reason=reason[:1500])
        return dict(original, action_source='history_referent_comparison',
                    response=dict(original['response'], text=json.dumps(action)))
