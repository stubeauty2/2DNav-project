"""CityNav navigation actions, model prompts and observation conventions."""
import json
import math

import numpy as np
from PIL import Image
from shapely.geometry import Polygon
from shapely.ops import unary_union

from CityNav.adapter import ENABLE_THINKING, GENERIC, MAX_REQUESTS, words
from CityNav.contracts import public_episode, validate_action
from CityNav.prompts import REVIEW_SYSTEM, SYSTEM
from navcore.geometry import bearing, box_points, normalized, project, rect_corners
from navcore.model import NavigationModel, fold_review_evidence
from navcore.navigation import NavigationAgent
from navcore.runtime import Halt, model_context
from navcore.transport import DEFAULT_URL, call_model
from navcore.views import Environment as RasterEnvironment


def heading_of_view(view):
    if view.get('source') in ('history_sheet', 'evidence_sheet'):
        return view['image_up_heading_deg']
    c=np.asarray(view['world_corners_xy_m'],dtype=float)
    return bearing((c[2]+c[3])/2,(c[0]+c[1])/2)

def overlaps(a,b):
    """Separating-axis test for two convex polygons (inclusive boundaries)."""
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    for poly in (a,b):
        for p,q in zip(poly,np.roll(poly,-1,axis=0)):
            edge=q-p;axis=np.array([-edge[1],edge[0]])
            if np.linalg.norm(axis)<1e-12:continue
            x,y=a@axis,b@axis
            if x.max()<y.min()-1e-8 or y.max()<x.min()-1e-8:return False
    return True

def in_view(view, xy):
    p=normalized(view,[xy])[0]
    return all(-1e-8<=v<=1000+1e-8 for v in p)

def polygon_parts(shape):
    if shape.geom_type=='Polygon':
        return [shape] if shape.area>0.5 else []
    return [p for child in getattr(shape,'geoms',[]) for p in polygon_parts(child)]

def unseen_extent_hints(box, map_region, observed_region, position, heading, main_height):
    if not box:
        return dict(extent_observed_fraction=None,unobserved_extent_probes=[])
    region=Polygon(box_points(box)).intersection(map_region)
    if region.area<1e-8:
        return dict(extent_observed_fraction=None,unobserved_extent_probes=[])
    unseen=region.difference(observed_region)
    probes=[]
    for part in sorted(polygon_parts(unseen),key=lambda p:(-p.area,p.bounds))[:2]:
        point=part.representative_point()
        xy=[point.x,point.y]
        distance=float(np.linalg.norm(np.asarray(xy)-position))
        if distance<1e-6:continue
        h=bearing(position,xy)
        probes.append(dict(xy_m=xy,turn_deg=round((h-heading+180)%360-180,4),
                           step_scale=round(distance/main_height,8),
                           unobserved_component_area_m2=round(part.area,2)))
    return dict(extent_observed_fraction=round(max(0.,min(1.,1-unseen.area/region.area)),4),
                unobserved_extent_probes=probes)

def navigation_context(landmarks, position, heading, current_view, observed_views, specification, trajectory):
    corners=project(np.linalg.inv(specification['world_to_raster']),
                    box_points([0,0,*specification['image_size']]))
    map_region=Polygon(corners)
    # Include the current view delivered with this context. This is footprint
    # arithmetic only: no unobserved RGB is loaded to create the suggestions.
    observed_region=unary_union([Polygon(v['world_corners_xy_m']) for v in
                                 observed_views+[current_view]]).intersection(map_region)
    refs=[]
    for landmark in landmarks:
        xy=landmark['xy_m']
        delta=np.asarray(xy,dtype=float)-position
        distance=float(np.linalg.norm(delta))
        absolute=bearing(position,xy) if distance>1e-8 else None
        relative=(absolute-heading+180)%360-180 if absolute is not None else None
        pixel=project(specification['world_to_raster'],[xy])[0]
        within_map=all(0<=v<n for v,n in zip(pixel,specification['image_size']))
        visible=within_map and in_view(current_view,xy)
        box=landmark['bbox_xy_m']
        nearest=None
        if box:
            lo=np.array(box[:2]);hi=np.array(box[2:])
            nearest=float(np.linalg.norm(np.maximum(np.maximum(lo-position,np.asarray(position)-hi),0)))
        refs.append(dict(landmark_id=landmark['id'],name=landmark['name'],
            distance_to_center_m=round(distance,2),distance_to_extent_m=round(nearest,2) if nearest is not None else None,
            bearing_deg=round(absolute,2) if absolute is not None else None,
            turn_from_current_heading_deg=round(relative,2) if relative is not None else None,
            center_in_current_view=bool(visible),
            center_image_point=[round(v,1) for v in normalized(current_view,[xy])[0]] if visible else None,
            extent_overlaps_current_view=bool(overlaps(box_points(box),current_view['world_corners_xy_m'])) if box else bool(visible),
            center_previously_observed=bool(within_map and any(in_view(v,xy) for v in observed_views)),
            center_is_valid_exploration_waypoint=within_map,
            **unseen_extent_hints(box,map_region,observed_region,position,heading,current_view['height_m'])))
    return dict(source='public landmark catalog, public map calibration and executed trajectory only',
        current_main_view_id=current_view['view_id'],main_image_up_heading_deg=round(heading_of_view(current_view),2),
        map_corners_xy_m=corners,landmarks=refs,last_executed_moves=trajectory[-3:],
        note='Coverage and probes use only public reference extents and observed footprints. Probes are optional exploration positions, not detections or target predictions. No remote RGB or target coordinates are used.')


def distance_to_extent(point, box):
    return math.hypot(max(box[0]-point[0], point[0]-box[2], 0),
                      max(box[1]-point[1], point[1]-box[3], 0))


def named_references(instruction, landmarks):
    instruction = ' ' + ' '.join(words(instruction)) + ' '
    groups = {}
    for landmark in landmarks:
        tokens = words(landmark['name'])
        name = ' '.join(tokens)
        if any(t not in GENERIC for t in tokens) and ' ' + name + ' ' in instruction:
            groups.setdefault(name, []).append(landmark)
    return groups


def launch_landmark(context, main):
    """Suggest one existing exploration action when the named references localize one off-screen area."""
    groups = named_references(context['instruction_raw'], context['named_landmarks'])
    valid = {r['landmark_id'] for r in context['navigation']['landmarks'] if r['center_is_valid_exploration_waypoint']}
    radius = min(main['width_m'], main['height_m']) / 2
    options = []
    for entries in groups.values():
        for target in entries:
            center, box = target['xy_m'], target['bbox_xy_m']
            if target['id'] not in valid or not box:
                continue
            extent_radius = max(math.dist(center, p) for p in box_points(box))
            if extent_radius > radius:
                continue
            # At least one extent or public point for each exact name must fit
            # within a half-view of this center, even when a street has many segments.
            separation = max(min(distance_to_extent(center, ref['bbox_xy_m']) if ref['bbox_xy_m']
                                 else math.dist(center, ref['xy_m']) for ref in group)
                             for group in groups.values())
            if separation <= radius:
                options.append((separation, extent_radius, target['id'], target))
    if not options:
        return None
    xs, ys = zip(*(row[-1]['xy_m'] for row in options))
    if math.hypot(max(xs)-min(xs), max(ys)-min(ys)) > radius:
        return None
    target = min(options, key=lambda row: row[:3])[-1]
    # The reference must lie outside the launch image for every possible yaw.
    if math.dist(context['position_xy_m'], target['xy_m']) <= math.hypot(main['width_m'], main['height_m']) / 2:
        return None
    return dict(reference_name=target['name'], matched_names=sorted(groups),
                guidance='If the current RGB cannot establish the target, use this public reference for a new observation. Inspect the RGB there before proposing a target.',
                optional_action=dict(action='explore', mode='landmark', landmark_id=target['id'],
                                     reason='Inspect the area around the named reference.'))


def baseline_request(request, packed):
    def send(context, views):
        if (context.get('mode') == 'decision' and context.get('round') == 1 and views
                and views[0]['source'] == 'main' and 'navigation' in context):
            hint = launch_landmark(context, views[0])
            if hint:
                context = dict(context, reference_exploration=hint)
        if packed and context['mode'] != 'target_evidence':
            context = pack_catalog(context)
        return request(context, views)
    return send


def candidate_context(center, episode, position, heading):
    start = episode['agent_input']['initial_pose']['xy_m']
    prior = episode['initialization']['direction']
    initial_distance = math.dist(start, center)
    current_distance = math.dist(position, center)
    initial_bearing = bearing(start, center) if initial_distance > 1e-8 else None
    current_bearing = bearing(position, center) if current_distance > 1e-8 else None
    result = dict(
        source='Candidate projection, public initial pose and executed pose only',
        distance_from_initial_m=round(initial_distance, 2),
        bearing_from_initial_deg=round(initial_bearing, 2) if initial_bearing is not None else None,
        turn_from_initial_prior_deg=round((initial_bearing-prior+180)%360-180, 2)
            if initial_bearing is not None and prior is not None else None,
        distance_from_current_m=round(current_distance, 2),
        turn_from_current_heading_deg=round((current_bearing-heading+180)%360-180, 2)
            if current_bearing is not None else None,
        note='The initial direction is uncertain. These are geometric relations, not target evidence.')
    groups = {}
    for landmark in episode['agent_input']['named_landmarks']:
        name = landmark['name']
        distance = math.dist(center, landmark['xy_m'])
        box = landmark.get('bbox_xy_m')
        extent_distance = distance_to_extent(center, box) if box else None
        ref = dict(landmark_id=landmark['id'], distance_to_center_m=round(distance, 2),
                   distance_to_extent_m=round(extent_distance, 2) if extent_distance is not None else None)
        groups.setdefault(name, []).append(ref)
    result['public_reference_distances'] = [dict(name=name,
        nearest_center=min(refs, key=lambda r:r['distance_to_center_m']),
        nearest_extent=min((r for r in refs if r['distance_to_extent_m'] is not None),
                           key=lambda r:r['distance_to_extent_m'], default=None))
        for name, refs in sorted(groups.items())]
    result['reference_note'] = ('Distances are from this candidate, not the agent. Extents are catalog bounding '
        'rectangles, not exact building/road outlines. A zero extent distance is not identity confirmation.')
    return result


def safe_view(view):
    return model_context(dict({k:v for k,v in view.items() if k not in ('image_path','valid_mask_path','unmarked_image_path')},
                              image_up_heading_deg=heading_of_view(view)))

def pack_catalog(context):
    """Losslessly encode repeated public landmark fields for the large-catalog sensitivity run."""
    names = {}
    ref_keys = ['landmark_id','distance_to_center_m','distance_to_extent_m']

    def table(records):
        if not records:
            return []
        keys = list(records[0])
        if not all(set(r)==set(keys) for r in records):
            return records
        return dict(columns=keys,rows=[[r[k] for k in keys] for r in records])

    def visit(value):
        if isinstance(value,list):
            return [visit(v) for v in value]
        if not isinstance(value,dict):
            return value
        result = {}
        for key,item in value.items():
            if key=='public_reference_distances':
                records = []
                for r in item:
                    code = names.setdefault(r['name'],len(names))
                    center,extent = r['nearest_center'],r['nearest_extent']
                    if set(r)!={'name','nearest_center','nearest_extent'} or any(
                            set(ref)!=set(ref_keys) for ref in (center,extent) if ref is not None):
                        raise ValueError('Unknown field in public reference table')
                    unpack = lambda ref: [ref[k] for k in ref_keys] if ref is not None else None
                    records.append([code,unpack(center),'=' if extent==center else unpack(extent)])
                result[key] = records
            elif key in ('named_landmarks','landmarks') and isinstance(item,list) and all(isinstance(i,dict) for i in item):
                result[key] = table(item)
            else:
                result[key] = visit(item)
        return result
    packed = visit(context)
    packed['catalog_encoding'] = dict(
        names=list(names),reference_columns=ref_keys,
        instruction='Tables use rows in columns order. Each public_reference_distances row is '
                    '[name index, nearest center reference, nearest extent reference]. '
                    'Each reference follows reference_columns. An equals sign repeats the center reference.')
    return packed


class Model(NavigationModel):
    think_in_review = False
    safe_view = staticmethod(safe_view)

    @staticmethod
    def transport(*args, **kwargs):
        return call_model(*args, **kwargs)

    def __init__(self, directory, model, key, max_requests=MAX_REQUESTS, url=DEFAULT_URL,
                 enable_thinking=ENABLE_THINKING, thinking_budget=1024, decision_model='qwen3.5-flash', prefix_directory=None,
                 connect_timeout=None, request_timeout=90):
        super().__init__(directory, model, key, max_requests=max_requests, url=url,
                         enable_thinking=enable_thinking, thinking_budget=thinking_budget,
                         decision_model=decision_model, prefix_directory=prefix_directory,
                         decision_prompt=SYSTEM, review_prompt=REVIEW_SYSTEM,
                         connect_timeout=connect_timeout, request_timeout=request_timeout)


def parse_action(text):
    text=text.strip()
    if text.startswith('```') and text.endswith('```'):
        text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
    obj=json.loads(text)
    if not isinstance(obj,dict) or not isinstance(obj.get('reason'),str) or not obj['reason'].strip():
        raise ValueError('Return one JSON action with a nonempty reason')
    return obj


class Environment(RasterEnvironment):
    def main(self, position, heading, view_id):
        self.check_position(position)
        return self.render(rect_corners(position,heading,self.spec['main_width_m'],
                                       self.spec['main_height_m']),view_id,'main')

    def tool_overlay(self, view, candidates, view_id):
        from PIL import ImageDraw
        with Image.open(view['image_path']) as source:
            image=source.convert('RGBA')
        colors=[(255,60,60),(30,220,90),(70,140,255),(255,200,0)]
        for i,c in enumerate(candidates):
            self.locate(view,c['bbox'])
            color=colors[i%len(colors)]
            if c.get('mask_path'):
                with Image.open(c['mask_path']) as mask:
                    if mask.size!=image.size:raise ValueError('SAM3 mask dimensions differ from source view')
                    alpha=mask.convert('L').point(lambda v:80 if v else 0)
                    layer=Image.new('RGBA',image.size,(*color,0));layer.putalpha(alpha)
                    image=Image.alpha_composite(image,layer)
            draw=ImageDraw.Draw(image)
            box=[v*767/1000 for v in c['bbox']]
            draw.rectangle(box,outline=(*color,255),width=2)
            draw.text((box[0],box[1]),str(c['candidate_id']),fill=(*color,255))
        path=self.output/(view_id+'.png');image.convert('RGB').save(path)
        overlay=dict(view,view_id=view_id,image_path=str(path.resolve()),source='grounding_overlay',parent_id=view['view_id'])
        self.views[view_id]=overlay
        return overlay


class Agent(NavigationAgent):
    public_episode = staticmethod(public_episode)
    candidate_context = staticmethod(candidate_context)
    parse_action = staticmethod(parse_action)
    safe_view = staticmethod(safe_view)

    reuse_observations = False
    reference_history = False
    reference_recovery = False

    @staticmethod
    def validate_action(action, review=False, alternatives=False):
        return validate_action(action, review=review)

    def request_context(self, mode, feedback, tools, candidate, main):
        context = self.context(mode, feedback, tools, candidate, displayed_main=main)
        if self.reference_recovery and mode == 'decision' and self.round and main['source'] == 'main':
            self.add_reference_probe(context, main)
        return context

    def observe(self):
        main, views, tools, feedback = super().observe()
        if not self.reference_history or not self.round:
            return main, views, tools, feedback
        recalled = self.reference_frame(main, views)
        if recalled:
            view, note = recalled
            views = [*views, view]
            feedback = [*feedback, dict(reference_view_memory=note)]
            self.event('history_city_reference_frame', **note)
        return main, views, tools, feedback

    def reference_frame(self, main, views):
        """Retrieve verified prior RGB that shows named references missing from the current camera."""
        shown = [event for event in self.events if event['kind'] == 'history_city_reference_frame']
        if len(shown) >= 2:
            return None
        source = self.episode['agent_input']
        refs = named_references(source['instruction_raw'], source['named_landmarks'])
        missing = {name: entries for name, entries in refs.items()
                   if not any(in_view(main, r['xy_m']) for r in entries)}
        if not missing:
            return None
        current = Polygon(main['world_corners_xy_m'])
        exclude = {v['view_id'] for v in views} | {row['prior_view_id'] for row in shown}
        best = None
        for visit in reversed(self.memory['visits'][:-1]):
            ident = visit['view_id']
            if ident in exclude or ident not in self.allowed:
                continue
            old = self.env.views[ident]
            area = Polygon(old['world_corners_xy_m'])
            names = sorted(name for name, entries in missing.items() if any(in_view(old,r['xy_m']) for r in entries))
            if not names or area.area <= 0:
                continue
            novelty = area.difference(current).area / area.area
            if novelty < .25:
                continue
            rank = (len(names), novelty)
            if best is None or rank > best[0]:
                note = dict(prior_view_id=ident, current_view_id=main['view_id'], reference_names=names,
                            displacement_from_prior_xy_m=[round(a-b, 1) for a,b in zip(self.position, visit['xy_m'])],
                            guidance='Compare these named reference locations with the current camera and the instruction.')
                best = rank, old, note
        return (best[1], best[2]) if best else None

    def add_reference_probe(self, context, main):
        """After a failed final review, rank unseen components of the named public reference extents."""
        from navcore.history import review_visits

        shown = [e for e in self.events if e['kind'] == 'history_city_reference_probe']
        if any(e['round'] == self.round for e in shown):
            context['reference_recovery'] = shown[-1]['proposal']
            return
        if len(shown) >= 2:
            return
        objections = review_visits(self)
        if not objections or objections[-1]['round'] != self.round-1:
            return
        groups = named_references(context['instruction_raw'], context['named_landmarks'])
        names = {r['id']: name for name, entries in groups.items() for r in entries}
        radius = min(main['width_m'], main['height_m']) / 2
        attempted = [e['proposal']['waypoint_xy_m'] for e in shown]
        best = None
        for ref in context['navigation']['landmarks']:
            name = names.get(ref['landmark_id'])
            if name is None:
                continue
            for probe in ref['unobserved_extent_probes']:
                xy = probe['xy_m']
                if any(math.dist(xy, q) < radius/2 for q in attempted):
                    continue
                supported = sum(any((distance_to_extent(xy, entry['bbox_xy_m']) if entry['bbox_xy_m']
                                     else math.dist(xy, entry['xy_m'])) <= radius for entry in group)
                                for group in groups.values())
                if supported != len(groups):
                    continue
                gain = min(1., probe['unobserved_component_area_m2'] / (main['width_m']*main['height_m']))
                rank = gain / (1. + probe['step_scale'])
                if best is None or rank > best[0]:
                    best = rank, name, probe
        if best is None:
            return
        _, name, probe = best
        proposal = dict(reference_name=name, previous_review=objections[-1]['verdict'],
                        waypoint_xy_m=probe['xy_m'], guidance='Inspect this unobserved reference area with a new camera.',
                        optional_action=dict(action='explore', mode='offset', turn_deg=probe['turn_deg'],
                                             step_scale=probe['step_scale'], reason='Inspect uncovered reference extent.'))
        self.event('history_city_reference_probe', proposal=proposal)
        context['reference_recovery'] = proposal

    def context(self, mode, feedback, tools, candidate=None, displayed_main=None):
        context = super().context(mode, feedback, tools, candidate)
        context['allowed_actions'] = (
            ['review'] if mode == 'review' else ['explore', 'locate', 'tool', 'give_up']
        )
        context['navigation'] = navigation_context(
            context['named_landmarks'],
            self.position,
            self.heading,
            displayed_main or self.current_main,
            [self.env.views[k] for k in sorted(self.allowed)],
            self.env.spec,
            self.trajectory,
        )
        return context


class AdaptedAgent(Agent):
    @staticmethod
    def validate_action(action, review=False, alternatives=False):
        return validate_action(fold_review_evidence(action) if review else action, review=review)


if __name__ == "__main__":
    from navcore.runner import dataset_main

    dataset_main("CityNav")
