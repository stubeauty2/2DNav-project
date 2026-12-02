"""Dataset-specific route following, exploration and physical stop rules."""
import math
import re

from AVDN.navigation import Agent as BaseAgent
from navcore.geometry import bearing, normalized, offset
from navcore.runtime import Halt
from SatNav.route_geometry import spiral_offsets

from .route_geometry import final_ray, guidance, numeric_route, project_ray
from .semantic_plan import REGIONS, aligned_heading, validate_plan


class Agent(BaseAgent):
    def memory_reobservation_pose(self, candidate, main):
        if self.language_route is None:
            return super().memory_reobservation_pose(candidate, main)
        endpoint = self.language_route['endpoint_xy_m']
        heading = self.language_route['final_heading_deg']
        index = getattr(self, 'memory_view_index', 0)
        self.memory_view_index = index + 1
        # Reobserve around the language stopping area with overlapping footprints.
        # The first view restores the language-defined terminal orientation.
        target = list(endpoint)
        if index > 0:
            angle = math.radians(heading + 90 * ((index - 1) % 4))
            radius = 0.2 * main['height_m']
            target = [endpoint[0] + radius * math.sin(angle),
                      endpoint[1] + radius * math.cos(angle)]
        distance = math.dist(self.position, target)
        maximum = 0.25 * main['height_m']
        if distance > maximum:
            target = [self.position[i] + (target[i] - self.position[i]) * maximum / distance
                      for i in (0, 1)]
        return target, heading

    def __init__(self, *args, route_diagnostics=None, route_guard=False, route_stop_gate=False, bounded_exploration=False, **kwargs):
        self.language_route = numeric_route(route_diagnostics)
        self.route_guard = route_guard
        self.route_stop_gate = route_stop_gate
        self.bounded_exploration = bounded_exploration
        self.route_area_visited = False
        super().__init__(*args, **kwargs)

    def move(self, xy, heading, source):
        if self.bounded_exploration and self.language_route is None and source.startswith('explore'):
            distance=math.dist(self.position,xy)
            maximum=.5*self.env.spec['main_height_m']
            if distance>maximum:
                proposed=xy[:]
                xy=[self.position[i]+(xy[i]-self.position[i])*maximum/distance for i in (0,1)]
                self.event('exploration_stride_clipped',proposed_xy_m=proposed,executed_xy_m=xy,
                           reason='Overlapping observations; a long instruction leg is not one camera hop')
        if self.route_guard and self.language_route is not None and source.startswith('explore') and not self.route_area_visited:
            endpoint=self.language_route['endpoint_xy_m']
            distance=math.dist(self.position,endpoint)
            if distance<=1.:
                self.route_area_visited=True
            else:
                step=math.dist(self.position,xy)
                after=math.dist(xy,endpoint)
                maximum=min(.7*self.env.spec['main_height_m'],distance)
                if after>=distance or step>maximum+1e-6:
                    original=dict(xy_m=xy,heading_deg=heading,source=source)
                    heading=bearing(self.position,endpoint,self.heading)
                    xy=[self.position[i]+(endpoint[i]-self.position[i])*maximum/distance for i in (0,1)]
                    self.event('language_motion_correction',proposed=original,executed_xy_m=xy,
                               reason='Approach complete numeric-language endpoint with overlapping views; never use GT')
                if math.dist(xy,endpoint)<=1.:
                    self.route_area_visited=True
        return super().move(xy,heading,source)

    def context(self, mode, feedback, tools, candidate=None):
        context = super().context(mode, feedback, tools, candidate)
        context['navigation_contract'] = dict(
            direction_role='initialization.direction estimates start-to-final displacement; NOT the first narrated route segment',
            original_first_heading_deg=self.episode['agent_input']['initial_pose']['heading_deg'],
            exploration='Use the final-direction prior to search for the final target. Choose movement distances for observing new areas; do not attach original first-segment distance to a different composed heading.',
            unresolved='If direction is null, current heading is only a fallback exploration heading, not a known final bearing.',
            stop='Target identity confirmation is followed by a separate language-conditioned physical stopping action.')
        if self.bounded_exploration and self.language_route is None:
            context['navigation_contract']['max_exploration_step_m']=.5*self.env.spec['main_height_m']
            context['navigation_contract']['distance_progress']='Original instruction distances describe whole route segments, not a fresh distance to repeat every round. Follow executed poses and inspect overlapping views; actual exploration hops are capped at half a footprint.'
        if self.language_route is not None:
            context['language_route_guidance'] = guidance(self.language_route,self.position,self.heading)
            context['language_route_guidance']['motion_guard_enabled']=self.route_guard
            context['language_route_guidance']['predicted_area_visited']=self.route_area_visited
            if self.route_stop_gate:
                context['language_route_guidance']['stop_verification']='If the language stopping area is outside the current view, a confirmed candidate remains provisional. Approach with a bounded move and inspect the next view before stopping.'
        return context

    def review(self, proposal, main, candidate):
        super().review(proposal, main, candidate)
        if self.termination != 'confirmed_final':
            return
        # Base loop confirms identity, not a physical stopping location.
        self.termination = None
        if self.language_route is not None:
            endpoint = self.language_route['endpoint_xy_m']
            image_point = normalized(main,[endpoint])[0]
            if all(0<=v<=1000 for v in image_point):
                # Only use an observed map location after visual identity review.
                xy = self.env.check_point(main,image_point)
                self.event('stop_pose_from_language', endpoint_xy_m=xy,
                           source=self.language_route['source'], image_point=image_point)
                self.move(xy,self.language_route['final_heading_deg'],'numeric_language_stop')
                final_view=self.env.main(self.position,self.heading,f'r{self.round:02d}-stop')
                self.termination='confirmed_final'
                self.event('stop',xy_m=self.position,heading_deg=self.heading,
                           view_id=final_view['view_id'],basis='complete numeric language route plus confirmed visual target')
                return
            if self.route_stop_gate:
                # An early visual match must not erase contradictory route evidence.
                # Move only one overlapping-view step, then let the ordinary loop
                # ground and review again. Never STOP solely on a predicted coordinate.
                provisional = self.final
                self.final = None
                self.memory['candidates'].append(dict(candidate, target='final', status='deferred',
                    reason='Visual match is provisional: language stopping area is outside current view. Reobserve after approaching.'))
                distance = math.dist(self.position, endpoint)
                step = min(.7*self.env.spec['main_height_m'], distance)
                heading = bearing(self.position, endpoint, self.language_route['final_heading_deg'])
                # A proposal can come from an old view after arrival at the route endpoint.
                # Refresh the observation there before accepting a stopping decision.
                xy = ([self.position[i]+(endpoint[i]-self.position[i])*step/distance for i in (0,1)]
                      if distance else list(self.position))
                self.event('stop_deferred_for_route', provisional=provisional,
                           endpoint_xy_m=endpoint, next_xy_m=xy,
                           reason='Require fresh visual confirmation near language stopping area')
                self.move(xy, heading, 'language_stop_reobserve')
                return
        feedback = [dict(instruction=(
            'Final target identity has been confirmed. Now select the UAV stopping '
            'position from the original instruction, including its final image-region '
            'condition. Do not automatically fly to the object center. Return an '
            'explore action in point mode for the stopping position within this main '
            'view, or offset mode for a position outside it. This move is followed by '
            'STOP. To stop at the current position use point [500,500] in this view.'),
            confirmed_target=self.final)]
        for _ in range(3):
            action = self.ask('decision', [main], 0, feedback=feedback)
            self.event('stop_pose_proposal', action=action)
            try:
                if action['action'] != 'explore' or action.get('mode') not in ('point', 'offset'):
                    raise ValueError('Stopping pose requires explore point or offset')
                if action['mode'] == 'point':
                    if action['view_id'] != main['view_id']:
                        raise ValueError('Use the supplied main view')
                    xy = self.env.check_point(main, action['point'])
                    # Image-region condition is interpreted in current camera heading.
                    heading = self.heading
                else:
                    xy, heading = offset(self.position, self.heading, action['turn_deg'],
                                         action['step_scale'], main['height_m'])
                self.move(xy, heading, 'language_conditioned_stop')
                final_view = self.env.main(self.position, self.heading, f'r{self.round:02d}-stop')
                self.termination = 'confirmed_final'
                self.event('stop', xy_m=self.position, heading_deg=self.heading,
                           view_id=final_view['view_id'], basis='language and confirmed visual target only')
                return
            except ValueError as exc:
                feedback.append(dict(error=str(exc)))
        raise Halt('invalid_stop_pose_limit')


def stopping_side(text):
    matches=re.findall(r'\b(?:upper|lower|middle|top|bottom|center|centre)[\s-]+(left|right)\b',text.lower())
    return matches[-1] if matches else None


def stopping_vertical(text):
    matches=re.findall(r'\b(upper|top|lower|bottom)\b',text.lower())
    return (1 if matches[-1] in ('lower','bottom') else -1) if matches else 0


class RayAgent(Agent):
    def __init__(self, *args, route_diagnostics=None, region_stop=False, **kwargs):
        super().__init__(*args, route_diagnostics=route_diagnostics, **kwargs)
        self.ray = final_ray(route_diagnostics) if self.language_route is None else None
        self.ray_ready = False
        self.ray_side = stopping_side((route_diagnostics or {}).get('stop_condition',''))
        self.ray_rejections = 0
        self.review_stalls = 0
        self.region_stop = region_stop
        self.ray_vertical = stopping_vertical((route_diagnostics or {}).get('stop_condition',''))

    def context(self, mode, feedback, tools, candidate=None):
        context = super().context(mode, feedback, tools, candidate)
        if self.ray:
            context['partial_language_route'] = dict(self.ray, prefix_reached=self.ray_ready,
                instruction='Final distance is unknown. Approach the known prefix endpoint, then search forward along the final ray with overlapping views. Select the final landmark only from RGB. An early similar object before the prefix is provisional; do not fly to auxiliary object centers. Exploration actions follow this public-language corridor. Geometry alone never confirms identity.')
            context['partial_language_route']['required_target_side']=self.ray_side
            context['partial_language_route']['candidate_rejection']='A rejected candidate does not mean the entire view is empty. Inspect other objects in the SAME view before exploring. Opposite-side landmarks cannot satisfy the final left/right placement by moving forward.'
            if candidate and candidate.get('center_xy_m'):
                context['partial_language_route']['candidate_geometry']=self.candidate_geometry(candidate)
            if mode=='review' and candidate and candidate.get('target')=='final':
                context['verification_target']=dict(role='FINAL destination only',description=self.observation_target(),
                    instruction='An auxiliary landmark named earlier in the instruction is not the final destination. Confirm this proposal only against the final description and final-side constraint.')
        return context

    def ground(self, view, name, query, tool_index):
        result,overlay=super().ground(view,name,query,tool_index)
        if not self.ray or not self.ray_ready or result.get('status')!='ok':
            return result,overlay
        valid=[]
        for candidate in result['candidates']:
            geometry=self.candidate_geometry(self.env.locate(view,candidate['bbox']))
            enriched=dict(candidate,partial_route_geometry=geometry)
            if geometry['side_conflict'] or geometry['distance_to_ray_m']>30.:
                result['rejected_candidates'].append(dict(enriched,reason='Inconsistent with final language ray or required side; not a visual category rejection'))
            else:
                valid.append(enriched)
        result['candidates']=valid
        result['note']='Only geometric consistency was checked, not identity. Empty compatible proposals do not prove target absence. Inspect RGB or move for a better view.'
        overlay=self.env.tool_overlay(view,valid,f'r{self.round:02d}-{name}{tool_index}-ray') if valid else None
        return result,overlay

    def next_ray_camera(self):
        step = .5*self.env.spec['main_height_m']
        anchor = self.ray['anchor_xy_m']
        ready = self.ray_ready
        if not self.ray_ready:
            distance = math.dist(self.position, anchor)
            xy = anchor[:] if distance <= step else [self.position[i]+(anchor[i]-self.position[i])*step/distance for i in (0, 1)]
            heading = bearing(self.position, anchor, self.heading)
            if distance <= step:
                ready = True
                heading = self.ray['heading_deg']
        else:
            projected, _ = project_ray(self.ray, self.position)
            xy = [projected[i]+step*self.ray['axis'][i] for i in (0, 1)]
            heading = self.ray['heading_deg']
        return xy, heading, ready

    def advance_ray(self, source):
        self.ray_rejections = 0
        self.review_stalls = 0
        xy, heading, self.ray_ready = self.next_ray_camera()
        self.event('partial_route_advance', next_xy_m=xy, prefix_reached=self.ray_ready,
                   source=self.ray['source'])
        return BaseAgent.move(self, xy, heading, source)

    def move(self, xy, heading, source):
        if getattr(self, 'ray', None) and source.startswith('explore'):
            return self.advance_ray(source)
        return super().move(xy, heading, source)

    def auxiliary_confirmed(self, refined, reason):
        if not self.ray:
            return super().auxiliary_confirmed(refined, reason)
        self.memory['confirmed_auxiliary'].append(dict(refined, reason=reason))
        return self.advance_ray('partial_route_auxiliary')

    def review(self, proposal, main, candidate):
        if not self.ray:
            return super().review(proposal, main, candidate)
        if not self.ray_ready:
            self.event('partial_prefix_candidate_deferred',candidate=candidate,
                       reason='Known prefix not reached; continue to the final search corridor and require a new visual review there')
            return self.advance_ray('partial_prefix_reobserve')
        self.ray_main = main
        before=self.position[:]
        BaseAgent.review(self, proposal, main, candidate)
        if self.termination is None and math.dist(before,self.position)<1e-6:
            self.review_stalls+=1
            if self.review_stalls>=2:
                self.event('partial_review_stall_recovery',
                           reason='Two unsuccessful reviews without movement; inspect the next overlapping view')
                self.advance_ray('partial_review_recovery')
        else:
            self.review_stalls=0

    def candidate_geometry(self, refined):
        target,distance=project_ray(self.ray,refined['center_xy_m'])
        dx,dy=(refined['center_xy_m'][i]-self.ray['anchor_xy_m'][i] for i in (0,1))
        right=dx*self.ray['axis'][1]-dy*self.ray['axis'][0]
        side_conflict=(self.ray_side=='left' and right>5.) or (self.ray_side=='right' and right < -5.)
        return dict(projected_stop_xy_m=target,distance_to_ray_m=distance,right_of_final_course_m=right,
                    side_conflict=side_conflict)

    def stopping_position(self, center):
        target,_=project_ray(self.ray,center)
        if self.region_stop:
            # Center of the upper/lower third in the public 3x3 image-region
            # convention. Fixed from observation scale, never fitted to goals.
            shift=self.ray_vertical*self.env.spec['main_height_m']/3.
            target=[target[i]+shift*self.ray['axis'][i] for i in (0,1)]
            target,_=project_ray(self.ray,target)
        return target

    def final_confirmed(self, refined, reason, view):
        if not self.ray:
            return super().final_confirmed(refined, reason, view)
        geometry=self.candidate_geometry(refined)
        target,distance=self.stopping_position(refined['center_xy_m']),geometry['distance_to_ray_m']
        # Public generation constraint, Appendix C.2: decision poses are within
        # 30m of their landmark. This is not an episode evaluator radius input.
        conflict = distance > 30. or geometry['side_conflict']
        in_view = all(0 <= v <= 1000 for v in normalized(self.ray_main, [target])[0])
        if not self.ray_ready or conflict or not in_view:
            self.memory['candidates'].append(dict(refined, target='final', status='reject' if conflict and self.ray_ready else 'deferred',
                geometry=geometry,reason='Require the final instruction corridor and side; inspect OTHER candidates in the same view after a geometry rejection.'))
            self.event('partial_route_deferred', distance_to_ray_m=distance,
                       prefix_reached=self.ray_ready, projected_stop_in_view=in_view,side_conflict=geometry['side_conflict'])
            if self.ray_ready and conflict:
                self.ray_rejections+=1
                if self.ray_rejections<=2:
                    return
            if self.region_stop and self.ray_ready and not conflict and not in_view:
                distance=math.dist(self.position,target)
                step=min(.5*self.env.spec['main_height_m'],distance)
                xy=[self.position[i]+(target[i]-self.position[i])*step/distance for i in (0,1)]
                self.ray_rejections=0;self.review_stalls=0
                self.event('partial_region_alignment',target_xy_m=target,next_xy_m=xy,
                           reason='Stopping camera outside this view; align then require a fresh visual review')
                BaseAgent.move(self,xy,self.ray['heading_deg'],'partial_region_reobserve')
                return
            self.advance_ray('partial_route_reobserve')
            return
        BaseAgent.final_confirmed(self, refined, reason, view)
        BaseAgent.move(self, target, self.ray['heading_deg'], 'partial_route_stop')
        final_view = self.env.main(self.position, self.heading, f'r{self.round:02d}-stop')
        self.event('stop', xy_m=self.position, heading_deg=self.heading, view_id=final_view['view_id'],
                   basis='Visually confirmed landmark and final language ray',region_stop=self.region_stop)


class PriorSearchAgent(RayAgent):
    def make_route_motion(self):
        if self.search_prior:
            from SatNav.sector_search import TextRouteScan, conditional_routes
            particles = conditional_routes(self.episode['agent_input'], self.search_prior, self.env.spec['main_height_m'])
            if particles is not None:
                return TextRouteScan(self, particles)
        return None

    def __init__(self,*args,search_prior=None,sector_plan=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.search_prior=search_prior if self.language_route is None and self.ray is None else None
        self.sector_plan=sector_plan
        self.sector_scan=None
        self.prior_area_reached=False;self.prior_scan_index=0;self.prior_review_stalls=0
        if self.search_prior:
            self.heading=self.search_prior['bearing_deg'] if self.search_prior['bearing_deg'] is not None else self.heading
            self.trajectory[0]['heading_deg']=self.heading

    def enable_sector_search(self, use_coverage, *, exploration_only=False, retain_first=False):
        if self.search_prior and not self.ray and not self.language_route:
            from .sector_search import SectorSearch, calibrated_center
            center=calibrated_center(self.sector_plan,self.search_prior,self.episode['agent_input']['initial_pose'])
            if center is not None:
                self.sector_scan=SectorSearch(self,center,use_coverage,exploration_only=exploration_only,
                                              retain_first=retain_first)

    def context(self,mode,feedback,tools,candidate=None):
        value=super().context(mode,feedback,tools,candidate)
        if self.search_prior:
            value['uncertain_search_prior']=dict(self.search_prior,area_reached=self.prior_area_reached,
                scan_index=self.prior_scan_index,policy='Approach the statistical search area, then inspect overlapping nearby views. This prior is not proof of target identity. Locate the FINAL described object from RGB; do not reenact the first distance repeatedly.')
            value['navigation_contract']['exploration']='Search around the uncertain language/training-text proposal. The movement controller covers neighboring views; identify the final target visually.'
            if mode=='review' and candidate and candidate.get('target')=='final':
                value['verification_target']=dict(role='FINAL destination only',description=self.observation_target(),
                    instruction='An earlier auxiliary landmark is not the destination. The statistical search prior does not certify this object; compare its visible attributes and relations with the final description.')
        return value

    def search_step(self, target):
        maximum = .7 * self.env.spec['main_height_m']
        distance = math.dist(self.position, target)
        reached = distance <= maximum
        xy = target[:] if reached else [p + (v-p)*maximum/distance for p,v in zip(self.position,target)]
        heading = (self.search_prior['estimated_final_heading_deg'] if reached or self.prior_area_reached
                   else bearing(self.position, target, self.heading))
        return xy, heading, reached

    def nominal_search_camera(self):
        center = self.search_prior['search_center_xy_m']
        target = center
        if self.prior_area_reached:
            offsets = spiral_offsets(.5*self.env.spec['main_height_m'])
            delta = offsets[self.prior_scan_index % len(offsets)]
            target = [p + v for p,v in zip(center,delta)]
        xy, heading, _ = self.search_step(target)
        return xy, heading

    def advance_search(self,source):
        center=self.search_prior['search_center_xy_m'];maximum=.7*self.env.spec['main_height_m']
        supplementary=None
        if not self.prior_area_reached:
            target=center
        else:
            offsets=spiral_offsets(.5*self.env.spec['main_height_m'])
            slot = self.prior_scan_index
            motion = None if source == 'explore_history_resume' else self.history_motion
            if motion is not None:
                slot = motion.spiral_slot(center, offsets, slot, maximum,
                                          self.search_prior['estimated_final_heading_deg'])
            offset=offsets[slot%len(offsets)]
            target=[center[i]+offset[i] for i in (0,1)]
            scan = None if source == 'explore_history_resume' else getattr(self,'sector_scan',None)
            retain_first = getattr(scan,'retain_first',False)
            query_slot = 1 if retain_first else 0
            if scan and slot == self.prior_scan_index == query_slot:
                if getattr(scan,'exploration_only',False) and source not in ('explore_offset','explore_point'):
                    self.event('history_preserved_search_recovery', motion_source=source)
                elif retain_first:
                    first = [center[i]+offsets[0][i] for i in (0,1)]
                    supplementary = scan.after_first_scan(center, first, target, source)
                else:
                    supplementary=scan.after_center(center,target)
                if supplementary is not None:
                    target=supplementary
        xy, heading, reached = self.search_step(target)
        if reached:
            if self.prior_area_reached and supplementary is None:
                self.prior_scan_index = (motion.reached(slot, self.prior_scan_index)
                                         if motion is not None else self.prior_scan_index + 1)
            else:self.prior_area_reached=True
        self.prior_review_stalls=0
        self.event('uncertain_prior_search',target_xy_m=target,next_xy_m=xy,area_reached=self.prior_area_reached,
                   note='Search motion only; this location never authorizes STOP')
        return BaseAgent.move(self,xy,heading,source)

    def move(self,xy,heading,source):
        if getattr(self,'search_prior',None) and source.startswith('explore'):
            return self.advance_search(source)
        return super().move(xy,heading,source)

    def auxiliary_confirmed(self,refined,reason):
        if not self.search_prior:return super().auxiliary_confirmed(refined,reason)
        self.memory['confirmed_auxiliary'].append(dict(refined,reason=reason))
        return self.advance_search('prior_auxiliary_reobserve')

    def review(self,proposal,main,candidate):
        if not self.search_prior:return super().review(proposal,main,candidate)
        if not self.prior_area_reached:
            self.event('prior_early_candidate_deferred',candidate=candidate,
                       reason='Obtain a view near the uncertain search area before final verification')
            return self.advance_search('prior_approach')
        before=self.position[:]
        BaseAgent.review(self,proposal,main,candidate)
        if self.termination is None and math.dist(before,self.position)<1e-6:
            self.prior_review_stalls+=1
            if self.prior_review_stalls>=2:self.advance_search('prior_review_recovery')

    def final_confirmed(self,refined,reason,view):
        if not self.search_prior:return super().final_confirmed(refined,reason,view)
        # STOP uses an observed object, never the statistical center.
        BaseAgent.final_confirmed(self,refined,reason,view)
        BaseAgent.move(self,refined['center_xy_m'],self.heading,'observed_target_stop')
        stopped=self.env.main(self.position,self.heading,f'r{self.round:02d}-stop')
        self.event('stop',xy_m=self.position,heading_deg=self.heading,view_id=stopped['view_id'],
                   basis='Current visual confirmation and observed object center; not imputed route endpoint')


class SemanticAgent(Agent):
    def __init__(self, *args, semantic_plan=None, **kwargs):
        super().__init__(*args, **kwargs)
        plan=validate_plan(semantic_plan) if semantic_plan is not None else None
        self.legs=plan['legs'] if plan and self.language_route is None else []
        self.phase=0
        if self.legs:
            self.heading=self.episode['agent_input']['initial_pose']['heading_deg']
            self.trajectory[0]['heading_deg']=self.heading
        self.phase_origin=self.position[:]
        self.phase_heading=self.heading
        self.local_search_steps=0
        self.phase_distance_reached=False

    def observation_target(self):
        return self.legs[self.phase]['landmark'] if self.legs else super().observation_target()

    def observation_cache_key(self, main):
        return (main['view_id'],self.phase,self.observation_target()) if self.legs else super().observation_cache_key(main)

    def context(self, mode, feedback, tools, candidate=None):
        value=super().context(mode,feedback,tools,candidate)
        if self.legs:
            value['semantic_route']=dict(phase_index=self.phase,phase_count=len(self.legs),
                current_leg=self.legs[self.phase],phase_start_xy_m=self.phase_origin,
                phase_heading_deg=self.phase_heading,completed_legs=self.legs[:self.phase],
                current_target_type='final' if self.phase==len(self.legs)-1 else 'auxiliary',
                instruction='Ground and review the CURRENT leg landmark. Future destination sightings do not complete earlier legs. Follow forward travel until its cue is confirmed; image-region alignment and specified turns are then applied from observed geometry. Do not fly to an auxiliary object center by default.')
            value['semantic_route']['metric_endpoint_xy_m']=self.metric_endpoint()
            value['semantic_route']['explicit_distance_reached']=self.phase_distance_reached
            value['semantic_route']['forward_constraint']='Before a turn, travel follows the phase forward axis. A left/right arrival cue must agree with the landmark side of that axis; lateral movement cannot manufacture a matching cue.'
            value['semantic_route']['local_search_radius_m']=.5*self.env.spec['main_height_m'] if self.metric_endpoint() is not None else None
            value['navigation_contract']['direction_role']='Follow the current leg heading; original first heading is authoritative for the first traversal. The composed final-direction prior does not replace this stage plan.'
            value['navigation_contract']['exploration']='Ground the active leg landmark; complete its arrival and turn conditions before advancing to the next leg.'
            value['navigation_contract']['unresolved']='Unknown final bearing does not erase the observed original heading or the ordered public instruction phases.'
        return value

    def metric_endpoint(self):
        distance=self.legs[self.phase]['distance_m']
        if distance is None:return None
        angle=math.radians(self.phase_heading)
        return [self.phase_origin[0]+distance*math.sin(angle),
                self.phase_origin[1]+distance*math.cos(angle)]

    def phase_coordinates(self, point):
        angle=math.radians(self.phase_heading)
        dx,dy=point[0]-self.phase_origin[0],point[1]-self.phase_origin[1]
        return dx*math.sin(angle)+dy*math.cos(angle), dx*math.cos(angle)-dy*math.sin(angle)

    def candidate_conflict(self, refined):
        region=self.legs[self.phase]['arrival_region']
        if region is None:return None
        _,right=self.phase_coordinates(refined['center_xy_m'])
        tolerance=.05*self.env.spec['main_width_m']
        side=region.split('_')[1]
        if (side=='right' and right < -tolerance) or (side=='left' and right > tolerance):
            return f'Landmark is {right:.1f}m right of the forward axis, inconsistent with the {side} arrival cue. Do not shift sideways to force the cue; inspect another candidate.'
        return None

    def accept_phase_candidate(self, refined):
        conflict=self.candidate_conflict(refined)
        if conflict is None:return True
        self.memory['candidates'].append(dict(refined,status='reject',phase=self.phase,reason=conflict))
        self.event('semantic_geometry_reject',phase=self.phase,reason=conflict)
        return False

    def bounded_local_search(self, proposed, endpoint):
        radius=.5*self.env.spec['main_height_m']
        dx,dy=proposed[0]-endpoint[0],proposed[1]-endpoint[1]
        distance=math.hypot(dx,dy)
        result=proposed if distance<=radius else [endpoint[0]+dx*radius/distance,endpoint[1]+dy*radius/distance]
        if math.dist(result,self.position)<5.:
            angle=math.radians(self.phase_heading+90*(self.local_search_steps%4))
            result=[endpoint[0]+.5*radius*math.sin(angle),endpoint[1]+.5*radius*math.cos(angle)]
            self.local_search_steps+=1
        step=math.dist(self.position,result)
        if step>radius:
            result=[self.position[i]+(result[i]-self.position[i])*radius/step for i in (0,1)]
        return result

    def move(self, xy, heading, source):
        if getattr(self,'legs',None) and source.startswith('explore'):
            endpoint=self.metric_endpoint()
            angle=math.radians(self.phase_heading)
            axis=[math.sin(angle),math.cos(angle)]
            travelled=sum((self.position[i]-self.phase_origin[i])*axis[i] for i in (0,1))
            remaining=None if endpoint is None else self.legs[self.phase]['distance_m']-travelled
            if remaining is not None and remaining<=5.:self.phase_distance_reached=True
            if remaining is None or (remaining>5. and not self.phase_distance_reached):
                proposed=math.dist(self.position,xy)
                step=min(max(proposed,.2*self.env.spec['main_height_m']),.5*self.env.spec['main_height_m'])
                if remaining is not None:step=min(step,remaining)
                xy=[self.position[i]+step*axis[i] for i in (0,1)]
                heading=self.phase_heading
                self.event('semantic_forward',phase=self.phase,next_xy_m=xy,
                           reason='Bounded forward scan along active instruction leg')
            elif endpoint is not None:
                xy=self.bounded_local_search(xy,endpoint)
                heading=self.phase_heading
                self.event('semantic_local_search',phase=self.phase,next_xy_m=xy,
                           endpoint_xy_m=endpoint,reason='Search locally after the explicit traversal distance; do not keep flying beyond it')
        return super().move(xy,heading,source)

    def review(self, proposal, main, candidate):
        if not self.legs:return super().review(proposal,main,candidate)
        self._phase_main=main
        target='final' if self.phase==len(self.legs)-1 else 'auxiliary'
        if proposal['target']!=target:
            self.event('semantic_target_scope',proposed=proposal['target'],required=target,phase=self.phase)
        return BaseAgent.review(self,dict(proposal,target=target),main,candidate)

    def desired_camera(self, refined, final=False):
        endpoint=self.metric_endpoint()
        if endpoint is not None:return endpoint
        region=self.legs[self.phase]['arrival_region']
        if region is None:return self.position[:]
        forward,right=self.phase_coordinates(refined['center_xy_m'])
        ahead=(500-REGIONS[region][1])/1000*self.env.spec['main_height_m']
        if region=='middle_center' and self.legs[self.phase]['align_region'] is not None and abs(right)<5.:
            ahead=10. # Keep an observed ray for the following rotation.
        travel=max(0.,forward-ahead)
        angle=math.radians(self.phase_heading)
        return [self.phase_origin[0]+travel*math.sin(angle),self.phase_origin[1]+travel*math.cos(angle)]

    def approach_camera(self, target, source):
        distance=math.dist(self.position,target)
        maximum=.5*self.env.spec['main_height_m']
        step=min(distance,maximum)
        if distance>1e-6:
            xy=[self.position[i]+(target[i]-self.position[i])*step/distance for i in (0,1)]
            self.move(xy,self.phase_heading,source)
        return distance<=maximum+1e-6

    def auxiliary_confirmed(self, refined, reason):
        if not self.legs:return super().auxiliary_confirmed(refined,reason)
        if not self.accept_phase_candidate(refined):return
        leg=self.legs[self.phase]
        target=self.desired_camera(refined)
        if not self.approach_camera(target,'semantic_arrival_alignment'):
            self.event('semantic_arrival_pending',phase=self.phase,target_xy_m=target)
            return
        heading=self.phase_heading
        if leg['turn_deg'] is not None:
            heading=(heading+leg['turn_deg']*(1 if leg['turn_direction']=='right' else -1))%360
        elif leg['align_region'] is not None:
            heading=aligned_heading(self.position,refined['center_xy_m'],leg['align_region'])
        self.memory['confirmed_auxiliary'].append(dict(refined,reason=reason,phase=self.phase))
        self.event('semantic_phase_complete',phase=self.phase,observed_landmark=refined['center_xy_m'],next_heading_deg=heading)
        self.phase+=1
        self.local_search_steps=0
        self.phase_distance_reached=False
        self.phase_origin=self.position[:];self.phase_heading=heading
        self.move(self.position[:],heading,'semantic_turn')

    def final_confirmed(self, refined, reason, view):
        if not self.legs:return super().final_confirmed(refined,reason,view)
        if not self.accept_phase_candidate(refined):return
        target=self.desired_camera(refined,final=True)
        if math.dist(self.position,target)>5.:
            self.final=None;self.termination=None
            self.approach_camera(target,'semantic_final_reobserve')
            self.event('semantic_stop_deferred',target_xy_m=target,
                       reason='Fresh visual review required after stopping-position alignment')
            return
        BaseAgent.final_confirmed(self,refined,reason,view)
        self.move(target,self.phase_heading,'semantic_language_stop')
        final_view=self.env.main(self.position,self.heading,f'r{self.round:02d}-stop')
        self.event('stop',xy_m=self.position,heading_deg=self.heading,view_id=final_view['view_id'],
                   basis='Completed public instruction phases and fresh visual confirmation')
