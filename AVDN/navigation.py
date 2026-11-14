"""Small observation/tool/grounding loop. No evaluator imports or goal access."""
from pathlib import Path
import numpy as np
from .agent.contracts import public_episode, validate_action
from .tools.geometry import offset, bearing, project, square_bbox, normalized
from .tools.llm import Halt, parse_action, safe_view
from .tools.candidate_context import candidate_context
from .tools.grounding import observation_query
from .agent.io import save_json, load_json, digest
from .config import MAX_ROUNDS, MAX_TOOLS_PER_ROUND

class Agent:
    def __init__(self, episode, environment, model, sam3, output, max_rounds=MAX_ROUNDS, max_tools=MAX_TOOLS_PER_ROUND, grounders=None, observation_grounder=None, observation_query_mode="full", evidence_memory='off'):
        self.adaptive_instruction = evidence_memory == 'adaptive_instruction'
        self.decision_only_memory = evidence_memory == 'review_decision_only'
        self.review_triggered = evidence_memory in ('review_instruction', 'review_independent', 'review_evidence', 'review_decision_only')
        self.review_memory_active = False
        self.deferred_instruction = evidence_memory in ('deferred_instruction', 'review_instruction') or self.adaptive_instruction
        self.history_independent = evidence_memory in ('history_independent', 'review_independent')
        evidence_memory = {'deferred_instruction': 'instruction_graph',
                           'adaptive_instruction': 'instruction_graph',
                           'history_independent': 'independent_no_write',
                           'review_instruction': 'instruction_graph',
                           'review_evidence': 'history_evidence',
                           'review_decision_only': 'history_evidence',
                           'review_independent': 'independent_no_write'}.get(evidence_memory, evidence_memory)
        if evidence_memory not in ('off', 'full', 'no_association', 'no_conditional_negative', 'no_proposals', 'active', 'consensus', 'visual', 'visual_evidence', 'visual_alternatives', 'alternatives_no_write', 'visual_independent', 'independent_no_write', 'history_evidence', 'instruction_graph', 'instruction_no_temporal', 'instruction_isolated'):
            raise ValueError('Unknown evidence memory variant')
        self.evidence_memory = None
        self.active_memory = evidence_memory == 'active'
        self.consensus_memory = evidence_memory == 'consensus'
        self.alternative_memory = evidence_memory in ('visual_alternatives', 'alternatives_no_write', 'visual_independent', 'independent_no_write')
        self.retain_alternatives = evidence_memory in ('visual_alternatives', 'visual_independent')
        self.independent_review = evidence_memory in ('visual_independent', 'independent_no_write', 'instruction_isolated')
        self.visual_memory = evidence_memory in ('visual', 'visual_evidence', 'visual_alternatives', 'alternatives_no_write', 'visual_independent', 'independent_no_write', 'history_evidence', 'instruction_graph', 'instruction_no_temporal', 'instruction_isolated')
        self.visual_evidence = evidence_memory in ('visual_evidence', 'visual_alternatives', 'alternatives_no_write', 'visual_independent', 'independent_no_write', 'history_evidence', 'instruction_graph', 'instruction_no_temporal', 'instruction_isolated')
        self.history_memory = self.history_independent or evidence_memory in ('history_evidence', 'instruction_graph', 'instruction_no_temporal', 'instruction_isolated')
        self.instruction_memory = None
        self.compile_instruction = evidence_memory in ('instruction_graph', 'instruction_no_temporal', 'instruction_isolated')
        self.temporal_instruction = evidence_memory not in ('instruction_no_temporal', 'instruction_isolated')
        self.alternative_edges = []
        self.memory_view_ids = set()
        self.unresolved_observations = []
        self.remember_proposals = evidence_memory not in ('off', 'no_proposals', 'active', 'consensus', 'visual', 'visual_evidence', 'visual_alternatives', 'alternatives_no_write', 'visual_independent', 'independent_no_write', 'history_evidence', 'instruction_graph', 'instruction_no_temporal', 'instruction_isolated')
        if evidence_memory not in ('off', 'visual'):
            from .tools.evidence_memory import EvidenceMemory
            self.evidence_memory = EvidenceMemory(
                associate=evidence_memory != 'no_association',
                conditional_negative=evidence_memory != 'no_conditional_negative')
        self.episode=public_episode(episode)
        self.env,self.model,self.sam=environment,model,sam3
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.max_rounds,self.max_tools=max_rounds,max_tools
        self.observation_cache={}
        self.observation_grounder=observation_grounder
        self.observation_query_mode=observation_query_mode
        source=episode['agent_input'];self.position=list(source['initial_pose']['xy_m'])
        prior=episode['initialization']['direction']
        self.heading=prior if prior is not None else source['initial_pose']['heading_deg']
        if self.heading is None:self.heading=0.
        self.memory=dict(visits=[],confirmed_auxiliary=[],candidates=[],recent_decisions=[])
        self.events=[];self.allowed=set();self.final=None;self.round=0
        self.grounders={'sam3':sam3, **(grounders or {})}
        self.tool_status={name:('available' if tool.available() else 'unavailable')
                          for name,tool in self.grounders.items()}
        for name in ('sam3','dino','locate_anything'):self.tool_status.setdefault(name,'unavailable')
        capability_file=self.output/'tool_capabilities.json'
        if capability_file.exists():self.tool_status=load_json(capability_file)
        else:save_json(capability_file,self.tool_status)
        self.trajectory=[dict(xy_m=self.position[:],heading_deg=self.heading,source='initial')]
        self.termination=None

    def event(self, kind, **details):
        self.events.append(dict(round=self.round,kind=kind,**details))
        self.persist()

    def persist(self):
        save_json(self.output/'trace.json',dict(episode_id=self.episode['episode_id'],
            events=self.events,views=list(self.env.views.values()),delivered_view_ids=sorted(self.allowed),
            memory=self.memory,trajectory=self.trajectory,final=self.final,termination=self.termination,
            model_requests=self.model.cursor))

    def context(self, mode, feedback, tools, candidate=None):
        source=self.episode['agent_input']
        return dict(mode=mode,instruction_raw=source['instruction_raw'],turns=source['turns'],
            initialization=self.episode['initialization'],initial_pose=source['initial_pose'],
            position_xy_m=self.position,heading_deg=self.heading,coordinate_frame=source['coordinate_frame'],
            named_landmarks=source['named_landmarks'],memory=self.memory,
            round=self.round+1,rounds_remaining=self.max_rounds-self.round,
            optional_tools_remaining=self.max_tools-tools,
            capabilities=dict(zoom=True,**self.tool_status),
            available_grounding_tools=[k for k,v in self.tool_status.items() if v=='available'],
            candidate=candidate,feedback=feedback)

    def ask(self, mode, views, tools, candidate=None, feedback=None):
        feedback=list(feedback or [])
        memory_ready = (not self.review_triggered or self.review_memory_active) and not (
            self.decision_only_memory and mode == 'review')
        map_evidence = []
        if self.visual_evidence and not (self.independent_review and mode == 'review'):
            summary = self.evidence_memory.summarize(
                views[0], self.position, self.observation_target(), phase=getattr(self, 'phase', None))
            polygons = {e['entity_id']: e['polygon_xy_m'] for e in self.evidence_memory.entities}
            map_evidence = [dict(row, polygon_xy_m=polygons[row['entity_id']])
                            for row in summary['entities']]
        use_visual_memory = self.visual_memory
        if self.visual_memory:
            from .tools.visual_memory import build_memory_view
            observed = {v['view_id']: v for v in self.env.views.values()
                        if v['source'] == 'main' and v['view_id'] in self.allowed}
            observed[views[0]['view_id']] = views[0]
            use_visual_memory = memory_ready and (not self.history_memory or len(observed) > 1 or bool(map_evidence))
            if use_visual_memory:
                memory_view = build_memory_view(list(observed.values()), self.trajectory,
                                                self.output / 'memory_maps', f'memory-{self.model.cursor:03d}',
                                                evidence=map_evidence)
                self.env.views[memory_view['view_id']] = memory_view
                self.memory_view_ids.add(memory_view['view_id'])
                views = list(views) + [memory_view]
        for attempt in range(3):
            context=self.context(mode,feedback,tools,candidate)
            if self.instruction_memory is not None:
                from .tools.instruction_memory import retrieve_memory
                context['instruction_constraints'] = retrieve_memory(
                    self.instruction_memory, temporal=self.temporal_instruction)
            if self.alternative_memory and memory_ready and (not self.history_independent or self.round > 0):
                if mode == 'review':
                    context['alternative_candidate_contract'] = True
                elif self.alternative_edges:
                    context['candidate_alternatives'] = dict(
                        edges=[edge for edge in self.alternative_edges
                               if edge['phase'] == getattr(self, 'phase', None)
                               and edge['target'] == self.observation_target()][-6:],
                        instruction='Compare these unverified alternatives against the rejected or uncertain source candidate. Use the current camera projection to propose a distinct candidate for review. Historical suggestions require visual checking.')
            if use_visual_memory:
                context['visual_memory_contract'] = dict(
                    read_only_view_id=memory_view['view_id'],
                    current_camera_view_id=views[0]['view_id'],
                    instruction='Use the north-up mosaic to compare observed landmark relationships and executed travel. Gray areas are unknown. Select action coordinates only from supplied camera or tool views.')
                if map_evidence:
                    context['visual_memory_contract']['evidence'] = summary
            if self.evidence_memory is not None and not (self.active_memory or self.consensus_memory or self.visual_evidence):
                evidence = self.evidence_memory.summarize(
                    views[0], self.position, self.observation_target(),
                    phase=getattr(self, 'phase', None))
                if evidence['entities']:
                    context['spatial_evidence'] = evidence
            record=self.model.request(context,views)
            self.allowed.update(self.model.successful_views - self.memory_view_ids)
            self.event('model_response',request_index=self.model.cursor-1,status=record['status'],
                       view_ids=[v['view_id'] for v in views])
            if record['status']!='ok':
                feedback.append(dict(error='API request failed; retry'))
                continue
            try:
                raw_action=parse_action(record['response']['text'])
                action=validate_action(raw_action,review=mode=='review', alternatives=self.alternative_memory)
                if action!=raw_action:
                    self.event('format_normalization',raw_action=raw_action,action=action,
                               note='Normalized output syntax; no movement or target confirmation inferred')
                return action
            except (ValueError,KeyError,TypeError) as exc:
                feedback.append(dict(error=str(exc),invalid_response=record['response']['text']))
                self.event('invalid_format',error=str(exc))
        raise Halt('interface_error')

    def remember(self, action):
        self.memory['recent_decisions']=(self.memory['recent_decisions']+[action])[-3:]

    def move(self, xy, heading, source):
        self.position=self.env.check_position(xy);self.heading=heading%360
        self.trajectory.append(dict(xy_m=self.position[:],heading_deg=self.heading,source=source))
        self.event('move',**self.trajectory[-1])

    def main_parent(self, view):
        while view.get('parent_id'):
            view=self.env.views[view['parent_id']]
        return view

    def observation_target(self):
        return self.episode['initialization']['final_target']

    def observation_cache_key(self, main):
        return main['view_id']

    def auxiliary_confirmed(self, refined, reason):
        self.memory['confirmed_auxiliary'].append(dict(refined,reason=reason))
        self.move(refined['center_xy_m'],bearing(self.position,refined['center_xy_m'],self.heading),'reviewed_auxiliary')

    def final_confirmed(self, refined, reason, view):
        self.final=dict(refined,reason=reason,
            evaluation_polygon_xy_m=project(view['pixel_to_world'],square_bbox(refined['bbox_pixels'])))
        self.termination='confirmed_final'
        self.event('final_localization',localization=self.final,actual_move=False)

    def review(self, proposal, main, candidate):
        detail=self.env.review(candidate,main,f'r{self.round:02d}-review')
        detail=self.env.mark_review(detail,candidate)
        self.event('review_created',candidate=candidate,view=safe_view(detail))
        footprint=np.asarray(normalized(detail,candidate['polygon_xy_m']))
        review_candidate=dict(candidate,target=proposal['target'],
            public_geometry=candidate_context(candidate['center_xy_m'],self.episode,self.position,self.heading),
            projection_in_review=dict(view_id=detail['view_id'],
                bbox=[*footprint.min(axis=0).tolist(),*footprint.max(axis=0).tolist()],
                note='Geometric projection of the unconfirmed proposal; refine or reject from RGB'))
        feedback=[]
        for invalid in range(3):
            answer=self.ask('review',[main,detail],0,candidate=review_candidate,feedback=feedback)
            self.remember(answer)
            if answer['verdict']!='confirm':
                if self.review_triggered and proposal['target'] == 'final':
                    self.review_memory_active = True
                if self.consensus_memory:
                    self.memory.pop('tentative_final', None)
                self.record_evidence(candidate, main, answer, proposal['target'])
                self.record_alternatives(answer, candidate, main, detail, proposal['target'])
                self.memory['candidates'].append(dict(candidate,target=proposal['target'],
                    status=answer['verdict'],reason=answer['reason']))
                self.event('review_result',answer=answer,candidate=candidate)
                self.reobserve_if_stalled(candidate, main, proposal['target'])
                return
            try:
                view=self.env.view(answer['view_id'],{main['view_id'],detail['view_id']})
                refined=self.env.locate(view,answer['bbox'])
            except ValueError as exc:
                feedback.append(dict(error=str(exc)));self.event('invalid_review',error=str(exc))
                continue
            self.record_evidence(refined, main, answer, proposal['target'])
            self.event('review_result',answer=answer,candidate=candidate,refined=refined)
            if proposal['target']=='auxiliary':
                self.auxiliary_confirmed(refined,answer['reason'])
            else:
                if self.confirmation_consistent(refined, main):
                    self.final_confirmed(refined,answer['reason'],view)
            return
        raise Halt('invalid_review_limit')

    def record_alternatives(self, answer, candidate, main, detail, target_role):
        if not self.retain_alternatives or target_role != 'final':
            return
        from .tools.evidence_memory import overlap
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
                located, main, target, phase, 'proposed', alternative['reason'])
            edge = dict(source_polygon_xy_m=candidate['polygon_xy_m'], alternative_entity_id=entity_id,
                        source_verdict=answer['verdict'], reason=alternative['reason'],
                        observation_view_id=view['view_id'], phase=phase, target=target)
            if edge not in self.alternative_edges:
                self.alternative_edges.append(edge)
            self.event('alternative_recorded', edge=edge, candidate=located)
        save_json(self.output / 'candidate_alternatives.json', self.alternative_edges)
        save_json(self.output / 'spatial_evidence.json', self.evidence_memory.serialize())

    def confirmation_consistent(self, candidate, main):
        if not self.consensus_memory:
            return True
        from .tools.evidence_memory import overlap
        previous = self.memory.get('tentative_final')
        if previous and overlap(previous['candidate']['polygon_xy_m'], candidate['polygon_xy_m']) >= 0.5:
            if overlap(previous['footprint'], main['world_corners_xy_m']) < 0.8:
                self.event('cross_view_confirmation', previous=previous['candidate'], current=candidate)
                self.memory.pop('tentative_final', None)
                return True
        self.memory['tentative_final'] = dict(
            candidate=candidate, footprint=main['world_corners_xy_m'],
            instruction='Tentative target identity. Reobserve this world-space entity and verify all destination relations from the next RGB view. Choose a different entity if contradicted.')
        xy, heading = self.memory_reobservation_pose(candidate, main)
        self.event('confirmation_reobservation', candidate=candidate, proposed_xy_m=xy,
                   proposed_heading_deg=heading)
        self.move(xy, heading, 'explore_memory_reobserve')
        return False

    def reobserve_if_stalled(self, candidate, main, target_role):
        if not self.active_memory or target_role != 'final':
            return
        from .tools.evidence_memory import overlap
        observation = dict(polygon=candidate['polygon_xy_m'],
                           footprint=main['world_corners_xy_m'], phase=getattr(self, 'phase', None))
        previous = self.unresolved_observations[-1] if self.unresolved_observations else None
        self.unresolved_observations.append(observation)
        if previous is None or previous['phase'] != observation['phase']:
            return
        if overlap(previous['polygon'], observation['polygon']) < 0.5 or overlap(
                previous['footprint'], observation['footprint']) < 0.8:
            return
        xy, heading = self.memory_reobservation_pose(candidate, main)
        self.event('memory_reobservation', candidate=candidate,
                   reason='Repeated unresolved entity under overlapping observations',
                   proposed_xy_m=xy, proposed_heading_deg=heading)
        self.move(xy, heading, 'explore_memory_reobserve')
        self.unresolved_observations.clear()

    def memory_reobservation_pose(self, candidate, main):
        delta = np.asarray(candidate['center_xy_m']) - self.position
        distance = float(np.linalg.norm(delta))
        step = 0.25 * main['height_m']
        if distance > step:
            xy = (np.asarray(self.position) + delta * step / distance).tolist()
        else:
            xy, _ = offset(self.position, self.heading, 90., 0.25, main['height_m'])
        return xy, self.heading

    def record_evidence(self, candidate, main, answer, target_role):
        if self.evidence_memory is None or target_role != 'final':
            return
        self.evidence_memory.record(candidate, main, self.observation_target(),
                                    getattr(self, 'phase', None),
                                    answer['verdict'], answer['reason'])
        save_json(self.output / 'spatial_evidence.json', self.evidence_memory.serialize())

    def ground(self, view, name, query, tool_index):
        grounder=self.grounders.get(name)
        if grounder is None:
            return dict(status='unavailable',backend=name,candidates=[],
                error='Service not configured; this is not evidence of absence'),None
        result=grounder.candidates(view,query,self.output/'tools'/f'r{self.round:02d}-{tool_index}.json')
        result={k:v for k,v in result.items() if k not in ('raw','input','signature')}
        overlay=None
        if result['status']=='ok':
            valid=[];rejected=[]
            for candidate in result['candidates']:
                try:located=self.env.locate(view,candidate['bbox'])
                except ValueError as exc:
                    rejected.append(dict(candidate_id=candidate['candidate_id'],error=str(exc)))
                else:
                    valid.append(dict(candidate,public_geometry=candidate_context(
                        located['center_xy_m'],self.episode,self.position,self.heading)))
                    if self.remember_proposals:
                        self.evidence_memory.record(
                            located, view, self.observation_target(), getattr(self, 'phase', None),
                            'proposed', 'Detector proposal for query: ' + query)
            result['candidates']=valid;result['rejected_candidates']=rejected
            if valid:
                overlay=self.env.tool_overlay(view,valid,f'r{self.round:02d}-{name}{tool_index}')
        return result,overlay

    def initialize_instruction_memory(self):
        from .tools.instruction_memory import validate_memory
        turns = self.episode['agent_input']['turns']
        feedback = []
        for attempt in range(3):
            record = self.model.request(dict(mode='instruction_memory', turns=turns, feedback=feedback), [])
            if record['status'] != 'ok':
                feedback.append(dict(error='Memory extraction request failed'))
                continue
            try:
                self.instruction_memory = validate_memory(parse_action(record['response']['text']), turns)
            except (ValueError, KeyError, TypeError) as exc:
                feedback.append(dict(error=str(exc)))
                continue
            save_json(self.output / 'instruction_memory.json', self.instruction_memory)
            self.event('instruction_memory_created', memory=self.instruction_memory)
            return
        self.instruction_memory = dict(action='instruction_memory', nodes=[],
            reason='Extraction failed validation; use the original dialogue in navigation context')
        save_json(self.output / 'instruction_memory.json', self.instruction_memory)
        self.event('instruction_memory_unavailable', feedback=feedback)

    def run(self):
        try:
            if self.compile_instruction and not self.deferred_instruction:
                self.initialize_instruction_memory()
            for self.round in range(self.max_rounds):
                if (self.deferred_instruction and self.round > 0 and self.instruction_memory is None
                        and (not self.review_triggered or self.review_memory_active)):
                    self.initialize_instruction_memory()
                main=self.env.main(self.position,self.heading,f'r{self.round:02d}-main')
                if not self.memory['visits'] or self.memory['visits'][-1]['view_id']!=main['view_id']:
                    self.memory['visits'].append(dict(xy_m=self.position[:],heading_deg=self.heading,
                        view_id=main['view_id'],world_corners_xy_m=main['world_corners_xy_m']))
                views=[main];tools=0;feedback=[]
                if main['view_id'] in self.allowed:
                    feedback.append(dict(observation='This is an already delivered main view, not a new observation. Pose and raster content are unchanged; compare prior candidate rejections in this same view.'))
                # Optional experimental policy: inspect the current observation with a
                # local grounder before deciding to leave it. Counts toward tool limit.
                if self.observation_grounder and self.max_tools>0 and self.tool_status.get(self.observation_grounder)=='available':
                    observation_key=self.observation_cache_key(main)
                    cached=self.observation_cache.get(observation_key)
                    if cached is not None:
                        result,overlay=cached
                        if overlay:views=[main,overlay]
                        feedback.append(dict(tool_result=result,reused_observation=True))
                        self.event('tool_reused',backend=self.observation_grounder,view_id=main['view_id'],
                            note='Cached successful proposal result for the identical main observation; no new tool call')
                    else:
                        tools=1
                        action=dict(action='tool',tool=self.observation_grounder,view_id=main['view_id'],
                            query=observation_query(self.observation_target(),self.observation_query_mode),
                            reason='Observation proposal policy; full instruction retained for candidate selection')
                        result,overlay=self.ground(main,action['tool'],action['query'],tools)
                        if overlay:views=[main,overlay]
                        feedback.append(dict(tool_result=result))
                        self.event('tool',input=action,output=result,origin='observation_policy')
                        if result['status']=='ok':
                            self.observation_cache[observation_key]=(result,overlay)
                while True:
                    action=self.ask('decision',views,tools,feedback=feedback)
                    if (self.adaptive_instruction and self.instruction_memory is None
                            and action['action'] in ('explore', 'give_up')):
                        self.event('instruction_memory_trigger', proposed_action=action)
                        self.initialize_instruction_memory()
                        continue
                    self.remember(action);self.event('decision',action=action)
                    try:
                        if action['action']=='give_up':
                            self.termination='give_up';break
                        if action['action']=='tool':
                            if tools>=self.max_tools:raise ValueError('Optional tool limit reached; explore, locate or give_up')
                            view=self.env.view(action['view_id'],self.allowed)
                            tools+=1
                            if action['tool']=='zoom':
                                zoom=self.env.zoom(view,action['bbox'],f'r{self.round:02d}-zoom{tools}')
                                result=dict(status='ok',tool='zoom',view_id=zoom['view_id'])
                                views=[main,zoom]
                            else:
                                result,overlay=self.ground(view,action['tool'],action['query'],tools)
                                if overlay:views=[main,overlay]
                            feedback.append(dict(tool_result=result))
                            self.event('tool',input=action,output=result)
                            continue
                        if action['action']=='explore':
                            mode=action['mode']
                            if mode=='offset':
                                xy,h=offset(self.position,self.heading,action['turn_deg'],action['step_scale'],main['height_m'])
                            elif mode=='point':
                                xy=self.env.check_point(self.env.view(action['view_id'],self.allowed),action['point'])
                                h=bearing(self.position,xy,self.heading)
                            else:
                                matches=[l for l in self.episode['agent_input']['named_landmarks'] if l['id']==action['landmark_id']]
                                if not matches:raise ValueError('Unknown public landmark_id')
                                xy=matches[0]['xy_m'];h=bearing(self.position,xy,self.heading)
                            self.move(xy,h,'explore_'+mode)
                            break
                        view=self.env.view(action['view_id'],self.allowed)
                        candidate=self.env.locate(view,action['bbox'])
                        self.event('candidate',candidate=candidate,target=action['target'],reason=action['reason'])
                        self.review(action,self.main_parent(view),candidate)
                        break
                    except ValueError as exc:
                        feedback.append(dict(error=str(exc),rejected_action=action))
                        self.event('invalid_action',action=action,error=str(exc))
                        # Invalid choices consume the same global 48-request allowance.
                        # Do not add an earlier movement-specific termination rule.
                if self.termination:break
            if self.termination is None:self.termination='step_limit'
        except Halt as exc:
            self.termination=str(exc)
        self.persist()
        result=dict(episode_id=self.episode['episode_id'],termination=self.termination,
                    completed=self.termination in ('confirmed_final','give_up','step_limit','model_request_limit',
                        'invalid_action_limit','invalid_review_limit','interface_error'),
                    final=self.final,actual_stop_xy_m=self.position,model_requests=self.model.cursor,
                    rounds=self.round+1,observed_view_count=len(self.allowed),
                    tool_capabilities=self.tool_status,observation_grounder=self.observation_grounder,
                    observation_query_mode=self.observation_query_mode,
                    tool_calls=[dict(backend=e['input']['tool'],status=e['output']['status'])
                                for e in self.events if e['kind']=='tool'],
                    input_sha256=digest(self.episode))
        save_json(self.output/'result.json',result)
        return result



if __name__ == "__main__":
    from .agent.cli import main
    main()
