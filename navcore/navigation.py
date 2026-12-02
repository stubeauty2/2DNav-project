"""Shared observation, tool-use, candidate review and navigation loop."""

from pathlib import Path

from navcore.runtime import MAX_ROUNDS, MAX_TOOLS_PER_ROUND

from .evidence_policy import EvidencePolicy
from .geometry import bearing, offset, project, square_bbox
from .io import digest, load_json, save_json
from .runtime import Halt
from .target_evidence import TargetEvidence


class NavigationAgent(EvidencePolicy):
    """Dataset adapters supply the public input, action contract and candidate geometry."""

    reuse_observations = True
    current_main = None
    history_motion = None

    def __init__(
        self,
        episode,
        environment,
        model,
        sam3,
        output,
        max_rounds=MAX_ROUNDS,
        max_tools=MAX_TOOLS_PER_ROUND,
        grounders=None,
        observation_grounder=None,
        observation_query_mode="full",
        evidence_memory='off',
        target_evidence='off',
        initial_heading=None,
    ):
        self.target_evidence = target_evidence
        self.target_search = TargetEvidence(self)
        self.history_revisit = None
        self.history_resume = None
        self.history_landmarks = None
        self.history_lookahead = None
        self.evidence_review = False
        self.round_tools = 0
        self.configure_evidence(evidence_memory)
        self.episode = self.public_episode(episode)
        self.env, self.model, self.sam = environment, model, sam3
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.max_rounds, self.max_tools = max_rounds, max_tools
        self.observation_cache = {}
        self.observation_grounder = observation_grounder
        self.observation_query_mode = observation_query_mode
        source = episode['agent_input']
        self.position = list(source['initial_pose']['xy_m'])
        heading = initial_heading if initial_heading is not None else episode['initialization']['direction']
        self.heading = heading if heading is not None else source['initial_pose']['heading_deg']
        if self.heading is None:
            self.heading = 0.0
        self.memory = dict(visits=[], confirmed_auxiliary=[], candidates=[], recent_decisions=[])
        self.events = []
        self.allowed = set()
        self.final = None
        self.round = 0
        self.grounders = {'sam3': sam3, **(grounders or {})}
        self.tool_status = {
            name: ('available' if tool.available() else 'unavailable')
            for name, tool in self.grounders.items()
        }
        for name in ('sam3', 'dino', 'locate_anything'):
            self.tool_status.setdefault(name, 'unavailable')
        capability_file = self.output / 'tool_capabilities.json'
        if capability_file.exists():
            self.tool_status = load_json(capability_file)
        else:
            save_json(capability_file, self.tool_status)
        self.trajectory = [dict(xy_m=self.position[:], heading_deg=self.heading, source='initial')]
        self.termination = None

    def event(self, kind, **details):
        self.events.append(dict(round=self.round, kind=kind, **details))
        self.persist()

    def persist(self):
        save_json(
            self.output / 'trace.json',
            dict(
                episode_id=self.episode['episode_id'],
                events=self.events,
                views=list(self.env.views.values()),
                delivered_view_ids=sorted(self.allowed),
                memory=self.memory,
                trajectory=self.trajectory,
                final=self.final,
                termination=self.termination,
                model_requests=self.model.cursor,
            ),
        )

    def context(self, mode, feedback, tools, candidate=None):
        source = self.episode['agent_input']
        return dict(
            mode=mode,
            instruction_raw=source['instruction_raw'],
            turns=source['turns'],
            initialization=self.episode['initialization'],
            initial_pose=source['initial_pose'],
            position_xy_m=self.position,
            heading_deg=self.heading,
            coordinate_frame=source['coordinate_frame'],
            named_landmarks=source['named_landmarks'],
            memory=self.memory,
            round=self.round + 1,
            rounds_remaining=self.max_rounds - self.round,
            optional_tools_remaining=self.max_tools - tools,
            capabilities=dict(zoom=True, **self.tool_status),
            available_grounding_tools=[k for k, v in self.tool_status.items() if v == 'available'],
            candidate=candidate,
            feedback=feedback,
        )

    def request_context(self, mode, feedback, tools, candidate, main):
        return self.context(mode, feedback, tools, candidate)

    def ask(self, mode, views, tools, candidate=None, feedback=None):
        feedback = list(feedback or [])
        views, memory_context = self.memory_inputs(mode, views)
        for attempt in range(3):
            context = self.request_context(mode, feedback, tools, candidate, views[0])
            context.update(memory_context)
            record = self.model.request(context, views)
            self.allowed.update(self.model.successful_views - self.memory_view_ids)
            self.event(
                'model_response',
                request_index=self.model.cursor - 1,
                status=record['status'],
                view_ids=[v['view_id'] for v in views],
            )
            if record['status'] != 'ok':
                feedback.append(dict(error='API request failed; retry'))
                continue
            try:
                raw_action = self.parse_action(record['response']['text'])
                action = self.validate_action(
                    raw_action, review=mode == 'review', alternatives=self.alternative_memory
                )
                if action != raw_action:
                    self.event(
                        'format_normalization',
                        raw_action=raw_action,
                        action=action,
                        note='Normalized output syntax; no movement or target confirmation inferred',
                    )
                return action
            except (ValueError, KeyError, TypeError) as exc:
                feedback.append(dict(error=str(exc), invalid_response=record['response']['text']))
                self.event('invalid_format', error=str(exc))
        raise Halt('interface_error')

    def remember(self, action):
        self.memory['recent_decisions'] = (self.memory['recent_decisions'] + [action])[-3:]

    def move(self, xy, heading, source):
        self.position = self.env.check_position(xy)
        self.heading = heading % 360
        self.trajectory.append(dict(xy_m=self.position[:], heading_deg=self.heading, source=source))
        self.event('move', **self.trajectory[-1])

    def main_parent(self, view):
        while view.get('parent_id'):
            view = self.env.views[view['parent_id']]
        return view

    def observation_target(self):
        return self.episode['initialization']['final_target']

    def observation_cache_key(self, main):
        return main['view_id']

    def auxiliary_confirmed(self, refined, reason):
        self.memory['confirmed_auxiliary'].append(dict(refined, reason=reason))
        self.move(
            refined['center_xy_m'],
            bearing(self.position, refined['center_xy_m'], self.heading),
            'reviewed_auxiliary',
        )

    def final_confirmed(self, refined, reason, view):
        self.final = dict(
            refined,
            reason=reason,
            evaluation_polygon_xy_m=project(view['pixel_to_world'], square_bbox(refined['bbox_pixels'])),
        )
        self.termination = 'confirmed_final'
        self.event('final_localization', localization=self.final, actual_move=False)

    def review(self, proposal, main, candidate):
        return self.target_search.review(proposal, main, candidate)

    def ground(self, view, name, query, tool_index):
        return self.target_search.ground(view, name, query, tool_index)

    def observe(self):
        main = self.env.main(self.position, self.heading, f'r{self.round:02d}-main')
        self.current_main = main
        if (
            not self.reuse_observations
            or not self.memory['visits']
            or self.memory['visits'][-1]['view_id'] != main['view_id']
        ):
            self.memory['visits'].append(
                dict(
                    xy_m=self.position[:],
                    heading_deg=self.heading,
                    view_id=main['view_id'],
                    world_corners_xy_m=main['world_corners_xy_m'],
                )
            )
        views, tools, feedback = self.target_search.observe(main)
        if self.history_landmarks is not None:
            views, tools, feedback = self.history_landmarks.observe(main, views, tools, feedback)
        return main, views, tools, feedback

    def explore(self, action, main):
        mode = action['mode']
        if mode == 'offset':
            xy, h = offset(
                self.position, self.heading, action['turn_deg'], action['step_scale'], main['height_m']
            )
        elif mode == 'point':
            xy = self.env.check_point(self.env.view(action['view_id'], self.allowed), action['point'])
            h = bearing(self.position, xy, self.heading)
        else:
            matches = [
                l for l in self.episode['agent_input']['named_landmarks'] if l['id'] == action['landmark_id']
            ]
            if not matches:
                raise ValueError('Unknown public landmark_id')
            xy = matches[0]['xy_m']
            h = bearing(self.position, xy, self.heading)
        source = ('history_forward_probe' if self.history_lookahead is not None
                  and self.history_lookahead.consume_move(action) else 'explore_' + mode)
        if (self.history_motion is not None and source.startswith('explore') and not any(
                getattr(self, name, None) for name in ('search_prior', 'language_route', 'ray', 'legs'))):
            xy, h = self.history_motion.free_step(xy, h, main['height_m'])
        self.move(xy, h, source)

    def run_round(self):
        main, views, tools, feedback = self.observe()
        self.round_tools = tools
        while True:
            action = self.ask('decision', views, tools, feedback=feedback)
            if (
                self.adaptive_instruction
                and self.instruction_memory is None
                and action['action'] in ('explore', 'give_up')
            ):
                self.event('instruction_memory_trigger', proposed_action=action)
                self.initialize_instruction_memory()
                continue
            self.remember(action)
            self.event('decision', action=action)
            try:
                if action['action'] == 'give_up':
                    self.termination = 'give_up'
                    break
                if action['action'] == 'tool':
                    if tools >= self.max_tools:
                        raise ValueError('Optional tool limit reached; explore, locate or give_up')
                    view = self.env.view(action['view_id'], self.allowed)
                    tools += 1
                    self.round_tools = tools
                    views = self.target_search.use_tool(action, main, view, views, feedback, tools)
                    continue
                if action['action'] == 'explore':
                    self.explore(action, main)
                    break
                self.target_search.submit(action)
                break
            except ValueError as exc:
                feedback.append(dict(error=str(exc), rejected_action=action))
                self.event('invalid_action', action=action, error=str(exc))
                # Invalid choices consume the same global 48-request allowance.
                # Do not add an earlier movement-specific termination rule.

    def run_remaining_rounds(self, start):
        for self.round in range(start, self.max_rounds):
            if (self.deferred_instruction and self.round > 0 and self.instruction_memory is None
                    and (not self.review_triggered or self.review_memory_active)):
                self.initialize_instruction_memory()
            self.run_round()
            if self.termination:
                return
        self.termination = 'step_limit'

    def run(self):
        try:
            if self.compile_instruction and not self.deferred_instruction:
                self.initialize_instruction_memory()
            self.run_remaining_rounds(0)
        except Halt as exc:
            self.termination = str(exc)
        try:
            self.target_search.recover(self.round_tools)
            if self.history_revisit is not None:
                self.history_revisit()
            if self.history_resume is not None:
                self.history_resume()
        except Halt as exc:
            self.termination = str(exc)
        self.persist()
        result = dict(
            episode_id=self.episode['episode_id'],
            termination=self.termination,
            completed=self.termination
            in (
                'confirmed_final',
                'give_up',
                'step_limit',
                'model_request_limit',
                'invalid_action_limit',
                'invalid_review_limit',
                'interface_error',
            ),
            final=self.final,
            actual_stop_xy_m=self.position,
            model_requests=self.model.cursor,
            rounds=self.round + 1,
            observed_view_count=len(self.allowed),
            tool_capabilities=self.tool_status,
            observation_grounder=self.observation_grounder,
            observation_query_mode=self.observation_query_mode,
            tool_calls=[
                dict(backend=e['input']['tool'], status=e['output']['status'])
                for e in self.events
                if e['kind'] == 'tool'
            ],
            input_sha256=digest(self.episode),
        )
        save_json(self.output / 'result.json', result)
        return result
