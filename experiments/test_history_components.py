"""Ablations use the real action loop, public projection and independent review."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
from shapely.geometry import Polygon, box

from AVDN.navigation import Agent
from AVDN.navigation import Model
from navcore.views import Environment
from experiments.history_ablation import PairedPrefixes, protocol, provider_connection, public_directory
from experiments.history_cohort import recovered_stages
from experiments.history_orders import check_order
from navcore.grounding import SAM3
from navcore.geometry import rect_corners
from navcore.history_search import archived_windows
from navcore.history import Frame, corresponding_frame, enable_history, history_policy, project_invalid_offset
from navcore.history_search import needs_surroundings
from navcore.history_search import dispute_changed, informative_recall, matching_reviews, past_view


class Decisions:
    def __init__(self, verdict='reject'):
        self.cursor, self.max_requests = 0, 48
        self.verdict = verdict
        self.successful_views = set()
        self.requests = []

    def request(self, context, views):
        self.requests.append((context['mode'], 'spatial_review_history' in context))
        self.successful_views.update(v['view_id'] for v in views)
        self.cursor += 1
        if context['mode'] == 'review':
            action = dict(action='review', verdict=self.verdict, reason='Check the shape of the marked roof.')
        else:
            action = dict(action='locate', target='final', view_id=views[0]['view_id'],
                          bbox=[400, 400, 600, 600], reason='Inspect the roof.')
        return dict(status='ok', response=dict(text=json.dumps(action)))


def episode(root, mode, instruction='Find the roof', verdict='reject', model=None):
    path = root / 'raster.png'
    Image.new('RGB', (400, 400), 'green').save(path)
    spec = dict(image_path=str(path), image_size=[400, 400], world_to_raster=[[1,0,0],[0,-1,399],[0,0,1]],
                main_height_m=80, main_width_m=80)
    entry = dict(episode_id='review', environment=spec, initialization=dict(direction=0, final_target='roof', auxiliary=[]),
                 agent_input=dict(dataset='AVDN', setting='visual', instruction_raw=instruction, turns=[],
                                  coordinate_frame='east/north', initial_pose=dict(xy_m=[200,200], heading_deg=0),
                                  named_landmarks=[], views=[]))
    env = Environment(spec, root / 'views')
    model = model or Decisions(verdict)
    try:
        agent = enable_history(Agent(entry, env, model, SAM3(), root, max_rounds=4), mode)
        agent.run()
        return agent, model
    finally:
        env.close()


class Components(unittest.TestCase):
    def test_provider_socket_keeps_upload_timeout_and_reuses_the_working_dns_peer(self):
        peers = [(None,None,None,None,(ip,443)) for ip in ('2001:db8::1','192.0.2.1')]
        sock = Mock()
        connect = Mock(side_effect=[TimeoutError(),sock,sock,TimeoutError(),TimeoutError(),sock,sock])
        resolver = Mock(return_value=peers)
        open_socket = provider_connection(connect, resolver, 'model.example')
        self.assertIs(open_socket(('model.example',443),90),sock)
        self.assertEqual(connect.call_args.args, (('192.0.2.1',443),2))
        sock.settimeout.assert_called_once_with(90)
        open_socket(('model.example',443),90)
        self.assertEqual(connect.call_count, 3)
        open_socket(('model.example',443),90)
        self.assertEqual(connect.call_args.args, (('model.example',443),90))
        open_socket(('another.example',443),90)
        self.assertEqual(connect.call_args.args, (('another.example',443),90))
        self.assertEqual(resolver.call_count,3)

    def test_worker_isolates_already_loaded_packages_from_worktree(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)
            (src/'navcore').mkdir()
            (src/'navcore/__init__.py').write_text('frozen = True\n',encoding='utf-8')
            (src/'experiments').mkdir()
            (src/'experiments/keyframe_history.py').write_text('frozen = True\n',encoding='utf-8')
            script = """
from pathlib import Path
import sys
from experiments import history_ablation as ab
from experiments import keyframe_history
import navcore.history
source=Path(sys.argv[1]).resolve()
ab.initialize(source)
import navcore
from experiments import keyframe_history as frozen_helper
assert navcore.frozen and frozen_helper.frozen
assert set(ab.loaded_runtime(source)) == {'navcore/__init__.py','experiments/keyframe_history.py'}
"""
            subprocess.run([sys.executable,'-c',script,str(src)],check=True)

    def test_order_check_does_not_infer_success_for_unmeasured_intermediate_arms(self):
        order = ('correction','recall','frontier','retrieval')
        full = 'retrieval+correction+recall+frontier'
        def count(a, s):
            return dict(AVDN=a, SatNav=s)
        counts = {'off': count(0,0), full: count(5,3)}
        result = check_order(order, counts)
        self.assertEqual((result['status'], result['required_gain_on_each']), ('impossible', 4))
        counts[full] = count(5,4)
        self.assertEqual(check_order(order, counts)['status'], 'unresolved')
        counts.update({'correction': count(1,1), 'correction+recall': count(2,2),
                       'correction+recall+frontier': count(3,3)})
        self.assertEqual(check_order(order, counts)['status'], 'strict')

    def test_disjoint_run_uses_exactly_the_frozen_public_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cohort = root / 'routes'
            ids = {'AVDN': ['building'], 'SatNav': ['park']}
            for dataset, (ident,) in ids.items():
                folder = cohort / 'inputs' / dataset
                folder.mkdir(parents=True)
                (folder / (ident + '.json')).write_text('{}')
            (cohort / 'selection.json').write_text(json.dumps(dict(ids=ids, seed='fixed', dev_per_dataset=0)))
            plan = protocol(root / 'run', cohort)
            self.assertEqual(public_directory(plan), cohort / 'inputs')
            self.assertEqual(protocol(root / 'run'), plan)
            (cohort / 'inputs' / 'SatNav' / 'extra.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'fixed ID list'):
                protocol(root / 'run')

    def test_public_initializer_recovers_valid_answer_with_malformed_optional_plan(self):
        agent = dict(initial_pose=dict(heading_deg=90))
        answer = dict(direction=None, final_target='brown roof', auxiliary=[])
        tagged_answer = '<answer>' + json.dumps(answer) + '</answer>'
        result, _ = recovered_stages('<plan>{broken}</plan>' + tagged_answer, agent)
        self.assertEqual(result, answer)
        plan = dict(stages=[dict(move_dir='236', weight=1, target='roof')], assumptions=[])
        result, _ = recovered_stages('<plan>' + json.dumps(plan) + '</plan>' + tagged_answer, agent)
        self.assertAlmostEqual(result['direction'], 236)

    def test_terminal_keyframes_only_authorize_independent_review_of_a_new_region(self):
        class NewRegion(Decisions):
            def request(self, context, views):
                record = super().request(context, views)
                if any('keyframe_archive' in note for note in context.get('feedback', [])):
                    answer = dict(action='locate', target='final', view_id=views[0]['view_id'],
                                  bbox=[100,100,200,200], reason='A different roof is visible here.')
                elif context['mode'] == 'review' and views[-1]['view_id'].endswith('-history-review'):
                    answer = dict(action='review', verdict='confirm', view_id=views[0]['view_id'],
                                  bbox=[100,100,200,200], reason='The newly inspected roof matches.')
                else:
                    return record
                return dict(record, response=dict(text=json.dumps(answer)))
        def windows(agent, frames, reviews):
            return [(1., frames[-1], frames[-1].area, 'search_area')]
        with tempfile.TemporaryDirectory() as tmp, patch('navcore.history_search.archived_windows', windows):
            agent, _ = episode(Path(tmp), 'retrieval', model=NewRegion())
            self.assertEqual(agent.termination, 'confirmed_final')
            self.assertEqual(sum(e['kind']=='history_archive_read' for e in agent.events), 1)
            self.assertEqual(agent.events[-1]['kind'], 'final_localization')
            self.assertTrue(any(e.get('origin')=='history_archive' for e in agent.events))
            self.assertIn('r03-history-review', agent.env.views)
            self.assertIn('r03-review', agent.env.views)
        with tempfile.TemporaryDirectory() as tmp:
            agent, _ = episode(Path(tmp), 'retrieval', verdict='confirm')
            self.assertFalse(any(e['kind']=='history_archive_read' for e in agent.events))

    def test_archive_removes_previously_inspected_ground(self):
        view = dict(view_id='camera', height_m=40, world_corners_xy_m=rect_corners([0,0],0,40,40))
        footprint = Polygon(view['world_corners_xy_m'])
        frame = Frame(view, [0,0], 0, footprint, set(), set(), 0)
        agent = SimpleNamespace(allowed={'camera'}, observation_target=lambda: 'roof',
                                episode={'agent_input': {'instruction_raw':'Find the roof'}})
        seen, new = box(-8,-8,-2,-2), box(4,4,9,9)
        rows = [dict(backend='dino',footprint=g,weight=.8) for g in (seen,new)]
        with patch('navcore.history_search.collect', return_value=rows), patch('navcore.history_search.search_tiles',return_value=[]):
            result = archived_windows(agent, [frame], [dict(polygon=seen)])
            self.assertEqual([r[2] for r in result], [new])

    def test_direct_parent_precedes_an_older_policy_and_skip_does_not_resample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def client(name):
                return Model(root / name / 'requests', 'qwen3.7-flash', 'test')
            response = lambda t: dict(status=200, text=t)
            for name, contexts, outputs in [('parent', ('start', 'review'), ('A', 'B')),
                                            ('older', ('start', 'history'), ('A', 'C')),
                                            ('different', ('start', 'end'), ('X', 'Y'))]:
                model = client(name)
                model.transport = lambda *args, **kwargs: response(outputs[model.cursor-1])
                for step in contexts:
                    model.request(dict(mode=step), [])
            for name, steps, answers in [('skip', ('start', 'review'), ('A', 'B')),
                                         ('activate', ('start', 'history'), ('A', 'C')),
                                         ('diverge', ('start', 'end'), ('A', 'live'))]:
                model = client(name)
                model.replay_prefix = PairedPrefixes([root / p for p in ('parent', 'different', 'older')])
                model.prefix_active = True
                model.transport = lambda *args, **kwargs: response('live')
                records = [model.request(dict(mode=step), []) for step in steps]
                self.assertEqual(tuple(r['response']['text'] for r in records), answers)
                self.assertEqual(bool(records[1].get('prefix_replayed')), name != 'diverge')
                self.assertEqual(Path(records[0]['prefix_source']).parents[1], root / 'parent')

    def test_cross_view_selection_uses_visibility_and_camera_geometry(self):
        def frame(x, heading, index):
            corners = rect_corners([x, 0], heading, 40, 40)
            view = dict(view_id=str(index), height_m=40, world_corners_xy_m=corners)
            return Frame(view, [x, 0], heading, Polygon(corners), set(), set(), index)
        current, central, rotated = frame(0, 0, 2), frame(15, 0, 1), frame(0, 60, 0)
        self.assertIs(corresponding_frame([central, current], box(16,-1,18,1), False), central)
        self.assertIsNone(corresponding_frame([rotated, current], box(-2,-2,2,2), False))
        self.assertIs(corresponding_frame([rotated, current], box(-2,-2,2,2), True), rotated)
        self.assertIsNone(corresponding_frame([central, current], box(-19,-1,-17,1), True))

    def test_recall_requires_new_information_before_reusing_an_objection(self):
        def pose(i, x):
            return dict(view_id=i, height_m=40, world_corners_xy_m=rect_corners([x,0],0,40,40))
        home, away = pose('origin',0), pose('later',24)
        old = dict(round=0, pose=home)
        trajectory = [dict(xy_m=[0,0])]
        self.assertFalse(informative_recall(home, [(1., old)], trajectory))
        self.assertTrue(informative_recall(home, [(.7, old)], trajectory))
        self.assertFalse(informative_recall(away, [(.7, old)], trajectory))
        self.assertTrue(informative_recall(away, [(.9, old), (.8, dict(round=1, pose=pose('other',6)))], trajectory))

    def test_modes_are_composable_and_legacy_name_is_valid(self):
        self.assertEqual(history_policy('frontier+recall'), 'recall+frontier')
        self.assertEqual(history_policy('keyframe'), 'keyframe')
        for value in ('retrieval+retrieval', 'unknown', ''):
            with self.assertRaises(ValueError):
                history_policy(value)

    def test_dispute_uses_motion_after_the_matched_review(self):
        pose = dict(view_id='endpoint', height_m=40, world_corners_xy_m=rect_corners([100, 0], 0, 40, 40))
        previous = dict(round=3, pose=pose, index=1)
        events = [dict(kind='move', xy_m=[100, 0]), dict(kind='review_result')]
        self.assertFalse(dispute_changed(pose, [(1., previous)], events))
        events.extend([dict(kind='move', xy_m=[120, 0]), dict(kind='move', xy_m=[100, 0])])
        self.assertTrue(dispute_changed(pose, [(1., previous)], events))
        self.assertFalse(needs_surroundings('a small bright blue rectangular pool'))
        self.assertTrue(needs_surroundings('a white U-shaped building after passing a road'))
        self.assertTrue(needs_surroundings('a beige structure next to the long white structure'))

    def test_tightened_box_and_unrelated_location_are_distinct(self):
        previous = [dict(index=2, polygon=box(0,0,10,10), verdict='reject')]
        self.assertEqual(len(matching_reviews(box(0,0,10,10), previous)), 1)
        self.assertFalse(matching_reviews(box(0,0,5,5), previous))
        self.assertFalse(matching_reviews(box(11,11,12,12), previous))

    def test_boundary_projection_preserves_valid_moves_and_returns_a_reachable_offset(self):
        def check(xy):
            if not all(0 <= n < 100 for n in xy):
                raise ValueError('outside map')
            return xy
        view = dict(width_m=40, height_m=40, world_corners_xy_m=rect_corners([50,80],0,40,40))
        env = SimpleNamespace(check_position=check, spec=dict(world_to_raster=[[1,0,0],[0,1,0],[0,0,1]],
                                                              image_size=[100,100]))
        agent = SimpleNamespace(position=[50,80], heading=0, env=env, memory=dict(visits=[view]))
        self.assertIsNone(project_invalid_offset(agent, view, dict(mode='offset', turn_deg=0, step_scale=.2)))
        bounded = project_invalid_offset(agent, view, dict(mode='offset', turn_deg=0, step_scale=3))
        self.assertEqual(check(bounded['proposed_xy_m']), bounded['proposed_xy_m'])
        self.assertGreater(bounded['proposed_xy_m'][1], 80)

    def test_recall_and_frontier_are_independently_effective_in_the_loop(self):
        for mode, recall, move in [('off', False, False), ('recall', True, False),
                                   ('frontier', False, True), ('recall+frontier', True, True)]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                agent, client = episode(Path(d), mode)
                events = [e for e in agent.events if e['kind'] == 'history_frontier']
                self.assertEqual(bool(events), move)
                self.assertEqual(('decision', True) in client.requests, recall)
                self.assertNotIn(('review', True), client.requests)
                if move:
                    self.assertGreaterEqual(events[0]['new_fraction'], .12)
                    self.assertFalse(events[0]['has_uncertain_region'])
                    self.assertGreater(len(agent.trajectory), 1)
                self.assertIsNone(agent.final)

    def test_geometric_correction_recovers_a_directed_leg_after_repeat_failures(self):
        with tempfile.TemporaryDirectory() as d:
            agent, _ = episode(Path(d), 'correction', 'Move forward past the trees to the roof.')
            repairs = [e for e in agent.events if e['kind'] == 'history_leg_progress']
            self.assertEqual(len(repairs), 1)
            self.assertEqual(repairs[0]['traveled_along_leg_m'], 0)
            self.assertEqual(repairs[0]['failed_rounds'], [0, 1])
            self.assertGreater(agent.position[1], 200)

    def test_uncertainty_retains_the_region_for_another_view(self):
        with tempfile.TemporaryDirectory() as d:
            agent, _ = episode(Path(d), 'frontier', verdict='uncertain')
            repair = next(e for e in agent.events if e['kind'] == 'history_frontier')
            self.assertTrue(repair['has_uncertain_region'])
            self.assertGreaterEqual(repair['retained_fraction'], .25)

    def test_historical_view_search_uses_unresolved_regions_in_delivered_cameras(self):
        def camera(i, x):
            return dict(view_id=i, height_m=40, world_corners_xy_m=rect_corners([x,0],0,40,40))
        old, current = camera('before', 0), camera('now', 100)
        region = box(-4,-4,4,4)
        row = dict(view=old, footprint=region, backend='dino', weight=.7, box=[400,400,600,600], observations=1)
        a = SimpleNamespace(env=SimpleNamespace(views={'before':old, 'now':current}))
        with patch('navcore.target_evidence.collect', return_value=[row]):
            self.assertEqual(past_view(a, current, [], set())[0]['view_id'], 'before')
            self.assertIsNone(past_view(a, current, [], {'before'}))
            self.assertIsNone(past_view(a, current, [dict(index=2, polygon=region, verdict='reject')], set()))

