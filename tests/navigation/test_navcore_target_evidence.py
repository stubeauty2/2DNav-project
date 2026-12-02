import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from PIL import Image

from AVDN.navigation import Agent
from navcore.views import Environment
from navcore.grounding import SAM3
from navcore.target_evidence import collect, select_report, valid_report


class Client:
    def __init__(self, verdict, max_requests, initial):
        self.cursor = 0
        self.successful_views = set()
        self.max_requests = max_requests
        self.verdict = verdict
        self.initial = initial
        self.modes = []

    def request(self, context, views):
        self.cursor += 1
        assert self.cursor <= self.max_requests
        self.successful_views.update(v['view_id'] for v in views)
        mode = context['mode']
        self.modes.append(mode)
        if mode == 'decision':
            answer = self.initial
        elif mode == 'target_evidence':
            assert context['search_tiles'] and all(v['id'].startswith('T') for v in context['search_tiles'])
            answer = dict(
                assessments=[],
                discovery=dict(
                    view_id='r00-main',
                    bbox=[310, 330, 580, 570],
                    identity='supports',
                    appearance='supports',
                    relation='unknown',
                    reason='Blue water visible inside rectangle.',
                ),
            )
        else:
            # The separate reviewer sees only its own proposal projection and source camera.
            assert mode == 'review' and all(v['source'] != 'evidence_sheet' for v in views)
            assert 'assessments' not in context and 'discovery' not in context
            answer = dict(action='review', verdict=self.verdict, reason='Checked current proposal.')
            if self.verdict == 'confirm':
                answer.update(view_id='r00-main', bbox=[310, 330, 580, 570])
        return dict(status='ok', response=dict(text=json.dumps(answer)))


class TargetEvidenceTests(unittest.TestCase):
    def execute(self, verdict='confirm', requests=8, policy='active', initial=None, client=None,
                sensor=None, rounds=1):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tile = root / 'map.png'
            Image.new('RGB', (256, 256), 'green').save(tile)
            spec = dict(
                image_path=str(tile),
                image_size=[256, 256],
                world_to_raster=[[1, 0, 0], [0, -1, 255], [0, 0, 1]],
                main_width_m=80,
                main_height_m=80,
            )
            user = dict(
                dataset='AVDN',
                setting='visual',
                instruction_raw='Find the blue pool',
                turns=[],
                coordinate_frame='east/north',
                initial_pose=dict(xy_m=[120, 120], heading_deg=0),
                named_landmarks=[],
                views=[],
            )
            ep = dict(
                environment=spec,
                episode_id='fixture',
                agent_input=user,
                initialization=dict(direction=0, final_target='blue pool', auxiliary=[]),
            )
            if client is None:
                client = Client(verdict, requests, initial or dict(action='give_up', reason='Unresolved'))
            env = Environment(spec, root / 'views')
            try:
                agent = Agent(ep, env, client, sensor or SAM3(None), root, max_rounds=rounds,
                              target_evidence=policy, observation_grounder='sam3' if sensor else None)
                result = agent.run()
                return result, client.modes, agent.allowed
            finally:
                env.close()

    def test_recovery_requires_independent_confirmation_and_preserves_camera_pose(self):
        for verdict, expected in [('confirm', 'confirmed_final'), ('reject', 'give_up')]:
            result, modes, allowed = self.execute(verdict)
            self.assertEqual(modes, ['decision', 'target_evidence', 'review'])
            self.assertEqual(result['termination'], expected)
            self.assertEqual(result['actual_stop_xy_m'], [120, 120])
            self.assertFalse(any('evidence-panels' in k for k in allowed))
            self.assertEqual(result['tool_calls'], [dict(backend='contrast_crop', status='ok')])

    def test_existing_success_and_exhausted_allowance_do_not_trigger(self):
        for opts in [dict(requests=3), dict(policy='off')]:
            result, modes, _ = self.execute(**opts)
            self.assertEqual(modes, ['decision'])
            self.assertIsNone(result['final'])
        result, modes, _ = self.execute(
            initial=dict(
                action='locate',
                target='final',
                view_id='r00-main',
                bbox=[310, 330, 580, 570],
                reason='Propose object',
            )
        )
        self.assertEqual(modes, ['decision', 'review'])
        self.assertEqual(result['termination'], 'confirmed_final')

    def test_rejects_free_text_as_facet_and_local_sheet_coordinates(self):
        discovery = dict(
            identity='supports',
            appearance='blue',
            relation='unknown',
            reason='Blue panel.',
            bbox=[10, 10, 90, 90],
            view_id='evidence-panels',
        )
        report = dict(assessments=[], discovery=discovery)
        self.assertFalse(valid_report(report, []))
        discovery['appearance'] = 'supports'
        self.assertTrue(valid_report(report, []))
        self.assertIsNone(select_report(report, [], {}))

    def test_zoom_detection_returns_parent_box_and_does_not_add_an_independent_pose(self):
        main = dict(view_id='main', source='main', image_size=[101, 101], height_m=100,
                    pixel_to_world=[[1,0,0],[0,1,0],[0,0,1]],
                    world_corners_xy_m=[[0,0],[100,0],[100,100],[0,100]])
        zoom = dict(main, view_id='zoom', source='zoom', parent_id='main',
                    pixel_to_world=[[.5,0,25],[0,.5,25],[0,0,1]])
        events = [
            dict(round=0, kind='tool', input=dict(tool='sam3', view_id=view, query='pool'),
                 output=dict(status='ok', candidates=[dict(bbox=box, score=score)]))
            for view, box, score in [('main',[300,300,500,500],.7),('zoom',[100,100,500,500],.9)]
        ]
        agent = SimpleNamespace(episode={'agent_input': dict(instruction_raw='pool', named_landmarks=[])},
                                memory={'candidates': []}, events=events, allowed={'main','zoom'},
                                observation_target=lambda: 'pool', main_parent=lambda _: main,
                                env=SimpleNamespace(views={'main':main, 'zoom':zoom}))
        rows = collect(agent, main)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['box'], [300,300,500,500])
        self.assertEqual(rows[0]['observations'], 1)
        self.assertIs(rows[0]['view'], main)

    def test_comparison_requires_reinspection_or_uncertain_review(self):
        boxes = [[160, 300, 350, 600], [580, 300, 770, 600]]
        schedules = {
            'first_look': ['zoom', 'locate'],
            'second_look': ['zoom', 'move', 'zoom', 'locate'],
            'uncertain': ['locate', 'zoom', 'locate'],
            'reject': ['locate', 'zoom', 'locate'],
        }

        def detect(payload):
            return dict(coordinate_extent=[1000, 1000], candidates=[
                dict(bbox_2d=box, score=0.8, label='pool') for box in boxes
            ])

        class DecisionClient:
            max_requests = 8

            def __init__(self, scenario):
                self.scenario = scenario
                self.actions = iter(schedules[scenario])
                self.cursor = 0
                self.successful_views = set()
                self.modes = []
                self.comparisons = []
                self.reviews = 0

            def request(self, context, views):
                self.cursor += 1
                self.modes.append(context['mode'])
                self.successful_views.update(v['view_id'] for v in views)
                packets = [x['target_comparison'] for x in context['feedback'] if 'target_comparison' in x]
                source = views[0]['view_id']
                if context['mode'] == 'review':
                    assert not packets and [v['source'] for v in views] == ['main', 'mandatory_review']
                    verdict = (self.scenario if self.reviews == 0 and self.scenario in ('reject', 'uncertain')
                               else 'confirm')
                    self.reviews += 1
                    answer = dict(action='review', verdict=verdict, reason='Independent finding')
                    if verdict == 'confirm':
                        answer.update(view_id=source, bbox=context['candidate']['bbox'])
                else:
                    assert context['mode'] == 'decision'
                    step = next(self.actions)
                    if packets:
                        assert step == 'locate'
                        self.comparisons.extend(packets)
                    if step == 'zoom':
                        answer = dict(action='tool', tool='zoom', view_id=source,
                                      bbox=[100, 200, 850, 800], reason='Inspect this region')
                    elif step == 'move':
                        answer = dict(action='explore', mode='offset', turn_deg=0,
                                      step_scale=.02, reason='Inspect from nearby')
                    else:
                        box = packets[0]['candidates'][1]['bbox'] if packets else boxes[1]
                        answer = dict(action='locate', target='final', view_id=source,
                                      bbox=box, reason='Inspect pool')
                return dict(status='ok', response=dict(text=json.dumps(answer)))

        for scenario, schedule in schedules.items():
            for policy in ('terminal', 'active'):
                with self.subTest(scenario=scenario, policy=policy):
                    client = DecisionClient(scenario)
                    result, modes, allowed = self.execute(client=client, sensor=SAM3(transport=detect),
                                                          rounds=2, policy=policy)
                    self.assertEqual(result['termination'], 'confirmed_final')
                    self.assertEqual(modes.count('decision'), len(schedule))
                    self.assertEqual(modes.count('review'), schedule.count('locate'))
                    self.assertEqual(len(result['tool_calls']), 4 if scenario == 'second_look' else 2)
                    compare = policy == 'active' and scenario in ('second_look', 'uncertain')
                    self.assertEqual(len(client.comparisons), int(compare))
                    if compare:
                        packet = client.comparisons[0]
                        self.assertEqual([r['observations'] for r in packet['candidates']],
                                         [2, 2] if scenario == 'second_look' else [1, 1])
                        self.assertEqual(result['final']['bbox'], packet['candidates'][1]['bbox'])
                        self.assertNotIn(packet['read_only_sheet'], allowed)
                        self.assertEqual(packet['crop_scale'], 4.5)
