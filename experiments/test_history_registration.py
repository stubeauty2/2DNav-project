import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image

from AVDN.navigation import Agent
from navcore.views import Environment
from experiments.test_history_components import Decisions
from navcore.geometry import box_points, project
from navcore.grounding import SAM3
from navcore.history import enable_history
from navcore.history_registration import stable_assignment
from navcore.history_course import available_poses, visibility_information


class RegisteredViews(unittest.TestCase):
    def test_ambiguous_assignments_stay_unmatched_and_controller_poses_are_executable(self):
        self.assertEqual(stable_assignment([[.95,.1],[.15,.87]]), {0:0,1:1})
        self.assertEqual(stable_assignment([[.9,.89],[.88,.9]]), {})
        self.assertEqual(stable_assignment([[.1,.13]]), {})
        self.assertAlmostEqual(visibility_information([.5,.5], [1,1]), 0)
        self.assertGreater(visibility_information([.9,.1], [1,1]), .5)
        agent = SimpleNamespace(ray=True,next_ray_camera=lambda:([15,20],25,True))
        self.assertEqual(available_poses(agent,{},90), [([15,20],25)])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.old = self.view('old', np.eye(3))
        # The new camera rotated 90 degrees and translated half a frame east.
        self.now = self.view('now', [[0, 1, 20], [-1, 0, 39], [0, 0, 1]])
        self.client = Decisions()
        self.client.successful_views.add('old')
        self.agent = SimpleNamespace(output=self.root, model=self.client, round=1, events=[],
                                     episode={'agent_input': {'initial_pose': {'heading_deg': 0}}},
                                     env=SimpleNamespace(views={'old': self.old, 'now': self.now}),
                                     memory_view_ids=set(), event=Mock(), main_parent=lambda v: v)
        self.model = enable_history(self.agent, 'view_registration').model
        self.pair = dict(mode='decision', feedback=[{'forward_comparison': {
            'previous_view': 'old', 'provisional_bbox': [20, 20, 50, 50]}}])

    def view(self, ident, matrix):
        yy, xx = np.indices((40, 40))
        xy = np.asarray(project(matrix, list(zip(xx.flat, yy.flat)))).reshape(40, 40, 2)
        rgb = np.dstack((xy[:, :, 0]*3, xy[:, :, 1]*4, np.full((40, 40), 50))).astype('uint8')
        path, mask = self.root/(ident+'.png'), self.root/(ident+'.valid.png')
        Image.fromarray(rgb).save(path)
        Image.new('L', (40, 40), 255).save(mask)
        return dict(source='main', view_id=ident, image_path=str(path), valid_mask_path=str(mask),
                    image_size=[40, 40], world_corners_xy_m=project(matrix, box_points([0, 0, 39, 39])),
                    pixel_to_world=matrix, image_up_heading_deg=0 if ident=='old' else 90)

    def test_rotation_translation_masks_and_original_only_coordinates(self):
        with Image.open(self.old['valid_mask_path']) as im:
            mask = im.copy()
        mask.paste(0, (29, 22, 33, 26))
        mask.save(self.old['valid_mask_path'])
        self.model.request(self.pair, [self.now, self.old])
        ((_,), fields) = self.agent.event.call_args
        self.assertAlmostEqual(fields['shared_fraction'], .49)
        ident = fields['registered_sheet']
        self.assertEqual(self.model.successful_views, {'old', 'now'})
        self.assertIn(ident, self.agent.memory_view_ids)
        with Image.open(self.root/'history_registration'/(ident+'.png')) as sheet:
            self.assertEqual(sheet.getpixel((6, 8)), sheet.getpixel((46, 8)))
            for x, y in [(15, 10), (20, 30)]:
                self.assertEqual(sheet.getpixel((x, y)), (55, 60, 66))
                self.assertNotEqual(sheet.getpixel((40+x, y)), (55, 60, 66))
        self.model.request(self.pair, [self.now])
        self.model.request(dict(mode='review'), [self.now])
        self.assertEqual(self.agent.event.call_count, 1)
        self.assertEqual(self.client.cursor, 3)

    def test_archive_unresolved_review_and_route_gate(self):
        self.model.request(dict(mode='decision', historical_view_search={
            'view_id': 'old', 'candidate_regions': [{'bbox': [100, 100, 200, 200]}]}), [self.now])
        self.assertEqual(self.agent.event.call_args.kwargs['earlier_candidate_status'], 'unverified')
        self.model.shown.clear()
        self.agent.events = [dict(kind='candidate', target='final'),
                             dict(kind='review_result', round=0, answer=dict(verdict='uncertain', reason='occlusion'),
                                  candidate=dict(view_id='old', polygon_xy_m=box_points([3, 3, 6, 6])))]
        self.agent.ray, self.agent.ray_ready = {'heading_deg': 15}, False
        self.model.request(dict(mode='decision'), [self.now])
        self.assertEqual(self.agent.event.call_count, 1)
        self.agent.ray_ready = True
        self.model.request(dict(mode='decision'), [self.now])
        self.assertEqual(self.agent.event.call_args.kwargs['earlier_candidate_status'], 'uncertain')

    def test_skip_undelivered_disjoint_stationary_and_invalid_views(self):
        self.client.successful_views.clear()
        self.model.request(self.pair, [self.now])
        self.client.successful_views.add('old')
        self.model.request(self.pair, [self.old])
        self.model.request(self.pair, [self.view('far', [[1, 0, 40], [0, 1, 0], [0, 0, 1]])])
        Image.new('L', (40, 40), 0).save(self.now['valid_mask_path'])
        self.model.request(self.pair, [self.now])
        self.agent.event.assert_not_called()
        self.assertEqual(self.client.cursor, 4)

    def test_full_navigation_ladder_delivers_sheet_only_to_registered_decision(self):
        class Navigator(Decisions):
            def request(self, context, views):
                record = super().request(context, views)
                if context['mode'] == 'review':
                    self.review_images = [v['source'] for v in views]
                    closeup = next(v for v in views if v['source'] == 'mandatory_review')
                    action = dict(action='review', verdict='confirm', view_id=closeup['view_id'],
                                  bbox=[400, 400, 600, 600], reason='Confirmed in the original close-up.')
                else:
                    action = dict(action='locate', target='final', view_id=views[0]['view_id'],
                                  bbox=[660, 750, 750, 880], reason='Check the proposed roof.')
                return dict(record, response=dict(text=json.dumps(action)))

        instruction = "Fly at 12 o'clock to the roof."
        raster = self.root/'scene.png'
        Image.new('RGB', (400, 400), 'green').save(raster)
        spec = dict(image_path=str(raster), image_size=[400, 400], world_to_raster=[[1,0,0],[0,-1,399],[0,0,1]],
                    main_height_m=80, main_width_m=80)
        public = dict(dataset='AVDN', setting='visual', instruction_raw=instruction, named_landmarks=[], views=[],
                      initial_pose=dict(xy_m=[200,200], heading_deg=0), coordinate_frame='local east/north meters',
                      turns=[dict(turn_id='t0', role='INS', text=instruction)])
        entry = dict(episode_id='course', agent_input=public, environment=spec,
                     initialization=dict(final_target='roof', direction=0, auxiliary=[]))
        for frontier, registration in (('course_frontier',''),('course_frontier','view_registration'),
                                       ('information_frontier',''),('information_frontier','instance_registration')):
            policy = 'transition_retrieval+branch_correction+'+frontier
            folder = self.root/(frontier+registration)
            model, env = Navigator(), Environment(spec, folder/'views')
            try:
                agent = Agent(entry, env, model, SAM3(), folder, max_rounds=4, target_evidence='active')
                enable_history(agent, policy+'+'+registration if registration else policy)
                agent.run()
                self.assertEqual(agent.termination, 'confirmed_final')
                kinds = [e['kind'] for e in agent.events]
                event = 'history_course_probe' if frontier=='course_frontier' else 'history_information_probe'
                self.assertEqual(kinds.count(event), 1)
                self.assertEqual(kinds.count('history_registered_observation'), int(bool(registration)))
                self.assertNotIn('history_sheet', model.review_images)
                self.assertTrue(agent.allowed.isdisjoint(agent.memory_view_ids))
                self.assertIn(agent.final['view_id'], env.views)
            finally:
                env.close()
