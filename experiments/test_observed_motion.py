import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from shapely.geometry import box

from navcore.geometry import rect_corners
from navcore.history import history_policy
from navcore.history_course import launch_reference
from navcore.history_search import ObservationMotion, visibility
from navcore.history_route_map import native_support
from navcore.history_search import SearchHistory
from SatNav.navigation import PriorSearchAgent
from SatNav.sector_search import conditional_routes, endpoint


class ObservedMotionTests(unittest.TestCase):
    def test_rotated_non_square_camera(self):
        points = np.array([[0, 0], [40, 0], [0, 40], [70, 70]], dtype=float)
        np.testing.assert_allclose(visibility(points, [0, 0], 90, 60, 100), [1, .68, 0, 0])

    def test_clock_anchor_uses_first_operator_pose(self):
        public = dict(initial_pose=dict(heading_deg=30), turns=[dict(role='INS', text="Your eleven o'clock."),
                      dict(role='INS', text="Now turn to your 4 o'clock.")])
        self.assertEqual(launch_reference(public), (0, 11))
        for phrase in ("11 o'clock then 4 o'clock", "Turn clockwise"):
            self.assertIsNone(launch_reference(dict(public, turns=[dict(role='INS', text=phrase)])))

    def test_same_pose_and_repeated_sensor_do_not_create_independent_witnesses(self):
        corners = rect_corners([50, 50], 0, 100, 100)
        view = dict(source='main', world_corners_xy_m=corners, pixel_to_world=np.eye(3), image_size=[101, 101])
        agent = SimpleNamespace(env=SimpleNamespace(views={'a': view, 'b': view}), observation_target=lambda: 'roof')
        samples = [(1, tool, ident, [dict(bbox=[100, 100, 200, 200])])
                   for tool, ident in [('dino', 'a'), ('sam3', 'b'), ('visual_proposal', 'a')]]
        region = box(10, 10, 20, 20)
        with patch('navcore.history_route_map.observations', return_value=samples):
            self.assertEqual(native_support(agent, region, {'a', 'b'}, []), (1, 1.))
            self.assertEqual(native_support(agent, region, set(), []), (0, 0.))
            self.assertEqual(native_support(agent, region, {'a'}, [dict(verdict='reject', polygon=region)]), (0, 0.))

    def test_native_search_executes_selected_slot_and_keeps_skipped_slot_pending(self):
        agent = PriorSearchAgent.__new__(PriorSearchAgent)
        agent.position = [0., 0.]
        agent.heading = 0.
        agent.env = SimpleNamespace(spec={'main_height_m': 100})
        agent.search_prior = dict(search_center_xy_m=[0., 0.], estimated_final_heading_deg=90.)
        agent.prior_area_reached = True
        agent.prior_scan_index = 0
        agent.history_motion = ObservationMotion(agent)
        agent.event = lambda *args, **kwargs: None
        with patch.object(agent.history_motion, 'choose', side_effect=lambda choices, *_: next(
                i for i, (xy, _) in enumerate(choices) if xy == [0., 50.])), patch('AVDN.navigation.Agent.move') as move:
            agent.advance_search('explore_offset')
            self.assertEqual(move.call_args.args[1:3], ([0., 50.], 90.))
            self.assertLessEqual(math.dist(agent.position, move.call_args.args[1]), 70.)
        self.assertEqual(agent.prior_scan_index, 0)
        self.assertEqual(agent.history_motion.completed_slots, {2})
        self.assertEqual(agent.history_motion.reached(0, 0), 1)
        self.assertEqual(agent.history_motion.reached(1, 1), 3)

    def test_policy_validates_mutually_exclusive_variants(self):
        self.assertEqual(history_policy('motion_correction+witness_retrieval'), 'witness_retrieval+motion_correction')
        for mode in ('witness_retrieval+map_retrieval', 'correction+motion_correction', 'route_correction+motion_correction'):
            with self.assertRaises(ValueError):
                history_policy(mode)

    def test_route_distribution_requires_reconstruction_from_public_units(self):
        public = dict(instruction_raw='Fly forward 80 meters, turn left and continue until the pool.',
                      initial_pose={'heading_deg':0, 'xy_m':[0., 0.]})
        point, yaw = endpoint(np.array([[80., 150.]]), np.array([[100.]]), [-1], 0., [0., 0.])
        prior = dict(search_center_xy_m=point[0].tolist(), estimated_final_heading_deg=yaw[0] % 360,
                     imputed=[dict(leg=0, field='turn_deg', value=100.), dict(leg=1, field='distance_m', value=150.)])
        points, weights = conditional_routes(public, prior, 100.)
        self.assertAlmostEqual(float(weights.sum()), 1.)
        self.assertGreater(len(np.unique(points, axis=0)), 1)
        self.assertIsNone(conditional_routes(public, dict(prior, search_center_xy_m=[0., 0.]), 100.))
        self.assertIsNone(conditional_routes(dict(public, instruction_raw='Fly forward past the first pool.'), prior, 100.))

    def test_recall_measures_motion_after_the_matching_review(self):
        region = box(-2,-2,2,2)
        view = dict(world_corners_xy_m=rect_corners([0,0], 0, 100, 100), image_up_heading_deg=0, height_m=100)
        moved = dict(kind='move', xy_m=[60,0], heading_deg=0)
        agent = SimpleNamespace(events=[moved, dict(kind='review_result')])
        policy = SearchHistory(agent, None, None, {'temporal_recall','recall'})
        match = (1., dict(round=3, index=1, pose=view))
        with patch('navcore.target_evidence.collect', return_value=[]):
            self.assertIsNone(policy.recall_context(view, region, [match], []))
            agent.events.append(moved)
            self.assertTrue(policy.recall_context(view, region, [match], [])['moved_since_matching_review'])
            self.assertIsNone(policy.recall_context(view, region, [match], []))


if __name__ == '__main__':
    unittest.main()
