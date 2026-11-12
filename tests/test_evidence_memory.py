"""Regression checks for conditional spatial evidence."""
import unittest
from unittest.mock import Mock

from AVDN.tools.evidence_memory import EvidenceMemory


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.candidate = dict(polygon_xy_m=[[0, 0], [2, 0], [2, 2], [0, 2]],
                              center_xy_m=[1, 1])
        self.view = dict(view_id='v1', world_corners_xy_m=[
            [0, 0], [10, 0], [10, 10], [0, 10]])

    def test_duplicate_support_counts_once_and_conflict_is_retained(self):
        memory = EvidenceMemory()
        for _ in range(2):
            memory.record(self.candidate, self.view, 'roof', None, 'confirm', 'match')
        memory.record(self.candidate, self.view, 'roof', None, 'reject', 'mismatch')
        row = memory.summarize(self.view, [0, 0], 'roof')['entities'][0]
        self.assertEqual(len(memory.entities[0]['evidence']), 2)
        self.assertEqual(row['supporting_observation_groups'], 1)
        self.assertEqual(row['state'], 'conflicting')

    def test_changed_footprint_reactivates_rejected_candidate(self):
        memory = EvidenceMemory()
        memory.record(self.candidate, self.view, 'roof', 1, 'reject', 'mismatch')
        changed = dict(view_id='v2', world_corners_xy_m=[
            [-10, -10], [10, -10], [10, 10], [-10, 10]])
        row = memory.summarize(changed, [0, 0], 'roof', phase=1)['entities'][0]
        self.assertEqual(row['state'], 'reobserve')
        self.assertEqual(memory.summarize(changed, [0, 0], 'roof', phase=2)['entities'], [])

    def test_association_ablation_keeps_observations_separate(self):
        memory = EvidenceMemory(associate=False)
        for name in ('v1', 'v2'):
            memory.record(self.candidate, dict(self.view, view_id=name),
                          'roof', None, 'reject', 'mismatch')
        self.assertEqual(len(memory.entities), 2)

    def test_entity_projection_uses_current_view_calibration(self):
        memory = EvidenceMemory()
        memory.record(self.candidate, self.view, 'roof', None, 'reject', 'mismatch')
        calibrated = dict(self.view, image_size=[101, 101],
                          pixel_to_world=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        row = memory.summarize(calibrated, [0, 0], 'roof')['entities'][0]
        self.assertEqual(row['current_projection']['bbox'], [0., 0., 20., 20.])

    def test_detector_proposal_never_counts_as_confirmation(self):
        memory = EvidenceMemory()
        memory.record(self.candidate, self.view, 'roof', None, 'proposed', 'detected roof')
        row = memory.summarize(self.view, [0, 0], 'roof')['entities'][0]
        self.assertEqual(row['state'], 'unverified')
        self.assertEqual(row['supporting_observation_groups'], 0)

    def test_active_memory_moves_only_after_repeated_unresolved_entity(self):
        from AVDN.navigation import Agent
        agent = Agent.__new__(Agent)
        agent.active_memory = True
        agent.unresolved_observations = []
        agent.position = [0., 0.]
        agent.heading = 0.
        agent.event = Mock()
        agent.move = Mock()
        view = dict(self.view, height_m=100.)
        agent.reobserve_if_stalled(self.candidate, view, 'final')
        agent.move.assert_not_called()
        agent.reobserve_if_stalled(self.candidate, view, 'final')
        xy, heading, source = agent.move.call_args.args
        self.assertAlmostEqual(sum(v*v for v in xy), 625.)
        self.assertEqual(source, 'explore_memory_reobserve')
        self.assertEqual(agent.unresolved_observations, [])

    def test_satnav_reobservation_uses_language_area_and_final_heading(self):
        from SatNav.navigation import Agent
        agent = Agent.__new__(Agent)
        agent.position = [0., 0.]
        agent.language_route = dict(endpoint_xy_m=[100., 0.], final_heading_deg=180.)
        xy, heading = agent.memory_reobservation_pose(self.candidate, dict(height_m=100.))
        self.assertEqual(xy, [25., 0.])
        self.assertEqual(heading, 180.)
        self.assertEqual(agent.memory_view_index, 1)

    def test_consensus_requires_same_entity_and_changed_footprint(self):
        from AVDN.navigation import Agent
        agent = Agent.__new__(Agent)
        agent.consensus_memory = True
        agent.memory = {}
        agent.event = Mock()
        agent.move = Mock()
        agent.memory_reobservation_pose = Mock(return_value=([1., 0.], 0.))
        self.assertFalse(agent.confirmation_consistent(self.candidate, self.view))
        self.assertFalse(agent.confirmation_consistent(self.candidate, self.view))
        changed = dict(self.view, world_corners_xy_m=[[-3, 0], [7, 0], [7, 10], [-3, 10]])
        self.assertTrue(agent.confirmation_consistent(self.candidate, changed))
        self.assertNotIn('tentative_final', agent.memory)


if __name__ == '__main__':
    unittest.main()
