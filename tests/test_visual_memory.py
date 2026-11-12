"""Spatial and visibility invariants for observed-RGB memory."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from AVDN.tools.geometry import project
from AVDN.tools.visual_memory import build_memory_view


class VisualMemoryTests(unittest.TestCase):
    def test_history_gate_keeps_first_decision_and_review_identical_to_baseline(self):
        import copy
        import hashlib
        import json
        from AVDN.agent.io import read_jsonl
        from AVDN.navigation import Agent
        from AVDN.tools.sam3 import SAM3
        from SatNav.environment import Environment

        source = Path('out/satnav/pilot_20261109/inputs.jsonl')
        if not source.exists():
            self.skipTest('Frozen raster fixture required')
        entry = dict(read_jsonl(source)[0], initialization=dict(
            direction=0., final_target='test object', auxiliary=[]))
        captured = {}

        class Model:
            def __init__(self):
                self.cursor = 0
                self.navigation_cursor = 0
                self.successful_views = set()
                self.inputs = []

            def request(self, context, views):
                self.inputs.append((copy.deepcopy(context), [hashlib.sha256(
                    Path(view['image_path']).read_bytes()).hexdigest() for view in views]))
                self.successful_views.update(view['view_id'] for view in views)
                if context['mode'] == 'instruction_memory':
                    self.cursor += 1
                    return dict(status='ok', response=dict(text=json.dumps(dict(
                        action='instruction_memory', reason='Test source extraction', nodes=[]))))
                action = dict(action='locate', target='final', view_id=views[0]['view_id'],
                              bbox=[400, 400, 600, 600], reason='Test candidate')
                if self.navigation_cursor == 1:
                    action = dict(action='review', verdict='reject', reason='Wrong roof')
                elif self.navigation_cursor == 3:
                    action = dict(action='review', verdict='confirm', view_id=views[0]['view_id'],
                                  bbox=[400, 400, 600, 600], reason='Match')
                self.cursor += 1
                self.navigation_cursor += 1
                return dict(status='ok', response=dict(text=json.dumps(action)))

        for variant in ('off', 'history_evidence', 'deferred_instruction', 'history_independent'):
            with tempfile.TemporaryDirectory() as directory:
                env = Environment(entry['environment'], Path(directory) / 'views')
                try:
                    model = Model()
                    agent = Agent(entry, env, model, SAM3(), directory, evidence_memory=variant)
                    self.assertEqual(agent.run()['termination'], 'confirmed_final')
                    captured[variant] = model.inputs
                finally:
                    env.close()
        self.assertEqual(captured['off'][:2], captured['history_evidence'][:2])
        self.assertIn('visual_memory_contract', captured['history_evidence'][2][0])
        self.assertNotIn('visual_memory_contract', captured['off'][2][0])
        for variant in ('deferred_instruction', 'history_independent'):
            self.assertEqual(captured['off'][:2], captured[variant][:2])
        self.assertEqual(captured['deferred_instruction'][2][0]['mode'], 'instruction_memory')
        self.assertIn('instruction_constraints', captured['deferred_instruction'][3][0])
        self.assertIn('visual_memory_contract', captured['history_independent'][2][0])
        self.assertIn('alternative_candidate_contract', captured['history_independent'][3][0])

    def test_disconnected_views_preserve_unobserved_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mask = root / 'mask.png'
            Image.new('L', (11, 11), 255).save(mask)
            views = []
            for index, offset in enumerate((0, 30)):
                path = root / f'view{index}.png'
                Image.new('RGB', (11, 11), (255, 0, 0)).save(path)
                views.append(dict(image_path=str(path), valid_mask_path=str(mask),
                                  pixel_to_world=[[1, 0, offset], [0, -1, 10], [0, 0, 1]],
                                  world_corners_xy_m=[[offset, 10], [offset+10, 10],
                                                      [offset+10, 0], [offset, 0]]))
            view = build_memory_view(views, [], root, 'memory')
            pixels = project(np.linalg.inv(view['pixel_to_world']), [[5, 5], [20, 5], [35, 5]])
            with Image.open(view['valid_mask_path']) as coverage:
                values = [coverage.getpixel(tuple(round(x) for x in point)) for point in pixels]
            self.assertEqual(values, [255, 0, 255])
            self.assertEqual(view['image_up_heading_deg'], 0.)
            annotated = build_memory_view(views, [], root, 'annotated', evidence=[dict(
                entity_id='e1', state='rejected_in_similar_view',
                polygon_xy_m=[[1, 9], [9, 9], [9, 1], [1, 1]])])
            with Image.open(view['valid_mask_path']) as plain_mask, Image.open(
                    annotated['valid_mask_path']) as annotated_mask:
                np.testing.assert_array_equal(np.asarray(plain_mask), np.asarray(annotated_mask))
            with Image.open(view['image_path']) as plain, Image.open(annotated['image_path']) as marked:
                self.assertFalse(np.array_equal(np.asarray(plain), np.asarray(marked)))


if __name__ == '__main__':
    unittest.main()
