"""Spatial and visibility invariants for observed-RGB memory."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from AVDN.tools.geometry import project
from AVDN.tools.visual_memory import build_memory_view


class VisualMemoryTests(unittest.TestCase):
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
