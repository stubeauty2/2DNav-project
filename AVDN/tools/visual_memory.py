"""North-up visual memory assembled exclusively from delivered observations."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .geometry import project, box_points


def build_memory_view(views, trajectory, output, view_id, size=768, evidence=()):
    if not views:
        raise ValueError('Visual memory requires observed views')
    corners = np.concatenate([np.asarray(v['world_corners_xy_m']) for v in views])
    lower, upper = corners.min(axis=0), corners.max(axis=0)
    center = (lower + upper) / 2
    extent = float(max(upper - lower)) * 1.05
    transform = np.array([[extent / (size - 1), 0, center[0] - extent / 2],
                          [0, -extent / (size - 1), center[1] + extent / 2],
                          [0, 0, 1]])
    canvas = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    for view in views:
        with Image.open(view.get('unmarked_image_path', view['image_path'])) as source:
            rgba = source.convert('RGBA')
        with Image.open(view['valid_mask_path']) as mask:
            rgba.putalpha(mask.convert('L'))
        mapping = np.linalg.inv(view['pixel_to_world']) @ transform
        mapping /= mapping[2, 2]
        warped = rgba.transform((size, size), Image.Transform.PERSPECTIVE,
                                tuple(mapping.flatten()[:8]), resample=Image.Resampling.BICUBIC)
        canvas = Image.alpha_composite(canvas, warped)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    mask_path = output / (view_id + '.valid.png')
    canvas.getchannel('A').save(mask_path)
    background = Image.new('RGBA', canvas.size, (55, 60, 66, 255))
    background.alpha_composite(canvas)
    image = background.convert('RGB')
    draw = ImageDraw.Draw(image)
    points = project(np.linalg.inv(transform), [p['xy_m'] for p in trajectory]) if trajectory else []
    points = [tuple(p) for p in points]
    if len(points) > 1:
        draw.line(points, fill='#ffcc66', width=3)
    if points:
        x, y = points[-1]
        draw.ellipse((x-5, y-5, x+5, y+5), fill='#00ffff')
    colors = dict(rejected_in_similar_view='#ff6565', reobserve='#ffcc66',
                  conflicting='#dd88ff', supported='#66dd99', unverified='#dddddd')
    for entity in evidence:
        polygon = [tuple(p) for p in project(np.linalg.inv(transform), entity['polygon_xy_m'])]
        color = colors[entity['state']]
        draw.line(polygon + [polygon[0]], fill=color, width=3)
        anchor = tuple(np.mean(polygon, axis=0))
        label = entity['entity_id'] + ' ' + entity['state']
        bounds = draw.textbbox(anchor, label)
        draw.rectangle(bounds, fill='#20252b')
        draw.text(anchor, label, fill=color)
    path = output / (view_id + '.png')
    image.save(path)
    return dict(view_id=view_id, image_path=str(path.resolve()),
                valid_mask_path=str(mask_path.resolve()), image_size=[size, size],
                pixel_to_world=transform.tolist(),
                world_corners_xy_m=project(transform, box_points([0, 0, size-1, size-1])),
                width_m=extent, height_m=extent, image_up_heading_deg=0.,
                source='memory_map', parent_id=None,
                annotation='Read-only north-up observed RGB mosaic. Gray is unobserved. Yellow is executed trajectory; cyan is current position. Use current camera views for action coordinates.')
