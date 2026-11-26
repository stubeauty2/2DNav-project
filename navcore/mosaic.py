"""North-up visual memory assembled exclusively from delivered observations."""
from pathlib import Path
import math

import numpy as np
from PIL import Image, ImageDraw

from .geometry import project, box_points


def build_memory_view(views, trajectory, output, view_id, size=768, evidence=(), keyframes=()):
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
    for row in keyframes:
        x, y = project(np.linalg.inv(transform), [row.xy])[0]
        angle = math.radians(row.heading)
        tip = (x+14*math.sin(angle), y-14*math.cos(angle))
        draw.line([(x,y), tip], fill='#00ffff', width=3)
        draw.ellipse((tip[0]-2,tip[1]-2,tip[0]+2,tip[1]+2), fill='#00ffff')
        draw.text((x+4,y+2), str(row.index), fill='white', stroke_width=2, stroke_fill='black')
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

def pack_history(overview, frames):
    """One read-only image with a north-up map and up to two camera-frame insets."""
    side = 512
    inset = 320
    height = max(side, inset * len(frames))
    canvas = Image.new('RGB', (side + inset, height), '#373c42')
    with Image.open(overview['image_path']) as source:
        canvas.paste(source.convert('RGB').resize((side,side), Image.Resampling.LANCZOS), (0,0))
    draw = ImageDraw.Draw(canvas)
    for index, frame in enumerate(frames):
        view = frame.view
        with Image.open(view.get('unmarked_image_path',view['image_path'])) as source:
            image = source.convert('RGB')
            image.thumbnail((inset,inset), Image.Resampling.LANCZOS)
        y = inset*index
        canvas.paste(image,(side,y))
        draw.text((side+4,y+4),f"Visit {frame.index}   {frame.heading:.0f} deg",
                  fill='white',stroke_width=2,stroke_fill='black')
    path = Path(overview['image_path']).with_suffix('.sheet.png')
    canvas.save(path)
    return dict(view_id=overview['view_id'],image_path=str(path),image_size=list(canvas.size),
                image_up_heading_deg=0.,source='history_sheet',parent_id=None,
                annotation='Read-only composite. Left: north-up observed map and path. Right: numbered camera '
                           'frames at their recorded headings. Neither panel supplies action coordinates.')
