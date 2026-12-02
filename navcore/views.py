"""Raster views, public initial crops and calibrated image coordinates."""
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from navcore.geometry import (
    bearing,
    box_points,
    homography,
    normalized,
    pixels,
    project,
    rect_corners,
    world,
)



def heading_corners(xy, heading, side):
    h = math.radians(heading or 0)
    forward = np.array([math.sin(h), math.cos(h)]) * side/2
    right = np.array([math.cos(h), -math.sin(h)]) * side/2
    p = np.asarray(xy)
    return np.array([p+forward-right, p+forward+right, p-forward+right, p-forward-right]).tolist()


def crop(image_path, raster_corners, world_corners, output, size=512):
    corners = [(0, 0), (size-1, 0), (size-1, size-1), (0, size-1)]
    to_source = homography(corners, raster_corners)
    coeffs = tuple(to_source.flatten()[:8])
    # Local source rasters are trusted large dataset assets, not external uploads.
    old_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(image_path) as raw:
            image = raw.convert('RGB')
        view = image.transform((size, size), Image.Transform.PERSPECTIVE, coeffs,
                               resample=Image.Resampling.BICUBIC)
        valid = Image.new('L', image.size, 255).transform((size, size), Image.Transform.PERSPECTIVE,
                                                       coeffs, resample=Image.Resampling.NEAREST)
        output.parent.mkdir(parents=True, exist_ok=True)
        view.save(output)
        mask_path = output.with_name(output.stem + '.valid.png')
        valid.save(mask_path)
        fraction = float(np.mean(np.asarray(valid) > 0))
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit
    return {'view_id': 'initial', 'image_path': str(output.resolve()),
            'valid_mask_path': str(mask_path.resolve()), 'valid_fraction': fraction,
            'image_size': [size, size], 'world_corners_xy_m': world_corners,
            'pixel_to_world': homography(corners, world_corners).tolist(),
            'valid_mask_scope': 'raster bounds only; point-cloud holes and occlusion are not measured',
            'source': 'initial_observation', 'outside_map_pixels': 'black, invalid'}


class Environment:
    def __init__(self, specification, output):
        self.spec = specification
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        old = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None
        try:
            self.image = Image.open(specification['image_path'])
        finally:
            Image.MAX_IMAGE_PIXELS = old
        if list(self.image.size) != specification['image_size']:
            raise ValueError('Raster dimensions changed since preparation')
        self.views = {}

    def close(self):
        self.image.close()

    def check_position(self, xy):
        if len(xy)!=2 or not np.isfinite(xy).all():
            raise ValueError('Position must be finite east/north XY')
        p = project(self.spec['world_to_raster'], [xy])[0]
        w,h = self.image.size
        if not (0 <= p[0] < w and 0 <= p[1] < h):
            bounds=project(np.linalg.inv(self.spec['world_to_raster']),[[0,0],[w,0],[w,h],[0,h]])
            raise ValueError('Requested position '+str(list(map(float,xy)))+
                ' is outside map. Valid east/north map corners: '+str(bounds)+
                '. Recompute heading/step or choose a valid image point or public landmark; no movement occurred.')
        return list(map(float,xy))

    def render(self, corners, view_id, source, parent_id=None):
        n = 768
        uv = box_points([0,0,n-1,n-1])
        raster = project(self.spec['world_to_raster'], corners)
        to_source = homography(uv, raster)
        # Decode only one source map per episode; crop before RGB conversion.
        a = np.asarray(raster)
        w,h = self.image.size
        left,top = max(0,int(np.floor(a[:,0].min()))-3), max(0,int(np.floor(a[:,1].min()))-3)
        right,bottom = min(w,int(np.ceil(a[:,0].max()))+4), min(h,int(np.ceil(a[:,1].max()))+4)
        if right<=left or bottom<=top:
            raise ValueError('View has no intersection with map')
        window = self.image.crop((left,top,right,bottom)).convert('RGB')
        local = np.array([[1,0,-left],[0,1,-top],[0,0,1]]) @ to_source
        out = window.transform((n,n),Image.Transform.PERSPECTIVE,tuple(local.flatten()[:8]),
                               resample=Image.Resampling.BICUBIC)
        yy,xx = np.mgrid[:n,:n]
        coords = project(to_source, np.c_[xx.ravel(),yy.ravel()])
        coords = np.asarray(coords).reshape(n,n,2)
        valid = ((coords[:,:,0]>=0)&(coords[:,:,0]<w)&(coords[:,:,1]>=0)&(coords[:,:,1]<h))
        path = self.output/(view_id+'.png')
        mask = self.output/(view_id+'.valid.png')
        out.save(path)
        Image.fromarray(valid.astype('uint8')*255).save(mask)
        view = dict(view_id=view_id, image_path=str(path.resolve()),valid_mask_path=str(mask.resolve()),
                    image_size=[n,n],pixel_to_world=homography(uv,corners).tolist(),
                    world_corners_xy_m=corners,valid_fraction=float(valid.mean()),
                    image_up_heading_deg=bearing((np.asarray(corners[2])+corners[3])/2,
                                                 (np.asarray(corners[0])+corners[1])/2),
                    width_m=float(np.linalg.norm(np.asarray(corners[1])-corners[0])),
                    height_m=float(np.linalg.norm(np.asarray(corners[3])-corners[0])),
                    source=source,parent_id=parent_id,
                    valid_mask_scope='raster bounds only; holes and semantic visibility are not measured')
        self.views[view_id] = view
        return view

    def main(self, position, heading, view_id):
        self.check_position(position)
        corners=rect_corners(position,heading,self.spec['main_width_m'],self.spec['main_height_m'])
        for existing in self.views.values():
            if existing['source']=='main' and np.allclose(existing['world_corners_xy_m'],corners,rtol=0,atol=1e-9):
                return existing  # Same immutable raster/pose is the same observation.
        return self.render(corners,view_id,'main')

    def view(self, ident, allowed):
        if ident not in allowed or ident not in self.views:
            raise ValueError('view_id must refer to an image delivered to the model')
        return self.views[ident]

    def check_point(self, view, point):
        if len(point)!=2 or not np.isfinite(point).all() or not all(0<=x<=1000 for x in point):
            raise ValueError('Image point must be in [0,1000]')
        uv = pixels(view,[point])[0]
        with Image.open(view['valid_mask_path']) as mask:
            if not mask.getpixel(tuple(int(round(x)) for x in uv)):
                raise ValueError('Image point is in the invalid raster area')
        return self.check_position(world(view,[point])[0])

    def locate(self, view, box):
        if len(box)!=4 or not np.isfinite(box).all() or not all(0<=x<=1000 for x in box):
            raise ValueError('bbox must be finite [x1,y1,x2,y2] in [0,1000]')
        x1,y1,x2,y2 = box
        if x2<=x1 or y2<=y1:
            raise ValueError('bbox must have positive width and height')
        center = self.check_point(view,[(x1+x2)/2,(y1+y2)/2])
        for point in box_points(box):
            self.check_point(view,point)
        return dict(view_id=view['view_id'],bbox=box,
                    bbox_pixels=[x1*767/1000,y1*767/1000,x2*767/1000,y2*767/1000],
                    polygon_xy_m=world(view,box_points(box)),center_xy_m=center)

    def zoom(self, parent, box, view_id):
        # Every crop remains inside its observed parent, including map padding.
        self.locate(parent,box)
        return self.render(world(parent,box_points(box)),view_id,'zoom',parent['view_id'])

    def review(self, candidate, parent, view_id):
        # Build the crop in the parent MAIN view, even for a tool-view candidate.
        p = np.asarray(normalized(parent,candidate['polygon_xy_m']))
        lo,hi = p.min(axis=0),p.max(axis=0)
        if np.any(lo < -1e-5) or np.any(hi > 1000+1e-5):
            raise ValueError('Candidate is not within the parent main view')
        # Physical square; rectangular main footprints remain supported.
        width,height = parent['width_m'],parent['height_m']
        extent = (hi-lo)/1000*[width,height]
        side = max(2*max(extent), max(width,height)/4)
        sides = np.minimum([width,height],side)/[width,height]*1000
        center = (lo+hi)/2
        center = np.maximum(sides/2,np.minimum(1000-sides/2,center))
        box = [*(center-sides/2),*(center+sides/2)]
        return self.render(world(parent,box_points(box)),view_id,'mandatory_review',parent['view_id'])

    def mark_review(self, detail, candidate):
        """Mark only the unconfirmed proposal; keep raw RGB and exact view geometry."""
        from PIL import ImageDraw
        footprint=np.asarray(normalized(detail,candidate['polygon_xy_m']))
        box=[*footprint.min(axis=0).tolist(),*footprint.max(axis=0).tolist()]
        with Image.open(detail['image_path']) as source:
            image=source.convert('RGB')
        draw=ImageDraw.Draw(image)
        pixel_box=[v*767/1000 for v in box]
        draw.rectangle(pixel_box,outline='black',width=5)
        draw.rectangle(pixel_box,outline='yellow',width=2)
        draw.text((pixel_box[0]+3,max(0,pixel_box[1]-13)), 'UNCONFIRMED',fill='yellow',
                  stroke_width=1,stroke_fill='black')
        path=self.output/(detail['view_id']+'.marked.png')
        image.save(path)
        marked=dict(detail,image_path=str(path.resolve()),unmarked_image_path=detail['image_path'],
            proposal_bbox=box,annotation='Thin yellow rectangle marks the current UNCONFIRMED proposal; not a detection or proof')
        self.views[detail['view_id']]=marked
        return marked

    def tool_overlay(self, view, candidates, view_id):
        from PIL import ImageDraw
        with Image.open(view['image_path']) as source:
            image=source.convert('RGB')
        for c in candidates:
            self.locate(view,c['bbox'])
            if c.get('mask_path'):
                with Image.open(c['mask_path']) as mask:
                    if mask.size!=image.size:raise ValueError('SAM3 mask dimensions differ from source view')
                # Keep the service mask as an artifact, but never tint roof/wall
                # interiors in a model input used to judge object appearance.
            draw=ImageDraw.Draw(image)
            box=[v*767/1000 for v in c['bbox']]
            draw.rectangle(box,outline='black',width=3)
            draw.rectangle(box,outline='white',width=1)
            draw.text((box[0]+3,box[1]+3),str(c['candidate_id']),fill='white',stroke_width=1,stroke_fill='black')
        path=self.output/(view_id+'.png');image.convert('RGB').save(path)
        overlay=dict(view,view_id=view_id,image_path=str(path.resolve()),source='grounding_overlay',parent_id=view['view_id'],
            annotation='Monochrome candidate outlines and IDs only; object interiors are not color-filled. These are unconfirmed proposals.')
        self.views[view_id]=overlay
        return overlay


def build_memory_view(views, trajectory, output, view_id, size=768, evidence=(), keyframes=(),
                      query_heading=None, initial_xy=None):
    if not views:
        raise ValueError('Visual memory requires observed views')
    corners = np.concatenate([np.asarray(v['world_corners_xy_m']) for v in views])
    heading = float(query_heading or 0.)
    radians = math.radians(heading)
    axes = np.array([[math.cos(radians), math.sin(radians)], [-math.sin(radians), math.cos(radians)]])
    local = corners @ axes if query_heading is not None else corners
    lower, upper = local.min(axis=0), local.max(axis=0)
    center = (lower + upper) / 2
    extent = float(max(upper - lower)) * 1.05
    transform = np.array([[extent / (size - 1), 0, center[0] - extent / 2],
                          [0, -extent / (size - 1), center[1] + extent / 2],
                          [0, 0, 1]])
    if query_heading is not None:
        transform[:2] = axes @ transform[:2]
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
    if initial_xy is not None:
        x, y = project(np.linalg.inv(transform), [initial_xy])[0]
        if 0 <= x < size and 0 <= y < size:
            draw.ellipse((x-7, y-7, x+7, y+7), outline='white', width=2)
            draw.text((x+8,y-8), 'start', fill='white', stroke_width=1, stroke_fill='black')
    for row in keyframes:
        x, y = project(np.linalg.inv(transform), [row.xy])[0]
        angle = math.radians(row.heading - heading)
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
                width_m=extent, height_m=extent, image_up_heading_deg=heading,
                source='memory_map' if query_heading is None else 'registered_route_map', parent_id=None,
                annotation=('Read-only north-up observed RGB mosaic. Gray is unobserved. Yellow is executed trajectory; cyan is current position. Use current camera views for action coordinates.'
                            if query_heading is None else
                            'Observed RGB in the instruction reference heading. Gray is unobserved. White ring is start, cyan is the current camera, yellow is executed travel. A map query must be transferred to a contributing camera before execution.'))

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
