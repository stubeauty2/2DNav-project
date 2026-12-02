"""Plan secondary scan poses from public route text and observed camera coverage."""
import itertools
import math
import re
from functools import lru_cache

import numpy as np
from shapely.affinity import rotate
from shapely.geometry import box

from navcore.geometry import project
from navcore.history import angle_delta
from navcore.history_search import ObservationMotion, observed_cameras, visibility
from SatNav.route_geometry import search_region

from .route_text_prior import ROUTE_SCRIPTS


def sector_bounds(name, width, height):
    row, col = name.split('_')
    i = ('left', 'center', 'right').index(col)
    j = ('lower', 'middle', 'upper').index(row)
    return ((i / 3 - .5) * width, (j / 3 - .5) * height,
            ((i + 1) / 3 - .5) * width, ((j + 1) / 3 - .5) * height)


@lru_cache(maxsize=256)
def angle_likelihood(before, after, sign, width, height):
    """Integrate out the unknown point in the initial sector in camera right/forward meters."""
    first = box(*sector_bounds(before, width, height))
    last = box(*sector_bounds(after, width, height))
    angles = np.arange(5., 181., 5.)
    # A positive right turn rotates the new camera axes clockwise in the initial frame.
    likelihood = np.array([first.intersection(rotate(last, -sign*a, origin=(0, 0))).area
                           / first.area for a in angles])
    return angles, likelihood


def heading_vector(yaw):
    return np.column_stack((np.sin(yaw), np.cos(yaw)))


def relative_support(xy, positions, yaw, sector, width, height):
    """Soft membership in the indicated image third for a real detected landmark."""
    delta = np.asarray(xy) - positions
    right = np.sum(delta * heading_vector(yaw + np.pi / 2), axis=1)
    forward = np.sum(delta * heading_vector(yaw), axis=1)
    x0, y0, x1, y1 = sector_bounds(sector, width, height)
    dx = np.maximum(0, np.maximum(x0-right, right-x1)) / (.15 * width)
    dy = np.maximum(0, np.maximum(y0-forward, forward-y1)) / (.15 * height)
    return np.exp(-.5 * (dx*dx + dy*dy))


def search_pose(points, yaw, weights):
    """Weighted spatial median, with a circular mean for the final search-camera heading."""
    weights = weights / weights.sum()
    xy = np.average(points, axis=0, weights=weights)
    for _ in range(20):
        inverse = weights / np.maximum(.01, np.linalg.norm(points - xy, axis=1))
        new = np.average(points, axis=0, weights=inverse)
        if np.linalg.norm(new - xy) < .01:
            break
        xy = new
    vector = weights @ heading_vector(yaw)
    return new.tolist(), math.degrees(math.atan2(*vector)) % 360


def infer(legs, prior, origin, width, height, observations=None):
    """Marginalize missing lengths and turns; preserve explicit legs and the original coordinate frame.

    observations maps a leg index to (world-space landmark center, detector confidence) pairs.
    It may only contain evidence from cameras actually delivered before the search decision.
    """
    missing = {(row['leg'], row['field']): row['value'] for row in prior['imputed']}
    if not legs or origin['heading_deg'] is None or not any(
        (i, 'turn_deg') in missing and leg['arrival_region'] and leg['align_region'] for i, leg in enumerate(legs)
    ):
        return None
    count = 1536
    random = np.random.default_rng(31)
    grid = (np.arange(count) + .5) / count
    xy = np.tile(origin['xy_m'], (count, 1)).astype(float)
    nominal_xy = np.array(origin['xy_m'], dtype=float)
    nominal_yaw = float(origin['heading_deg'])
    yaw = np.full(count, np.radians(nominal_yaw))
    weights = np.ones(count)
    constraints = 0
    for i, leg in enumerate(legs):
        nominal_d = leg['distance_m'] if leg['distance_m'] is not None else missing.get((i, 'distance_m'))
        if nominal_d is None:
            return None
        d = nominal_d
        if leg['distance_m'] is None:
            d = np.maximum(0., nominal_d + height * (random.permutation(grid) - .5))
        xy += heading_vector(yaw) * np.asarray(d).reshape(-1, 1)
        nominal_xy += nominal_d * heading_vector(np.array([np.radians(nominal_yaw)]))[0]
        if i == len(legs)-1 or leg['turn_direction'] is None:
            continue
        sign = 1 if leg['turn_direction'] == 'right' else -1
        nominal_a = leg['turn_deg'] if leg['turn_deg'] is not None else missing.get((i, 'turn_deg'))
        if nominal_a is None:
            return None
        angle = nominal_a
        before, after = leg['arrival_region'], leg['align_region']
        if leg['turn_deg'] is None and before and after and before != 'middle_center':
            values, likelihood = angle_likelihood(before, after, sign, width, height)
            if likelihood.max() > 0.05 and np.ptp(likelihood) > .1:
                mass = likelihood * np.exp(-.5 * ((values - nominal_a) / 60.)**2)
                angle = values[np.searchsorted(np.cumsum(mass / mass.sum()), random.permutation(grid))]
                constraints += 1
        next_yaw = yaw + np.radians(sign * angle)
        matches = (observations or {}).get(i, ())
        if matches and before and after:
            support = np.zeros(count)
            for point, confidence in matches:
                membership = relative_support(point, xy, yaw, before, width, height)
                membership *= relative_support(point, xy, next_yaw, after, width, height)
                support = np.maximum(support, np.sqrt(membership) * min(1., 2 * confidence))
            weights *= .15 + .85 * support
        nominal_yaw += sign * nominal_a
        yaw = next_yaw
    # Reject a stale/incompatible plan before it can determine a navigation action.
    if (not constraints or math.dist(nominal_xy, prior['search_center_xy_m']) > .1 or
            abs((nominal_yaw - prior['estimated_final_heading_deg'] + 180) % 360 - 180) > .1):
        return None
    center, heading = search_pose(xy, yaw, weights)
    return dict(search_center_xy_m=center, estimated_final_heading_deg=heading, constraints=constraints)


def endpoint(distances, turns, signs, heading, origin):
    yaw = np.full(len(distances), float(heading))
    points = np.tile(origin, (len(distances), 1)).astype(float)
    for j, travel in enumerate(distances.T):
        points += (np.array([np.sin(np.radians(yaw)), np.cos(np.radians(yaw))]) * travel).T
        if j < len(signs):
            yaw += signs[j] * turns[:, j]
    return points, yaw


def conditional_routes(public, prior, height):
    """Recover explicit units and missing fields only when they reproduce the native public prior."""
    text, origin = public['instruction_raw'], public['initial_pose']
    explicit = {}
    for field, units in [('distance_m', r'(?:meters?|metres?|m)\b'), ('turn_deg', r'(?:degrees?\b|°)')]:
        explicit[field] = [float(x) for x in re.findall(r'\b(\d+(?:\.\d+)?)\s*[- ]?\s*'+units, text, re.I)]
    missing = {(entry['leg'], entry['field']): entry['value'] for entry in prior['imputed']}
    k = len(explicit['distance_m']) + sum(field == 'distance_m' for _, field in missing)
    if k not in ROUTE_SCRIPTS or len(explicit['turn_deg']) + sum(field == 'turn_deg' for _, field in missing) != k-1:
        return None
    scripts = np.asarray(ROUTE_SCRIPTS[k], dtype=float)
    weights = scripts[:, 0].copy()
    known, particles = {}, {}
    for field, length, bank, sigma in (('distance_m', k, scripts[:, 1:k+1], .5*height),
                                       ('turn_deg', k-1, scripts[:, k+1:], 30.)):
        if any(i < 0 or i >= length for i, key in missing if key == field):
            return None
        values = iter(explicit[field])
        nominal = []
        samples = bank.copy()
        for i in range(length):
            if (i, field) in missing:
                nominal.append(missing[i, field])
            else:
                stated = next(values)
                nominal.append(stated)
                weights *= np.exp(-.5*((bank[:, i]-stated)/sigma)**2)
                samples[:, i] = stated
        known[field], particles[field] = np.array([nominal]), samples
    direction = origin['heading_deg']
    if direction is None or not np.isfinite(weights).all() or weights.sum() <= 0:
        return None
    consistent = []
    for signs in itertools.product((-1, 1), repeat=k-1):
        xy, yaw = endpoint(known['distance_m'], known['turn_deg'], signs, direction, origin['xy_m'])
        if (math.dist(xy[0], prior['search_center_xy_m']) < .1 and
                abs(angle_delta(yaw[0], prior['estimated_final_heading_deg'])) < .1):
            consistent.append(signs)
    if len(consistent) != 1:
        return None
    points, _ = endpoint(particles['distance_m'], particles['turn_deg'], consistent[0], direction, origin['xy_m'])
    return points, weights / weights.sum()


class TextRouteScan(ObservationMotion):
    def __init__(self, agent, particles):
        super().__init__(agent)
        self.points, self.weights = particles
        self.attempted = False

    def choose(self, choices, center, source, require_review=False):
        a = self.agent
        if self.attempted or a.round + 1 >= a.max_rounds or not choices:
            return 0
        self.attempted = True
        cameras = observed_cameras(a)
        if len(cameras) < 2:
            return 0
        remaining = self.weights.copy()
        for camera in cameras:
            remaining *= 1 - .65 * visibility(self.points, *camera)
        width, height = a.env.spec['main_width_m'], a.env.spec['main_height_m']
        gains = []
        for xy, heading in choices:
            try:
                a.env.check_position(xy)
            except ValueError:
                gains.append(-1.)
                continue
            gains.append(float(remaining @ visibility(self.points, xy, heading, width, height)))
        best = int(np.argmax(gains))
        accepted = bool(best and gains[best] > max(1e-9, 1.15*gains[0]))
        a.event('history_route_distribution', hypotheses=len(self.points), observed_poses=len(cameras),
                choices=len(choices), accepted=accepted)
        if not accepted:
            return 0
        a.event('history_executable_motion', controller='text_route_distribution', observed_poses=len(cameras),
                nominal_xy_m=list(choices[0][0]), selected_xy_m=list(choices[best][0]),
                nominal_visible_mass=round(gains[0], 5), selected_visible_mass=round(gains[best], 5))
        return best


# Median right-turn magnitudes from separate wordings of 6,233 training tracks.
# Left turns use horizontal reflection. Each entry had at least 25 distinct tracks.
# Source and track exclusions are reproducible with experiments.route_instruction_pairs.
TURN_MEDIANS = {
    'lower_center': {'lower_right':60, 'middle_right':90, 'upper_right':120},
    'lower_left': {'lower_center':60, 'lower_right':105, 'middle_right':120},
    'lower_right': {'middle_right':60, 'upper_center':120, 'upper_right':90},
    'middle_left': {'lower_center':90, 'lower_left':60, 'lower_right':120},
    'middle_right': {'upper_center':90, 'upper_left':120, 'upper_right':60},
    'upper_center': {'lower_left':120, 'middle_left':90, 'upper_left':60},
    'upper_left': {'lower_center':120, 'lower_left':90, 'middle_left':60},
    'upper_right': {'middle_left':120, 'upper_center':60, 'upper_left':90},
}


def calibrated_center(plan, prior, origin):
    if not plan or not plan['legs'] or origin['heading_deg'] is None:
        return None
    legs = plan['legs']
    missing = {(v['leg'],v['field']):v['value'] for v in prior['imputed']}
    lengths = [missing.get((i,'distance_m'),1.) for i in range(len(legs))]
    turns = [missing.get((i,'turn_deg'),90.) for i in range(len(legs)-1)]
    def calculate(angles):
        positions = {str(len(legs)):dict(distance_medians_m=lengths,turn_medians_deg=angles)}
        estimate = search_region(origin['heading_deg'],plan,dict(distance_median_m=1.,angle_median_deg=90.,
                                                                 positional_priors=positions))
        xy = np.add(estimate['search_center_xy_m'],origin['xy_m']).tolist()
        return xy, estimate['estimated_final_heading_deg']
    xy, yaw = calculate(turns)
    if (math.dist(xy,prior['search_center_xy_m']) > .1 or
            abs((yaw-prior['estimated_final_heading_deg']+180)%360-180) > .1):
        return None
    support = 0
    for i,leg in enumerate(legs[:-1]):
        before, after = leg['arrival_region'],leg['align_region']
        if not before or not after or not leg['turn_direction'] or (i,'turn_deg') not in missing:
            continue
        if leg['turn_direction']=='left':
            def mirror(sector):
                row,col = sector.split('_')
                return row+'_'+{'left':'right','right':'left','center':'center'}[col]
            before, after = mirror(before),mirror(after)
        angle = TURN_MEDIANS.get(before,{}).get(after)
        if angle is not None:
            support += 1
            turns[i] = angle
    if not support:
        return None
    return calculate(turns)[0]


def search_grid(center, width, height, spec):
    spacing = min(width,height)/12
    axis = np.arange(-16,17) * spacing
    x,y = np.meshgrid(axis+center[0],axis+center[1])
    points = np.column_stack([x.ravel(),y.ravel()])
    pixels = np.asarray(project(spec['world_to_raster'],points))
    return points[((pixels>=0) & (pixels<spec['image_size'])).all(axis=1)]


def camera_options(center, alternative, height):
    angles = np.radians(np.arange(0,360,45))
    options = list(center+.5*height*np.column_stack([np.cos(angles),np.sin(angles)]))
    vector = np.subtract(alternative,center)
    distance = float(np.linalg.norm(vector))
    if distance > .15*height:
        options.append(center+min(distance,.7*height)*vector/distance)
    return options


def next_camera(center, alternative, heading, width, height, cameras, spec):
    """Compare new visible probability mass for reachable viewpoints using identical quadrature points."""
    center = np.asarray(center)
    points = search_grid(center, width, height, spec)
    options = camera_options(center, alternative, height)
    pixels = np.asarray(project(spec['world_to_raster'],options))
    valid = ((pixels>=0) & (pixels<spec['image_size'])).all(axis=1)
    if not valid[0] or not len(points):
        return options[0].tolist()
    def density(xy):
        return np.exp(-.5*np.sum(((points-xy)/(.65*height))**2,axis=1))
    mass = .5*(density(center)+density(alternative))
    for camera in cameras:
        mass *= 1-.8*visibility(points,*camera)
    scores = [float(mass @ visibility(points,xy,heading,width,height)) if permitted else -1.
              for xy,permitted in zip(options,valid)]
    best = int(np.argmax(scores))
    return options[best if scores[best] > 1.15*scores[0] else 0].tolist()


def retained_camera(position, nominal, center, alternative, heading, cameras, spec):
    """Keep the nominal second scan unless a reachable alternative improves residual coverage under both priors."""
    width, height = spec['main_width_m'], spec['main_height_m']
    points = search_grid(center, width, height, spec)
    if not len(points):
        return None
    mass = np.array([np.exp(-.5*np.sum(((points-xy)/(.65*height))**2, axis=1))
                     for xy in (center, alternative)])
    for camera in cameras:
        mass *= 1-.8*visibility(points, *camera)
    nominal_mass = mass @ visibility(points, nominal, heading, width, height)
    if np.any(nominal_mass <= 0):
        return None
    choices = camera_options(np.asarray(position), alternative, height)
    pixels = np.asarray(project(spec['world_to_raster'], choices))
    valid = ((pixels >= 0) & (pixels < spec['image_size'])).all(axis=1)
    best, score = None, 1.15
    for xy, allowed in zip(choices, valid):
        if not allowed:
            continue
        candidate_mass = mass @ visibility(points, xy, heading, width, height)
        gain = float(sum(candidate_mass) / sum(nominal_mass))
        if np.all(candidate_mass >= nominal_mass) and gain > score:
            best = dict(selected_xy_m=xy.tolist(), relative_mass=(candidate_mass/nominal_mass).tolist(),
                        combined_gain=gain)
            score = gain
    return best


class SectorSearch:
    def __init__(self, agent, alternative, use_coverage, *, exploration_only=False, retain_first=False):
        self.agent, self.alternative, self.use_coverage = agent, alternative, use_coverage
        self.exploration_only = exploration_only
        self.retain_first = retain_first
        self.attempted = False

    def after_first_scan(self, center, first, nominal, source):
        a = self.agent
        if self.attempted or math.dist(a.position,first) > 1e-4:
            return None
        cameras = observed_cameras(a)
        if not any(math.dist(camera[0],first) < 1e-4 for camera in cameras):
            return None
        self.attempted = True
        heading = a.search_prior['estimated_final_heading_deg']
        choice = retained_camera(first, nominal, center, self.alternative, heading, cameras, a.env.spec)
        a.event('history_retained_scan', camera=a.current_main['view_id'], first_xy_m=list(first), nominal_xy_m=list(nominal),
                source=source, proposal=choice, observed_poses=len(cameras))
        return choice['selected_xy_m'] if choice else None

    def after_center(self, center, nominal):
        a = self.agent
        if self.attempted or math.dist(a.position,center) > 1e-4:
            return None
        self.attempted = True
        cameras = observed_cameras(a)
        if not any(math.dist(camera[0],center)<1e-4 for camera in cameras):
            return None
        spec = a.env.spec
        xy = next_camera(center,self.alternative,a.search_prior['estimated_final_heading_deg'],
                         spec['main_width_m'],spec['main_height_m'],cameras if self.use_coverage else [],spec)
        changed = math.dist(xy,nominal)>1e-4
        a.event('history_sector_scan', observed_poses=len(cameras), use_coverage=self.use_coverage,
                alternative_center_xy_m=self.alternative, nominal_xy_m=list(nominal),
                selected_xy_m=xy, changed=changed)
        return xy if changed else None
