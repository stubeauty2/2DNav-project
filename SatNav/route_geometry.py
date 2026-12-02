"""Compose public route stages, project stops and estimate uncertain search regions."""
import math

from .semantic_plan import validate_plan


def numeric_route(diagnostics):
    stages = diagnostics.get('stages', []) if diagnostics else []
    if not stages:
        return None
    east = north = length = 0.
    points = []
    for stage in stages:
        heading, distance = stage.get('heading_deg'), stage.get('distance_m')
        if heading is None or distance is None:
            return None
        if any(isinstance(x, bool) or not isinstance(x, (float,int)) or not math.isfinite(x)
               for x in (heading,distance)) or distance < 0 or not 0<=heading<360:
            raise ValueError('Invalid language stage geometry')
        east += distance * math.sin(math.radians(heading))
        north += distance * math.cos(math.radians(heading))
        length += distance
        points.append([east,north])
    if length <= 0:
        return None
    return dict(source='model-extracted instruction distances and relative turns; NOT ground truth',
                endpoint_xy_m=[east,north], route_length_m=length,
                endpoint_distance_m=math.hypot(east,north),
                final_heading_deg=stages[-1]['heading_deg'],
                uncertainty='Conditional on correct language extraction and straight segments; verify target visually')


def guidance(route, position, heading):
    if route is None:
        return None
    dx,dy = (route['endpoint_xy_m'][i]-position[i] for i in (0,1))
    distance = math.hypot(dx,dy)
    bearing = math.degrees(math.atan2(dx,dy)) % 360 if distance>1e-9 else heading
    return dict(route, remaining_distance_m=distance, bearing_deg=bearing,
                relative_turn_deg=(bearing-heading+180)%360-180,
                instruction='Search near this language-predicted stopping area. This is a camera endpoint, not an object center. Do not confirm target identity from geometry alone.')


def final_ray(diagnostics):
    """Exact known prefix followed by one explicitly directed, unknown-length leg."""
    stages = diagnostics.get('stages', []) if diagnostics else []
    if len(stages) < 2 or stages[-1].get('distance_m') is not None:
        return None
    if any(s.get('heading_deg') is None for s in stages):
        return None
    prefix = numeric_route({'stages': stages[:-1]})
    if prefix is None:
        return None
    heading = stages[-1]['heading_deg']
    if isinstance(heading, bool) or not isinstance(heading, (int, float)) or not math.isfinite(heading) or not 0 <= heading < 360:
        raise ValueError('Invalid final ray heading')
    return dict(anchor_xy_m=prefix['endpoint_xy_m'], heading_deg=heading,
                axis=[math.sin(math.radians(heading)), math.cos(math.radians(heading))],
                source='Explicit instruction prefix and final heading; final distance UNKNOWN')


def project_ray(ray, point):
    along = max(0., sum((point[i]-ray['anchor_xy_m'][i])*ray['axis'][i] for i in (0, 1)))
    projected = [ray['anchor_xy_m'][i]+along*ray['axis'][i] for i in (0, 1)]
    return projected, math.dist(point, projected)


def estimate_bearing(initial_heading, legs, distance_prior_m, turn_prior_deg):
    if not legs:raise ValueError('Public semantic legs required')
    distances=list(distance_prior_m) if isinstance(distance_prior_m,(list,tuple)) else [distance_prior_m]*len(legs)
    turns=list(turn_prior_deg) if isinstance(turn_prior_deg,(list,tuple)) else [turn_prior_deg]*(len(legs)-1)
    if len(distances)!=len(legs) or len(turns)!=len(legs)-1:
        raise ValueError('Prior count must match public leg count')
    for value in [initial_heading]+distances+turns:
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('Finite numeric prior parameters required')
    if any(v<=0 for v in distances) or any(not 0<v<=180 for v in turns):
        raise ValueError('Invalid prior range')
    heading=initial_heading
    east=north=0.
    imputed=[]
    for index,leg in enumerate(legs):
        distance=leg['distance_m']
        if distance is None:
            distance=distances[index]
            imputed.append(dict(leg=index,field='distance_m',value=distance))
        east+=distance*math.sin(math.radians(heading))
        north+=distance*math.cos(math.radians(heading))
        if index<len(legs)-1 and leg['turn_direction'] is not None:
            turn=leg['turn_deg']
            if turn is None:
                turn=turns[index]
                imputed.append(dict(leg=index,field='turn_deg',value=turn))
            heading=(heading+turn*(1 if leg['turn_direction']=='right' else -1))%360
    direction=math.degrees(math.atan2(east,north))%360 if math.hypot(east,north)>1e-6 else None
    return dict(direction=direction,imputed=imputed,
        source='training instruction text statistics and public episode language; NOT ground truth',
        uncertain=True,warning='Search direction only; no precise stopping coordinate or guaranteed 90-degree bound')


def search_region(initial_heading, plan, statistics):
    legs=validate_plan(plan,allow_qualitative=True)['legs']
    if not legs:return None
    positional=statistics.get('positional_priors',{}).get(str(len(legs)),{})
    distances=positional.get('distance_medians_m',[statistics['distance_median_m']]*len(legs))
    turns=positional.get('turn_medians_deg',[statistics['angle_median_deg']]*(len(legs)-1))
    prior=estimate_bearing(initial_heading,legs,distances,turns)
    heading=initial_heading;center=[0.,0.]
    for i,leg in enumerate(legs):
        distance=leg['distance_m'] if leg['distance_m'] is not None else distances[i]
        center[0]+=distance*math.sin(math.radians(heading))
        center[1]+=distance*math.cos(math.radians(heading))
        if i<len(legs)-1 and leg['turn_direction']:
            turn=leg['turn_deg'] if leg['turn_deg'] is not None else turns[i]
            heading=(heading+turn*(1 if leg['turn_direction']=='right' else -1))%360
    return dict(search_center_xy_m=center,bearing_deg=prior['direction'],estimated_final_heading_deg=heading,
        uncertain=True,imputed=prior['imputed'],source=prior['source'],
        warning='Statistical search proposal, not an exact endpoint. Never STOP at this coordinate without observed target grounding.')


def spiral_offsets(spacing):
    # A connected square spiral: adjacent observations remain overlapping.
    x=y=0;result=[]
    for length in range(1,5):
        for dx,dy in ([(1,0),(0,1)] if length%2 else [(-1,0),(0,-1)]):
            for _ in range(length):
                x+=dx;y+=dy;result.append([x*spacing,y*spacing])
    return result
