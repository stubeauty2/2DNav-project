"""AVDN public episode, initialization and action validation."""
import json
import math
import re

from AVDN.adapter import bearing
from navcore.model import fold_review_evidence


def obj(properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)

SCHEMA = obj({
    'direction': {'type':['number','null'], 'minimum':0, 'exclusiveMaximum':360},
    'final_target': {'type':'string', 'minLength':1},
    'auxiliary': {'type':'array','items':{'type':'string'}}
})

def validate_result(result, agent):
    from jsonschema import Draft202012Validator
    Draft202012Validator(SCHEMA).validate(result)
    h = result['direction']
    if h is not None and not math.isfinite(h):
        raise ValueError('Direction must be finite or null')
    if not result['final_target'].strip():
        raise ValueError('Final target cannot be empty')
    return result

def parse_blocks(raw):
    text = raw.strip()
    if text.startswith('```') and text.endswith('```'):
        text = text.split('\n',1)[1].rsplit('```',1)[0].strip()
    answers = re.findall(r'<answer>\s*(.*?)\s*</answer>', text, re.S)
    plans = re.findall(r'<plan>\s*(.*?)\s*</plan>', text, re.S)
    # XML wrappers are optional transport decoration; accept complete JSON at EOF.
    # Incomplete JSON remains an error and still goes through normal repair.
    for tag, blocks in [('answer',answers),('plan',plans)]:
        if '<'+tag+'>' in text and not blocks:
            fragment=text.split('<'+tag+'>',1)[1].strip()
            try:
                value,end=json.JSONDecoder().raw_decode(fragment)
            except json.JSONDecodeError:
                continue
            trailing=fragment[end:].strip()
            if not trailing or (tag=='plan' and trailing.startswith('<answer>')):
                blocks.append(json.dumps(value))
    if text.count('<answer>')>1 or text.count('<plan>')>1:
        raise ValueError('Duplicate answer or plan blocks')
    if len(answers)>1 or len(plans)>1:
        raise ValueError('Duplicate answer or plan blocks')
    if '<answer>' in text and not answers:
        raise ValueError('Unclosed answer block')
    if '<plan>' in text and not plans:
        raise ValueError('Unclosed plan block')
    if plans and not answers:
        text = re.sub(r'<plan>\s*.*?\s*</plan>', '', text, count=1, flags=re.S).strip()
    return json.loads(answers[0] if answers else text), json.loads(plans[0]) if plans else None

def resolve_direction(result, agent):
    validate_result(result, agent)
    return {'heading_deg':result['direction'], 'source':'model' if result['direction'] is not None else 'unresolved',
            'resolved':result['direction'] is not None}

def exploration_seed(result, agent, diagnostics=None):
    if result is not None:
        resolved = resolve_direction(result, agent)
        if resolved['resolved']:
            return dict(resolved,role='goal_prior')
    stage_heading = (diagnostics or {}).get('first_stage_heading_deg')
    heading = stage_heading if stage_heading is not None else agent['initial_pose']['heading_deg']
    return {'heading_deg':heading, 'source':'first_route_stage' if stage_heading is not None else 'initial_heading_metadata',
            'role':'exploration_only', 'resolved':heading is not None}

def grounding_query(result):
    # The complete locating description is already one string.
    return result['final_target']

LEGACY_PLAN_SCHEMA = obj({
    'stages': {'type':'array','maxItems':12,'items':obj({
        'heading_deg':{'type':['number','null'],'minimum':0,'exclusiveMaximum':360},
        'weight':{'type':'number','exclusiveMinimum':0},
        'target':{'type':'string'}
    })},
    'assumptions':{'type':'array','items':{'type':'string'}}
})

PLAN_SCHEMA = obj({
    'stages': {'type':'array','maxItems':12,'items':obj({
        'move_dir':{'type':'string'},
        'weight':{'type':'number','minimum':0},
        'target':{'type':'string'}
    })},
    'assumptions':{'type':'array','items':{'type':'string'}}
})


def stage_heading(move_dir, previous):
    """Match the original parser: clock is relative; compass degrees are absolute."""
    value = str(move_dir).strip()
    compass={'N':0,'NORTH':0,'NE':45,'NORTHEAST':45,'E':90,'EAST':90,
             'SE':135,'SOUTHEAST':135,'S':180,'SOUTH':180,'SW':225,'SOUTHWEST':225,
             'W':270,'WEST':270,'NW':315,'NORTHWEST':315}
    normalized=re.sub(r'[\s_-]','',value.upper())
    if normalized in compass:return float(compass[normalized])
    if value.lower() == 'land':
        return None
    absolute = re.fullmatch(r'(\d+(?:\.\d+)?)\s*(?:deg|°)',value,re.I)
    if absolute:
        angle=float(absolute.group(1))
        if not 0<=angle<360: raise ValueError('Absolute direction outside [0,360)')
        return angle
    clock = re.fullmatch(r'(\d{1,2}):(\d{2})',value)
    if clock:
        hour,minute=map(int,clock.groups())
        if not 1<=hour<=12 or not 0<=minute<60:
            raise ValueError('Invalid relative clock direction')
        return (previous+(hour%12)*30+minute*0.5)%360 if previous is not None else None
    raise ValueError('move_dir must be a clock, absolute deg, or Land')


def compose_stages(plan, initial_heading=None):
    from jsonschema import Draft202012Validator
    legacy = bool(plan.get('stages')) and 'heading_deg' in plan['stages'][0]
    Draft202012Validator(LEGACY_PLAN_SCHEMA if legacy else PLAN_SCHEMA).validate(plan)
    headings, weights = [], []
    previous = initial_heading
    for stage in plan['stages']:
        h = stage['heading_deg'] if legacy else stage_heading(stage['move_dir'],previous)
        weight = stage['weight']
        if not math.isfinite(weight) or (h is not None and not math.isfinite(h)):
            raise ValueError('Stage values must be finite or null heading')
        headings.append(h)
        weights.append(weight)
        previous=h
    def combine(ws):
        if not headings or any(h is None and w>0 for h,w in zip(headings,ws)):
            return None
        total = sum(ws)
        if total<=0:return None
        # Normalize first to avoid scale-dependent cancellation tolerance.
        east = sum((w/total)*math.sin(math.radians(h)) for w,h in zip(ws,headings) if w>0)
        north = sum((w/total)*math.cos(math.radians(h)) for w,h in zip(ws,headings) if w>0)
        if math.hypot(east,north)<1e-6:
            return None
        heading = math.degrees(math.atan2(east,north)) % 360
        # Tiny negative east residuals can round modulo to exactly 360.0.
        return 0.0 if heading == 360.0 else heading
    return {'stage_headings_deg':headings, 'stage_weights':weights,
            'first_stage_heading_deg':next((h for h,w in zip(headings,weights) if w>0),None),
            'last_stage_heading_deg':headings[-1] if headings else None,
            'equal_weight_heading_deg':combine([int(w>0) for w in weights]),
            'weighted_heading_deg':combine(weights),
            'reference_assumption':'Legacy absolute headings or original-parser clock/compass conversion; later camera alignment is inferred, not observed'}

def parse_model_output(raw, agent, require_plan=False):
    result, plan = parse_blocks(raw)
    validate_result(result, agent)
    if require_plan and plan is None:
        raise ValueError('Staged mode requires a compact plan block')
    diagnostics = {'plan':plan, 'direction_source':'model_staged' if plan is not None else 'model_direct'}
    if plan is not None:
        diagnostics.update(compose_stages(plan,agent['initial_pose']['heading_deg']))
        if not plan['stages'] or 'move_dir' in plan['stages'][0]:
            diagnostics['raw_model_direction']=result['direction']
            heading=diagnostics['weighted_heading_deg']
            source='stage_vector'
            if heading is None:
                heading=result['direction']
                source='model_unresolved_plan'
            if heading is None:
                heading=diagnostics['first_stage_heading_deg']
                source='first_stage_prior'
            if heading is None:
                heading=agent['initial_pose']['heading_deg']
                source='initial_heading_prior'
            result=dict(result,direction=heading)
            diagnostics['direction_source']=source
    return result, diagnostics


def validate_agent_input(agent):
    allowed = {'dataset', 'setting', 'instruction_raw', 'turns', 'initial_pose',
               'coordinate_frame', 'named_landmarks', 'views'}
    if set(agent) != allowed:
        raise ValueError('Agent input contains unexpected or missing fields')
    if set(agent['initial_pose']) != {'xy_m', 'heading_deg'}:
        raise ValueError('Only initial xy and heading are agent-visible')
    if agent['setting'] == 'visual' and agent['named_landmarks']:
        raise ValueError('Visual-only input cannot contain geographic landmarks')
    for lm in agent['named_landmarks']:
        if set(lm) != {'id','name','type','xy_m','bbox_xy_m'}:
            raise ValueError('Landmarks must use public geometry/name whitelist')
    for turn in agent['turns']:
        if set(turn) != {'turn_id','role','text'}:
            raise ValueError('Turn metadata outside whitelist')


def public_episode(episode):
    if set(episode)!={'episode_id','agent_input','initialization','environment'}:
        raise ValueError('Unexpected episode fields: navigation accepts public input only')
    validate_agent_input(episode['agent_input'])
    validate_result(episode['initialization'],episode['agent_input'])
    spec=episode['environment']
    if set(spec)!={'image_path','image_size','world_to_raster','main_width_m','main_height_m'}:
        raise ValueError('Environment must contain only public raster calibration')
    return episode

def number(value):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
        raise ValueError('Coordinate or angle must be a finite number')
    return value

def validate_action(a, review=False, alternatives=False):
    if review and alternatives and 'alternative_candidates' in a:
        if 'alternatives' in a:
            raise ValueError('Use one alternative candidate field')
        a = dict(a)
        a['alternatives'] = a.pop('alternative_candidates')
    if review:
        a = fold_review_evidence(a)
    if not review and a.get('action') == 'explore' and a.get('mode') == 'offset' and 'view_id' in a:
        # Offset movement is defined by the current pose, turn and scale only.
        # Some models also label the displayed view without changing the action.
        if not isinstance(a['view_id'], str) or not a['view_id'].strip():
            raise ValueError('view_id must be a nonempty string')
        a = {key: value for key, value in a.items() if key != 'view_id'}
    if review and alternatives and 'alternatives' in a:
        proposals = a['alternatives']
        if not isinstance(proposals, list) or len(proposals) > 2:
            raise ValueError('alternatives must contain at most two visible candidates')
        for proposal in proposals:
            if not isinstance(proposal, dict) or set(proposal) != {'view_id', 'bbox', 'reason'}:
                raise ValueError('Each alternative requires view_id, bbox, reason')
            if not isinstance(proposal['reason'], str) or not proposal['reason'].strip():
                raise ValueError('Alternative requires a visible distinguishing reason')
            validate_action(dict(proposal, action='locate', target='final'))
        action = validate_action({k: v for k, v in a.items() if k != 'alternatives'}, review=True)
        return dict(action, alternatives=proposals)
    # Some providers annotate the already-required corner convention. It is
    # redundant metadata, not a coordinate conversion or a new action.
    if 'bbox_format' in a:
        if a['bbox_format']!='xyxy' or 'bbox' not in a:
            raise ValueError('bbox_format, if present, must be xyxy with a bbox; other conventions are not converted')
        a={k:v for k,v in a.items() if k!='bbox_format'}
    # An explicit tool name as action is an unambiguous spelling alias. Never
    # infer missing coordinates, accept conflicting tools, or relax other fields.
    if not review and a.get('action') in ('zoom','sam3','dino','locate_anything'):
        name=a['action']
        if a.get('tool',name)!=name:
            raise ValueError('Conflicting action/tool names')
        a=dict(a,action='tool',tool=name)
    if review and a.get('verdict') in ('reject','uncertain'):
        # A non-confirming verdict never executes its illustrative box. Retain it
        # in the raw journal, without using it as a fallback localization.
        a={k:v for k,v in a.items() if k not in ('view_id','bbox')}
    if review:
        if a.get('action')!='review' or a.get('verdict') not in ('confirm','reject','uncertain'):
            raise ValueError('Review requires action review, verdict confirm/reject/uncertain')
        keys={'action','verdict','reason'}
        if a['verdict']=='confirm':
            keys|={'view_id','bbox'}
    elif a.get('action')=='explore':
        mode=a.get('mode')
        fields={'point':{'view_id','point'},'offset':{'turn_deg','step_scale'},'landmark':{'landmark_id'}}
        if mode not in fields:
            raise ValueError('explore mode must be point, offset or landmark')
        keys={'action','mode','reason'}|fields[mode]
        if mode=='offset':
            number(a.get('turn_deg'));number(a.get('step_scale'))
            if a['step_scale']<=0:raise ValueError('step_scale must be positive')
    elif a.get('action')=='locate':
        keys={'action','target','view_id','bbox','reason'}
        if a.get('target') not in ('final','auxiliary'):raise ValueError('Unknown target role')
    elif a.get('action')=='tool':
        if a.get('tool') not in ('zoom','sam3','dino','locate_anything'):raise ValueError('Unknown tool')
        keys={'action','tool','view_id','reason'}|({'bbox'} if a['tool']=='zoom' else {'query'})
    elif a.get('action')=='give_up':
        keys={'action','reason'}
    else:
        raise ValueError('Unknown action')
    if set(a)!=keys:raise ValueError('Action fields must be exactly '+str(sorted(keys)))
    for k in ('point','bbox'):
        if k in a:
            if not isinstance(a[k],list) or len(a[k])!=(2 if k=='point' else 4):
                raise ValueError('Invalid '+k+' length')
            for v in a[k]:number(v)
    for k in ('view_id','landmark_id','query'):
        if k in a and (not isinstance(a[k],str) or not a[k].strip()):
            raise ValueError(k+' must be a nonempty string')
    return a
