"""CityNav public episode, initialization and action validation."""
import json
import math
import re

from CityNav.adapter import bearing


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

PLAN_SCHEMA = obj({'landmark_id':{'type':['string','null']}})

def parse_model_output(raw, agent, require_plan=False):
    from jsonschema import Draft202012Validator
    result, plan = parse_blocks(raw)
    validate_result(result, agent)
    plan = plan or {'landmark_id':None}
    Draft202012Validator(PLAN_SCHEMA).validate(plan)
    landmark_id = plan['landmark_id']
    diagnostics = {'plan':plan, 'raw_model_direction':result['direction'], 'direction_source':'model_visual'}
    if landmark_id is not None:
        allowed = {lm['id']:lm for lm in agent['named_landmarks']}
        if agent['setting'] != 'landmark_assisted' or landmark_id not in allowed:
            raise ValueError('Selected landmark is absent from allowed geographic input')
        result = dict(result, direction=bearing(agent['initial_pose']['xy_m'],allowed[landmark_id]['xy_m']))
        diagnostics['direction_source']='landmark_center'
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

def validate_action(a, review=False):
    if not review and a.get('action')=='review':
        raise ValueError('This is the DECISION stage. Submit locate with target final or auxiliary, view_id, bbox and reason to propose an object. Only the separate reviewer may return review/verdict.')
    if not review and a.get('action') in ('tool','zoom','sam3','dino','locate_anything') and 'view_id' not in a:
        raise ValueError('Missing view_id: every tool request must include the source image view_id from the displayed views, together with action, tool, query or bbox, and reason.')
    if (not review and a.get('action')=='explore' and a.get('mode')=='offset'
            and a.get('point') is None):
        # Offset movement uses current pose; these optional empty/source labels
        # cannot change the numeric turn or distance already supplied.
        a={k:v for k,v in a.items() if k!='point' and not (k=='view_id' and isinstance(v,str))}
    # An explicit tool name as action is an unambiguous spelling alias. Never
    # infer missing coordinates, accept conflicting tools, or relax other fields.
    if not review and a.get('action') in ('zoom','sam3','dino','locate_anything'):
        name=a['action']
        if a.get('tool',name)!=name:
            raise ValueError('Conflicting action/tool names')
        a=dict(a,action='tool',tool=name)
    # Landmark coordinates are independent of any image. A redundant source-view
    # label is harmless metadata; keep the raw reply in the request journal, but
    # do not let it block an otherwise valid global landmark waypoint.
    if (not review and a.get('action')=='explore' and a.get('mode')=='landmark'
            and isinstance(a.get('view_id'),str)):
        a={k:v for k,v in a.items() if k!='view_id'}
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
