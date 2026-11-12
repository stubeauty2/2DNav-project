import math
from ..initialization.contracts import validate_agent_input, validate_result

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
    if review and isinstance(a.get('reason'), str):
        evidence_fields = [key for key in ('support', 'contradiction', 'unobservable', 'unresolved_alternatives')
                           if key in a]
        if evidence_fields:
            if any(a[key] not in (None, []) and not isinstance(a[key], str) for key in evidence_fields):
                raise ValueError('Review evidence fields must be text')
            reason = '\n'.join([a['reason']] + [key + ': ' + a[key] for key in evidence_fields
                                               if a[key] not in (None, [])])
            a = dict({key: value for key, value in a.items() if key not in evidence_fields}, reason=reason)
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

