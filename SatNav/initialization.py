"""Initialize SatNav from its instruction and launch heading."""
import json
import math
import os
import re
from pathlib import Path

from jsonschema.exceptions import ValidationError

from AVDN.contracts import validate_result
from navcore.io import digest, load_json, read_jsonl, save_json, write_jsonl
from navcore.transport import DEFAULT_URL, call_model
from SatNav.prompts import STAGE_SYSTEM as SYSTEM


def correct_single_turn_sign(value, instruction):
    """Repair only an unambiguous single explicit turn with the same magnitude."""
    stages=value.get('stages',[])
    if not instruction or not isinstance(stages,list) or len(stages)!=2 or not all(isinstance(s,dict) for s in stages) or stages[0].get('turn_before_deg')!=0:
        return []
    predicted=stages[1].get('turn_before_deg')
    if isinstance(predicted,bool) or not isinstance(predicted,(int,float)) or not math.isfinite(predicted):
        return []
    number=r'(\d+(?:\.\d+)?)'
    unit=r'(?:degrees?|deg|°)'
    patterns=[(number+r'[\s-]*'+unit+r'[\s-]+(?:to\s+the\s+)?(left|right)\b',False),
              (r'\b(left|right)(?:\s+turn)?\s+(?:(?:by|of|through)\s+)?'+number+r'[\s-]*'+unit+r'(?=$|[\s,.;:-])',True)]
    turns=[]
    for pattern,reverse in patterns:
        for match in re.finditer(pattern,instruction,re.I):
            amount,side=(match.group(2),match.group(1)) if reverse else match.groups()
            turns.append(float(amount)*(1 if side.lower()=='right' else -1))
    if len(turns)!=1 or not math.isclose(abs(predicted),abs(turns[0])) or predicted==turns[0]:
        return []
    stages[1]['turn_before_deg']=turns[0]
    return [dict(field='stages[1].turn_before_deg',model_value=predicted,corrected_value=turns[0],
                 basis='Single explicit left/right turn in public instruction, matching magnitude')]


def parse(text, initial_heading=None, instruction=None):
    value = json.loads(text)
    corrections=correct_single_turn_sign(value,instruction)
    relative = value.get('stages', [])
    if relative and 'turn_before_deg' in relative[0]:
        heading = initial_heading
        absolute = []
        for stage in relative:
            if set(stage) != {'turn_before_deg', 'distance_m'}:
                raise ValueError('Invalid relative stage fields')
            turn = stage['turn_before_deg']
            if turn is not None and (isinstance(turn, bool) or not isinstance(turn, (int, float)) or not math.isfinite(turn) or abs(turn)>360):
                raise ValueError('Invalid relative turn')
            heading = (heading + turn) % 360 if heading is not None and turn is not None else None
            absolute.append(dict(heading_deg=heading, distance_m=stage['distance_m']))
        value['stages'] = absolute
    required = {'stages', 'estimated_direction', 'final_target', 'auxiliary', 'assumptions', 'stop_condition'}
    if set(value) != required:
        raise ValueError('Initialization fields differ from contract')
    if not isinstance(value['stages'], list) or len(value['stages']) > 20:
        raise ValueError('Invalid stages')
    def number(x, angle=False):
        if x is None:
            return
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError('Expected finite number or null')
        if x < 0 or (angle and x >= 360):
            raise ValueError('Number out of range')
    number(value['estimated_direction'], True)
    for stage in value['stages']:
        if set(stage) != {'heading_deg', 'distance_m'}:
            raise ValueError('Invalid stage fields')
        number(stage['heading_deg'], True)
        number(stage['distance_m'])
    if not isinstance(value['assumptions'], list) or not all(isinstance(x, str) for x in value['assumptions']):
        raise ValueError('Invalid assumptions')
    if not isinstance(value['stop_condition'], str) or not value['stop_condition'].strip():
        raise ValueError('Missing stopping condition')
    heading = value['estimated_direction']
    source = 'language_estimate' if heading is not None else 'unresolved'
    stages = value['stages']
    if stages and all(s['heading_deg'] is not None and s['distance_m'] is not None for s in stages):
        east = sum(s['distance_m'] * math.sin(math.radians(s['heading_deg'])) for s in stages)
        north = sum(s['distance_m'] * math.cos(math.radians(s['heading_deg'])) for s in stages)
        heading = math.degrees(math.atan2(east, north)) % 360 if math.hypot(east, north) > 1e-6 else None
        source = 'numeric_vector' if heading is not None else 'zero_displacement'
    elif stages and all(s['heading_deg'] is not None for s in stages):
        # Any positive combination lies in this cone when its width is <180deg.
        # No guessed distances and no GT are required to select its midpoint.
        angles = sorted(s['heading_deg'] for s in stages)
        gaps = [(angles[(i+1) % len(angles)]-a) % 360 for i,a in enumerate(angles)]
        if len(set(angles)) == 1:
            heading, source = angles[0], 'heading_cone'
        else:
            i = max(range(len(gaps)), key=gaps.__getitem__)
            width = 360-gaps[i]
            if width < 180:
                heading = (angles[(i+1) % len(angles)]+width/2) % 360
                source = 'heading_cone'
    result = dict(direction=heading, final_target=value['final_target'], auxiliary=value['auxiliary'])
    try:
        validate_result(result, {})
    except ValidationError as exc:
        raise ValueError('Invalid initialization labels: ' + exc.message) from exc
    diagnostics=dict(value, direction_source=source, extracted_stages=relative)
    if corrections:diagnostics['language_consistency_corrections']=corrections
    return result, diagnostics


def initialize(root, model='qwen3.7-flash', url=DEFAULT_URL):
    root = Path(root)
    key = os.environ.get('DASHSCOPE_API_KEY') or os.environ.get('API_KEY')
    if not key:
        raise ValueError('Configure DASHSCOPE_API_KEY or API_KEY in process environment')
    episodes, outcomes = [], []
    for entry in read_jsonl(root / 'inputs.jsonl'):
        agent = entry['agent_input']
        messages = [dict(role='system', content=SYSTEM),
                    dict(role='user', content=json.dumps(agent, ensure_ascii=False))]
        signature = digest(dict(messages=messages, model=model, url=url))
        path = root / 'initialization' / (entry['episode_id'] + '.json')
        if path.exists():
            record = load_json(path)
            if record['signature'] != signature:
                raise ValueError('Changed initialization input; use a new experiment')
            if record['status'] == 'pending':
                raise ValueError('Uncertain pending API request; do not automatically reissue')
        else:
            record = dict(signature=signature, status='pending', messages=messages, model=model)
            save_json(path, record)
            try:
                response = call_model(url, model, key, messages, timeout=90,
                                      enable_thinking=False, max_tokens=2048,
                                      response_format={'type': 'json_object'})
                record.update(status='ok' if response['status'] == 200 else 'api_error', response=response)
            except Exception as exc:
                record.update(status='api_error', error=type(exc).__name__)
            save_json(path, record)
        outcome = dict(episode_id=entry['episode_id'], status=record['status'])
        if record['status'] == 'ok':
            try:
                result, diagnostics = parse(record['response']['text'], agent['initial_pose']['heading_deg'],agent['instruction_raw'])
                episodes.append(dict(entry, initialization=result))
                outcome.update(initialization=result, diagnostics=diagnostics)
            except (ValueError, TypeError, KeyError) as exc:
                outcome.update(status='parse_error', error=str(exc))
        outcomes.append(outcome)
        write_jsonl(root / 'initialization_results.jsonl', outcomes)
        write_jsonl(root / 'episodes.jsonl', episodes)
        print(entry['episode_id'], outcome['status'], flush=True)
    return outcomes


from SatNav import adapter
from SatNav.navigation import stopping_side
from SatNav.prompts import STAGE_SYSTEM
from SatNav.route_geometry import final_ray, numeric_route, search_region
from SatNav.semantic_plan import SYSTEM as PLAN_PROMPT
from SatNav.semantic_plan import parse_plan


def recovered_sat_stages(text, heading, instruction):
    value = json.loads(text)
    fields = {'stages', 'estimated_direction', 'final_target', 'auxiliary', 'assumptions'}
    if not isinstance(value, dict) or set(value) != fields:
        raise ValueError('Only an omitted stop_condition can be recovered from the instruction')
    sentences = re.split(r'(?<=[.!?])\s+', instruction.strip())
    terminal = sentences[-1]
    stop = r'\b(?:stop(?:s|ping|ped)?|halt(?:s|ing|ed)?|hover(?:s|ing|ed)?|come(?:s)? to (?:a stop|rest))\b'
    if not re.search(stop, terminal, re.I):
        raise ValueError('No explicit stopping clause at the end of the public instruction')
    if len(sentences) > 1 and len(terminal.split()) <= 4:
        last_start = instruction.rindex(terminal)
        previous_start = instruction.rindex(sentences[-2], 0, last_start)
        terminal = instruction[previous_start:].strip()
    value['stop_condition'] = terminal
    result, diagnostics = parse(json.dumps(value), heading, instruction)
    diagnostics['recovery'] = 'restored omitted stop_condition verbatim from the public instruction'
    return result, diagnostics


def recovered_statistical_plan(text, instruction=''):
    """Normalize public region fields while preserving all distances and turns."""
    value = json.loads(text)
    legs = value if isinstance(value, list) else value['legs']
    cleared = []
    terminal_region = None
    last = legs[-1] if legs else {}
    if (last.get('align_region') and last.get('arrival_region') is None
            and last.get('turn_direction') is None and last.get('turn_deg') is None):
        sentence = re.split(r'(?<=[.!?])\s+', instruction.strip())[-1].lower()
        regions = re.findall(r'\b(upper|middle|lower|top|bottom)[ -]+(left|right|center|centre)\b',sentence)
        if (regions and re.search(r'\b(stop\w*|halt\w*|cease\w*|hover\w*)\b',sentence)
                and not re.search(r'\b(turn\w*|rotat\w*|pivot\w*|yaw\w*)\b',sentence)):
            row, col = regions[-1]
            named = {'top':'upper','bottom':'lower'}.get(row,row)+'_'+('center' if col=='centre' else col)
            if last['align_region']==named:
                terminal_region = named
                last.update(arrival_region=named,align_region=None)
    for i, leg in enumerate(legs):
        if leg['align_region'] in ('middle_center', 'middle_middle'):
            if i == len(legs)-1 or leg['turn_direction'] not in ('left', 'right'):
                raise ValueError('Center cannot supply a turn or a direction')
            leg['align_region'] = None
            cleared.append(i)
    if not cleared and not terminal_region:
        raise ValueError('No recoverable public region field')
    plan = parse_plan(json.dumps(value), allow_qualitative=True)
    if terminal_region:
        return plan, dict(recovery='Final non-turning region matched the public stopping clause',
                          terminal_region=terminal_region, legs=cleared)
    return plan, dict(recovery='retained public turn direction; center gives no alignment angle', legs=cleared)


def initialize_episode(ident, row, calls, datasets, training):
    agent = adapter.public_input(row)
    text, heading = agent['instruction_raw'], agent['initial_pose']['heading_deg']
    init, diag = calls.initialize('stages', [dict(role='system',content=STAGE_SYSTEM),
                             dict(role='user',content=json.dumps(agent, ensure_ascii=False))],
                             lambda s: parse(s, heading, text), True,
                             lambda s: recovered_sat_stages(s, heading, text))
    route, ray = numeric_route(diag), final_ray(diag)
    options = dict(prior=None)
    if route:
        options['route'] = route
    elif ray:
        options.update(ray=ray, side=stopping_side(diag.get('stop_condition','')))
    else:
        plan, _ = calls.initialize('plan', [dict(role='system',content=PLAN_PROMPT),
                                            dict(role='user',content=text)],
                             lambda s: (parse_plan(s, allow_qualitative=True), {}), True,
                             lambda s: recovered_statistical_plan(s, text))
        options['prior'] = search_region(heading, plan, training)
    env = adapter.raster_spec(datasets/'SatNav/scenes_release/scenes'/(row['scene_id']+'.tif'), row['start_position'])
    return dict(episode_id=ident, agent_input=agent, initialization=init, environment=env), options
