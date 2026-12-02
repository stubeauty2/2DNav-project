"""AVDN online initialization and command-line interface."""
import json
import re
from functools import partial

from jsonschema import ValidationError
from PIL import Image

from AVDN import adapter
from AVDN.adapter import latlon_to_xy
from AVDN.contracts import parse_blocks, parse_model_output, validate_result
from navcore import initialization

prepare = partial(initialization.prepare, dataset="AVDN")
run = partial(initialization.run, dataset="AVDN")
evaluate = partial(initialization.evaluate, dataset="AVDN")


def model_messages(agent, direction_mode="staged"):
    return initialization.model_messages(agent, "AVDN", direction_mode)


def main():
    initialization.main("AVDN")


def recovered_stages(text, agent):
    note = None
    try:
        answer, plan = parse_blocks(text)
    except (json.JSONDecodeError, ValueError):
        blocks = re.findall(r'<answer>\s*(.*?)\s*</answer>', text, re.S)
        if len(blocks) != 1:
            raise
        raw = blocks[0]
        try:
            answer = json.loads(raw)
        except json.JSONDecodeError as exc:
            if exc.msg != "Expecting ',' delimiter" or raw[exc.pos:].strip() != '}':
                raise
            answer = json.loads(raw[:exc.pos] + ']' + raw[exc.pos:])
            if list(answer)[-1] != 'auxiliary' or not isinstance(answer['auxiliary'], list):
                raise
            note = 'restored missing closing bracket of the final auxiliary list'
        plan = None
        plans = re.findall(r'<plan>\s*(.*?)\s*</plan>', text, re.S)
        if len(plans) == 1:
            try:
                parsed = json.loads(plans[0])
                plan = parsed if isinstance(parsed, dict) else None
            except json.JSONDecodeError:
                pass
    validate_result(answer, agent)
    if plan is not None:
        for stage in plan.get('stages', []):
            value = str(stage.get('move_dir',''))
            if re.fullmatch(r'\d+(?:\.\d+)?', value) and 12 < float(value) < 360:
                stage['move_dir'] = value + 'deg'
        try:
            serialized = '<plan>' + json.dumps(plan) + '</plan><answer>' + json.dumps(answer) + '</answer>'
            result, diagnostics = parse_model_output(serialized, agent, require_plan=True)
            return result, dict(diagnostics, recovery=note or 'unambiguous absolute degree unit')
        except (ValidationError, ValueError, TypeError, KeyError):
            pass
    return answer, dict(recovery=note or 'validated public answer after invalid staged format')


def initialize_episode(ident, raw, calls, datasets, training=None):
    agent, context = raw["agent"], raw["context"]
    row, origin = context['row'], context['start']
    filename = str(row['map_name']) + '.tif'
    image = next((datasets/'AVDN'/part/filename for part in ('train_images','val_images')
                  if (datasets/'AVDN'/part/filename).is_file()))
    photo = adapter.render_initial(context, image.parent, calls.folder/'initialization/images'/(ident+'.png'))
    messages, _ = model_messages(dict(agent, views=[photo]))
    init, _ = calls.initialize('stages', messages,
                          lambda s: parse_model_output(s, agent, require_plan=True), False,
                          lambda s: recovered_stages(s, agent))
    with Image.open(image) as img:
        w, h = img.size
    low, high = row['gps_botm_left'], row['gps_top_right']
    west, north = latlon_to_xy([high[0], low[1]], origin)
    east, south = latlon_to_xy([low[0], high[1]], origin)
    sx, sy = w / (east-west), h / (south-north)
    env = dict(image_path=str(image.resolve()), image_size=[w,h], world_to_raster=[[sx,0,-west*sx],[0,sy,-north*sy],[0,0,1]],
               main_width_m=1120/abs(sx), main_height_m=1120/abs(sy))
    return dict(episode_id=ident, agent_input=agent, initialization=init, environment=env), {}


if __name__ == "__main__":
    main()
