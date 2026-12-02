"""AVDN navigation actions, model prompts and observation conventions."""
import json
import math

from AVDN.adapter import ENABLE_THINKING, MAX_REQUESTS
from AVDN.contracts import public_episode, validate_action
from AVDN.prompts import REVIEW_SYSTEM, SYSTEM
from navcore.geometry import bearing
from navcore.model import NavigationModel
from navcore.navigation import NavigationAgent
from navcore.runtime import Halt, model_context
from navcore.transport import DEFAULT_URL, call_model


def candidate_context(center, episode, position, heading):
    start = episode['agent_input']['initial_pose']['xy_m']
    prior = episode['initialization']['direction']
    original_heading = episode['agent_input']['initial_pose']['heading_deg']
    forward = right = None
    if original_heading is not None:
        angle = math.radians(original_heading)
        east, north = center[0]-start[0], center[1]-start[1]
        forward = round(east*math.sin(angle)+north*math.cos(angle), 2)
        right = round(east*math.cos(angle)-north*math.sin(angle), 2)
    initial_distance = math.dist(start, center)
    current_distance = math.dist(position, center)
    initial_bearing = bearing(start, center) if initial_distance > 1e-8 else None
    current_bearing = bearing(position, center) if current_distance > 1e-8 else None
    return dict(
        source='Candidate projection, public initial pose and executed pose only',
        distance_from_initial_m=round(initial_distance, 2),
        initial_forward_m=forward, initial_right_m=right,
        bearing_from_initial_deg=round(initial_bearing, 2) if initial_bearing is not None else None,
        turn_from_initial_prior_deg=round((initial_bearing-prior+180)%360-180, 2)
            if initial_bearing is not None and prior is not None else None,
        distance_from_current_m=round(current_distance, 2),
        turn_from_current_heading_deg=round((current_bearing-heading+180)%360-180, 2)
            if current_bearing is not None else None,
        note='initial_forward/right use the original pose heading, not the exploration prior. Signed geometry does not identify a road or target.')


def safe_view(view):
    return model_context({k:v for k,v in view.items() if k not in ('image_path','valid_mask_path','unmarked_image_path')})

class Model(NavigationModel):
    safe_view = staticmethod(safe_view)

    @staticmethod
    def transport(*args, **kwargs):
        return call_model(*args, **kwargs)

    def __init__(self, directory, model, key, max_requests=MAX_REQUESTS, url=DEFAULT_URL,
                 enable_thinking=ENABLE_THINKING, thinking_budget=1024,
                 decision_prompt=None, review_prompt=None, request_timeout=90, connect_timeout=20,
                 prefix_directory=None, decision_model=None):
        super().__init__(directory, model, key, max_requests=max_requests, url=url,
                         enable_thinking=enable_thinking, thinking_budget=thinking_budget,
                         decision_model=decision_model, prefix_directory=prefix_directory,
                         decision_prompt=SYSTEM if decision_prompt is None else decision_prompt,
                         review_prompt=REVIEW_SYSTEM if review_prompt is None else review_prompt,
                         request_timeout=request_timeout, connect_timeout=connect_timeout)


def parse_action(text):
    text=text.strip()
    if text.startswith('```') and text.endswith('```'):
        text=text.split('\n',1)[1].rsplit('```',1)[0].strip()
    obj=json.loads(text)
    if not isinstance(obj,dict) or not isinstance(obj.get('reason'),str) or not obj['reason'].strip():
        raise ValueError('Return one JSON action with a nonempty reason')
    if len(obj['reason'])>2000:
        raise ValueError('Keep reason concise')
    return obj


class Agent(NavigationAgent):
    public_episode = staticmethod(public_episode)
    candidate_context = staticmethod(candidate_context)
    parse_action = staticmethod(parse_action)
    safe_view = staticmethod(safe_view)
    validate_action = staticmethod(validate_action)


if __name__ == "__main__":
    from navcore.runner import dataset_main

    dataset_main("AVDN")
