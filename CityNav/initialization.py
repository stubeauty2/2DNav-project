"""CityNav online initialization and command-line interface."""
from functools import partial

from navcore import initialization

prepare = partial(initialization.prepare, dataset="CityNav")
run = partial(initialization.run, dataset="CityNav")
evaluate = partial(initialization.evaluate, dataset="CityNav")


def model_messages(agent, direction_mode="staged"):
    return initialization.model_messages(agent, "CityNav", direction_mode)


def main():
    initialization.main("CityNav")


def initialize_episode(ident, raw, calls, datasets, training=None):
    from CityNav.contracts import parse_model_output
    from navcore.geometry import project
    from navcore.views import crop, heading_corners

    agent, env = raw['agent'], raw['environment']
    pose = agent['initial_pose']
    world = heading_corners(pose['xy_m'], pose['heading_deg'], 100)
    raster = project(env['world_to_raster'], world)
    photo = crop(env['image_path'], raster, world, calls.folder/'initialization/images'/(ident+'.png'))
    photo.update(fov_side_m=100, observation_policy='fixed 100m default square, heading-up; altitude/pitch ignored in this 2D initialization experiment')
    messages, _ = model_messages(dict(agent, views=[photo]))
    initialization, _ = calls.initialize('stages', messages, lambda text: parse_model_output(text, agent), False)
    return dict(episode_id=ident, agent_input=agent, initialization=initialization, environment=env), {}


if __name__ == "__main__":
    main()
