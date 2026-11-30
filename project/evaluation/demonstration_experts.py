"""Generate candidate demonstrations in the staged environments themselves."""
import numpy as np

from evaluation.shelf_preflight import Reference
from evaluation.unified_preflight import PhysicalProbe, UnverifiedCase
from simulation.layout_sampling import HOME


def shelf_actions(env, seed, case):
    reference = Reference(env, case, seed, reset=False)
    if env.stage != 2:
        reference.pickup()
    if env.stage == 1:
        reference.wait(-1., frames=100)
    elif not reference.finished:
        y, height, side, angle = case['controller']
        reference.place(transit_y=y, extra=height, side=side, transit_angle=angle)
    return reference.actions


def dual_actions(env):
    probe = PhysicalProbe(env)
    if env.stage <= 2:
        arm = env.initial_side
    else:
        bases = np.array([[-.68, 0.], [.68, 0.]])
        distances = np.maximum(np.linalg.norm(bases - env.start[:2], axis=1),
                               np.linalg.norm(bases - env.goal[:2], axis=1))
        arm = int(np.argmin(distances))

    if env.stage != 2:
        probe.move(1-arm, HOME[1-arm], steps=85)
        for height in (.105, .035, .002):
            if probe.done:
                break
            point = env.data.xpos[env.payload_id].copy()
            point[2] = env.start[2] + height
            probe.move(arm, point, grip=1., steps=75)
        probe.move(arm, grip=-1., steps=45)
        for height in (.045, .10, .19):
            if probe.done:
                break
            probe.move(arm, env.start + [0., 0., height], grip=-1., steps=45)
        if env.stage == 1:
            probe.move(arm, grip=-1., steps=100)
            return probe.actions
        if probe.done or not env.qualified:
            raise UnverifiedCase('the pickup did not qualify for transport')

    start = env.data.site_xpos[env.sites[arm]].copy()
    travel_height = max(start[2], .87, float(env.obstacle_position[2]) + .15
                        if np.linalg.norm(env.obstacle_position[:2]) < 1. else .87)
    for fraction in np.linspace(0., 1., 7):
        point = (1.-fraction)*start + fraction*env.goal
        point[2] = travel_height
        probe.move(arm, point, grip=-1., steps=48)
        if probe.done:
            return probe.actions
    for height in (.17, .12, .075, .04, .016, .006):
        point = env.data.site_xpos[env.sites[arm]].copy()
        info = probe.info
        point[:2] += np.clip(env.goal[:2] - info['payload_position'][:2], -.023, .023)
        point[2] = env.goal[2] + height
        probe.move(arm, point, grip=-1., steps=42)
        if probe.done:
            return probe.actions
        if probe.info['table_support'] and probe.info['inside_goal'] and probe.info['goal_distance'] < .028:
            break
    probe.move(arm, grip=1., steps=35)
    retreat = env.data.site_xpos[env.sites[arm]].copy() + [0., 0., .10]
    probe.move(arm, retreat, grip=1., steps=105)
    return probe.actions


def replay(env, seed, actions, *, stopping=lambda: False):
    """Collect the observations preceding each real applied action."""
    observation, _ = env.reset(seed=seed)
    observations, applied = [], []
    for action in actions:
        if stopping():
            return None
        action = np.asarray(np.clip(action, -1., 1.), dtype=np.float32)
        observations.append(observation.copy())
        applied.append(action)
        observation, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            if info.get('is_success', False):
                return np.asarray(observations, dtype=np.float32), np.asarray(applied)
            return None
    return None
