"""Find physically complete shelf layouts using seven incremental joint actions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
from pathlib import Path

import mujoco
import numpy as np

from evaluation.unified_preflight import _rotation, _rotvec
from simulation.dual_reacher import MAX_ROT, rotvec_quat
from simulation.shelf_sorting import (
    COLOR_NAMES, COLUMNS, DEFAULT_CATALOG, FRONT, HELD_DISTANCES, MODEL_PATH, MOTION,
    PHYSICS_STATE, SHELF_VERSION, START_DISTANCES, ShelfSortingEnv, cell_center,
)
from training.history import atomic_json


class UnverifiedLayout(ValueError):
    pass


TWISTS = [_rotation([angle, 0., 0.]) for angle in np.linspace(-np.pi, np.pi, 25)]
BASE_ROTATION = _rotation([0., 0., np.pi/2])
SHOULDER = np.array([0., -.35, 1.10])
LINK_LENGTH = np.hypot(.36, .085)
YAW_OFFSETS = np.deg2rad((0, -10, 10, -20, 20, -30, 30, -5, 5, -15, 15, -40, 40))


class Reference:
    """An offline controller for reachability and reward verification."""

    def __init__(self, env, case, seed, *, target_color=None, reset=True):
        self.env = env
        self.case = case
        self.seed = seed
        self.scratch = mujoco.MjData(env.model)
        self.scratch.qpos[env.payload_qpos:env.payload_qpos + 3] = [1.25, 0, .625]
        if env.has_obstacle:
            self.scratch.mocap_pos[env.obstacle_mocap] = case['obstacle']
        if reset:
            self.env.reset(seed=seed, options={'layout': case})
        self.target = env.goal.copy() if target_color is None else cell_center(target_color, env.floors)
        self.floor = self.target[2] - .025
        self.info = env.info()
        self.held = [None] * len(HELD_DISTANCES)
        self.held_errors = np.full(len(HELD_DISTANCES), np.inf)
        self.actions = []
        self.discounted = 0.
        self.finished = False
        self.yaw = 0.
        self.shelf_penetration = 0.

    def _clear(self, action, opening):
        env, data = self.env, self.scratch
        for index, (qpos, _) in enumerate(env.joints):
            data.qpos[qpos:qpos + 4] = rotvec_quat(action[index*3:index*3 + 3]*MAX_ROT)
        for qpos, _ in env.fingers:
            data.qpos[qpos] = opening
        mujoco.mj_forward(env.model, data)
        return not any(contact.dist < -.0001 and (
            int(contact.geom1) in env.arm_geoms or int(contact.geom2) in env.arm_geoms
        ) for contact in data.contact[:data.ncon])

    def pose(self, point, opening, *, fixed_yaw=False):
        previous = self.env.target_action[:6]
        best_score, best = np.inf, None
        offset = np.asarray(point) - SHOULDER
        for yaw in (0.,) if fixed_yaw else YAW_OFFSETS:
            axis = np.array([-np.cos(yaw), -np.sin(yaw), 0.])
            axial = offset @ axis
            plane = offset - axial * axis
            distance = np.linalg.norm(plane)
            if distance <= .001:
                continue
            radial_squared = .43**2 - axial**2
            along = (distance**2 + radial_squared - LINK_LENGTH**2)/(2*distance)
            height_squared = radial_squared - along**2
            if height_squared <= 0.:
                continue
            tangent = plane/distance
            normal = np.cross(axis, tangent)
            for sign in (-1, 1):
                elbow = axial*axis + along*tangent + sign*np.sqrt(height_squared)*normal
                lower = (offset - elbow)/LINK_LENGTH
                across = np.cross(lower, axis)
                palm = np.column_stack(((.36*lower+.085*across)/LINK_LENGTH, axis,
                                        (-.085*lower+.36*across)/LINK_LENGTH))
                if palm[2,2] < .28:
                    continue
                direction = BASE_ROTATION.T @ elbow/.43
                swing_axis = np.cross([1., 0., 0.], direction)
                length = np.linalg.norm(swing_axis)
                swing = _rotation(swing_axis*(np.arctan2(length,direction[0])/length)) if length else np.eye(3)
                for twist in TWISTS:
                    shoulder = swing @ twist
                    elbow_joint = shoulder.T @ BASE_ROTATION.T @ palm
                    action = np.r_[_rotvec(shoulder), _rotvec(elbow_joint)]/MAX_ROT
                    if np.linalg.norm(action.reshape(2, 3), axis=1).max() > .971:
                        continue
                    score = np.linalg.norm(action - previous) + .72*abs(yaw - self.yaw) + .02*(1.-palm[2,2])
                    if score < best_score and self._clear(action, opening):
                        best_score, best = score, (action, yaw)
        if best is None:
            raise UnverifiedLayout(f'No clear gripper pose near {np.round(point, 3)}')
        return best

    def step(self, target, remember=True):
        if self.finished:
            return
        env = self.env
        action = np.clip((target - env.target_action) / MOTION, -1., 1.)
        _, reward, terminated, truncated, self.info = env.step(action)
        self.discounted += env.reward_gamma**len(self.actions) * reward
        self.actions.append(action)
        self.finished = terminated or truncated
        if self.info['shelf_contacts']:
            for contact in env.data.contact[:env.data.ncon]:
                pair = {int(contact.geom1), int(contact.geom2)}
                if pair & env.shelf_geoms and pair & (env.arm_geoms | {env.payload_geom}):
                    self.shelf_penetration = max(self.shelf_penetration, -float(contact.dist))
        if remember and env.carried and self.info['grasped'][0]:
            distance = FRONT - env.data.site_xpos[env.sites[0], 1]
            errors = np.abs(np.asarray(HELD_DISTANCES) - distance)
            if errors.min() < .04 and np.any(errors < self.held_errors):
                raw = np.empty(mujoco.mj_stateSize(env.model, PHYSICS_STATE))
                mujoco.mj_getState(env.model, env.data, raw, PHYSICS_STATE)
                self.held_errors = np.minimum(self.held_errors, errors)
                for i, error in enumerate(errors):
                    if error <= self.held_errors[i]:
                        self.held[i] = dict(physics=raw.tolist(), target_action=env.target_action.tolist())

    def wait(self, grip=None, frames=30):
        target = self.env.target_action.copy()
        if grip is not None:
            target[6] = grip
        for _ in range(frames):
            self.step(target)

    def move(self, point, grip, *, frames=24, fixed_yaw=False, adjust=False):
        env = self.env
        holding = grip < 0.
        opening = .027 if holding else .045
        tolerances = ((0., 0., 0.), (0., 0., -.012), (0., 0., .016),
                      (0., -.010, .028), (.015, 0., .009), (-.015, 0., .009))
        for offset in tolerances if adjust else tolerances[:1]:
            try:
                angles, yaw = self.pose(np.asarray(point) + offset, opening, fixed_yaw=fixed_yaw)
                break
            except UnverifiedLayout:
                continue
        else:
            raise UnverifiedLayout(f'No clear gripper pose near {np.round(point, 3)}')
        previous = env.target_action.copy()
        target = np.r_[angles, grip]
        count = max(frames, math.ceil(np.linalg.norm(angles-previous[:6])*MAX_ROT/.025))
        for frac in np.linspace(0., 1., count + 1)[1:]:
            self.step(previous + frac*(target-previous))
        self.wait(grip, 10)
        self.yaw = yaw

    def grip_starts(self):
        poses = []
        for distance in START_DISTANCES:
            point = self.env.start + [0., 0., distance]
            angles, _ = self.pose(point, .045, fixed_yaw=True)
            poses.append(angles.tolist())
        return poses

    def run(self, *, transit_y=.025, extra=.095, side=1, transit_angle=False):
        env = self.env
        a = env.start.copy()
        home, _ = self.pose(a + [0, 0, .105], .045, fixed_yaw=True)
        starts = self.grip_starts()
        env.reset(seed=self.seed, options={'layout': dict(self.case, home=home.tolist(), grip_starts=starts)})
        self.pickup()
        if not self.finished:
            self.place(transit_y=transit_y, extra=extra, side=side, transit_angle=transit_angle)
        return dict(home=home.tolist(), grip_starts=starts, held=self.held)

    def pickup(self):
        env = self.env
        a = env.start.copy()
        for distance in (.055, .025, .006):
            self.move(a + [0, 0, distance], 1., fixed_yaw=True, frames=32)
        self.wait(-1., 42)
        if self.finished:
            return
        if not self.info['grasped'][0]:
            raise UnverifiedLayout('Gripper missed a pad')
        for distance in (.050, .105, .160):
            self.move(a + [0, 0, distance], -1., fixed_yaw=True, frames=30)
            if self.finished:
                return
        if not env.carried:
            raise UnverifiedLayout('Grip broke before lifting')

    def place(self, *, transit_y=.025, extra=.095, side=1, transit_angle=False):
        env = self.env
        goal_x = self.target[0]
        top_center = abs(goal_x) < .01 and self.floor > 1.
        rise_x = side*.22 if top_center else goal_x
        travel = np.array([rise_x, transit_y, .793])
        start = env.data.site_xpos[env.sites[0]].copy()
        for fraction in (1/3, 2/3, 1.):
            self.move((1-fraction)*start+fraction*travel, -1., adjust=True)
        if self.floor > .7:
            for z in np.linspace(.793, self.floor + extra, 9)[1:]:
                self.move([rise_x, transit_y, z], -1., adjust=True, frames=20)
        if top_center:
            for fraction in np.linspace(0., 1., 9)[1:]:
                y = transit_y + fraction*.03 if transit_angle else transit_y
                self.move([(1.-fraction)*rise_x, y, self.floor + extra], -1., adjust=True, frames=22)
        self.place_from_entrance()

    def place_from_entrance(self):
        env = self.env
        goal_x = self.target[0]
        start = env.data.site_xpos[env.sites[0]].copy()
        entrance = np.array([goal_x, .035, self.floor + (.115 if self.floor > .7 else .130)])
        for fraction in (.35, .70, 1.):
            self.move((1-fraction)*start+fraction*entrance, -1., adjust=True)
        for y, z in ((.075,.105), (.12,.090), (.16,.075), (.20,.067), (.215,.057)):
            self.move([goal_x, y, self.floor + z], -1., adjust=True)
        for height in (.057, .049, .039, .032, .025):
            position = self.info['payload_position']
            hand = env.data.site_xpos[env.sites[0]].copy()
            hand[:2] += np.clip(np.array([goal_x, .225])-position[:2], -.011, .020)
            hand[2] = max(self.floor+.028, self.floor+height+(hand[2]-position[2]))
            try:
                self.move(hand, -1., frames=30)
            except UnverifiedLayout:
                continue
            if (position[1] > .181 and
                    self.info['payload_position'][2] - self.info['vertical_half_extent'] < self.floor+.004):
                break
        self.wait(1., 45)
        for y, z in ((.17,.065), (.13,.071), (.09,.085), (.05,.105)):
            if not self.finished:
                self.move([goal_x, y, self.floor + z], 1., adjust=True, frames=33)
        self.wait(frames=55)


def candidate(color, seed, farther, nominal=False, *, attempt=0):
    rng = np.random.default_rng(seed)
    column = COLUMNS[color % 3]
    side = -1 if column < 0. else 1
    start_x = column/.22*.17 + .035 if column else .18
    if farther and attempt < 8:
        start_x = -.165 * side
    elif farther and attempt < 16:
        start_x = .075 * side if column else -.09
    if not nominal:
        start_x += rng.uniform(-.022,.022)
    start_y = -.195 if nominal else rng.uniform(-.206,-.184)
    return dict(id=f'{color}-{seed}', color=color, start=[float(start_x),float(start_y),.627])


def verify_case(env, case, seed, *, thorough=False):
    top_center = case['color'] == 1
    profiles = [(.025, .095, 1, False)]
    if top_center:
        profiles = [(y,z,side,angle) for y,z,side,angle in (
            (.008,.13,1,False), (-.015,.13,1,False), (.008,.16,1,False),
            (-.015,.13,-1,False), (.008,.15,1,True), (-.02,.15,-1,True),
            (.025,.095,1,False), (.025,.12,-1,True), (.035,.12,1,True))]
    elif thorough:
        profiles += [(.016,.115,1,False), (.035,.10,1,False)]
    reasons = []
    for y,height,side,angle in profiles:
        reference = Reference(env, case, seed)
        try:
            initial = reference.run(transit_y=y, extra=height, side=side, transit_angle=angle)
            info = reference.info
            if not info.get('is_success'):
                raise UnverifiedLayout(f'Placement not settled at {np.round(info["payload_position"], 3)}')
            if reference.shelf_penetration > .004:
                raise UnverifiedLayout(f'{reference.shelf_penetration:.4f}m shelf overlap')
            if env.has_obstacle and env.obstacle_total:
                raise UnverifiedLayout(f'{env.obstacle_total} obstacle contacts')
            if not all(initial['held']) or np.max(reference.held_errors) > .065:
                raise UnverifiedLayout('Missing physically held entry states')
        except UnverifiedLayout as error:
            reasons.append(str(error))
            continue
        result = dict(steps=env.steps, return_=env.episode_return, discounted_return=reference.discounted,
                      torque=env.episode_torque, final=info['payload_position'].tolist(),
                      shelf_contacts=env.collision_total, max_shelf_penetration=reference.shelf_penetration)
        return dict(case, **initial, controller=[y,height,side,angle], proof=result)
    raise UnverifiedLayout(' / '.join(dict.fromkeys(reasons)))


def _compile_color(job):
    color, backend, per_group = job
    env = ShelfSortingEnv(physics_backend=backend)
    accepted = []
    try:
        for farther in (False, True):
            batch, reasons = [], []
            for attempt in range(40):
                seed = 40_000 + 1_000*color + 500*int(farther) + attempt
                case = candidate(color, seed, farther, nominal=attempt == 0, attempt=attempt)
                try:
                    batch.append(verify_case(env, case, seed, thorough=attempt < 3))
                except UnverifiedLayout as error:
                    reasons.append(str(error))
                if len(batch) == per_group:
                    break
            if len(batch) < per_group:
                raise UnverifiedLayout(f'{COLOR_NAMES[color]} · {farther=} · {len(batch)}/{per_group} · '+
                                       ' | '.join(list(dict.fromkeys(reasons))[:5]))
            accepted.append(batch)
        print(f'{COLOR_NAMES[color]} · {2*per_group} physical layouts validated', flush=True)
        return accepted
    finally:
        env.close()


def catalog_fingerprint():
    digest = hashlib.sha256(MODEL_PATH.read_bytes())
    for path in (Path(__file__), Path(__file__).resolve().parents[1]/'simulation/shelf_sorting.py'):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def compile_catalog(path, backend='cpu', workers=2):
    args = [(color, backend, 4) for color in range(9)]
    if backend == 'warp' or workers == 1:
        batches = list(map(_compile_color, args))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            batches = list(executor.map(_compile_color,args))
    splits = {key:[] for key in ('train','validation','test')}
    for batch in batches:
        for group in batch:
            splits['train'].extend(group[:-2])
            splits['validation'].append(group[-2])
            splits['test'].append(group[-1])
    probe_reward_order(splits['validation'])
    catalog = dict(version=SHELF_VERSION, model_fingerprint=catalog_fingerprint(),
                   proof_backend=backend, success_bonus=120., splits=splits)
    atomic_json(path, catalog)
    return catalog


def probe_reward_order(cases):
    # The layout proofs are physical, including the episode's time and effort costs.
    # A bounded shaping vector also bounds all raw returns without a success bonus.
    weakest = min(case['proof']['return_'] for case in cases)
    if weakest <= 60.:
        raise UnverifiedLayout(f'Success failed to outrank maximum unfinished reward: {weakest:.3f}')
    env = ShelfSortingEnv()
    try:
        env.reset(seed=45, options={'layout': cases[0]})
        total, discounted = 0., 0.
        for step in range(env.max_steps):
            _, reward, done, truncated, _ = env.step(np.zeros(7))
            total += reward
            discounted += env.reward_gamma**step * reward
            if done or truncated:
                break
        if total >= weakest or discounted >= min(case['proof']['discounted_return'] for case in cases):
            raise UnverifiedLayout('Stationary policy outranked safe shelf completion')
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_CATALOG)
    parser.add_argument('--physics-backend',choices=('cpu','warp'),default='cpu')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--color',type=int,choices=range(9))
    args = parser.parse_args()
    if args.color is not None:
        env = ShelfSortingEnv(physics_backend=args.physics_backend)
        try:
            case = candidate(args.color, 41, False, nominal=True)
            print(verify_case(env, case, 41, thorough=True)['proof'])
        finally:
            env.close()
        return
    catalog = compile_catalog(args.output, args.physics_backend, args.workers)
    print('Shelf approach, grip and placement physically verified',
          {split:len(cases) for split,cases in catalog['splits'].items()}, flush=True)


if __name__ == '__main__':
    main()
