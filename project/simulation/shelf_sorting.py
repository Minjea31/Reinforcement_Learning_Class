"""Single-arm color sorting with physical support and release."""

from copy import deepcopy
import json
from pathlib import Path
from xml.etree import ElementTree

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from simulation.dual_reacher import MAX_ROT, rotvec_quat
from simulation.grasp_quality import CENTERED_GRIP_WEIGHT, grasp_quality

MODEL_PATH = Path(__file__).resolve().parents[1] / 'models/single_arm_shelf.xml'
DEFAULT_CATALOG = Path('runtime/shelf_sorting_no_obstacles/catalog.json')
SHELF_VERSION = 2
TASK = 'shelf_sorting'
MODES = ('shelf_curriculum', 'shelf_unified')
COLOR_NAMES = ('빨강', '주황', '노랑', '초록', '청록', '파랑', '보라', '분홍', '흰색')
FLOORS = np.array([1.092, .852, .612])
SLOT_HEIGHT = .228
COLUMNS = np.array([-.22, 0., .22])
FRONT, BACK = .10, .32
FULL_INSERTION_DEPTH = .11
PARTIAL_SUPPORT_MARGIN = .01
TABLE = .60
HALF_WIDTH = .104
MOTION = np.array([.012] * 6 + [.15])
START_DISTANCES = (.065, .095, .125, .155, .185)
HELD_DISTANCES = (.04, .08, .12, .18, .24)
BLOCKED_RATES = (0., .125, .25, .375, .5)
OBS_DIM = 64
LEGACY_OBS_DIM = 79
PHYSICS_STATE = mujoco.mjtState.mjSTATE_INTEGRATION
VALIDATION_SEED = 1_200_000_000
TEST_SEED = 1_300_000_000
MILESTONE_WEIGHTS = np.array([6., 8., 14., 16., 16.])
PICKUP_GOALS = ('grasp', 'lift_1cm', 'lift_3cm', 'hold_1s')


def shelf_camera(model, camera):
    """Aim from the open side so the viewer can see all nine cells."""
    added_height = model.geom('shelf_board_3').pos[2] - 1.326
    camera.lookat[:] = [0., -.04, .94 + added_height / 2.]
    camera.distance, camera.azimuth, camera.elevation = 1.92, 115, -22


def shelf_scene_options():
    options = mujoco.MjvOption()
    options.sitegroup[3] = 1
    return options


def cell_center(color, floors=FLOORS):
    row, col = divmod(color, 3)
    return np.array([COLUMNS[col], .21, floors[row] + .025])


def _load_model(has_obstacle, extra_height):
    if has_obstacle and not extra_height:
        return mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    # Keep the original XML readable by running learners and saved legacy policies.
    xml = ElementTree.parse(MODEL_PATH).getroot()
    world = xml.find('worldbody')
    if not has_obstacle:
        world.remove(world.find("body[@name='obstacle_body']"))
        contact = xml.find('contact')
        contact.remove(contact.find("exclude[@body1='obstacle_body']"))
    if extra_height:
        def add_z(element, attr, offset):
            x, y, z = element.attrib[attr].split()
            element.set(attr, f'{x} {y} {float(z) + offset:.9f}')

        for i in range(4):
            add_z(world.find(f"geom[@name='shelf_board_{i}']"), 'pos', i * extra_height)
        for name in ('shelf_back', *(f'shelf_wall_{i}' for i in range(4))):
            geom = world.find(f"geom[@name='{name}']")
            add_z(geom, 'pos', 1.5 * extra_height)
            add_z(geom, 'size', 1.5 * extra_height)
        for color in range(9):
            step = 2 - color // 3
            panel = world.find(f"site[@name='shelf_color_{color}']")
            add_z(panel, 'pos', (step + .5) * extra_height)
            add_z(panel, 'size', .5 * extra_height)
            add_z(world.find(f"site[@name='shelf_label_{color}']"), 'pos', step * extra_height)
    return mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding='unicode'))


class ShelfSortingEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 50}

    def __init__(self, *, mode='shelf_unified', stage=4, level=4, split='train',
                 shelf_catalog=None, max_steps=2000, render_mode=None,
                 reward_gamma=.999, physics_backend='cpu', shelf_version=None, pickup_goal=None,
                 centered_pickup=False, placement_hold_seconds=1., placement_allow_overhang=False,
                 shelf_extra_height=0.):
        super().__init__()
        if mode not in MODES or stage not in range(1, 5) or level not in range(5):
            raise ValueError('Invalid shelf mode, stage, or level')
        if split not in ('train', 'validation', 'test'):
            raise ValueError('Invalid shelf catalog split')
        if physics_backend not in ('cpu', 'warp'):
            raise ValueError('Invalid shelf physics backend')
        if not np.isfinite(placement_hold_seconds) or not 0. <= placement_hold_seconds <= 1.:
            raise ValueError('Shelf placement hold must be between 0 and 1 second')
        self.placement_hold_seconds = placement_hold_seconds
        self.placement_allow_overhang = placement_allow_overhang
        if not np.isfinite(shelf_extra_height) or shelf_extra_height < 0.:
            raise ValueError('Shelf slot height increase must be finite and nonnegative')
        self.floors = FLOORS + shelf_extra_height * np.array([2., 1., 0.])
        self.slot_height = SLOT_HEIGHT + shelf_extra_height
        self.mode, self.split = mode, split
        self.centered_pickup = centered_pickup
        self.configure(stage, level, pickup_goal)
        self.render_mode, self.max_steps, self.reward_gamma = render_mode, max_steps, reward_gamma
        self.catalog = json.loads(Path(shelf_catalog).read_text()) if shelf_catalog else None
        catalog_version = self.catalog['version'] if self.catalog is not None else None
        self.shelf_version = shelf_version if shelf_version is not None else catalog_version or SHELF_VERSION
        if self.shelf_version not in (1, SHELF_VERSION) or catalog_version not in (None, self.shelf_version):
            raise ValueError('Shelf environment and layout catalog versions must agree')
        if self.catalog and self.catalog.get('shelf_extra_height', 0.) != shelf_extra_height:
            raise ValueError('Shelf environment and layout catalog must use the same slot height')
        self.has_obstacle = self.shelf_version == 1
        self.model = _load_model(self.has_obstacle, shelf_extra_height)
        self.data = mujoco.MjData(self.model)
        self.renderer = None
        self.physics = None
        self.static_physics_model = True
        self.gravity_compensation = self.motor_enabled = True
        self.frame_skip = 10
        self.dt = self.frame_skip * self.model.opt.timestep
        self.action_space = spaces.Box(-1., 1., (7,), dtype=np.float32)
        obs_dim = LEGACY_OBS_DIM if self.has_obstacle else OBS_DIM
        self.observation_space = spaces.Box(-20., 20., (obs_dim,), dtype=np.float32)
        self.sites = [self._id('SITE', 'left_grasp')]
        self.joints = [self._joint(name) for name in ('left_shoulder', 'left_elbow')]
        self.fingers = [self._joint('left_finger_' + letter + '_joint') for letter in ('a', 'b')]
        self.ball_dofs = np.array([d + i for _, d in self.joints for i in range(3)])
        self.payload_qpos, self.payload_dof = self._joint('payload_free')
        self.payload_id = self._id('BODY', 'payload')
        self.payload_geom = self._id('GEOM', 'payload_geom')
        if self.has_obstacle:
            self.obstacle_geom = self._id('GEOM', 'obstacle')
            self.obstacle_mocap = int(self.model.body_mocapid[self._id('BODY', 'obstacle_body')])
        self.pads = [self._id('GEOM', 'left_pad_' + side) for side in ('a', 'b')]
        self.floor_geom = self._id('GEOM', 'floor')
        self.boards = [self._id('GEOM', 'shelf_board_' + str(row)) for row in (2, 1, 0)]
        geom_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g)
                      for g in range(self.model.ngeom)]
        self.arm_geoms = {i for i, name in enumerate(geom_names) if name.startswith('left_')}
        self.shelf_geoms = {i for i, name in enumerate(geom_names) if name.startswith('shelf_')}
        self.palette = self.model.site_rgba[[self._id('SITE', f'shelf_color_{i}') for i in range(9)]].copy()
        self.cases = None
        if self.catalog:
            self.cases = self.catalog['splits'][split]
            if {case['color'] for case in self.cases} != set(range(9)):
                raise ValueError('Shelf catalog needs all nine colors in each split')
        if physics_backend == 'warp':
            from simulation.warp_physics import WarpPhysics
            self.physics = WarpPhysics(self)

    def _id(self, kind, name):
        return mujoco.mj_name2id(self.model, getattr(mujoco.mjtObj, 'mjOBJ_' + kind), name)

    def _joint(self, name):
        index = self._id('JOINT', name)
        return int(self.model.jnt_qposadr[index]), int(self.model.jnt_dofadr[index])

    @property
    def mass(self):
        return float(self.model.body_mass[self.payload_id])

    @property
    def effort_scale(self):
        return (self.level + 1) / 5. if self.stage == 4 else .2

    def configure(self, stage, level, pickup_goal=None):
        if pickup_goal is not None and (self.mode != 'shelf_curriculum' or stage != 1
                                        or pickup_goal not in PICKUP_GOALS):
            raise ValueError('Pickup goals require stage 1 of the shelf curriculum')
        self.stage, self.level = stage, level
        self.pickup_goal = pickup_goal

    def _layout(self, seed):
        if self.cases is None:
            color = int(self.np_random.integers(9))
            start_x = self.np_random.choice([-1., 1.]) * self.np_random.uniform(.15, .21)
            case = dict(color=color, start=[float(start_x), -.195, .627])
            if self.has_obstacle:
                case['obstacle'] = [float(-start_x), -.04, .634]
            return case
        if self.split != 'train':
            offset = VALIDATION_SEED if self.split == 'validation' else TEST_SEED
            index = (int(seed) - offset) % len(self.cases) if seed is not None else int(self.np_random.integers(len(self.cases)))
            return self.cases[index]
        color = int(seed) % 9 if seed is not None else int(self.np_random.integers(9))
        matching = [case for case in self.cases if case['color'] == color]
        if self.has_obstacle:
            blocked_rate = 0. if self.stage < 3 else BLOCKED_RATES[self.level] if self.stage == 3 else .5
            blocked = bool(self.np_random.random() < blocked_rate)
            matching = [case for case in matching if case['blocked'] == blocked]
        elif self.stage == 3 and self.level < 4:
            goal_x = COLUMNS[color % 3]
            matching.sort(key=lambda case: abs(case['start'][0] - goal_x))
            weights = np.linspace(1., .35 + .65 * self.level/4., len(matching))
            index = self.np_random.choice(len(matching), p=weights/weights.sum())
            return matching[int(index)]
        return matching[int(self.np_random.integers(len(matching)))]

    def _paint(self):
        self.model.geom_rgba[self.payload_geom] = self.palette[self.color]
        if self.has_obstacle:
            self.model.geom_rgba[self.obstacle_geom] = self.palette[self.obstacle_color]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        case = options.get('layout') or self._layout(seed)
        self.color = int(case['color'])
        self.start = np.asarray(case['start'], dtype=float)
        self.goal = cell_center(self.color, self.floors)
        self.steps = self.collision_total = 0
        self.grasp_seconds = self.lift_hold = self.placement_hold = 0.
        self.placement_cell = -1
        self.pickup_observed = self.episode_lifted = self.carried = False
        self.used_arms = np.zeros(1, dtype=bool)
        self.episode_return = self.episode_torque = self.episode_gripper = 0.
        self.best_centered_grip = 0.
        self.last_terms = {}
        self.peaks = np.zeros(5)
        mujoco.mj_resetData(self.model, self.data)
        if self.has_obstacle:
            self.obstacle_color = int(case['obstacle_color']) if 'obstacle_color' in case and self.split != 'train' else int(self.np_random.integers(9))
            self.obstacle_position = np.asarray(case['obstacle'], dtype=float)
            self.obstacle_total = 0
            self.data.mocap_pos[self.obstacle_mocap] = self.obstacle_position
        self.data.qpos[self.payload_qpos:self.payload_qpos + 3] = self.start
        home = np.array([0., 0., 1.45, 0., -.6, .1]) / MAX_ROT
        if 'home' in case:
            home = np.asarray(case['home'])
            if self.stage == 1 or (not self.has_obstacle and self.stage == 3):
                home = np.asarray(case['grip_starts'][self.level])
            elif self.stage == 4 and not self.has_obstacle:
                home = np.asarray(case['grip_starts'][int(self.np_random.integers(2, 5))])
        self.target_action = np.r_[home, 1.]
        for index, (qpos, _) in enumerate(self.joints):
            self.data.qpos[qpos:qpos + 4] = rotvec_quat(home[index*3:index*3 + 3] * MAX_ROT)
        for qpos, _ in self.fingers:
            self.data.qpos[qpos] = .045
        if self.stage == 2 and 'held' in case:
            state = case['held'][self.level]
            mujoco.mj_setState(self.model, self.data, np.asarray(state['physics']), PHYSICS_STATE)
            self.data.time = 0.
            self.target_action = np.asarray(state['target_action'])
            self.grasp_seconds = .1
            self.used_arms[0] = self.pickup_observed = self.episode_lifted = self.carried = True
        self._paint()
        mujoco.mj_forward(self.model, self.data)
        if self.physics is not None:
            self.physics.invalidate()
        info = self.info()
        self.peaks = self._progress(info)
        return self._observation(), info

    def _control(self):
        for index, (qpos, dof) in enumerate(self.joints):
            axis = slice(3*index, 3*index + 3)
            error = np.zeros(3)
            mujoco.mju_subQuat(error, rotvec_quat(self.target_action[axis] * MAX_ROT),
                               self.data.qpos[qpos:qpos + 4])
            torque = 180. * error - 16. * self.data.qvel[dof:dof + 3]
            if self.gravity_compensation:
                torque += self.data.qfrc_bias[dof:dof + 3]
            self.data.ctrl[axis] = np.clip(torque, -65., 65.) if self.motor_enabled else 0.
        self.data.ctrl[6] = .0225 * (1. + self.target_action[6])

    def _advance(self):
        if self.physics is not None:
            return self.physics.advance(self.target_action)
        torque, grip = 0., 0.
        timestep = self.model.opt.timestep
        for _ in range(self.frame_skip):
            self._control()
            mujoco.mj_step(self.model, self.data)
            torque += np.abs(self.data.qfrc_actuator[self.ball_dofs]).mean() * timestep / 65.
            grip += abs(self.data.actuator_force[6]) * timestep / 200.
        mujoco.mj_forward(self.model, self.data)
        return float(torque), float(grip)

    def info(self):
        position = self.data.xpos[self.payload_id].copy()
        rotation = self.data.xmat[self.payload_id].reshape(3, 3)
        extent = np.abs(rotation) @ self.model.geom_size[self.payload_geom]
        robot_contact, obstacle_contacts, shelf_contacts = False, set(), set()
        pad_contacts, support = set(), set()
        supported_front, supported_back = set(), set()
        floor_contact = False
        for index, contact in enumerate(self.data.contact[:self.data.ncon]):
            left, right = int(contact.geom1), int(contact.geom2)
            arm = left in self.arm_geoms or right in self.arm_geoms
            payload = left == self.payload_geom or right == self.payload_geom
            shelf = left in self.shelf_geoms or right in self.shelf_geoms
            if self.has_obstacle and self.obstacle_geom in (left, right) and (arm or payload):
                obstacle_contacts.add((left, right))
            if shelf and arm:
                shelf_contacts.add((left, right))
            if not payload:
                continue
            other = right if left == self.payload_geom else left
            robot_contact |= other in self.arm_geoms
            floor_contact |= other == self.floor_geom
            supported = False
            if other in self.pads or other in self.boards:
                force = np.zeros(6)
                mujoco.mj_contactForce(self.model, self.data, index, force)
                if other in self.pads and force[0] > .5:
                    pad_contacts.add(other)
                if other in self.boards and force[0] > .1:
                    row = self.boards.index(other)
                    supported = position[2] - extent[2] >= self.floors[row] - .004
                    if supported:
                        support.add(row)
                        if self.placement_allow_overhang and abs(contact.frame[2]) >= .7:
                            if contact.pos[1] <= position[1]:
                                supported_front.add(row)
                            if contact.pos[1] >= position[1]:
                                supported_back.add(row)
            if shelf and not supported:
                shelf_contacts.add((left, right))
        grasped = len(pad_contacts) == 2
        d = self.payload_dof
        slow = np.linalg.norm(self.data.qvel[d:d + 3]) <= .05 and np.linalg.norm(self.data.qvel[d + 3:d + 6]) <= .25
        cell = -1
        if slow and not robot_contact and position[1] + extent[1] <= BACK + .002:
            fully_inserted = position[1] - extent[1] >= FRONT - .002
            for row in support:
                for col, center in enumerate(COLUMNS):
                    candidate = row*3 + col
                    # A released box can overhang the entrance if its center is inside
                    # and the target board supports it on both sides of that center.
                    stable_overhang = (self.placement_allow_overhang and candidate == self.color
                                       and position[1] >= FRONT + PARTIAL_SUPPORT_MARGIN
                                       and row in supported_front and row in supported_back)
                    if ((fully_inserted or stable_overhang)
                            and abs(position[0] - center) + extent[0] <= HALF_WIDTH + .002
                            and position[2] + extent[2] <= self.floors[row] + self.slot_height + .002):
                        cell = candidate
        info = dict(payload_position=position, goal_distance=float(np.linalg.norm(position - self.goal)),
                    grasped=(grasped,), payload_robot_contacts=int(robot_contact), used_arms=self.used_arms,
                    carried=self.carried, pickup_observed=self.pickup_observed, episode_lifted=self.episode_lifted,
                    vertical_half_extent=float(extent[2]), payload_extent=extent,
                    shelf_contacts=len(shelf_contacts), shelf_color=self.color, placed_color=cell,
                    placed=cell == self.color, fallen=bool(floor_contact or position[2] < .55),
                    collision_total=self.collision_total,
                    episode_step=self.steps, episode_return=self.episode_return,
                    episode_torque=self.episode_torque, episode_gripper=self.episode_gripper,
                    episode_effort=self.episode_torque + self.episode_gripper,
                    success_hold_seconds=self.lift_hold if self.stage == 1 else self.placement_hold,
                    motor_torque=self.data.qfrc_actuator[self.ball_dofs].copy(),
                    gripper_force=self.data.actuator_force[6:7].copy(), reward_terms=self.last_terms,
                    physics_backend='warp' if self.physics is not None else 'cpu')
        if self.has_obstacle:
            info.update(obstacle_contacts=len(obstacle_contacts), obstacle_color=self.obstacle_color,
                        obstacle_total=self.obstacle_total)
        return info

    def _insertion_depth(self, position, extent):
        return np.clip((position[1] - FRONT) / FULL_INSERTION_DEPTH, 0., 1.)

    def _carry_progress(self, position):
        entrance = np.array([self.goal[0], FRONT - .075, self.goal[2] + .065])
        return np.clip(1. - np.linalg.norm(position - entrance) / .50, 0., 1.)

    def _additional_failure(self, info):
        return False

    def _progress(self, info):
        pos, extent = info['payload_position'], info['payload_extent']
        arm = self.data.site_xpos[self.sites[0]]
        hand_axis = self.data.site_xmat[self.sites[0]].reshape(3, 3)[:, 1]
        item_axis = self.data.xmat[self.payload_id].reshape(3, 3)[:, 0]
        approach = np.clip(1. - np.linalg.norm(arm - pos) / .30, 0., 1.) * float(hand_axis @ item_axis)**2
        grasp = min(1., self.grasp_seconds / .1)
        lift = np.clip((pos[2] - extent[2] - TABLE) / .03, 0., 1.) if grasp >= 1. else 0.
        carry, insert = 0., 0.
        if self.stage > 1 and self.carried:
            carry = self._carry_progress(pos)
            row = self.color // 3
            fits = abs(pos[0] - self.goal[0]) + extent[0] <= HALF_WIDTH + .002
            fits &= (pos[2] - extent[2] >= self.floors[row] - .004
                     and pos[2] + extent[2] <= self.floors[row] + self.slot_height + .002)
            if fits:
                insert = self._insertion_depth(pos, extent)
        return np.array([approach, grasp, lift, carry, insert])

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            raise ValueError('Shelf actions contain seven finite increments')
        self.target_action = np.clip(self.target_action + np.clip(action, -1., 1.) * MOTION, -1., 1.)
        for axis in (slice(0, 3), slice(3, 6)):
            self.target_action[axis] /= max(1., np.linalg.norm(self.target_action[axis]))
        torque, grip = self._advance()
        self.steps += 1
        info = self.info()
        self.grasp_seconds = min(.1, self.grasp_seconds + self.dt) if info['grasped'][0] else 0.
        self.pickup_observed |= self.grasp_seconds >= .1 - 1.e-9
        self.used_arms[0] = self.pickup_observed
        stable_grip = self.grasp_seconds >= .1 - 1.e-9
        clearance = info['payload_position'][2] - info['vertical_half_extent'] - TABLE
        lifting = bool(stable_grip and clearance >= .03 - 1.e-8)
        self.episode_lifted |= lifting
        self.carried = self.episode_lifted and self.grasp_seconds >= .1 - 1.e-9
        self.lift_hold = min(1., self.lift_hold + self.dt) if lifting else 0.
        cell = info['placed_color']
        if self.episode_lifted and cell >= 0:
            self.placement_hold = min(1., self.placement_hold + self.dt) if cell == self.placement_cell else self.dt
        else:
            self.placement_hold = 0.
        self.placement_cell = cell
        if self.stage != 1:
            success = (self.episode_lifted and cell == self.color
                       and self.placement_hold >= self.placement_hold_seconds - 1.e-9)
        elif self.pickup_goal == 'grasp':
            success = stable_grip
        elif self.pickup_goal == 'lift_1cm':
            success = stable_grip and clearance >= .01 - 1.e-8
        elif self.pickup_goal == 'lift_3cm':
            success = lifting
        else:
            success = self.lift_hold >= 1. - 1.e-9
        wrong = bool(self.stage > 1 and self.placement_hold >= 1. - 1.e-9 and cell != self.color)
        failed = bool(info['fallen'] or wrong or (not success and self._additional_failure(info)))
        terminated = success or failed
        truncated = self.steps >= self.max_steps and not terminated
        info['carried'] = self.carried
        previous = self.peaks.copy()
        self.peaks = np.maximum(self.peaks, self._progress(info))
        progress = (self.peaks - previous) * MILESTONE_WEIGHTS
        scale = self.effort_scale
        collision = info['shelf_contacts']
        if self.has_obstacle:
            collision += info['obstacle_contacts']
            self.obstacle_total += info['obstacle_contacts']
            info['obstacle_total'] = self.obstacle_total
        self.collision_total += collision
        self.episode_torque += torque
        self.episode_gripper += grip
        success_bonus = self.catalog.get('success_bonus', 120.) if self.catalog else 120.
        self.last_terms = dict(zip(('approach', 'grasp', 'lift', 'transport', 'insertion'), map(float, progress)))
        self.last_terms.update(success=success_bonus if success else 0., failure=-25. if failed else 0.,
                               collision=-.5*self.dt*min(5, collision), time=-.2*self.dt,
                               torque=-.30*scale*torque, gripper=-.025*scale*grip)
        if self.centered_pickup and self.stage == 1 and stable_grip:
            quality = grasp_quality(self.model, self.data, self.payload_geom, self.pads, depth=True)
            improvement = max(0., quality - self.best_centered_grip)
            self.best_centered_grip += improvement
            self.last_terms['centered_grip'] = CENTERED_GRIP_WEIGHT * improvement
        reward = float(sum(self.last_terms.values()))
        self.episode_return += reward
        info.update(is_success=bool(success), wrong_color=wrong, reward_terms=self.last_terms,
                    pickup_observed=self.pickup_observed, episode_lifted=self.episode_lifted,
                    episode_step=self.steps, episode_return=self.episode_return, collision_total=self.collision_total,
                    episode_torque=self.episode_torque, episode_gripper=self.episode_gripper,
                    episode_effort=self.episode_torque+self.episode_gripper,
                    success_hold_seconds=self.lift_hold if self.stage == 1 else self.placement_hold,
                    torque_integral=torque, gripper_integral=grip,
                    insertion_progress=float(self.peaks[4]))
        return self._observation(), reward, bool(terminated), bool(truncated), info

    def _observation(self):
        arm_pos = self.data.qpos[:self.payload_qpos].copy()
        arm_vel = self.data.qvel[:self.payload_dof].copy()
        for qpos, dof in self.fingers:
            arm_pos[qpos] /= .045
            arm_vel[dof] *= 20.
        arm_vel /= 10.
        q, d = self.payload_qpos, self.payload_dof
        colors = np.eye(9, dtype=np.float32)
        obstacles = (self.obstacle_position, self.model.geom_size[self.obstacle_geom] / .1) if self.has_obstacle else ()
        obstacle_color = (colors[self.obstacle_color],) if self.has_obstacle else ()
        state = np.concatenate((arm_pos, arm_vel, self.data.site_xpos[self.sites[0]],
                                self.data.qpos[q:q+7], self.data.qvel[d:d+6] / [1., 1., 1., 8., 8., 8.],
                                *obstacles, self.target_action, colors[self.color], *obstacle_color,
                                [self.grasp_seconds/.1, float(self.episode_lifted),
                                 self.lift_hold if self.stage == 1 else self.placement_hold,
                                 max(0., 1.-self.steps/self.max_steps)], self.peaks,
                                np.eye(4)[self.stage-1], [self.level/4.]))
        return np.clip(state, -20., 20.).astype(np.float32)

    def get_state(self):
        physics = np.empty(mujoco.mj_stateSize(self.model, PHYSICS_STATE))
        mujoco.mj_getState(self.model, self.data, physics, PHYSICS_STATE)
        fields = ('color', 'stage', 'level', 'steps', 'start', 'goal',
                  'target_action', 'used_arms', 'grasp_seconds', 'lift_hold', 'placement_hold', 'placement_cell',
                  'pickup_observed', 'episode_lifted', 'carried', 'collision_total',
                  'episode_return', 'episode_torque', 'episode_gripper', 'peaks', 'last_terms')
        if self.has_obstacle:
            fields += ('obstacle_color', 'obstacle_position', 'obstacle_total')
        if self.centered_pickup:
            fields += ('best_centered_grip',)
        return dict(physics=physics, task={field: deepcopy(getattr(self, field)) for field in fields},
                    rng=deepcopy(self.np_random.bit_generator.state))

    def set_state(self, state):
        self.best_centered_grip = 0.
        for field, value in state['task'].items():
            setattr(self, field, deepcopy(value))
        self.np_random.bit_generator.state = deepcopy(state['rng'])
        mujoco.mj_setState(self.model, self.data, state['physics'], PHYSICS_STATE)
        self._paint()
        mujoco.mj_forward(self.model, self.data)
        if self.physics is not None:
            self.physics.invalidate()
        return self._observation()

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=500, width=800)
        camera = mujoco.MjvCamera()
        shelf_camera(self.model, camera)
        self.renderer.update_scene(self.data, camera=camera, scene_option=shelf_scene_options())
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.physics is not None:
            self.physics.close()
