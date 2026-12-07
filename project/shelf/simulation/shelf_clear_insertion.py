"""Stage 2 placement with clearance-aware progress and strict arm contact tracking."""

import gymnasium as gym
import mujoco
import numpy as np

from simulation.shelf_sorting import BACK, FRONT, HALF_WIDTH, MILESTONE_WEIGHTS, ShelfSortingEnv
from simulation.shelf_tactile import GOAL_OFFSET_DIM, TACTILE_OBS_DIM, ShelfStage2GraspRecoveryEnv

CLEAR_INSERTION_EXTRA_OBS = 8
CLEAR_INSERTION_OBS_DIM = TACTILE_OBS_DIM + GOAL_OFFSET_DIM + CLEAR_INSERTION_EXTRA_OBS
FINAL_BOSS_REWARD_VERSION = 'shelf_final_boss_v1'
ENTRY_MARGIN = .020


class ShelfStage2ClearInsertionEnv(ShelfStage2GraspRecoveryEnv):
    collided_placement_bonus = 0.

    def __init__(self, *, goal_delta=True, physics_backend='cpu', **kwargs):
        if not goal_delta or physics_backend != 'cpu':
            raise ValueError('Clear insertion requires goal offsets and MuJoCo CPU physics')
        super().__init__(goal_delta=goal_delta, physics_backend=physics_backend, **kwargs)
        self.observation_space = gym.spaces.Box(-20., 20., (CLEAR_INSERTION_OBS_DIM,), dtype=np.float32)
        self.gripper_geoms = np.array([self._id('GEOM', name) for name in (
            'left_palm_geom', 'left_pad_a', 'left_pad_b', 'left_finger_stem_a', 'left_finger_stem_b')])
        self.arm_contact_steps = self.arm_contact_events = 0
        self.arm_contact_active = self._step_arm_contact = False
        self.first_arm_shelf_contact = None
        self.best_entry = self.best_insertion = self.best_lowering = 0.

    def _arm_shelf_pair(self, data=None):
        data = self.data if data is None else data
        for contact in data.contact[:data.ncon]:
            left, right = contact.geom1, contact.geom2
            if contact.dist <= 0.:
                if left in self.arm_geoms and right in self.shelf_geoms:
                    return left, right
                if right in self.arm_geoms and left in self.shelf_geoms:
                    return right, left
        return None

    def _arm_touching_shelf(self):
        return self._arm_shelf_pair() is not None

    def _record_first_contact(self, step):
        if self.first_arm_shelf_contact is not None:
            return
        pair = self._arm_shelf_pair()
        if pair is None:
            return
        y = self.data.xpos[self.payload_id, 1]
        half_depth = np.abs(self.data.xmat[self.payload_id, 3:6]) @ self.model.geom_size[self.payload_geom]
        if y + half_depth <= FRONT:
            phase = 'approach'
        elif y - half_depth < FRONT:
            phase = 'insertion'
        else:
            phase = 'lowering' if self.carried else 'release'
        arm, shelf = (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom) for geom in pair)
        self.first_arm_shelf_contact = dict(arm=arm, shelf=shelf, phase=phase, step=step)

    def _control(self):
        # Sample every physics substep, including contacts that disappear within an action.
        if self.stage > 1 and not self._step_arm_contact:
            self._step_arm_contact = self._arm_touching_shelf()
            if self._step_arm_contact:
                self._record_first_contact(self.steps + 1)
        super()._control()

    def _gripper_bounds(self):
        geoms = self.gripper_geoms
        centers = self.data.geom_xpos[geoms]
        rotations = self.data.geom_xmat[geoms].reshape(-1, 3, 3)
        half = np.einsum('nij,nj->ni', np.abs(rotations), self.model.geom_size[geoms])
        return centers, half

    def _opening(self, position, extent):
        hand_centers, half = self._gripper_bounds()
        floor = self.floors[self.color // 3]
        lowest = min(position[2] - extent[2], np.min(hand_centers[:, 2] - half[:, 2]))
        highest = max(position[2] + extent[2], np.max(hand_centers[:, 2] + half[:, 2]))
        widest = max(abs(position[0] - self.goal[0]) + extent[0],
                     np.max(np.abs(hand_centers[:, 0] - self.goal[0]) + half[:, 0]))
        return np.array([FRONT - (position[1] + extent[1]), lowest - floor, floor + self.slot_height - highest,
                         HALF_WIDTH - widest])

    def _horizontal_pose(self):
        item = self.data.xmat[self.payload_id].reshape(3, 3)
        horizontal = np.clip((abs(item[2, 2]) - .75) / .25, 0., 1.)
        yaw = np.clip((max(abs(item[0, 0]), abs(item[1, 0])) - .7071) / .2929, 0., 1.)
        return horizontal * yaw

    def _placement_progress(self, info, opening):
        position, extent = info['payload_position'], info['payload_extent']
        front_gap, bottom_margin, top_margin, side_margin = opening
        bottom = position[2] - extent[2] - self.floors[self.color // 3]
        pose = self._horizontal_pose()
        clearance = np.clip((min(bottom_margin, top_margin, side_margin) + .025) / (ENTRY_MARGIN + .025), 0., 1.)
        near = np.clip(1. - abs(front_gap - .025) / .20, 0., 1.)
        entry = near * clearance * pose if self.carried else 0.
        insertion = 0.
        if self.carried and min(bottom_margin, top_margin, side_margin) >= .005:
            insertion = pose * np.clip(-front_gap / (2. * extent[1] + .035), 0., 1.)
        seated_depth = position[1] - extent[1] >= FRONT + .005 and position[1] + extent[1] <= BACK + .002
        centered = abs(position[0] - self.goal[0]) + extent[0] <= HALF_WIDTH + .002
        lowering = 0.
        if seated_depth and centered and (self.carried or info['placed']):
            lowering = np.clip(1. - max(0., bottom) / .060, 0., 1.) * pose
        return float(entry), float(insertion), float(lowering)

    def _extra_observation(self, opening):
        return np.array([*opening, float(self.arm_contact_steps > 0), self.best_entry,
                         self.best_insertion, self.best_lowering], dtype=np.float32)

    def _observation(self):
        pos = self.data.xpos[self.payload_id]
        rotation = self.data.xmat[self.payload_id].reshape(3, 3)
        extent = np.abs(rotation) @ self.model.geom_size[self.payload_geom]
        return np.concatenate((super()._observation(), self._extra_observation(self._opening(pos, extent))))

    def reset(self, *, seed=None, options=None):
        self.arm_contact_steps = self.arm_contact_events = 0
        self.arm_contact_active = self._step_arm_contact = False
        self.first_arm_shelf_contact = None
        self.best_entry = self.best_insertion = self.best_lowering = 0.
        obs, info = super().reset(seed=seed, options=options)
        if (self.stage > 1 and options is None and self.split == 'train'
                and self.cases and self._arm_touching_shelf()):
            matches = [case for case in self.cases if case['color'] == self.color]
            for case in self.np_random.permutation(matches):
                obs, info = super().reset(seed=seed, options={'layout':case})
                if not self._arm_touching_shelf():
                    break
            else:
                raise ValueError('No contact-free training start for this color')
        opening = self._opening(info['payload_position'], info['payload_extent'])
        self.best_entry, self.best_insertion, self.best_lowering = self._placement_progress(info, opening)
        obs[-CLEAR_INSERTION_EXTRA_OBS:] = self._extra_observation(opening)
        return obs, info

    def _placement_terms(self, info, opening, started, touch, terminated):
        entry, insertion, lowering = self._placement_progress(info, opening)
        terms = dict(
            arm_shelf_contact=-.50 if started else -.05 if touch else 0.,
            entry_alignment=6. * max(0., entry - self.best_entry),
            insertion=MILESTONE_WEIGHTS[4] * max(0., insertion - self.best_insertion),
            lowering=8. * max(0., lowering - self.best_lowering),
        )
        self.best_entry = max(self.best_entry, entry)
        self.best_insertion = max(self.best_insertion, insertion)
        self.best_lowering = max(self.best_lowering, lowering)
        return terms

    def step(self, action):
        self._step_arm_contact = False
        obs, reward, terminated, truncated, info = super().step(action)
        touch = self._step_arm_contact or self._arm_touching_shelf()
        started = touch and not self.arm_contact_active
        self.arm_contact_steps += int(touch)
        self.arm_contact_events += int(started)
        self.arm_contact_active = touch
        if touch:
            self._record_first_contact(self.steps)

        opening = self._opening(info['payload_position'], info['payload_extent'])
        terms = self._placement_terms(info, opening, started, touch, terminated)
        settled = bool(info['is_success'])
        clean = not self.arm_contact_steps
        if settled and not clean:
            terms['success'] = self.collided_placement_bonus
        bonus = sum(value - self.last_terms.get(name, 0.) for name, value in terms.items())
        self.last_terms.update(terms)
        self.episode_return += bonus
        info.update(is_success=settled and clean, settled_in_target=settled,
                    arm_shelf_contact_steps=self.arm_contact_steps, arm_shelf_contact_events=self.arm_contact_events,
                    first_arm_shelf_contact=self.first_arm_shelf_contact,
                    episode_return=self.episode_return, safe_insertion_progress=self.best_insertion)
        obs[-CLEAR_INSERTION_EXTRA_OBS:] = self._extra_observation(opening)
        return obs, reward + bonus, terminated, truncated, info

    def get_state(self):
        state = super().get_state()
        state['clear_insertion'] = dict(arm_contact_steps=self.arm_contact_steps,
                                       arm_contact_events=self.arm_contact_events,
                                       first_arm_shelf_contact=self.first_arm_shelf_contact,
                                       arm_contact_active=self.arm_contact_active, best_entry=self.best_entry,
                                       best_insertion=self.best_insertion, best_lowering=self.best_lowering)
        return state

    def set_state(self, state):
        self.first_arm_shelf_contact = None
        for name, value in state['clear_insertion'].items():
            setattr(self, name, value)
        self._step_arm_contact = False
        return super().set_state(state)


class ShelfFinalBossEnv(ShelfStage2ClearInsertionEnv):
    """Use centered pickup in Stage 1 and clear insertion for all placement stages."""

    def _additional_failure(self, info):
        return self.stage > 1 and super()._additional_failure(info)

    def step(self, action):
        if self.stage == 1:
            # Keep the pickup-depth reward instead of replacing it with centered transport.
            return ShelfSortingEnv.step(self, action)
        return super().step(action)


def _smooth_fraction(value):
    value = min(1., max(0., value))
    return value * value * (3. - 2. * value)


class ShelfStage2ClearanceProgressEnv(ShelfStage2ClearInsertionEnv):
    """Shape aligned transport, insertion and supported release with state potentials."""

    def _placement_potential(self, info, opening):
        if not (self.carried or info['placed']):
            return np.zeros(4)
        position, extent = info['payload_position'], info['payload_extent']
        front_gap, bottom_margin, top_margin, side_margin = opening
        floor = self.floors[self.color // 3]
        x_error = abs(position[0] - self.goal[0])
        height_error = abs(position[2] - (floor + .114))
        rear_clearance = position[1] - extent[1] - FRONT
        back_clearance = BACK - (position[1] + extent[1])
        inside = _smooth_fraction(rear_clearance / .015) * _smooth_fraction(back_clearance / .012)
        inside *= _smooth_fraction((HALF_WIDTH - x_error - extent[0]) / .015)
        passage = _smooth_fraction(min(bottom_margin, top_margin, side_margin) / ENTRY_MARGIN)

        # Once the object clears the front edge, its bottom may touch the board.
        # Gripper parts inside the shelf must still clear the floor and dividers.
        lower_clearance = passage
        if inside:
            centers, half = self._gripper_bounds()
            entered = centers[:, 1] + half[:, 1] > FRONT
            if entered.any():
                centers, half = centers[entered], half[entered]
                margins = (centers[:, 2] - half[:, 2] - floor,
                           floor + self.slot_height - centers[:, 2] - half[:, 2],
                           HALF_WIDTH - np.abs(centers[:, 0] - self.goal[0]) - half[:, 0],
                           BACK - centers[:, 1] - half[:, 1])
                lower_clearance = _smooth_fraction(min(map(np.min, margins)) / .012)
            else:
                lower_clearance = 1.
        pose = self._horizontal_pose()
        aligned = pose * ((1. - inside) * passage + inside * lower_clearance)
        outer_approach = _smooth_fraction(1. - max(front_gap - .075, 0.) / .25)
        outer_approach /= 1. + (x_error / .10)**2 + (height_error / .12)**2
        near = _smooth_fraction(1. - max(front_gap - .025, 0.) / .18)
        depth = _smooth_fraction(-front_gap / (2. * extent[1] + .015))
        bottom = position[2] - extent[2] - floor
        lowered = _smooth_fraction(1. - max(0., bottom) / .060)
        dof = self.payload_dof
        speed = np.linalg.norm(self.data.qvel[dof:dof + 3])
        spin = np.linalg.norm(self.data.qvel[dof + 3:dof + 6])
        slow = _smooth_fraction(1. - speed / .18) * _smooth_fraction(1. - spin / 1.2)
        return np.array([4. * outer_approach + 12. * near * aligned, 6. * near * aligned,
                         16. * depth * aligned, 8. * inside * lowered * slow * pose * lower_clearance])

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.placement_potential = self._placement_potential(
            info, self._opening(info['payload_position'], info['payload_extent']))
        return obs, info

    def _placement_terms(self, info, opening, started, touch, terminated):
        # Keep the observation peaks identical to the checkpoint's input semantics.
        terms = super()._placement_terms(info, opening, started, touch, terminated)
        potential = np.zeros(4) if terminated else self._placement_potential(info, opening)
        progress = self.reward_gamma * potential - self.placement_potential
        self.placement_potential = potential
        terms.update(zip(('transport', 'entry_alignment', 'insertion', 'lowering'), map(float, progress)))
        terms['centered_grip'] = 0.  # Remove the remaining straight-line transport incentive.
        return terms

    def get_state(self):
        state = super().get_state()
        state['placement_potential'] = self.placement_potential.copy()
        return state

    def set_state(self, state):
        self.placement_potential = state['placement_potential'].copy()
        return super().set_state(state)
