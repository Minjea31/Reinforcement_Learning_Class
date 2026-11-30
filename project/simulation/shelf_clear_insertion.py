"""Stage 2 placement with clearance-aware progress and strict arm contact tracking."""

import gymnasium as gym
import numpy as np

from simulation.shelf_sorting import BACK, FLOORS, FRONT, HALF_WIDTH, MILESTONE_WEIGHTS
from simulation.shelf_tactile import GOAL_OFFSET_DIM, TACTILE_OBS_DIM, ShelfStage2GraspRecoveryEnv

CLEAR_INSERTION_EXTRA_OBS = 8
CLEAR_INSERTION_OBS_DIM = TACTILE_OBS_DIM + GOAL_OFFSET_DIM + CLEAR_INSERTION_EXTRA_OBS
ENTRY_MARGIN = .020


class ShelfStage2ClearInsertionEnv(ShelfStage2GraspRecoveryEnv):
    def __init__(self, *, goal_delta=True, physics_backend='cpu', **kwargs):
        if not goal_delta or physics_backend != 'cpu':
            raise ValueError('Clear insertion requires goal offsets and MuJoCo CPU physics')
        super().__init__(goal_delta=goal_delta, physics_backend=physics_backend, **kwargs)
        self.observation_space = gym.spaces.Box(-20., 20., (CLEAR_INSERTION_OBS_DIM,), dtype=np.float32)
        self.gripper_geoms = np.array([self._id('GEOM', name) for name in (
            'left_palm_geom', 'left_pad_a', 'left_pad_b', 'left_finger_stem_a', 'left_finger_stem_b')])
        self.arm_contact_steps = self.arm_contact_events = 0
        self.arm_contact_active = self._step_arm_contact = False
        self.best_entry = self.best_insertion = self.best_lowering = 0.

    def _arm_touching_shelf(self):
        for contact in self.data.contact[:self.data.ncon]:
            left, right = contact.geom1, contact.geom2
            if contact.dist <= 0. and ((left in self.arm_geoms and right in self.shelf_geoms)
                                      or (right in self.arm_geoms and left in self.shelf_geoms)):
                return True
        return False

    def _control(self):
        # Sample every physics substep, including contacts that disappear within an action.
        if not self._step_arm_contact:
            self._step_arm_contact = self._arm_touching_shelf()
        super()._control()

    def _opening(self, position, extent):
        geoms = self.gripper_geoms
        hand_centers = self.data.geom_xpos[geoms]
        rotations = self.data.geom_xmat[geoms].reshape(-1, 3, 3)
        half = np.einsum('nij,nj->ni', np.abs(rotations), self.model.geom_size[geoms])
        floor = FLOORS[self.color // 3]
        lowest = min(position[2] - extent[2], np.min(hand_centers[:, 2] - half[:, 2]))
        highest = max(position[2] + extent[2], np.max(hand_centers[:, 2] + half[:, 2]))
        widest = max(abs(position[0] - self.goal[0]) + extent[0],
                     np.max(np.abs(hand_centers[:, 0] - self.goal[0]) + half[:, 0]))
        return np.array([FRONT - (position[1] + extent[1]), lowest - floor, floor + .228 - highest,
                         HALF_WIDTH - widest])

    def _placement_progress(self, info, opening):
        position, extent = info['payload_position'], info['payload_extent']
        front_gap, bottom_margin, top_margin, side_margin = opening
        bottom = position[2] - extent[2] - FLOORS[self.color // 3]
        item = self.data.xmat[self.payload_id].reshape(3, 3)
        horizontal = np.clip((abs(item[2, 2]) - .75) / .25, 0., 1.)
        yaw = np.clip((max(abs(item[0, 0]), abs(item[1, 0])) - .7071) / .2929, 0., 1.)
        pose = horizontal * yaw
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
        self.best_entry = self.best_insertion = self.best_lowering = 0.
        obs, info = super().reset(seed=seed, options=options)
        if options is None and self.split == 'train' and self.cases and self._arm_touching_shelf():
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

    def step(self, action):
        self._step_arm_contact = False
        obs, reward, terminated, truncated, info = super().step(action)
        touch = self._step_arm_contact or self._arm_touching_shelf()
        started = touch and not self.arm_contact_active
        self.arm_contact_steps += int(touch)
        self.arm_contact_events += int(started)
        self.arm_contact_active = touch

        opening = self._opening(info['payload_position'], info['payload_extent'])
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
        settled = bool(info['is_success'])
        clean = not self.arm_contact_steps
        removed_bonus = self.last_terms['success'] if settled and not clean else 0.
        previous_insertion = self.last_terms['insertion']
        self.last_terms['success'] -= removed_bonus
        self.last_terms.update(terms)
        bonus = sum(terms.values()) - removed_bonus - previous_insertion
        self.episode_return += bonus
        info.update(is_success=settled and clean, settled_in_target=settled,
                    arm_shelf_contact_steps=self.arm_contact_steps, arm_shelf_contact_events=self.arm_contact_events,
                    episode_return=self.episode_return, safe_insertion_progress=self.best_insertion)
        obs[-CLEAR_INSERTION_EXTRA_OBS:] = self._extra_observation(opening)
        return obs, reward + bonus, terminated, truncated, info

    def get_state(self):
        state = super().get_state()
        state['clear_insertion'] = dict(arm_contact_steps=self.arm_contact_steps,
                                       arm_contact_events=self.arm_contact_events,
                                       arm_contact_active=self.arm_contact_active, best_entry=self.best_entry,
                                       best_insertion=self.best_insertion, best_lowering=self.best_lowering)
        return state

    def set_state(self, state):
        for name, value in state['clear_insertion'].items():
            setattr(self, name, value)
        self._step_arm_contact = False
        return super().set_state(state)
