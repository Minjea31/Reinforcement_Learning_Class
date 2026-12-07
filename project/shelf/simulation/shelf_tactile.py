"""Shelf observations with the payload's normal contact force on each pad."""

import gymnasium as gym
import mujoco
import numpy as np

from simulation.grasp_quality import grasp_quality, payload_contacts
from simulation.shelf_sorting import FRONT, FULL_INSERTION_DEPTH, HALF_WIDTH, OBS_DIM, TABLE, ShelfSortingEnv

TACTILE_OBS_DIM = OBS_DIM + 2
GOAL_OFFSET_DIM = 3
FORCE_REFERENCE_N = 200.
STAGE2_CLEAR_INSERTION = 'stage2_clear_insertion'
STAGE2_CLEARANCE_PROGRESS = 'stage2_clearance_progress'
STAGE2_COLLISION_PREVIEW = 'stage2_collision_preview'
STAGE2_REVERSE_INSERTION = 'stage2_reverse_insertion'
STAGE2_WAYPOINT_INSERTION = 'stage2_waypoint_insertion'
STAGE2_STRAIGHT_INSERTION = 'stage2_straight_insertion'
STAGE2_ALIGNED_INSERTION = 'stage2_aligned_insertion'
STAGE2_CLEAR_VARIANTS = (STAGE2_CLEAR_INSERTION, STAGE2_CLEARANCE_PROGRESS, STAGE2_COLLISION_PREVIEW,
                         STAGE2_REVERSE_INSERTION, STAGE2_WAYPOINT_INSERTION, STAGE2_STRAIGHT_INSERTION,
                         STAGE2_ALIGNED_INSERTION)
STAGE2_REWARD_VERSIONS = {
    'stage2_alignment': 'shelf_sorting_v2_stage2_alignment',
    'stage2_partial_insertion': 'shelf_sorting_v2_stage2_partial_insertion',
    'stage2_grasp_recovery': 'shelf_sorting_v2_stage2_grasp_recovery',
    STAGE2_CLEAR_INSERTION: 'shelf_sorting_v2_stage2_clear_insertion',
    STAGE2_CLEARANCE_PROGRESS: 'shelf_sorting_v2_stage2_clearance_progress',
    STAGE2_COLLISION_PREVIEW: 'shelf_sorting_v2_stage2_collision_preview',
    STAGE2_REVERSE_INSERTION: 'shelf_sorting_v2_stage2_reverse_insertion',
    STAGE2_WAYPOINT_INSERTION: 'shelf_sorting_v2_stage2_waypoint_insertion',
    STAGE2_STRAIGHT_INSERTION: 'shelf_sorting_v2_stage2_straight_insertion',
    STAGE2_ALIGNED_INSERTION: 'shelf_sorting_v2_stage2_aligned_insertion',
}


class ShelfTactileEnv(ShelfSortingEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.has_obstacle:
            self.close()
            raise ValueError('The tactile shelf uses the obstacle-free layout catalog')
        self.observation_space = gym.spaces.Box(-20., 20., (TACTILE_OBS_DIM,), dtype=np.float32)
        self.table_geom = self._id('GEOM', 'table')

    def _supported_by_table(self):
        force = np.empty(6)
        for index, geom, contact in payload_contacts(self.data, self.payload_geom):
            if geom == self.table_geom and abs(contact.pos[2] - TABLE) <= .01 and abs(contact.frame[2]) >= .7:
                mujoco.mj_contactForce(self.model, self.data, index, force)
                if force[0] > .5:
                    return True
        return False

    def _pad_forces(self):
        forces = np.zeros(2)
        wrench = np.empty(6)
        for index, contact in enumerate(self.data.contact[:self.data.ncon]):
            if contact.geom1 == self.payload_geom:
                other = contact.geom2
            elif contact.geom2 == self.payload_geom:
                other = contact.geom1
            else:
                continue
            if other in self.pads:
                mujoco.mj_contactForce(self.model, self.data, index, wrench)
                forces[self.pads.index(other)] += max(0., wrench[0])
        return forces

    def _observation(self):
        forces = np.minimum(self._pad_forces(), FORCE_REFERENCE_N)
        normalized = np.log1p(forces) / np.log1p(FORCE_REFERENCE_N)
        return np.concatenate((super()._observation(), normalized.astype(np.float32)))

    def _append_goal_offset(self, observation):
        offset = self.goal - self.data.xpos[self.payload_id]
        return np.concatenate((observation, np.clip(offset, -20., 20.).astype(np.float32)))

class ShelfStage2AlignmentEnv(ShelfTactileEnv):
    """Give up to two points for improved payload orientation near the entrance."""

    def _entry_alignment(self, info):
        if self.stage != 2 or not info['grasped'][0]:
            return 0.
        pos, extent = info['payload_position'], info['payload_extent']
        front_edge = pos[1] + extent[1]
        bottom = pos[2] - extent[2]
        floor = self.floors[self.color // 3]
        if (abs(pos[0] - self.goal[0]) > HALF_WIDTH
                or not FRONT - .12 <= front_edge <= FRONT + .02
                or not floor - .004 <= bottom <= floor + .10):
            return 0.

        rotation = self.data.xmat[self.payload_id].reshape(3, 3)
        # Either shelf axis can align with an edge of the rectangular payload.
        axis = rotation[:2, 0]
        horizontal = np.linalg.norm(axis)
        if horizontal < 1e-9:
            return 0.
        diagonal = np.sqrt(.5)
        yaw = (np.max(np.abs(axis)) / horizontal - diagonal) / (1. - diagonal)
        upright = abs(rotation[2, 2])
        return float(np.clip(yaw * upright, 0., 1.))

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.best_alignment = self._entry_alignment(info)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        best = max(self.best_alignment, self._entry_alignment(info))
        bonus = 2. * (best - self.best_alignment)
        self.best_alignment = best
        self.last_terms['entry_alignment'] = bonus
        self.episode_return += bonus
        info['episode_return'] = self.episode_return
        return obs, reward + bonus, terminated, truncated, info

    def get_state(self):
        state = super().get_state()
        state['best_alignment'] = self.best_alignment
        return state

    def set_state(self, state):
        obs = super().set_state(state)
        if 'best_alignment' in state:
            self.best_alignment = state['best_alignment']
        else:
            self.best_alignment = self._entry_alignment(self.info())
        return obs


class ShelfStage2PartialInsertionEnv(ShelfTactileEnv):
    """Score insertion from the leading edge of the payload."""

    def _insertion_depth(self, position, extent):
        penetration = position[1] + extent[1] - FRONT
        return np.clip(penetration / (FULL_INSERTION_DEPTH + extent[1]), 0., 1.)


class ShelfStage2GraspRecoveryEnv(ShelfTactileEnv):
    """Reward centered transport and end a failed tabletop recovery after one second."""

    def __init__(self, *, goal_delta=False, **kwargs):
        self.goal_delta = goal_delta
        super().__init__(**kwargs)
        if goal_delta:
            self.observation_space = gym.spaces.Box(-20., 20., (TACTILE_OBS_DIM + GOAL_OFFSET_DIM,),
                                                    dtype=np.float32)

    def _observation(self):
        observation = super()._observation()
        return self._append_goal_offset(observation) if self.goal_delta else observation

    def _additional_failure(self, info):
        if self.carried:
            self.recovery_seconds = None
        elif self.recovery_seconds is not None:
            self.recovery_seconds += self.dt
        elif self.episode_lifted and self._supported_by_table():
            self.recovery_seconds = 0.
        timeout = self.recovery_seconds is not None and self.recovery_seconds >= 1. - 1e-9
        info['table_drop_timeout'] = timeout
        return timeout

    def _centered_carry(self, info):
        if not self.carried:
            return 0.
        quality = grasp_quality(self.model, self.data, self.payload_geom, self.pads, depth=False)
        return quality * float(self._carry_progress(info['payload_position']))

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.recovery_seconds = None
        self.best_centered_carry = self._centered_carry(info)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        best = max(self.best_centered_carry, self._centered_carry(info))
        bonus = 3. * (best - self.best_centered_carry)
        self.best_centered_carry = best
        self.last_terms['centered_grip'] = bonus
        self.episode_return += bonus
        info['episode_return'] = self.episode_return
        return obs, reward + bonus, terminated, truncated, info

    def get_state(self):
        state = super().get_state()
        state['grasp_recovery'] = dict(seconds=self.recovery_seconds, best=self.best_centered_carry)
        return state

    def set_state(self, state):
        obs = super().set_state(state)
        recovery = state.get('grasp_recovery')
        self.recovery_seconds = recovery['seconds'] if recovery else None
        self.best_centered_carry = recovery['best'] if recovery else self._centered_carry(self.info())
        return obs


STAGE2_ENVIRONMENTS = {
    'stage2_alignment': ShelfStage2AlignmentEnv,
    'stage2_partial_insertion': ShelfStage2PartialInsertionEnv,
    'stage2_grasp_recovery': ShelfStage2GraspRecoveryEnv,
}
