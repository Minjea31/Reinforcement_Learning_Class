"""Cartesian hand control and grasp recovery for the shelf curriculum."""

import gymnasium as gym
import mujoco
import numpy as np

from simulation.dual_reacher import MAX_ROT, quat_rotvec, rotvec_quat
from simulation.grasp_quality import CENTERED_GRIP_WEIGHT, grasp_quality
from simulation.shelf_sorting import FLOORS, FRONT, FULL_INSERTION_DEPTH, HALF_WIDTH, MODEL_PATH, MOTION
from simulation.shelf_tactile import GOAL_OFFSET_DIM, TACTILE_OBS_DIM, ShelfTactileEnv

CARTESIAN_OBS_DIM = TACTILE_OBS_DIM + 2
GOAL_DELTA_OBS_DIM = CARTESIAN_OBS_DIM + GOAL_OFFSET_DIM
CARTESIAN_REWARD_VERSION = 'shelf_v2_cartesian_v1'
MAX_OPENING = .045


def bounded_vector(vector, limit):
    return vector * (limit / max(limit, np.linalg.norm(vector)))


class ShelfCartesianEnv(ShelfTactileEnv):
    """Track an incremental position and closing axis with the original joint PD."""

    def __init__(self, *, physics_backend='cpu', mink_python=None, goal_delta=False, **kwargs):
        if physics_backend != 'cpu':
            raise ValueError('The Cartesian shelf controller uses MuJoCo CPU physics')
        self.goal_delta = goal_delta
        super().__init__(physics_backend=physics_backend, centered_pickup=True, **kwargs)
        obs_dim = GOAL_DELTA_OBS_DIM if self.goal_delta else CARTESIAN_OBS_DIM
        self.observation_space = gym.spaces.Box(-20., 20., (obs_dim,), dtype=np.float32)
        self.ik = mujoco.MjData(self.model)
        self.jac_position = np.zeros((3, self.model.nv))
        self.jac_rotation = np.zeros_like(self.jac_position)
        self.ik_velocity = np.zeros(self.model.nv)
        self.ik_damping = .035**2 * np.eye(6)
        self.grip_opening = None
        self.recovery_seconds = None
        self.table_drops = 0
        self.best_alignment = 0.
        self.mink = None
        if mink_python is not None:
            from simulation.shelf_mink_client import MinkIK
            self.mink = MinkIK(mink_python, MODEL_PATH, self.model.nq, self.ball_dofs)

    def _joint_action(self, action):
        target = self.target_action.copy()
        if not np.any(action[:6]):
            return target
        self.ik.qpos[:] = self.data.qpos
        for index, (qpos, _) in enumerate(self.joints):
            axis = slice(3 * index, 3 * index + 3)
            self.ik.qpos[qpos:qpos + 4] = rotvec_quat(target[axis] * MAX_ROT)
        delta = (self.mink.solve(self.ik.qpos, action[:6]) if self.mink else self._damped_delta(action))
        self.ik_velocity[self.ball_dofs] = bounded_vector(delta, .045)
        mujoco.mj_integratePos(self.model, self.ik.qpos, self.ik_velocity, 1.)
        for index, (qpos, _) in enumerate(self.joints):
            axis = slice(3 * index, 3 * index + 3)
            wanted = self.ik.qpos[qpos:qpos + 4]
            actual = self.data.qpos[qpos:qpos + 4].copy()
            error = np.zeros(3)
            mujoco.mju_subQuat(error, wanted, actual)
            mujoco.mju_quatIntegrate(actual, bounded_vector(error, .16), 1.)
            target[axis] = bounded_vector(quat_rotvec(actual), MAX_ROT) / MAX_ROT
        return target

    def _damped_delta(self, action):
        mujoco.mj_kinematics(self.model, self.ik)
        mujoco.mj_comPos(self.model, self.ik)
        site = self.sites[0]
        closing = self.ik.site_xmat[site].reshape(3, 3)[:, 1]
        angular = bounded_vector(action[3:6], 1.) * .035
        projector = np.eye(3) - np.outer(closing, closing)
        mujoco.mj_jacSite(self.model, self.ik, self.jac_position, self.jac_rotation, site)
        rotation_scale = .15
        jacobian = np.vstack((self.jac_position[:, self.ball_dofs],
                              rotation_scale * (projector @ self.jac_rotation[:, self.ball_dofs])))
        desired = np.r_[bounded_vector(action[:3], 1.) * .006, rotation_scale * (projector @ angular)]
        return jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + self.ik_damping, desired)

    def _gripper_action(self, action, target):
        opening = MAX_OPENING * (1. + target) / 2.
        previous = self.grip_opening if self.grip_opening is not None else opening
        if action > .1:
            # Opening starts from the applied aperture so release takes priority.
            opening = min(MAX_OPENING, max(opening, previous + MAX_OPENING / 2. * MOTION[6] * action))
            logical = 2. * opening / MAX_OPENING - 1.
            return logical, opening
        forces = self._pad_forces()
        if min(forces) <= .5:
            return target, opening
        # Relax excess force, while respecting the minimum aperture requested by the policy.
        force_error = max(forces) - 20. if max(forces) > 20. else min(forces) - 10.
        if min(forces) >= 10. and max(forces) <= 20.:
            force_error = 0.
        correction = np.clip(.00006 * force_error, -.0006, .0006)
        return target, float(np.clip(previous + correction, opening, MAX_OPENING))

    def _control(self):
        super()._control()
        if self.grip_opening is not None:
            self.data.ctrl[6] = self.grip_opening

    def _horizontal_alignment(self):
        rotation = self.data.xmat[self.payload_id].reshape(3, 3)
        tilt_limit = np.cos(np.deg2rad(40.))
        horizontal = np.clip((abs(rotation[2, 2]) - tilt_limit) / (1. - tilt_limit), 0., 1.)
        axis = rotation[:2, 0]
        heading = np.max(np.abs(axis)) / max(1e-9, np.linalg.norm(axis))
        yaw = np.clip((heading - np.sqrt(.5)) / (1. - np.sqrt(.5)), 0., 1.)
        return float(horizontal * yaw)

    def _insertion_depth(self, position, extent):
        partial = np.clip((position[1] + extent[1] - FRONT) / (FULL_INSERTION_DEPTH + extent[1]), 0., 1.)
        return partial * self._horizontal_alignment()

    def _entry_alignment(self, info):
        if self.stage == 1 or not self.carried:
            return 0.
        position, extent = info['payload_position'], info['payload_extent']
        bottom = position[2] - extent[2]
        floor = FLOORS[self.color // 3]
        near = (abs(position[0] - self.goal[0]) + extent[0] <= HALF_WIDTH + .015
                and FRONT - .12 <= position[1] + extent[1] <= FRONT + .03
                and floor - .004 <= bottom <= floor + .08)
        return self._horizontal_alignment() if near else 0.

    def _additional_failure(self, info):
        if self.grasp_seconds >= .1 - 1e-9:
            self.recovery_seconds = None
        elif self.recovery_seconds is not None:
            self.recovery_seconds += self.dt
        elif self.episode_lifted and self._supported_by_table():
            self.recovery_seconds = 0.
            self.table_drops += 1
        timeout = self.recovery_seconds is not None and self.recovery_seconds >= 1. - 1e-9
        info['table_drop_timeout'] = timeout
        return timeout

    def reset(self, *, seed=None, options=None):
        self.grip_opening = None
        self.recovery_seconds = None
        self.table_drops = 0
        self.best_alignment = 0.
        obs, info = super().reset(seed=seed, options=options)
        self.best_alignment = self._entry_alignment(info)
        if self.carried:
            self.best_centered_grip = grasp_quality(self.model, self.data, self.payload_geom, self.pads, depth=True)
        return obs, info

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError('Cartesian shelf actions contain seven finite increments')
        action = np.clip(action, -1., 1.)
        target = self._joint_action(action)
        opening = float(np.clip(target[6] + action[6] * MOTION[6], -1., 1.))
        target[6], self.grip_opening = self._gripper_action(action[6], opening)
        joint_action = (target - self.target_action) / MOTION
        # A release from a force-regulated aperture can exceed one logical increment.
        if action[6] > .1:
            self.target_action[6] = target[6]
            joint_action[6] = 0.
        drops_before = self.table_drops
        obs, reward, terminated, truncated, info = super().step(joint_action)
        terms = {}
        if self.stage > 1:
            improvement = max(0., self._entry_alignment(info) - self.best_alignment)
            self.best_alignment += improvement
            terms['entry_alignment'] = 4. * improvement
            if self.grasp_seconds >= .1 - 1e-9:
                quality = grasp_quality(self.model, self.data, self.payload_geom, self.pads, depth=True)
                improvement = max(0., quality - self.best_centered_grip)
                self.best_centered_grip += improvement
                terms['centered_grip'] = CENTERED_GRIP_WEIGHT * improvement
        if self.table_drops > drops_before:
            terms['fall'] = -5.
        self.last_terms.update(terms)
        bonus = sum(terms.values())
        self.episode_return += bonus
        info.update(episode_return=self.episode_return, table_drops=self.table_drops)
        return obs, reward + bonus, terminated, truncated, info

    def _observation(self):
        opening = self.target_action[6] if self.grip_opening is None else 2. * self.grip_opening / MAX_OPENING - 1.
        recovery = -1. if self.recovery_seconds is None else min(1., self.recovery_seconds)
        observation = np.concatenate((super()._observation(), np.array([opening, recovery], dtype=np.float32)))
        return self._append_goal_offset(observation) if self.goal_delta else observation

    def get_state(self):
        state = super().get_state()
        state['cartesian'] = dict(grip_opening=self.grip_opening, recovery_seconds=self.recovery_seconds,
                                  table_drops=self.table_drops, best_alignment=self.best_alignment)
        return state

    def set_state(self, state):
        for name, value in state['cartesian'].items():
            setattr(self, name, value)
        return super().set_state(state)

    def close(self):
        if getattr(self, 'mink', None) is not None:
            self.mink.close()
            self.mink = None
        super().close()
