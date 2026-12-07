"""Reward a deep, load-bearing grip during the first shelf stage."""

import gymnasium as gym
import numpy as np

from simulation.grasp_quality import grasp_quality
from simulation.shelf_cartesian import CARTESIAN_OBS_DIM, ShelfCartesianEnv

GRASP_STRENGTH_OBS_DIM = CARTESIAN_OBS_DIM + 4
GRASP_STRENGTH_REWARD_VERSION = 'shelf_v2_cartesian_grasp_strength_v1'
SETUP_WEIGHT, DEPTH_WEIGHT, FORCE_WEIGHT = 6., 10., 6.
TARGET_PAD_FORCE = 12.
TARGET_GRASP_QUALITY = .45
SHALLOW_QUALITY = .15
SHALLOW_COST_LIMIT = 8.


class ShelfGraspStrengthEnv(ShelfCartesianEnv):
    def __init__(self, **kwargs):
        self.pickup_best = np.zeros(3)
        self.shallow_cost = 0.
        super().__init__(**kwargs)
        self.observation_space = gym.spaces.Box(-20., 20., (GRASP_STRENGTH_OBS_DIM,), dtype=np.float32)

    def _pickup_setup(self, position):
        pads = self.data.geom_xpos[self.pads]
        hand = self.data.site_xmat[self.sites[0]].reshape(3, 3)
        item = self.data.xmat[self.payload_id].reshape(3, 3)
        offset = hand.T @ (position - pads.mean(axis=0))
        # Aim between the pads and toward their center, with the jaws parallel to the box faces.
        reach = np.clip(1. - np.linalg.norm(offset / [.065, .055, .085]), 0., 1.)
        closing = hand[:, 1]
        alignment = float(closing @ item[:, 0]) ** 2
        half_gap = .5 * abs((pads[0] - pads[1]) @ closing) - self.model.geom_size[self.pads[0], 1]
        half_width = np.abs(closing @ item) @ self.model.geom_size[self.payload_geom]
        opening = .4 + .6 * np.clip(half_gap / half_width, 0., 1.)
        palmar_axis = float(hand[:, 2] @ item[:, 2])
        return float(reach * alignment * opening * np.clip(palmar_axis, 0., 1.))

    def _pickup_features(self):
        return np.array([*self.pickup_best, self.shallow_cost / SHALLOW_COST_LIMIT], dtype=np.float32)

    def _observation(self):
        return np.concatenate((super()._observation(), self._pickup_features()))

    def reset(self, *, seed=None, options=None):
        self.pickup_best.fill(0.)
        self.shallow_cost = 0.
        obs, info = super().reset(seed=seed, options=options)
        if self.stage == 1:
            self.pickup_best[0] = self._pickup_setup(info['payload_position'])
            obs[-4:] = self._pickup_features()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if self.stage != 1:
            return obs, reward, terminated, truncated, info

        quality = force_score = 0.
        sustained_contact = self.grasp_seconds >= .06 - 1.e-9
        if sustained_contact:
            quality = grasp_quality(self.model, self.data, self.payload_geom, self.pads, depth=True)
            # Score the weaker pad. Extra squeeze beyond the load-bearing target has zero value.
            force_score = min(1., float(min(self._pad_forces())) / TARGET_PAD_FORCE)
        depth = min(1., quality / TARGET_GRASP_QUALITY)
        scores = [self._pickup_setup(info['payload_position']), depth, depth * force_score]
        best = np.maximum(self.pickup_best, scores)
        improvements = (best - self.pickup_best) * [SETUP_WEIGHT, DEPTH_WEIGHT, FORCE_WEIGHT]
        self.pickup_best = best

        shallow = max(0., 1. - quality / SHALLOW_QUALITY) if sustained_contact else 0.
        penalty = min(SHALLOW_COST_LIMIT - self.shallow_cost, SHALLOW_COST_LIMIT * self.dt * shallow)
        self.shallow_cost += penalty
        terms = dict(zip(('grip_setup', 'grip_depth', 'grip_force'), map(float, improvements)))
        terms['shallow_grip'] = -penalty
        self.last_terms.update(terms)
        bonus = sum(terms.values())
        self.episode_return += bonus
        info.update(episode_return=self.episode_return, grasp_quality=quality)
        obs[-4:] = self._pickup_features()
        return obs, reward + bonus, terminated, truncated, info

    def get_state(self):
        state = super().get_state()
        state['grasp_strength'] = dict(best=self.pickup_best.copy(), shallow_cost=self.shallow_cost)
        return state

    def set_state(self, state):
        pickup = state['grasp_strength']
        self.pickup_best = pickup['best'].copy()
        self.shallow_cost = pickup['shallow_cost']
        return super().set_state(state)
