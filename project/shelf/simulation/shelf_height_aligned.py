"""Shape outside alignment and release timing for the shelf PPO curriculum."""

import numpy as np

from simulation.shelf_insertion_variants import ShelfStage2AlignedInsertionEnv
from simulation.shelf_sorting import BACK, FRONT, HALF_WIDTH, MOTION, ShelfSortingEnv


HEIGHT_ALIGNED_REWARD_VERSION = 'shelf_height_aligned_v1'
OUTSIDE_GAP = .05
OPENING_MARGIN = .005
RELEASE_HEIGHT = .015
EARLY_OPEN_COST = .15


class ShelfHeightAlignedEnv(ShelfStage2AlignedInsertionEnv):
    def _layout(self, seed):
        if self.stage == 2:
            return super()._layout(seed)
        return ShelfSortingEnv._layout(self, seed)

    def _additional_failure(self, info):
        return self.stage > 1 and super()._additional_failure(info)

    def _ready_to_release(self, info):
        (x, y, z), (half_x, half_y, half_z) = info['payload_position'], info['payload_extent']
        bottom = z - half_z - self.floors[self.color // 3]
        return bool(-.004 <= bottom <= RELEASE_HEIGHT
                    and FRONT + max(.01, .5 * half_y) <= y <= BACK + .002 - half_y
                    and abs(x - self.goal[0]) + half_x <= HALF_WIDTH + .002)

    def _transport_potential(self, info, opening):
        if not (self.carried or self._ready_to_release(info)):
            return 0.
        gap, bottom, top, side = opening
        x_error = abs(info['payload_position'][0] - self.goal[0])
        # Center the combined hand/payload envelope in the opening. Start the
        # lift or descent in front of the lip when that envelope cannot fit.
        height_error = .5 * abs(bottom - top)
        height = np.exp(-height_error / .15)
        lateral = np.exp(-x_error / .12)
        fits = min(bottom, top, side) >= OPENING_MARGIN
        if fits or self._ready_to_release(info):
            gap_error = max(0., gap - OUTSIDE_GAP)
        else:
            gap_error = abs(gap - OUTSIDE_GAP)
        outside = np.exp(-gap_error / .065)
        return float(16. * (.25 * outside + (.75 + .25 * outside) * (.55 * height + .20 * lateral)))

    def reset(self, *, seed=None, options=None):
        self.release_ready = False
        self.premature_open_steps = 0
        obs, info = super().reset(seed=seed, options=options)
        self.transport_potential = 0.
        if self.stage > 1:
            opening = self._opening(info['payload_position'], info['payload_extent'])
            self.transport_potential = self._transport_potential(info, opening)
        return obs, info

    def _placement_terms(self, info, opening, started, touch, terminated):
        terms = super()._placement_terms(info, opening, started, touch, terminated)
        potential = 0. if terminated else self._transport_potential(info, opening)
        terms['transport'] = self.reward_gamma * potential - self.transport_potential
        # Both parent terms were based on the old direct route to the entrance.
        terms['centered_grip'] = 0.
        self.transport_potential = potential
        return terms

    def step(self, action):
        if self.stage == 1:
            return ShelfSortingEnv.step(self, action)
        held = self.carried
        ready = held and self._ready_to_release(self.info())
        aperture = self.target_action[6]
        obs, reward, terminated, truncated, info = super().step(action)
        ready |= self._ready_to_release(info)
        self.release_ready |= held and ready
        increase = max(0., self.target_action[6] - aperture)
        cost = -EARLY_OPEN_COST * increase / MOTION[6] if held and not ready else 0.
        self.premature_open_steps += int(cost < 0.)
        self.last_terms['premature_release'] = cost
        self.episode_return += cost
        info.update(episode_return=self.episode_return, release_ready=self.release_ready,
                    premature_open_steps=self.premature_open_steps)
        return obs, reward + cost, terminated, truncated, info

    def get_state(self):
        state = super().get_state()
        state['height_aligned'] = dict(transport_potential=self.transport_potential,
                                      release_ready=self.release_ready,
                                      premature_open_steps=self.premature_open_steps)
        return state

    def set_state(self, state):
        for name, value in state['height_aligned'].items():
            setattr(self, name, value)
        return super().set_state(state)
