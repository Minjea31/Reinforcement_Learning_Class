"""Shelf curricula that keep useful starts in the training distribution."""

import numpy as np

from simulation.shelf_clear_insertion import ShelfFinalBossEnv


MIXED_STARTS_REWARD_VERSION = 'shelf_mixed_starts_v1'
PICKUP_PATIENCE_STEPS = 900
APPROACH_IMPROVEMENT = .01


class ShelfMixedStartsEnv(ShelfFinalBossEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.catalog or not {'mixed_inside', 'mixed_outside'} <= self.catalog.keys():
            self.close()
            raise ValueError('Mixed starts require a physically verified shelf catalog')

    def _layout(self, seed):
        case = super()._layout(seed)
        if self.split != 'train':
            return case
        if self.stage == 1 and self.level > 0:
            draw = self.np_random.random()
            if draw < .45:
                previous, current = map(np.asarray, case['grip_starts'][self.level-1:self.level+1])
                starts = list(case['grip_starts'])
                self.start_variant = 'previous_distance' if draw < .20 else 'intermediate_distance'
                starts[self.level] = previous if draw < .20 else (previous + current) / 2.
                return dict(case, grip_starts=starts)
        elif self.stage == 2:
            draw = self.np_random.random()
            color = str(case['color'])
            pool = self.catalog['mixed_inside' if self.level == 0 else 'mixed_outside'].get(color, [])
            if draw < (.5 if self.level == 0 else .4) and pool:
                self.start_variant = 'inside' if self.level == 0 else 'outside_aligned'
                held = pool[int(self.np_random.integers(len(pool)))]
                return dict(case, held=[held] * len(case['held']))
            if self.level > 0 and draw < .6:
                self.start_variant = 'previous_held_pose'
                held = case['held'][self.level - 1]
                return dict(case, held=[held] * len(case['held']))
        return case

    def reset(self, *, seed=None, options=None):
        self.start_variant = 'standard'
        self.entry_aligned = False
        self.last_approach_step = 0
        obs, info = super().reset(seed=seed, options=options)
        self.approach_mark = float(self.peaks[0])
        info['start_variant'] = self.start_variant
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if self.stage == 1 and self.split == 'train' and not self.pickup_observed:
            approach = float(self.peaks[0])
            if approach >= self.approach_mark + APPROACH_IMPROVEMENT:
                self.approach_mark = approach
                self.last_approach_step = self.steps
            if not terminated and not truncated and self.steps - self.last_approach_step >= PICKUP_PATIENCE_STEPS:
                truncated = True
                info['pickup_no_progress_timeout'] = True
        if self.stage > 1:
            info['entry_aligned'] = self.entry_aligned
        info['start_variant'] = self.start_variant
        return obs, reward, terminated, truncated, info

    def _placement_terms(self, info, opening, started, touch, terminated):
        self.entry_aligned |= bool(self.carried and not touch and 0. <= opening[0] <= .12
                                   and min(opening[1:]) >= .005)
        return super()._placement_terms(info, opening, started, touch, terminated)

    def get_state(self):
        state = super().get_state()
        state['mixed_starts'] = dict(start_variant=self.start_variant, entry_aligned=self.entry_aligned,
                                    last_approach_step=self.last_approach_step,
                                    approach_mark=self.approach_mark)
        return state

    def set_state(self, state):
        for key, value in state['mixed_starts'].items():
            setattr(self, key, value)
        return super().set_state(state)
