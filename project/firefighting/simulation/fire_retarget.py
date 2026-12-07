"""Practice reaching the next fire while retaining full-scene training."""
import mujoco
import numpy as np

from simulation.fire_layout import RAIL_LIMIT, RAIL_LINES, partition_interval
from simulation.fire_suppression import CeilingFireNozzle, GAMMA

JUNCTIONS = np.array([(x, y) for x in RAIL_LINES[0] for y in RAIL_LINES[1]])


class FireRetargetEnv(CeilingFireNozzle):
    def __init__(self, warm_probability=0., model=None):
        super().__init__(scenario="mixed", model=model)
        self.warm_probability = warm_probability

    def _stations(self):
        stations = []
        for target in self.fire_xy[:self.fire_count]:
            x, y = np.clip(target, -RAIL_LIMIT, RAIL_LIMIT)
            projections = np.vstack([JUNCTIONS,
                                     [[x, line] for line in RAIL_LINES[1]],
                                     [[line, y] for line in RAIL_LINES[0]]])
            visible = []
            for point in projections:
                vector = target - point
                if self.layout is None or partition_interval(
                        np.r_[point, 1.9], np.array([[*vector, 0.]]), self.layout)[0][0] > 1.:
                    visible.append(point)
            stations.append(np.asarray(visible or projections.tolist()))
        return stations

    def _reset_layout(self, seed, options):
        super().reset(seed=seed, options=options)

    def reset(self, *, seed=None, options=None):
        self._reset_layout(seed, options)
        self.retarget_start = bool(self.warm_probability and self.fire_count > 1
                                   and self.np_random.random() < self.warm_probability)
        self.stations = self._stations()
        if self.retarget_start:
            first = int(self.np_random.integers(self.fire_count))
            points = self.stations[first]
            nearest = np.linalg.norm(points - self.fire_xy[first], axis=1).argsort()[:3]
            self.data.mocap_pos[0, :2] = points[self.np_random.choice(nearest)]
            self.intensity[first] = self.heat[first] = 0.
            self.fuel[first] = False
            self.water = float(self.np_random.uniform(7.5, 11.5))
            self.step_count = int(self.np_random.integers(20, 85))
            mujoco.mj_forward(self.model, self.data)
            self.potential = self._aim_potential()
        self.retarget_reference = self._next_fire_potential() if self.retarget_start else None
        return self._observation(), dict(self._info(), retarget_start=self.retarget_start)

    def _next_fire_potential(self):
        current = self.data.mocap_pos[0, :2]
        active = np.flatnonzero(self.intensity.any(axis=1))
        if not len(active):
            return 0.
        travel = min(np.abs(self.stations[i] - current).sum(axis=1).min() for i in active)
        return self._aim_potential() - .55 * min(float(travel), 8.)

    def step(self, action):
        previous = int(self.intensity.any(axis=1).sum())
        obs, _, terminated, truncated, info = super().step(action)
        remaining = info["fires_remaining"]
        terms = info["reward_terms"]
        info["retarget_start"] = self.retarget_start
        if self.fire_count > 1 and remaining < self.fire_count:
            score = self._next_fire_potential()
            if self.retarget_reference is not None:
                # The first fire's disappearance changes the objective discontinuously.
                # A later disappearance is rewarded explicitly, with no aiming jump.
                terms["next_fire_route"] = GAMMA * score - self.retarget_reference if remaining == previous else 0.
                terms["next_fire_progress"] = .5 * (terms["extinguishing"] + terms["spread"])
                terms["next_fire_out"] = 8. * (previous - remaining)
            self.retarget_reference = score
        return obs, sum(terms.values()), terminated, truncated, info

    def get_state(self):
        return dict(super().get_state(), retarget_start=self.retarget_start,
                    retarget_reference=self.retarget_reference)

    def set_state(self, state):
        super().set_state(state)
        self.stations = self._stations()
        self.retarget_start = state["retarget_start"]
        self.retarget_reference = state["retarget_reference"]
