"""Observations of water coverage at three nozzle pressures."""
import gymnasium as gym
import numpy as np

from simulation.fire_layout import ROOM_HEIGHT
from simulation.fire_suppression import JET_WEIGHT
from simulation.fire_warehouse_route import ROUTE_STAGES, WarehouseRouteFireEnv

ENV_ID = "WarehouseSprayPreview-v0"
CONSERVATION_ENV_ID = "WarehouseWaterConservation-v0"
MISS_PENALTY_ENV_ID = "WarehouseMissPenalty-v0"
SPRAY_GATE_ENV_ID = "WarehouseSprayGate-v0"
OBSTACLE_PENALTY_ENV_ID = "WarehouseObstaclePenalty-v0"
REAIM_ENV_ID = "WarehouseSprayReaim-v0"
PRESSURES = (.25, .60, 1.)


class WarehouseSprayPreviewEnv(WarehouseRouteFireEnv):
    ceiling_water_cost = .20

    def __init__(self, scenario=ROUTE_STAGES[-1], render_mode=None):
        super().__init__(scenario, render_mode)
        self.observation_space = gym.spaces.Box(
            -1., 1., (self.observation_space.shape[0] + len(PRESSURES),), np.float32
        )

    def _preview(self, active=None):
        if active is None:
            active = self.patch_xy[self.intensity > 0.]
        result = np.zeros(len(PRESSURES), dtype=np.float32)
        if len(active) and self.water > 0.:
            max_pressure = self.water / (self.rate * self.dt)
            for i, pressure in enumerate(PRESSURES):
                trajectory = self._jet(min(pressure, max_pressure))
                result[i] = self._estimated_hit_rate(trajectory, active)
        return result

    def _estimated_hit_rate(self, trajectory, active):
        proximity = self._spray_proximity(trajectory, active)
        return float(np.clip(JET_WEIGHT @ np.minimum(1., proximity.sum(axis=1)), 0., 1.))

    def _observation(self):
        base = super()._observation()
        self.predicted_hit_rates = self._preview()
        return np.concatenate((base, self.predicted_hit_rates))

    def _info(self, terms=None, reason=None):
        return dict(super()._info(terms, reason), predicted_hit_rates=self.predicted_hit_rates.tolist(),
                    ceiling_water=self.ceiling_water)

    def reset(self, *, seed=None, options=None):
        self.ceiling_water = 0.
        return super().reset(seed=seed, options=options)

    def _apply_spray(self, water, trajectory):
        super()._apply_spray(water, trajectory)
        origin, velocity, flight, floor = trajectory
        vertical = velocity[:, 2]
        gravity = -self.model.opt.gravity[2]
        height = origin[2] + vertical * flight - .5 * gravity * flight**2
        ceiling = (~floor & (vertical > 0.) & (vertical - gravity * flight >= -1e-8)
                   & np.isclose(height, ROOM_HEIGHT, rtol=0., atol=1e-7))
        self._record_spray_impacts(water, floor, ceiling)

    def _record_spray_impacts(self, water, floor, ceiling):
        self.ceiling_water += float(water * JET_WEIGHT[ceiling].sum())

    def step(self, action):
        before = self.ceiling_water
        obs, _, terminated, truncated, info = super().step(action)
        info["reward_terms"]["ceiling_water"] = -self.ceiling_water_cost * (self.ceiling_water - before)
        return obs, sum(info["reward_terms"].values()), terminated, truncated, info

    def get_state(self):
        return dict(super().get_state(), ceiling_water=self.ceiling_water)

    def set_state(self, state):
        super().set_state(state)
        self.predicted_hit_rates = self._preview()
        self.ceiling_water = state.get("ceiling_water", 0.)


class WarehouseWaterConservationEnv(WarehouseSprayPreviewEnv):
    missed_water_cost = .30
    ceiling_water_cost = .40


class WarehouseMissPenaltyEnv(WarehouseWaterConservationEnv):
    missed_water_cost = .35


class WarehouseSprayGateEnv(WarehouseWaterConservationEnv):
    spray_gate_min = .10

    def reset(self, *, seed=None, options=None):
        self.blocked_spray_water = 0.
        self.spray_gated = False
        return super().reset(seed=seed, options=options)

    def _spray(self, water, fire_active):
        self.spray_gated = False
        if not water or not fire_active:
            return super()._spray(water, fire_active)
        pressure = water / (self.rate * self.dt)
        trajectory = self._jet(pressure)
        active = self.patch_xy[self.intensity > 0.]
        if self._estimated_hit_rate(trajectory, active) < self.spray_gate_min:
            self.blocked_spray_water += water
            self.spray_gated = True
            return super()._spray(0., fire_active)
        self.water -= water
        self.pressure = pressure
        self._apply_spray(water, trajectory)
        return water

    def _info(self, terms=None, reason=None):
        return dict(super()._info(terms, reason), blocked_spray_water=self.blocked_spray_water,
                    spray_gated=self.spray_gated)

    def get_state(self):
        return dict(super().get_state(), blocked_spray_water=self.blocked_spray_water, spray_gated=self.spray_gated)

    def set_state(self, state):
        super().set_state(state)
        self.blocked_spray_water = state.get("blocked_spray_water", 0.)
        self.spray_gated = state.get("spray_gated", False)


class WarehouseObstaclePenaltyEnv(WarehouseSprayGateEnv):
    obstacle_water_cost = .20

    def reset(self, *, seed=None, options=None):
        self.obstacle_water = 0.
        return super().reset(seed=seed, options=options)

    def _record_spray_impacts(self, water, floor, ceiling):
        super()._record_spray_impacts(water, floor, ceiling)
        # The remaining first impacts in the warehouse are side walls and racks.
        self.obstacle_water += float(water * JET_WEIGHT[~floor & ~ceiling].sum())

    def _info(self, terms=None, reason=None):
        return dict(super()._info(terms, reason), obstacle_water=self.obstacle_water)

    def step(self, action):
        before = self.obstacle_water
        obs, _, terminated, truncated, info = super().step(action)
        info["reward_terms"]["obstacle_water"] = -self.obstacle_water_cost * (self.obstacle_water - before)
        return obs, sum(info["reward_terms"].values()), terminated, truncated, info

    def get_state(self):
        return dict(super().get_state(), obstacle_water=self.obstacle_water)

    def set_state(self, state):
        super().set_state(state)
        self.obstacle_water = state.get("obstacle_water", 0.)


class WarehouseSprayReaimEnv(WarehouseSprayGateEnv):
    reaim_reward = .75
    reaim_blocked_steps = 10
    reaim_min_travel = .25

    def reset(self, *, seed=None, options=None):
        self.blocked_spray_streak = 0
        self.reaim_anchor = None
        self.reaimed_targets = set()
        return super().reset(seed=seed, options=options)

    def _target_can_be_sprayed(self, target):
        if self.predicted_hit_rates.max() < self.spray_gate_min:
            return False
        active = self.patch_xy[target, self.intensity[target] > 0.]
        return self._preview(active).max() >= self.spray_gate_min

    def _reaim_bonus(self, target):
        self.blocked_spray_streak = self.blocked_spray_streak + 1 if self.spray_gated else 0
        if target in self.reaimed_targets:
            return 0.
        rail = self.data.mocap_pos[0, :2]
        if self.reaim_anchor is None:
            # Periodically check whether a different pressure could already hit this target.
            if (self.blocked_spray_streak and self.blocked_spray_streak % self.reaim_blocked_steps == 0
                    and not self._target_can_be_sprayed(target)):
                self.reaim_anchor = rail.copy()
            return 0.
        if np.linalg.norm(rail - self.reaim_anchor) < self.reaim_min_travel or not self._target_can_be_sprayed(target):
            return 0.
        self.reaimed_targets.add(target)
        self.reaim_anchor = None
        return self.reaim_reward

    def _info(self, terms=None, reason=None):
        return dict(super()._info(terms, reason), blocked_spray_streak=self.blocked_spray_streak,
                    reaim_recoveries=len(self.reaimed_targets))

    def step(self, action):
        target = self.target
        obs, _, terminated, truncated, info = super().step(action)
        bonus = 0.
        if terminated or truncated or target != self.target:
            self.blocked_spray_streak = 0
            self.reaim_anchor = None
        else:
            bonus = self._reaim_bonus(target)
        info.update(blocked_spray_streak=self.blocked_spray_streak, reaim_recoveries=len(self.reaimed_targets))
        info["reward_terms"]["spray_recovery"] = bonus
        return obs, sum(info["reward_terms"].values()), terminated, truncated, info

    def get_state(self):
        return dict(super().get_state(), blocked_spray_streak=self.blocked_spray_streak,
                    reaim_anchor=None if self.reaim_anchor is None else self.reaim_anchor.copy(),
                    reaimed_targets=tuple(sorted(self.reaimed_targets)))

    def set_state(self, state):
        super().set_state(state)
        self.blocked_spray_streak = state.get("blocked_spray_streak", 0)
        anchor = state.get("reaim_anchor")
        self.reaim_anchor = None if anchor is None else anchor.copy()
        self.reaimed_targets = set(state.get("reaimed_targets", ()))


gym.register(ENV_ID, entry_point=WarehouseSprayPreviewEnv)
gym.register(CONSERVATION_ENV_ID, entry_point=WarehouseWaterConservationEnv)
gym.register(MISS_PENALTY_ENV_ID, entry_point=WarehouseMissPenaltyEnv)
gym.register(SPRAY_GATE_ENV_ID, entry_point=WarehouseSprayGateEnv)
gym.register(OBSTACLE_PENALTY_ENV_ID, entry_point=WarehouseObstaclePenaltyEnv)
gym.register(REAIM_ENV_ID, entry_point=WarehouseSprayReaimEnv)
