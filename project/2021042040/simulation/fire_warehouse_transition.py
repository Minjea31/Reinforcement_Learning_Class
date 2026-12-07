"""Reward following an intact rail route, re-aiming, and hitting each new fire."""
import gymnasium as gym
import numpy as np

from simulation.fire_warehouse_damaged_rails import WarehouseWideDamagedRailsEnv
from simulation.fire_warehouse_route import APPROACH_METERS


ENV_ID = "WarehouseWideFireTransition-v0"
STAGES = ("transition_pair", "transition_three", "warehouse_route")
FULL_SCENARIO = STAGES[-1]


class NextFireTransitionReward:
    """Add signed retargeting progress to a warehouse with a rail network."""
    distance_weight = .65
    aim_weight = 2.
    hit_litres = .10
    hit_reward = .50
    # The warehouse spray model removes 1.65 intensity units per effective litre.
    suppression_per_litre = 1.65
    _step_jets = None

    def reset(self, *, seed=None, options=None):
        self.next_fire_litres = {}
        self.next_fire_hits = set()
        self.previous_target_preview = 0.
        return super().reset(seed=seed, options=options)

    def _prepare_fire_geometry(self):
        super()._prepare_fire_geometry()
        position = self.data.mocap_pos[0, :2]
        self.reachable_stations = [
            points[np.isfinite(self._routes(position, points)[0])] for points in self.stations
        ]

    def _station_route(self, rail):
        if self.first_fire_seconds is None:
            return super()._station_route(rail)
        candidates = self.reachable_stations[self.target]
        distances, waypoints = self._routes(rail, candidates)
        nearest = distances.argmin()
        station = candidates[nearest]
        self.shooting_stations[self.target] = station
        return station, float(distances[nearest]), waypoints[nearest]

    def _jet(self, pressure):
        if self._step_jets is None:
            return super()._jet(pressure)
        # The nozzle and obstacles stay fixed after the physics step. Reuse
        # each trajectory for global and target-specific spray previews.
        if pressure not in self._step_jets:
            self._step_jets[pressure] = super()._jet(pressure)
        return self._step_jets[pressure]

    def _target_preview(self):
        if self.route_error > APPROACH_METERS:
            return 0.
        points = self.patch_xy[self.target, self.intensity[self.target] > 0.]
        return float(self._preview(points).max()) if len(points) else 0.

    def _reaim_bonus(self, target):
        if self.first_fire_seconds is None:
            return super()._reaim_bonus(target)
        self.blocked_spray_streak = self.blocked_spray_streak + 1 if self.spray_gated else 0
        self.reaim_anchor = None
        return 0.

    def _apply_spray(self, water, trajectory):
        target = self.target
        before = self.intensity[target].sum()
        super()._apply_spray(water, trajectory)
        if self.first_fire_seconds is not None and target not in self.next_fire_hits:
            effective = max(0., float(before - self.intensity[target].sum())) / self.suppression_per_litre
            self.next_fire_litres[target] = self.next_fire_litres.get(target, 0.) + effective

    def _info(self, terms=None, reason=None):
        return dict(super()._info(terms, reason), next_fire_hits=len(self.next_fire_hits))

    def step(self, action):
        self._step_jets = {}
        try:
            return self._step_transition(action)
        finally:
            self._step_jets = None

    def _step_transition(self, action):
        followup = self.first_fire_seconds is not None
        target = self.target
        distance = self.route_error
        obs, _, terminated, truncated, info = super().step(action)
        terms = info["reward_terms"]
        terms["next_fire_hit"] = 0.

        if followup:
            terms["rail_approach"] = terms["nozzle_aim"] = 0.
            if self.next_fire_litres.get(target, 0.) >= self.hit_litres and target not in self.next_fire_hits:
                self.next_fire_hits.add(target)
                terms["next_fire_hit"] = self.hit_reward
        elif self.first_fire_seconds is not None and not terminated:
            # The first fire was extinguished this step. Recompute the initial
            # station and observation for the next target before the policy acts.
            self.potential = self._aim_potential()
            self.best_route = self.route_error
            self.best_aim = self._initial_aim_record()
            obs = self._observation()

        if self.first_fire_seconds is not None and not terminated:
            preview = self._target_preview()
            if followup and target == self.target:
                terms["rail_approach"] = self.distance_weight * (distance - self.route_error)
                terms["nozzle_aim"] = self.aim_weight * (preview - self.previous_target_preview)
            self.previous_target_preview = preview
        info = self._info(terms, info["termination_reason"])
        return obs, sum(terms.values()), terminated, truncated, info

    def get_state(self):
        return dict(super().get_state(), next_fire_hits=tuple(sorted(self.next_fire_hits)),
                    next_fire_litres=self.next_fire_litres.copy(), previous_target_preview=self.previous_target_preview)

    def set_state(self, state):
        self.first_fire_seconds = state["first_fire_seconds"]
        self.next_fire_hits = set(state["next_fire_hits"])
        self.next_fire_litres = state["next_fire_litres"].copy()
        self.previous_target_preview = state["previous_target_preview"]
        super().set_state(state)


class WarehouseWideFireTransitionEnv(NextFireTransitionReward, WarehouseWideDamagedRailsEnv):
    def __init__(self, scenario=FULL_SCENARIO, render_mode=None):
        if scenario not in STAGES:
            raise ValueError("Unknown fire transition scenario")
        super().__init__(FULL_SCENARIO, render_mode)
        self.scenario = scenario

    def _initial_layout(self, options):
        first, count, racks, radius = super()._initial_layout(dict(options, route_case=FULL_SCENARIO))
        if self.scenario == STAGES[0]:
            return first, 2, min(racks, 4), radius
        if self.scenario == STAGES[1]:
            return first, 3, min(racks, 7), radius
        if "fire_count" not in options:
            count = int(self.np_random.integers(1, 6))
        return first, count, racks, radius

    def validation_options(self, episode):
        if self.scenario == STAGES[0]:
            return dict(fire_count=2, obstacle_count=4 if episode % 2 else 0)
        if self.scenario == STAGES[1]:
            return dict(fire_count=3, obstacle_count=6 if episode % 2 else 0)
        return super().validation_options(episode)

    def reset(self, *, seed=None, options=None):
        self.max_damage = STAGES.index(self.scenario) + 1
        return super().reset(seed=seed, options=options)


gym.register(ENV_ID, entry_point=WarehouseWideFireTransitionEnv)
