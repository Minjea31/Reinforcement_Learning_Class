"""Learn to reach a shooting station, aim, and then extinguish each fire."""
import gymnasium as gym
import numpy as np

from simulation.fire_layout import rail_routes
from simulation.fire_warehouse import FIRE_GROUPS, PARTS, RAIL_END, RAIL_POINTS, ROOM, SITES, SLOTS, WarehouseFireEnv

ENV_ID = "WarehouseRouteFireNozzle-v0"
ROUTE_STAGES = ("near_route", "short_route", "long_route", "blocked_route", "warehouse_route")
DISTANCE_BANDS = dict(zip(ROUTE_STAGES, ((.5, 1.5), (1.5, 3.), (3., 5.), (1.5, 6.))))
APPROACH_METERS = 1.25
MAX_AIM_ERROR = 2.
EXTRA_OBSERVATIONS = 8
CENTRAL_STARTS = RAIL_POINTS[(abs(RAIL_POINTS) <= [6.5, 5.5]).all(axis=1)]
CENTRAL_SLOTS = SLOTS[(abs(SLOTS) <= [4., 3.]).all(axis=1)]


class WarehouseRouteFireEnv(WarehouseFireEnv):
    def __init__(self, scenario=ROUTE_STAGES[-1], render_mode=None):
        if scenario not in (*ROUTE_STAGES, "route_mix"):
            raise ValueError("Unknown route scenario")
        super().__init__(render_mode=render_mode)
        self.scenario = self.layout_scenario = scenario
        self.observation_space = gym.spaces.Box(
            -1., 1., (self.observation_space.shape[0] + EXTRA_OBSERVATIONS,), np.float32
        )

    def validation_options(self, episode):
        if self.scenario in ("route_mix", ROUTE_STAGES[-1]):
            return dict(super().validation_options(episode), route_case=ROUTE_STAGES[-1])
        if self.scenario == "blocked_route":
            return dict(fire_count=1, obstacle_count=4 + (episode - 1) % 4)
        return dict(fire_count=1, obstacle_count=0)

    def reset(self, *, seed=None, options=None):
        self.first_fire_seconds = None
        observation, info = super().reset(seed=seed, options=options)
        self.best_route = self.route_error
        self.best_aim = self._initial_aim_record()
        return observation, info

    def _initial_layout(self, options):
        self.layout_scenario = options.get("route_case", self.scenario)
        if self.layout_scenario == "route_mix":
            self.layout_scenario = str(self.np_random.choice(ROUTE_STAGES, p=(.25, .20, .15, .15, .25)))
        if self.layout_scenario == ROUTE_STAGES[-1]:
            first, _, racks, radius = super()._initial_layout(options)
            return first, int(self.np_random.integers(2, FIRE_GROUPS + 1)), racks, radius
        obstructed = self.layout_scenario == "blocked_route"
        if obstructed:
            self.screen_slot = CENTRAL_SLOTS[self.np_random.integers(len(CENTRAL_SLOTS))]
            direction = np.eye(2)[self.np_random.integers(2)] * self.np_random.choice([-1., 1.])
            start_position = self.screen_slot + 2.45 * direction
            allowed = RAIL_POINTS[np.linalg.norm(RAIL_POINTS - self.screen_slot, axis=1) >= 2.]
            first = allowed[np.argmin(np.linalg.norm(allowed - start_position, axis=1))]
            away = self.screen_slot - first
            self.screen_goal = self.screen_slot + 2.05 * away / np.linalg.norm(away)
        else:
            first = CENTRAL_STARTS[int(self.np_random.integers(len(CENTRAL_STARTS)))]
        return first, 1, int(self.np_random.integers(4, 8)) if obstructed else 0, 1.2 if obstructed else .6

    def _obstacle_candidates(self, count):
        if self.layout_scenario != "blocked_route" or not count:
            return super()._obstacle_candidates(count)
        valid = (SLOTS != self.screen_slot).any(axis=1) & (np.linalg.norm(SLOTS - self.screen_goal, axis=1) > 2.35)
        locations = self.np_random.permutation(SLOTS[valid])
        kinds = self.np_random.choice(len(PARTS) - 1, count - 1, replace=False)
        return np.vstack((self.screen_slot, locations)), np.r_[len(PARTS) - 1, kinds]

    def _initial_fires(self, first, radius, options):
        if self.layout_scenario == ROUTE_STAGES[-1]:
            super()._initial_fires(first, radius, options)
            self.hidden_fire = bool((~self._visible(first[None, :], self.fire_xy[:self.fire_count])).any())
            return
        low, high = DISTANCE_BANDS[self.layout_scenario]
        sites = SITES + self.np_random.uniform(-.12, .12, SITES.shape)
        if self.layout_scenario == "blocked_route" and self.footprints:
            center = self.footprints[0][0]
            away = center - first
            away = away / np.linalg.norm(away)
            extension = center + np.linspace(1.25, 2.75, 19)[:, None] * away
            sites = np.concatenate((sites, extension))
        distance = np.linalg.norm(sites - first, axis=1)
        sites = sites[(distance >= low) & (distance <= high) & (abs(sites) <= ROOM - .40).all(axis=1)
                      & self._clear_positions(sites, self.footprints, .85)]
        sites = self.np_random.permutation(sites)
        visibility = self._visible(first[None, :], sites)
        if self.layout_scenario == "blocked_route":
            order = np.argsort(visibility, kind="stable")
        else:
            order = np.arange(len(sites))
        for index in order:
            if len(self._workable_stations(sites[index])):
                self.fire_xy[0] = sites[index]
                self.hidden_fire = not visibility[index]
                return
        raise ValueError("Could not place a reachable fire within the route distance band")

    def _prepare_fire_geometry(self):
        super()._prepare_fire_geometry()
        self.shooting_stations = np.array([points[0] for points in self.stations])

    def _routes(self, position, destinations):
        return rail_routes(position, destinations, self.rail_lines)

    def _next_target(self):
        active = np.flatnonzero(self.intensity.any(axis=1))
        if not len(active):
            return 0
        distances, _ = self._routes(self.data.mocap_pos[0, :2], self.shooting_stations[active])
        return int(active[np.argmin(distances)])

    def _station_route(self, rail):
        station = self.shooting_stations[self.target]
        distances, waypoints = self._routes(rail, station)
        return station, float(distances[0]), waypoints[0]

    def _aim_potential(self):
        active = self.intensity[self.target] > 0
        self.station_delta = np.zeros(2)
        self.waypoint_delta = np.zeros(2)
        self.aim_delta = np.zeros(2)
        self.route_error = self.aim_error = 0.
        self.shot_clear = False
        if active.any():
            rail = self.data.mocap_pos[0, :2]
            station, self.route_error, waypoint = self._station_route(rail)
            self.station_delta = station - rail
            self.waypoint_delta = waypoint - rail
            origin, velocities, times, floor = self._jet(.76)
            landing = origin[:2] + velocities[0, :2] * times[0]
            patches = self.patch_xy[self.target, active]
            delta = patches - landing
            nearest = np.argmin(np.linalg.norm(delta, axis=1))
            self.aim_delta = delta[nearest]
            self.shot_clear = bool(floor[0])
            self.aim_error = float(np.linalg.norm(self.aim_delta)) if self.shot_clear else MAX_AIM_ERROR
        return 0.

    def _initial_aim_record(self):
        return min(self.aim_error, MAX_AIM_ERROR) if self.route_error <= APPROACH_METERS else MAX_AIM_ERROR

    def _observation(self):
        base = super()._observation()
        extra = [*(self.waypoint_delta / 3.), *(self.station_delta / (2 * RAIL_END)),
                 *(self.aim_delta / 3.), self.route_error / (2 * RAIL_END.sum()), float(self.shot_clear)]
        return np.concatenate((base, np.clip(extra, -1., 1.).astype(np.float32)))

    def _info(self, terms=None, reason=None):
        used = self.capacity - self.water
        return dict(super()._info(terms, reason), first_fire_seconds=self.first_fire_seconds,
                    water_hit_rate=float(np.clip(1. - self.missed_water / used, 0., 1.)) if used > 0. else None,
                    route_distance=self.route_error, aim_error=self.aim_error,
                    route_layout=ROUTE_STAGES.index(self.layout_scenario) + 1)

    def step(self, action):
        target = self.target
        obs, _, terminated, truncated, info = super().step(action)
        terms = info["reward_terms"]
        terms["rail_approach"] = terms["nozzle_aim"] = 0.
        if self.first_fire_seconds is None and info["fires_remaining"] < self.fire_count:
            self.first_fire_seconds = self.step_count * self.dt
        if terminated:
            self._aim_potential()
            obs = self._observation()
        elif self.target != target:
            self.best_route = self.route_error
            self.best_aim = self._initial_aim_record()
        else:
            if self.route_error < self.best_route:
                terms["rail_approach"] = .65 * (self.best_route - self.route_error)
                self.best_route = self.route_error
            if self.route_error <= APPROACH_METERS and self.shot_clear and self.aim_error < self.best_aim:
                terms["nozzle_aim"] = 1.2 * (self.best_aim - self.aim_error)
                self.best_aim = self.aim_error
        return obs, sum(terms.values()), terminated, truncated, self._info(terms, info["termination_reason"])

    def get_state(self):
        return dict(super().get_state(), layout_scenario=self.layout_scenario, best_route=self.best_route,
                    best_aim=self.best_aim, first_fire_seconds=self.first_fire_seconds)

    def set_state(self, state):
        super().set_state(state)
        self.layout_scenario = state["layout_scenario"]
        self.best_route = state["best_route"]
        self.best_aim = state["best_aim"]
        self.first_fire_seconds = state["first_fire_seconds"]
        self._aim_potential()


gym.register(ENV_ID, entry_point=WarehouseRouteFireEnv)
