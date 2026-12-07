"""Warehouse firefighting with impassable gaps in the ceiling rails."""
from collections import deque
from functools import lru_cache

import gymnasium as gym
import mujoco
import numpy as np

from simulation.fire_warehouse import JUNCTIONS, LINES, RAIL_END
from simulation.fire_warehouse_spray_preview import WarehouseSprayReaimEnv


ENV_ID = "WarehouseDamagedRails-v0"
WIDE_ENV_ID = "WarehouseWideDamagedRails-v0"
RECOVERY_ENV_ID = "WarehouseWideRailRecovery-v0"
GAP_HALF = .35
TOL = 1e-7
# Each gap is (travel axis, transverse coordinate, lower limit, upper limit).
SEGMENT_BREAKS = tuple(((axis, line, middle - GAP_HALF, middle + GAP_HALF),)
                       for axis in (0, 1) for line in LINES[1 - axis]
                       for middle in (LINES[axis][:-1] + LINES[axis][1:]) / 2.)
JUNCTION_BREAKS = tuple(((0, y, x - GAP_HALF, x + GAP_HALF), (1, x, y - GAP_HALF, y + GAP_HALF))
                        for x, y in JUNCTIONS)
BREAKS = SEGMENT_BREAKS + JUNCTION_BREAKS


class RailNetwork:
    def __init__(self, damage_ids, gap_width_m=2 * GAP_HALF):
        extra_half = gap_width_m / 2. - GAP_HALF
        self.gaps = tuple((axis, line, lo - extra_half, hi + extra_half)
                          for item in damage_ids for axis, line, lo, hi in BREAKS[item])
        sections = []
        for axis in (0, 1):
            for line in LINES[1 - axis]:
                start = -RAIL_END[axis]
                for lo, hi in sorted((lo, hi) for a, fixed, lo, hi in self.gaps if (a, fixed) == (axis, line)):
                    if lo > start:
                        sections.append((axis, line, start, lo))
                    start = max(start, hi)
                sections.append((axis, line, start, RAIL_END[axis]))
        self.sections = np.asarray(sections)
        self.axes = self.sections[:, 0].astype(int)
        self.junction_sections = self._membership(JUNCTIONS)
        shared = self.junction_sections @ self.junction_sections.T
        lengths = abs(JUNCTIONS[:, None] - JUNCTIONS).sum(axis=2)
        self.distances = np.where(shared, lengths, np.inf)
        self.next_junction = np.broadcast_to(np.arange(len(JUNCTIONS)), shared.shape).copy()
        for i in range(len(JUNCTIONS)):
            through = self.distances[:, i, None] + self.distances[i, :]
            shorter = through < self.distances
            self.next_junction = np.where(shorter, self.next_junction[:, i, None], self.next_junction)
            self.distances = np.minimum(self.distances, through)

    def _membership(self, points):
        along = points[:, self.axes]
        across = points[:, 1 - self.axes]
        return ((abs(across - self.sections[:, 1]) < TOL) & (along >= self.sections[:, 2] - TOL)
                & (along <= self.sections[:, 3] + TOL))

    def routes(self, start, destinations):
        destinations = np.atleast_2d(destinations)
        source_section = self._membership(start[None, :])[0]
        target_sections = self._membership(destinations)
        source_attach = np.where(self.junction_sections @ source_section, abs(JUNCTIONS - start).sum(axis=1), np.inf)
        via = source_attach[:, None] + self.distances
        enter = via.argmin(axis=0)
        target_attach = np.where(target_sections @ self.junction_sections.T,
                                 abs(destinations[:, None] - JUNCTIONS).sum(axis=2), np.inf)
        via_target = target_attach + via.min(axis=0)
        exit_at = via_target.argmin(axis=1)
        distances = via_target[np.arange(len(destinations)), exit_at]
        first = enter[exit_at]
        waypoints = JUNCTIONS[first].copy()
        at_first = source_attach[first] < TOL
        waypoints[at_first] = JUNCTIONS[self.next_junction[first[at_first], exit_at[at_first]]]
        direct = target_sections @ source_section
        direct_distance = abs(destinations - start).sum(axis=1)
        use_direct = direct & (direct_distance <= distances + TOL)
        waypoints[use_direct] = destinations[use_direct]
        distances[use_direct] = direct_distance[use_direct]
        return distances, waypoints

    def clamp_move(self, start, arrival):
        delta = arrival - start
        axis = int(abs(delta[1]) > abs(delta[0]))
        if abs(delta[axis]) < TOL:
            return arrival, False
        section = self.sections[self._membership(start[None, :])[0] & (self.axes == axis)]
        if len(section) == 0:
            raise ValueError("The carriage must start on intact rail")
        clipped = float(np.clip(arrival[axis], *section[0, 2:]))
        blocked = bool(abs(clipped - arrival[axis]) > TOL)
        arrival[axis] = clipped
        return arrival, blocked


rail_network = lru_cache(maxsize=128)(RailNetwork)


class WarehouseDamagedRailsEnv(WarehouseSprayReaimEnv):
    damage_cost = .15
    max_damage = 2
    gap_width_m = 2 * GAP_HALF
    damage_observations = len(BREAKS)

    def __init__(self, scenario="route_mix", render_mode=None):
        super().__init__(scenario, render_mode)
        for axis in ('x', 'y'):
            for i in range(len(LINES[0])):
                self.model.geom(f"warehouse_rail_{axis}_{i}").rgba[3] = 0.
        self.observation_space = gym.spaces.Box(
            -1., 1., (self.observation_space.shape[0] + self.damage_observations,), np.float32)

    def reset(self, *, seed=None, options=None):
        self.damage_ids = None
        self.damage_hits = 0
        self.damage_hit = False
        return super().reset(seed=seed, options=options)

    def _prepare_fire_geometry(self):
        super()._prepare_fire_geometry()
        start = self.data.mocap_pos[0, :2]
        stations = np.concatenate(self.stations)
        splits = np.cumsum([len(points) for points in self.stations])[:-1]
        if self.damage_ids is None:
            count = int(self.np_random.integers(1, self.max_damage + 1))
            candidates = [tuple(sorted(self.np_random.choice(len(BREAKS), size, replace=False)))
                          for size in range(count, 1, -1) for _ in range(16)]
            candidates.extend((i,) for i in self.np_random.permutation(len(BREAKS)))
        else:
            candidates = [self.damage_ids]
        for ids in candidates:
            network = rail_network(ids, self.gap_width_m)
            reachable = np.isfinite(network.routes(start, stations)[0])
            available = [points[ok] for points, ok in zip(self.stations, np.split(reachable, splits), strict=True)]
            if all(len(points) for points in available):
                self.damage_ids, self.network = ids, network
                self.shooting_stations = np.asarray([points[0] for points in available])
                self.damage_mask = np.zeros(self.damage_observations, dtype=np.float32)
                self.damage_mask[list(ids)] = 1.
                return
        raise ValueError("Rail damage leaves a fire without a reachable station")

    def _routes(self, position, destinations):
        return self.network.routes(position, destinations)

    def _move_rail(self, start, command):
        arrival, wrong_rail = super()._move_rail(start, command)
        arrival, self.damage_hit = self.network.clamp_move(start, arrival)
        self.damage_hits += int(self.damage_hit)
        return arrival, wrong_rail

    def _observation(self):
        return np.concatenate((super()._observation(), self.damage_mask))

    def _info(self, terms=None, reason=None):
        return dict(super()._info(terms, reason), rail_breaks=len(self.damage_ids),
                    rail_break_attempts=self.damage_hits, rail_break_attempt=self.damage_hit)

    def step(self, action):
        obs, _, terminated, truncated, info = super().step(action)
        info["reward_terms"]["damaged_rail"] = -self.damage_cost * self.damage_hit
        return obs, sum(info["reward_terms"].values()), terminated, truncated, info

    def get_state(self):
        return dict(super().get_state(), damage_ids=self.damage_ids,
                    damage_hits=self.damage_hits, damage_hit=self.damage_hit)

    def set_state(self, state):
        self.damage_ids = state.get("damage_ids", ())
        self.damage_hits = state.get("damage_hits", 0)
        self.damage_hit = bool(state.get("damage_hit", False))
        super().set_state(state)

    def view_scene(self):
        return dict(super().view_scene(), rail_sections=self.network.sections.round(4).tolist(),
                    rail_gaps=self.network.gaps)

    def draw(self, scene):
        super().draw(scene)
        for intervals, color, marker in ((self.network.sections, [.67, .73, .79, 1.], False),
                                         (self.network.gaps, [1., .28, .1, 1.], True)):
            for axis, line, lo, hi in intervals:
                axis = int(axis)
                pos, size = np.full(3, line), np.full(3, .052)
                pos[2] = 3.2
                if not marker:
                    pos[axis], size[axis] = (lo + hi) / 2., (hi - lo) / 2.
                    self._geom(scene, mujoco.mjtGeom.mjGEOM_BOX, size, pos, color)
                else:
                    for edge in (lo, hi):
                        pos[axis] = edge
                        self._geom(scene, mujoco.mjtGeom.mjGEOM_BOX, [.073] * 3, pos, color)


class WarehouseWideDamagedRailsEnv(WarehouseDamagedRailsEnv):
    max_damage = 3
    gap_width_m = 1.4


class WarehouseWideRailRecoveryEnv(WarehouseWideDamagedRailsEnv):
    recovery_window = 10
    recovery_blocked_steps = 8
    recovery_min_distance = .25
    rail_recovery_reward = .25
    hit_recovery_reward = .50

    def reset(self, *, seed=None, options=None):
        self.recovery_blocks = deque(maxlen=self.recovery_window)
        self.recovery_distance = None
        self.routed_targets = set()
        return super().reset(seed=seed, options=options)

    def _reaim_bonus(self, target):
        self.blocked_spray_streak = self.blocked_spray_streak + 1 if self.spray_gated else 0
        return 0.

    def _apply_spray(self, water, trajectory):
        before = self.intensity[self.target].sum()
        super()._apply_spray(water, trajectory)
        self.recovery_hit = before - self.intensity[self.target].sum() > 1e-8

    def _info(self, terms=None, reason=None):
        return dict(super()._info(terms, reason), rail_recoveries=len(self.routed_targets))

    def step(self, action):
        target = self.target
        start = self.data.mocap_pos[0, :2].copy()
        self.recovery_hit = False
        obs, _, terminated, truncated, info = super().step(action)
        terms = info["reward_terms"]
        terms["rail_recovery"] = 0.
        if self.recovery_distance is not None and self.recovery_hit and target not in self.reaimed_targets:
            self.reaimed_targets.add(target)
            terms["spray_recovery"] = self.hit_recovery_reward

        if terminated or truncated or target != self.target:
            self.recovery_blocks.clear()
            self.recovery_distance = None
        else:
            moved = np.linalg.norm(self.data.mocap_pos[0, :2] - start)
            blocked = self.damage_hit or self.spray_gated or (terms["wrong_rail"] < 0. and moved < .02)
            self.recovery_blocks.append(blocked)
            if self.recovery_distance is None:
                if (len(self.recovery_blocks) == self.recovery_window
                        and sum(self.recovery_blocks) >= self.recovery_blocked_steps
                        and not self._target_can_be_sprayed(target)):
                    self.recovery_distance = self.route_error
            elif (target not in self.routed_targets and moved > TOL
                  and self.recovery_distance - self.route_error >= self.recovery_min_distance):
                self.routed_targets.add(target)
                terms["rail_recovery"] = self.rail_recovery_reward
        info.update(rail_recoveries=len(self.routed_targets), reaim_recoveries=len(self.reaimed_targets))
        return obs, sum(terms.values()), terminated, truncated, info

    def get_state(self):
        return dict(super().get_state(), recovery_blocks=tuple(self.recovery_blocks),
                    recovery_distance=self.recovery_distance, routed_targets=tuple(sorted(self.routed_targets)))

    def set_state(self, state):
        self.recovery_blocks = deque(state["recovery_blocks"], maxlen=self.recovery_window)
        self.recovery_distance = state["recovery_distance"]
        self.routed_targets = set(state["routed_targets"])
        super().set_state(state)


gym.register(ENV_ID, entry_point=WarehouseDamagedRailsEnv)
gym.register(WIDE_ENV_ID, entry_point=WarehouseWideDamagedRailsEnv)
gym.register(RECOVERY_ENV_ID, entry_point=WarehouseWideRailRecoveryEnv)
