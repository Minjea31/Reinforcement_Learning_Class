"""The same warehouse task with obstacle presence and rail damage varied independently."""
from simulation.fire_suppression import JET_WEIGHT
from simulation.fire_warehouse_damaged_rails import WarehouseWideDamagedRailsEnv, WarehouseWideRailRecoveryEnv
from simulation.fire_warehouse_route import ROUTE_STAGES
from simulation.fire_warehouse_transition import NextFireTransitionReward


FULL_SCENARIO = ROUTE_STAGES[-1]
DOMAIN_LABELS = {
    "open_intact": "Open / intact",
    "open_damaged": "Open / damaged",
    "obstacles_intact": "Obstacles / intact",
    "obstacles_damaged": "Obstacles / damaged",
}


class WarehouseAblationDomains:
    """Share the four layouts and diagnostic counters across reward variants."""
    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        self.obstacle_water = 0.
        self.blocked_steps = self.longest_blocked_run = self.blocked_run = 0
        for _ in range(16):
            try:
                return super().reset(seed=seed, options=options)
            except ValueError as error:
                if not str(error).startswith(("Could not place ", "Rail damage leaves ")):
                    raise
                placement_error = error
                seed = None
        raise placement_error

    def _initial_layout(self, options):
        first, count, racks, radius = super()._initial_layout(options)
        if self.layout_scenario == FULL_SCENARIO:
            count = int(self.np_random.integers(1, 6))
            racks = int(self.np_random.integers(4, 11)) if self.np_random.random() < .5 else 0
        damage_available = self.layout_scenario in (ROUTE_STAGES[2], ROUTE_STAGES[3], FULL_SCENARIO)
        damaged = damage_available and self.np_random.random() < .5
        if not options.get("damaged", damaged):
            self.damage_ids = ()
        return first, count, racks, radius

    def _record_spray_impacts(self, water, floor, ceiling):
        super()._record_spray_impacts(water, floor, ceiling)
        self.obstacle_water += float(water * JET_WEIGHT[~floor & ~ceiling].sum())

    def _info(self, terms=None, reason=None):
        return dict(super()._info(terms, reason), obstacle_water=self.obstacle_water,
                    blocked_steps=self.blocked_steps, longest_blocked_run=self.longest_blocked_run)

    def step(self, action):
        start = self.data.mocap_pos[0, :2].copy()
        obs, reward, done, truncated, info = super().step(action)
        moved = abs(self.data.mocap_pos[0, :2] - start).sum()
        blocked = self.damage_hit or self.spray_gated or (info["reward_terms"]["wrong_rail"] < 0. and moved < .02)
        self.blocked_steps += int(blocked)
        self.blocked_run = self.blocked_run + 1 if blocked else 0
        self.longest_blocked_run = max(self.longest_blocked_run, self.blocked_run)
        info.update(blocked_steps=self.blocked_steps, longest_blocked_run=self.longest_blocked_run)
        return obs, reward, done, truncated, info

    def get_state(self):
        return dict(super().get_state(), obstacle_water=self.obstacle_water, blocked_steps=self.blocked_steps,
                    longest_blocked_run=self.longest_blocked_run, blocked_run=self.blocked_run)

    def set_state(self, state):
        self.obstacle_water = state["obstacle_water"]
        self.blocked_steps = state["blocked_steps"]
        self.longest_blocked_run = state["longest_blocked_run"]
        self.blocked_run = state["blocked_run"]
        super().set_state(state)


class WarehouseAblationEnv(WarehouseAblationDomains, WarehouseWideRailRecoveryEnv):
    """The original gated recovery reward."""


class WarehouseTransitionAblationEnv(WarehouseAblationDomains, NextFireTransitionReward, WarehouseWideDamagedRailsEnv):
    """The signed next-fire transition reward on the same four domains."""


def full_evaluation_cases(count_per_domain=10):
    """Shared cold starts with a disjoint seed stream and equal domain weights."""
    for obstacles in (False, True):
        for damaged in (False, True):
            for trial in range(count_per_domain):
                seed = 1_600_000_000 + 1000 * obstacles + 100 * damaged + trial
                yield seed, dict(fire_count=1 + trial % 5, obstacle_count=4 + trial % 7 if obstacles else 0,
                                 damaged=damaged)
