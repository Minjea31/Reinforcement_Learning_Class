"""Reward physically backing out of a blocked rail and taking the detour."""
import gymnasium as gym
import numpy as np

from simulation.fire_warehouse import JUNCTIONS
from simulation.fire_warehouse_damaged_rails import TOL
from simulation.fire_warehouse_transition import WarehouseWideFireTransitionEnv


ENV_ID = "WarehouseWideFireRailEscape-v0"


class WarehouseWideFireRailEscapeEnv(WarehouseWideFireTransitionEnv):
    blocked_steps_to_arm = 4
    retreat_weight = .30
    retreat_limit = .25
    junction_reward = .25

    def reset(self, *, seed=None, options=None):
        self.escape_targets = set()
        self.escape_turns = 0
        self.escape_blocks = 0
        self.escape_junction = None
        self.escape_best_distance = 0.
        self.escape_retreat_paid = 0.
        return super().reset(seed=seed, options=options)

    def _info(self, terms=None, reason=None):
        return dict(super()._info(terms, reason), rail_escape_turns=self.escape_turns,
                    rail_escape_entries=len(self.escape_targets))

    def _arm_retreat(self, action, position):
        # A valid first waypoint lies along the occupied rail behind the carriage.
        delta = self.waypoint_delta
        axis = int(np.argmax(np.abs(delta)))
        if action[axis] * delta[axis] >= 0. or abs(delta[1 - axis]) > TOL:
            return
        waypoint = position + delta
        nearest = JUNCTIONS[np.abs(JUNCTIONS - waypoint).sum(axis=1).argmin()]
        if np.abs(nearest - waypoint).sum() > TOL:
            return
        self.escape_junction = nearest.copy()
        self.escape_best_distance = float(abs(delta[axis]))
        self.escape_retreat_paid = 0.
        self.escape_targets.add(self.target)

    def step(self, action):
        followup = self.first_fire_seconds is not None
        target = self.target
        start = self.data.mocap_pos[0, :2].copy()
        turning = self.escape_junction is not None and np.abs(start - self.escape_junction).sum() <= TOL
        distance = self.route_error
        direction = self.waypoint_delta.copy() if turning else None
        obs, _, terminated, truncated, info = super().step(action)
        terms = info["reward_terms"]
        terms["rail_escape_retreat"] = terms["rail_escape_turn"] = 0.

        if terminated or truncated or target != self.target or not followup:
            self.escape_blocks = 0
            self.escape_junction = None
        else:
            position = self.data.mocap_pos[0, :2]
            if self.escape_junction is not None:
                remaining = float(np.abs(position - self.escape_junction).sum())
                if remaining < self.escape_best_distance:
                    progress = self.escape_best_distance - remaining
                    gain = min(self.retreat_weight * progress, self.retreat_limit - self.escape_retreat_paid)
                    self.escape_best_distance = remaining
                    self.escape_retreat_paid += gain
                    terms["rail_escape_retreat"] = gain
                if (turning and not self.damage_hit and self.route_error < distance - TOL
                        and np.dot(position - start, direction) > TOL):
                    self.escape_turns += 1
                    self.escape_junction = None
                    terms["rail_escape_turn"] = self.junction_reward
            elif target not in self.escape_targets:
                self.escape_blocks = self.escape_blocks + 1 if self.damage_hit else 0
                if self.escape_blocks >= self.blocked_steps_to_arm:
                    self._arm_retreat(action, position)
        return obs, sum(terms.values()), terminated, truncated, self._info(terms, info["termination_reason"])

    def get_state(self):
        return dict(super().get_state(), escape_targets=tuple(sorted(self.escape_targets)),
                    escape_turns=self.escape_turns, escape_blocks=self.escape_blocks,
                    escape_junction=None if self.escape_junction is None else self.escape_junction.copy(),
                    escape_best_distance=self.escape_best_distance, escape_retreat_paid=self.escape_retreat_paid)

    def set_state(self, state):
        self.escape_targets = set(state["escape_targets"])
        self.escape_turns = state["escape_turns"]
        self.escape_blocks = state["escape_blocks"]
        junction = state["escape_junction"]
        self.escape_junction = None if junction is None else junction.copy()
        self.escape_best_distance = state["escape_best_distance"]
        self.escape_retreat_paid = state["escape_retreat_paid"]
        super().set_state(state)


gym.register(ENV_ID, entry_point=WarehouseWideFireRailEscapeEnv)
