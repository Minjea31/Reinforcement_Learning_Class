"""Stage 2 alternatives with the same PPO observation and action spaces."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from simulation.shelf_clear_insertion import (
    ShelfStage2ClearanceProgressEnv, ShelfStage2ClearInsertionEnv, _smooth_fraction,
)
from simulation.shelf_sorting import BACK, FRONT, FULL_INSERTION_DEPTH, HALF_WIDTH, MOTION, PHYSICS_STATE, TABLE, ShelfSortingEnv
from simulation.shelf_tactile import (
    STAGE2_ALIGNED_INSERTION, STAGE2_CLEARANCE_PROGRESS, STAGE2_CLEAR_INSERTION, STAGE2_COLLISION_PREVIEW,
    STAGE2_REVERSE_INSERTION, STAGE2_STRAIGHT_INSERTION, STAGE2_WAYPOINT_INSERTION,
)


class ShelfStage2CollisionPreviewEnv(ShelfStage2ClearInsertionEnv):
    """Check the next 20 ms in scratch physics before applying a joint command."""

    clearance = .004

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.preview = SimpleNamespace(data=mujoco.MjData(self.model), joints=self.joints)
        self.preview_state = np.empty(mujoco.mj_stateSize(self.model, PHYSICS_STATE))
        self.preview_geoms = np.array(sorted(self.arm_geoms))
        self.shelf_indices = np.array(sorted(self.shelf_geoms))
        geom_types = self.model.geom_type[self.preview_geoms]
        self.round_geoms = np.isin(geom_types, [mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE])
        self.capsules = geom_types == mujoco.mjtGeom.mjGEOM_CAPSULE
        self.preview_counts = np.zeros(3, dtype=np.int64)

    def _nearby_pairs(self):
        geoms = self.preview_geoms
        sizes = self.model.geom_size[geoms]
        rotation = np.abs(self.data.geom_xmat[geoms].reshape(-1, 3, 3))
        half = np.einsum('nij,nj->ni', rotation, sizes)
        half[self.round_geoms] = sizes[self.round_geoms, :1]
        half[self.capsules] += rotation[self.capsules, :, 2] * sizes[self.capsules, 1:2]
        separation = np.abs(self.data.geom_xpos[geoms, None] - self.data.geom_xpos[self.shelf_indices])
        separation -= half[:, None] + self.model.geom_size[self.shelf_indices]
        moving = np.linalg.norm(self.data.qvel[self.ball_dofs].reshape(2, 3), axis=1).sum()
        arm, shelf = np.nonzero(np.max(separation, axis=2) < .025 + .8 * self.dt * moving)
        return list(zip(geoms[arm], self.shelf_indices[shelf]))

    def _collision_cost(self, action, pairs):
        controller = self.preview
        controller.target_action = np.clip(self.target_action + action * MOTION, -1., 1.)
        for axis in (slice(0, 3), slice(3, 6)):
            controller.target_action[axis] /= max(1., np.linalg.norm(controller.target_action[axis]))
        data = controller.data
        mujoco.mj_setState(self.model, data, self.preview_state, PHYSICS_STATE)
        mujoco.mj_forward(self.model, data)
        collisions = 0
        for step in range(self.frame_skip):
            ShelfSortingEnv._control(controller)
            mujoco.mj_step(self.model, data)
            pair = self._arm_shelf_pair(data)
            if pair is not None:
                if not self.arm_contact_active:
                    clearance, surface = self._minimum_clearance(data, [pair])
                    return (2, self.frame_skip - step, -clearance), surface
                collisions += 1
        mujoco.mj_forward(self.model, data)
        clearance, surface = self._minimum_clearance(data, pairs)
        if collisions:
            return (2, -clearance, collisions), surface
        if clearance < self.clearance:
            return (1, -clearance, 0), surface
        return (0, 0., 0), None

    def _minimum_clearance(self, data, pairs):
        closest, surface = self.clearance, None
        points = np.empty(6)
        for arm, shelf in pairs:
            distance = mujoco.mj_geomDistance(self.model, data, arm, shelf, self.clearance, points)
            if distance < closest:
                direction = points[:3] - points[3:]
                norm = np.linalg.norm(direction)
                if norm > 1.e-8:
                    normal = direction / norm if distance >= 0. else -direction / norm
                    surface = (arm, points[:3].copy(), normal)
                else:
                    surface = None
                closest = distance
        return closest, surface

    def _deflect(self, action, surface):
        if surface is None:
            return -.65 * action[:6]
        arm, point, outward = surface
        jac = np.empty((3, self.model.nv))
        mujoco.mj_jac(self.model, self.preview.data, jac, None, point, self.model.geom_bodyid[arm])
        direction = outward @ jac[:, self.ball_dofs]
        norm = np.linalg.norm(direction)
        if norm <= 1.e-8:
            return -.65 * action[:6]
        direction /= norm
        correction = .55 - min(0., action[:6] @ direction)
        return np.clip(action[:6] + correction * direction, -1., 1.)

    def _safe_action(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != self.action_space.shape or not np.isfinite(action).all():
            return action  # The normal entry point validates invalid actions.
        pairs = self._nearby_pairs()
        if not pairs:
            return action
        self.preview_counts[0] += 1
        action = np.clip(action, -1., 1.)
        self.preview.gravity_compensation = self.gravity_compensation
        self.preview.motor_enabled = self.motor_enabled
        mujoco.mj_getState(self.model, self.data, self.preview_state, PHYSICS_STATE)
        best = action
        best_cost, surface = self._collision_cost(action, pairs)
        if best_cost[0] == 0:
            return best
        deflected = self._deflect(action, surface)
        choices = (deflected, np.zeros(6)) if self.arm_contact_active else (
            deflected, .5 * action[:6], np.zeros(6), -.65 * action[:6])
        for motion in choices:
            candidate = np.r_[motion, action[6]]
            cost, _ = self._collision_cost(candidate, pairs)
            if cost < best_cost:
                best, best_cost = candidate, cost
            if best_cost[0] == 0:
                break
        self.preview_counts[1] += not np.array_equal(best, action)
        self.preview_counts[2] += best_cost[0] == 2
        return best

    def reset(self, *, seed=None, options=None):
        self.preview_counts.fill(0)
        return super().reset(seed=seed, options=options)

    def step(self, action):
        interventions, unresolved = self.preview_counts[1:].copy()
        obs, reward, terminated, truncated, info = super().step(self._safe_action(action))
        cost = -.02 * (self.preview_counts[1] - interventions) - .05 * (self.preview_counts[2] - unresolved)
        self.last_terms['preview_intervention'] = float(cost)
        self.episode_return += cost
        info['episode_return'] = self.episode_return
        for key, value in zip(('preview_checks', 'preview_interventions', 'preview_unresolved'), self.preview_counts):
            info[key] = int(value)
        return obs, reward + cost, terminated, truncated, info

    def get_state(self):
        state = super().get_state()
        state['preview_counts'] = self.preview_counts.copy()
        return state

    def set_state(self, state):
        self.preview_counts[:] = state['preview_counts']
        return super().set_state(state)


class ShelfStage2StraightInsertionEnv(ShelfStage2CollisionPreviewEnv):
    """Reward movement normal to the opening and allow a tabletop recovery."""

    recovery_limit = 5.
    insertion_clearance = .005

    def reset(self, *, seed=None, options=None):
        self.table_drops = self.table_recoveries = 0
        self.best_recovery = 0.
        return super().reset(seed=seed, options=options)

    def _additional_failure(self, info):
        if self.recovery_seconds is not None:
            clearance = info['payload_position'][2] - info['vertical_half_extent'] - TABLE
            if self.carried and clearance >= .03 - 1.e-8:
                self.recovery_seconds = None
                self.table_recoveries += 1
                info['table_recovered'] = True
            else:
                self.recovery_seconds += self.dt
        elif self.episode_lifted and not self.carried and self._supported_by_table():
            self.recovery_seconds = 0.
            self.table_drops += 1
            info['table_drop_started'] = True
        timeout = self.recovery_seconds is not None and self.recovery_seconds >= self.recovery_limit - 1.e-9
        info['table_drop_timeout'] = timeout
        return timeout

    def _placement_terms(self, info, opening, started, touch, terminated):
        terms = super()._placement_terms(info, opening, started, touch, terminated)
        if self._entry_start is None or touch or not self.carried:
            terms['insertion'] = 0.
        elif terms['insertion'] > 0.:
            travel = self.data.site_xpos[self.sites[0]] - self._entry_start
            normal_component = travel[1] / max(np.linalg.norm(travel), 1.e-7)
            terms['insertion'] *= float(np.clip((normal_component - .90) / .10, 0., 1.))
        return terms

    def step(self, action):
        self._entry_start = None
        if self.carried:
            position = self.data.xpos[self.payload_id]
            rotation = self.data.xmat[self.payload_id].reshape(3, 3)
            extent = np.abs(rotation) @ self.model.geom_size[self.payload_geom]
            if min(self._opening(position, extent)[1:]) >= self.insertion_clearance:
                self._entry_start = self.data.site_xpos[self.sites[0]].copy()

        obs, reward, terminated, truncated, info = super().step(action)
        recovery_bonus = 0.
        if self.recovery_seconds is not None or info.get('table_recovered'):
            position = info['payload_position']
            approach = np.clip(1. - np.linalg.norm(self.data.site_xpos[self.sites[0]] - position) / .20, 0., 1.)
            grip = min(1., self.grasp_seconds / .1)
            height = position[2] - info['vertical_half_extent'] - TABLE
            lift = np.clip(height / .03, 0., 1.) if self.carried else 0.
            # Award recovery progress once, even if repeated drops reset the timer.
            best = max(self.best_recovery, float(approach + 2. * grip + 2. * lift))
            recovery_bonus = best - self.best_recovery
            self.best_recovery = best
        drop_cost = -5. if info.get('table_drop_started') else 0.
        self.last_terms.update(table_recovery=recovery_bonus, table_drop=drop_cost)
        self.episode_return += drop_cost + recovery_bonus
        info.update(episode_return=self.episode_return, table_drops=self.table_drops,
                    table_recoveries=self.table_recoveries)
        return obs, reward + drop_cost + recovery_bonus, terminated, truncated, info

    def get_state(self):
        state = super().get_state()
        state['table_recovery'] = (self.table_drops, self.table_recoveries, self.best_recovery)
        return state

    def set_state(self, state):
        self.table_drops, self.table_recoveries, self.best_recovery = state['table_recovery']
        return super().set_state(state)


class ShelfStage2AlignedInsertionEnv(ShelfStage2StraightInsertionEnv):
    """Teach alignment, collision-free forward progress, and a supported release."""

    collided_placement_bonus = 40.
    recovery_start_fraction = .20
    approach_gap = .035
    insertion_depth = FULL_INSERTION_DEPTH + .052

    def _layout(self, seed):
        case = super()._layout(seed)
        if (self.split == 'train' and self.cases is not None
                and self.np_random.random() < self.recovery_start_fraction):
            self.recovery_start = True
            return dict(color=case['color'], start=case['start'], home=case['grip_starts'][0])
        return case

    def reset(self, *, seed=None, options=None):
        self.recovery_start = self.entry_aligned = self.advanced_straight = False
        obs, info = super().reset(seed=seed, options=options)
        self.recovery_start &= not self.episode_lifted
        if self.recovery_start:
            self.recovery_seconds = 0.
        info['recovery_start'] = self.recovery_start
        return obs, info

    def _placement_progress(self, info, opening):
        position, extent = info['payload_position'], info['payload_extent']
        front_gap, *margins = opening
        floor = self.floors[self.color // 3]
        bottom = position[2] - extent[2] - floor
        side = abs(position[0] - self.goal[0])

        entry = 0.
        if self.carried and front_gap >= 0.:
            deficits = np.maximum(0., .020 - np.asarray(margins))
            # Give a gradient towards the opening even when the hand is well below it.
            error = np.r_[(front_gap - self.approach_gap) / .24, side / .20, deficits / [.25, .25, .16]]
            entry = np.exp(-np.linalg.norm(error)) * (.65 + .35 * self._horizontal_pose())
        depth = 0.
        if self.carried and min(margins) >= self.insertion_clearance:
            depth = np.clip(-front_gap / self.insertion_depth, 0., 1.)

        release_depth = FRONT + max(.01, .5 * extent[1])
        room_to_lower = (release_depth <= position[1] and position[1] + extent[1] <= BACK + .002
                         and side + extent[0] <= HALF_WIDTH + .002
                         and -.004 <= bottom and bottom + 2. * extent[2] <= self.slot_height + .002)
        lowering = 0.
        if room_to_lower and (self.carried or info['placed']):
            lowering = .8 * np.clip(1. - bottom / .08, 0., 1.) + .2 * float(info['placed'])
        return float(entry), float(depth), float(lowering)

    def _straight_progress_reward(self, depth, payload_y):
        travel = self.data.site_xpos[self.sites[0]] - self._entry_start
        direction = travel[1] / max(np.linalg.norm(travel), 1.e-7)
        quality = float(np.clip((direction - .90) / .10, 0., 1.))
        forward = (payload_y - self._prior_payload_y) / self.insertion_depth
        improvement = min(forward, depth - self.best_insertion)
        if improvement <= 0. or quality <= 0.:
            return 0.
        self.best_insertion = depth
        self.advanced_straight = True
        return 16. * improvement * quality

    def _placement_terms(self, info, opening, started, touch, terminated):
        entry, depth, lowering = self._placement_progress(info, opening)
        insertion = 0.
        if touch:
            entry = 0.
        elif self.carried:
            if 0. <= opening[0] <= .08 and min(opening[1:]) >= self.insertion_clearance:
                self.entry_aligned = True
            if self._entry_start is not None and depth > self.best_insertion:
                insertion = self._straight_progress_reward(depth, info['payload_position'][1])
        terms = dict(arm_shelf_contact=-.50 if started else -.05 if touch else 0.,
                     entry_alignment=8. * max(0., entry - self.best_entry),
                     insertion=insertion,
                     lowering=6. * max(0., lowering - self.best_lowering))
        self.best_entry = max(self.best_entry, entry)
        self.best_lowering = max(self.best_lowering, lowering)
        return terms

    def step(self, action):
        self._prior_payload_y = float(self.data.xpos[self.payload_id, 1])
        obs, reward, terminated, truncated, info = super().step(action)
        info.update(entry_aligned=self.entry_aligned, advanced_straight=self.advanced_straight,
                    recovery_start=self.recovery_start)
        return obs, reward, terminated, truncated, info

    def get_state(self):
        state = super().get_state()
        state['aligned_insertion'] = (self.entry_aligned, self.advanced_straight, self.recovery_start)
        return state

    def set_state(self, state):
        self.entry_aligned, self.advanced_straight, self.recovery_start = state['aligned_insertion']
        return super().set_state(state)


class ShelfStage2ReverseInsertionEnv(ShelfStage2ClearanceProgressEnv):
    """Mix verified held states near the drop point with the original training starts."""

    def __init__(self, *, reverse_starts, **kwargs):
        super().__init__(**kwargs)
        self.reverse_cases = None
        if self.split == 'train':
            bank = json.loads(Path(reverse_starts).read_bytes())
            original = hashlib.sha256(Path(kwargs['shelf_catalog']).read_bytes()).hexdigest()
            if bank['source_sha256'] != original:
                raise ValueError('Reverse starts do not belong to this shelf layout catalog')
            self.reverse_cases = {color: [row for row in bank['states'] if row['layout']['color'] == color]
                                  for color in range(9)}
            if not all(self.reverse_cases.values()):
                raise ValueError('Reverse insertion requires verified starts for all nine cells')
        self.training_resets = 0
        self.reverse_start = None

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.reverse_start = None
        if self.reverse_cases is not None and options is None:
            self.training_resets += 1
            mix = (.68 - .09 * self.level) * (1. - .65 * min(1., self.training_resets / 2400))
            if self.np_random.random() < mix:
                choices = self.reverse_cases[self.color]
                preferred = 'inside' if self.np_random.random() < max(.20, .75 - self.training_resets / 3000) else 'entry'
                choices = [row for row in choices if row['phase'] == preferred] or choices
                case = choices[int(self.np_random.integers(len(choices)))]
                layout = dict(case['layout'], held=[case['state']] * 5)
                obs, info = super().reset(options={'layout': layout})
                self.reverse_start = case['phase']
        info['reverse_start'] = self.reverse_start
        return obs, info

    def get_state(self):
        state = super().get_state()
        state['reverse_curriculum'] = (self.training_resets, self.reverse_start)
        return state

    def set_state(self, state):
        self.training_resets, self.reverse_start = state['reverse_curriculum']
        return super().set_state(state)


class ShelfStage2WaypointInsertionEnv(ShelfStage2ClearanceProgressEnv):
    """Reward following an outside alignment route into the destination cell."""

    def _route(self):
        x, floor = self.goal[0], self.floors[self.color // 3]
        high = floor + (.130 if self.color // 3 == 2 else .115)
        # The upper middle cell is approached from the side with the elbow outside.
        via_x = np.copysign(.16, self.start[0]) if self.color == 1 else x
        return np.array([[via_x, -.12, floor + .045], [via_x, -.027, high],
                         [x, .015, high], [x, .083, high - .006],
                         [x, .150, floor + .092], [x, .221, floor + .053]])

    def _placement_potential(self, info, opening):
        terms = super()._placement_potential(info, opening)
        if not (self.carried or info['placed']):
            return terms
        path = self._route() / [.085, .095, .085]
        point = info['payload_position'] / [.085, .095, .085]
        directions = np.diff(path, axis=0)
        spans = np.linalg.norm(directions, axis=1)
        fractions = np.clip(np.sum((point - path[:-1]) * directions, axis=1) / spans**2, 0., 1.)
        offsets = point - (path[:-1] + fractions[:, None] * directions)
        distances = np.linalg.norm(offsets, axis=1)
        closest = int(distances.argmin())
        progress = (spans[:closest].sum() + fractions[closest] * spans[closest]) / spans.sum()
        # Only the aligned part of the route increases the score near the mouth.
        penetration = _smooth_fraction(-opening[0] / .035)
        quality = 1. - penetration * (1. - terms[1] / 6.)
        terms[0] = 16. * progress * quality / (1. + distances[closest]**2)
        return terms


STAGE2_CLEAR_ENVIRONMENTS = {
    STAGE2_CLEAR_INSERTION: ShelfStage2ClearInsertionEnv,
    STAGE2_CLEARANCE_PROGRESS: ShelfStage2ClearanceProgressEnv,
    STAGE2_COLLISION_PREVIEW: ShelfStage2CollisionPreviewEnv,
    STAGE2_REVERSE_INSERTION: ShelfStage2ReverseInsertionEnv,
    STAGE2_WAYPOINT_INSERTION: ShelfStage2WaypointInsertionEnv,
    STAGE2_STRAIGHT_INSERTION: ShelfStage2StraightInsertionEnv,
    STAGE2_ALIGNED_INSERTION: ShelfStage2AlignedInsertionEnv,
}
