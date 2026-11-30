"""End-to-end pick, carry and place with both arms always available."""
from dataclasses import replace

import mujoco
import numpy as np

from simulation.arm_initialization import randomize_arms
from simulation.layout_sampling import HIDDEN_OBSTACLE, OBSTACLE_SIZE, markers_separated
from simulation.placement_curriculum import PlacementCurriculumEnv
from simulation.reward_design import (
    UNIFIED_ASSISTED_REWARD, UNIFIED_MILESTONE_REWARD, UNIFIED_SCHEME, lift_condition, placement_condition,
    unified_progress, unified_reward,
)
from simulation.study_curriculum import StudyCurriculumEnv
from simulation.unified_catalog import read_catalog, select_case


PHYSICS_STATE = mujoco.mjtState.mjSTATE_INTEGRATION
HANDOFF_OBSERVATION = 64
_INITIAL_CASE = dict(kind='solo', side=0, start=[-.44, -.24, .625],
                     goal=[-.42, .22, .625], obstacle=HIDDEN_OBSTACLE.tolist(),
                     size=OBSTACLE_SIZE.tolist())


class UnifiedTransportEnv(StudyCurriculumEnv):
    def __init__(self, *, reward_scheme=UNIFIED_SCHEME, unified_catalog=None, verification=False,
                 stage=3, difficulty=0., effort_scale=0., arm_mask=None, pickup_checkpoint=None,
                 layout_mode='progressive', payload_mass=1., unified_milestones=False,
                 verify_assisted=False, **kwargs):
        if (stage != 3 or difficulty != 0. or effort_scale != 0. or arm_mask is not None
                or pickup_checkpoint is not None or payload_mass != 1.
                or reward_scheme != UNIFIED_SCHEME or layout_mode != 'progressive'):
            raise ValueError('Unified transport uses one 1 kg task with both arms available')
        if verification == bool(unified_catalog):
            raise ValueError('Provide either an approved catalog or offline verification mode')
        self.catalog = read_catalog(unified_catalog)[0] if unified_catalog else None
        self.assisted_task = verify_assisted or bool(self.catalog and self.catalog.get('assisted_start'))
        if (verify_assisted and not verification) or (self.assisted_task and not unified_milestones):
            raise ValueError('Assisted starts require the versioned milestone reward')
        self.success_bonus = self.catalog['success_bonus'] if self.catalog else 120
        self.verification = verification
        self.unified_milestones = unified_milestones
        self.case = _INITIAL_CASE
        self.warm_start = False
        self.release_ready = False
        self.airborne_gap = 0.
        self.handoff_complete = False
        self.milestone_scores = (0., 0., 0.)
        super().__init__(reward_scheme=reward_scheme, stage=3, payload_mass=payload_mass, **kwargs)
        if self.assisted_task:
            self.reward_version = UNIFIED_ASSISTED_REWARD
        elif self.unified_milestones:
            self.reward_version = UNIFIED_MILESTONE_REWARD

    def _sample_random_layout(self, randomize, options):
        self.random_episode = True
        return tuple(np.array(self.case[key], dtype=float) for key in ('start', 'goal', 'obstacle', 'size'))

    def reset(self, *, seed=None, options=None):
        if self._study_initializing:
            return super().reset(seed=seed, options=options)
        options = options or {}
        if options and not self.verification:
            raise ValueError('Custom resets are reserved for physical verification')
        gym_seed = seed if seed is not None else int(self.np_random.integers(0, 1_000_000_000))
        self.case, self.warm_start = (select_case(self.catalog, gym_seed) if self.catalog
                                     else (options.get('case', self.case), bool(options.get('warm'))))
        assisted_reset = self.case.get('assisted_reset')
        self.initial_side = self.case['side']
        self._clear_progress()
        # The bootstrap layout keeps construction valid before a real case is selected.
        PlacementCurriculumEnv.reset(self, seed=gym_seed)
        size = self.model.geom_size[self.obstacle_geom]
        if (not markers_separated(self.start, self.goal)
                or not all(self._clear_table_area(point, [.13, .08], self.obstacle_position, size)
                           for point in (self.start, self.goal))):
            raise ValueError('Unified layout has overlapping markers or unsafe endpoints')
        if assisted_reset:
            self._restore_snapshot(self.case[assisted_reset])
        elif self.warm_start:
            self._restore_snapshot(self.case['warm'])
        elif self.case.get('near_reset'):
            self._restore_snapshot(self.case['near'])
        elif 'pose' in self.case:
            self.target_action = np.array(self.case['pose'], dtype=float)
            self.apply_pose(self.target_action)
            self._control(self.target_action)
            mujoco.mj_forward(self.model, self.data)
        else:
            randomize_arms(self)

        self.qualified = self.warm_start
        self.carried = self.qualified
        self.lift_hold = .2 if self.qualified else 0.
        self.lift_seconds = self.lift_hold
        self.placement_hold = self.airborne_gap = 0.
        self.release_ready = False
        self.ever_lifted = self.episode_lifted = False
        self.pickup_observed = False
        self.handoff_complete = bool(assisted_reset == 'preplace' and self.case['preplace'].get('handoff'))
        self.previous_carrier = (self.case['preplace']['carrier'] if assisted_reset == 'preplace'
                                 else self.initial_side if self.warm_start else None)
        self.shared_grip = False
        self.episode_torque = self.episode_gripper = 0.
        self.first_lift_break = ''
        self.first_placement_break = ''
        self.max_gripped_clearance = 0.
        self.pickup_progress = 0
        self.initial_goal_distance = float(np.linalg.norm(self.data.xpos[self.payload_id, :2]-self.goal[:2]))
        info = PlacementCurriculumEnv.info(self)
        if self.warm_start or assisted_reset == 'prelift':
            self.grasp_seconds = np.where(info['grasped'], .1, 0.)
            self.used_arms = self.grasp_seconds > 0.
        self.previous_progress = unified_progress(self.reward_state(info), self.release_ready)
        self.milestone_scores = (self.previous_progress['approach']/4., 0., 0.)
        if assisted_reset == 'prelift' and any(info['grasped']):
            self.pickup_progress, self.pickup_observed = 5, True
        if assisted_reset == 'preplace':
            self.episode_goal_progress = max(0., self.previous_progress['transport']/25.)
        if assisted_reset:
            self._credit_milestones(self.previous_progress)
        return self._observation(), self._unified_info(info)

    def _restore_snapshot(self, start):
        self.target_action = np.array(start['target'], dtype=float)
        mujoco.mj_setState(self.model, self.data, np.array(start['physics'], dtype=float), PHYSICS_STATE)
        self.data.time = 0.
        mujoco.mj_forward(self.model, self.data)

    def carry_snapshot(self):
        """Capture a simulator-generated reset state for the validated catalog."""
        physics = np.empty(mujoco.mj_stateSize(self.model, PHYSICS_STATE))
        mujoco.mj_getState(self.model, self.data, physics, PHYSICS_STATE)
        return dict(physics=physics.tolist(), target=self.target_action.tolist())

    def _observation(self):
        obs = super()._observation()
        if not self._study_initializing:
            if self.assisted_task:
                # The payload mass is constant in this task.
                obs[HANDOFF_OBSERVATION] = float(self.handoff_complete)
            obs[82] = min(self.lift_hold/.2, 1.)
            obs[-6:-3] = (float(self.release_ready), min(self.airborne_gap/.1, 1.),
                          min(self.steps/self.max_steps, 1.))
            obs[-3:] = (np.asarray(self.milestone_scores)/[5., 25., 16.]
                        if self.unified_milestones else 0.)
        return obs

    def _credit_milestones(self, progress):
        # Grasp, lift and transport diagnostics are already monotonic. Only
        # the approach score needs an explicit per-episode maximum.
        before = self.milestone_scores
        self.milestone_scores = (
            max(before[0], progress['approach']/4.),
            8.*self.pickup_observed + 10.*np.clip(self.max_gripped_clearance/.03, 0., 1.)
            + 7.*self.episode_lifted,
            12.*self.episode_goal_progress + 4.*self.episode_released_in_goal,
        )
        return float(sum(self.milestone_scores)-sum(before))

    def _record_pickup(self, state, pad_forces):
        if self.warm_start:
            return
        progress = self.pickup_progress
        for arm, (distance, alignment, forces) in enumerate(zip(
                state.hand_distances, state.closing_alignments, pad_forces)):
            if distance <= .04:
                progress = max(progress, 1)
                if alignment >= .9396926208:
                    progress = max(progress, 2)
                    if self.target_action[7*arm+6] <= 0.:
                        progress = max(progress, 3)
            if min(forces) > .5:
                progress = max(progress, 4)
            if state.grasp_seconds[arm] >= .1-1e-9:
                progress = max(progress, 5)
                if not state.table_support:
                    self.max_gripped_clearance = max(self.max_gripped_clearance, state.clearance)
                    if state.clearance >= .03:
                        progress = max(progress, 6)
        self.pickup_progress = progress
        self.pickup_observed = progress >= 5

    def _record_handoff(self, state):
        if not self.qualified or state.table_support:
            self.previous_carrier = None
            self.shared_grip = False
            return
        holders = np.flatnonzero(self.grasp_seconds >= .1-1e-9)
        if len(holders) == 2:
            self.shared_grip = self.previous_carrier is not None
        elif len(holders) == 1:
            arm = int(holders[0])
            self.handoff_complete |= self.shared_grip and arm != self.previous_carrier
            self.previous_carrier = arm
            self.shared_grip = False
        elif self.assisted_task:
            self.previous_carrier = None
            self.shared_grip = False

    def _unified_info(self, info):
        assisted_reset = self.case.get('assisted_reset')
        info.update(layout_mode=UNIFIED_SCHEME, reward_version=self.reward_version,
                    scenario=self.case['kind'], initial_side='left' if self.initial_side == 0 else 'right',
                    start_mode=assisted_reset or ('warm' if self.warm_start else 'cold'),
                    cold_setup=(None if self.warm_start or assisted_reset
                                else 'near' if self.case.get('near_reset') else 'original'),
                    pickup_observed=self.pickup_observed, pickup_progress=self.pickup_progress,
                    max_gripped_clearance=self.max_gripped_clearance,
                    first_lift_break=self.first_lift_break, first_placement_break=self.first_placement_break,
                    handoff_complete=self.handoff_complete, episode_torque=self.episode_torque,
                    episode_gripper=self.episode_gripper, episode_return=self.episode_return)
        if self.assisted_task:
            info.update(layout_seed=self.case.get('seed'),
                        handoff_at_start=bool(assisted_reset == 'preplace' and self.case['preplace'].get('handoff')))
        return info

    def info(self):
        info = super().info()
        if not self._study_initializing and hasattr(self, 'pickup_observed'):
            return self._unified_info(info)
        return info

    def step(self, action):
        info = self._advance_study_step(action)
        state = self.reward_state(info)
        self._record_pickup(state, info['pad_normal_forces'])
        old_lift_hold = self.lift_hold
        self.lift_hold = min(.2, self.lift_hold+self.dt) if lift_condition(state) else 0.
        if old_lift_hold and not self.lift_hold and not self.qualified and not self.first_lift_break:
            self.first_lift_break = _hold_break(state)
        if self.lift_hold >= .2-1e-9:
            self.qualified = True
            self.ever_lifted |= not self.warm_start
        has_grip = any(state.grasped)
        at_goal = state.inside_goal and state.goal_distance < .04
        if self.qualified and state.table_support and not at_goal:
            self.qualified = False
        lifted_again = has_grip and not state.table_support and state.clearance >= .03
        self.release_ready = (self.qualified and at_goal and not lifted_again
                              and (self.release_ready or (state.table_support and has_grip)))
        if self.qualified and not self.release_ready and not state.table_support and not has_grip:
            self.airborne_gap += self.dt
        else:
            self.airborne_gap = 0.
        lost_grip = self.airborne_gap >= .1-1e-9
        if lost_grip:
            self.qualified = False
            self.airborne_gap = 0.
        state = replace(state, lift_hold_seconds=self.lift_hold, carry_qualified=self.qualified)
        placed = self.release_ready and placement_condition(state)
        if self.placement_hold and not placed and not self.first_placement_break:
            self.first_placement_break = _hold_break(state, placement=True)
        self.placement_hold = min(1., self.placement_hold+self.dt) if placed else 0.
        state = replace(state, placement_hold_seconds=self.placement_hold)
        self._record_handoff(state)
        handoff_ok = not self.assisted_task or self.case['kind'] != 'handoff' or self.handoff_complete
        success = placed and self.placement_hold >= 1.-1e-9 and handoff_ok
        progress = unified_progress(state, self.release_ready)
        result = unified_reward(self.previous_progress, progress, state, success=success, lost_grip=lost_grip,
                                bonus=self.success_bonus, gamma=self.reward_gamma, dt=self.dt)
        self.previous_progress = progress
        self.carried = self.qualified
        self.episode_lifted = self.ever_lifted
        self.lift_seconds = self.lift_hold
        self.success_steps = round(self.placement_hold/self.dt)
        self.episode_torque += state.torque_integral
        self.episode_gripper += state.gripper_integral
        self.episode_effort = self.episode_torque + .25*self.episode_gripper
        self.episode_goal_progress = max(self.episode_goal_progress, progress['transport']/25.)
        self.episode_goal_reached |= bool(self.qualified and at_goal)
        self.episode_released_in_goal |= bool(self.release_ready and state.robot_contacts == 0 and not has_grip
                                             and (state.table_support or not self.assisted_task))
        self.episode_placed |= placed
        self.episode_premature_releases += int(lost_grip)
        if self.unified_milestones:
            credit = self._credit_milestones(progress)
            result = replace(result, terms=dict(result.terms, milestones=credit),
                             breakdown=dict(result.breakdown, milestones=credit))
        self.episode_return += result.total
        info.update(is_success=result.success, fallen=state.fallen, placed=placed,
                    reward_terms=result.terms, reward_breakdown=result.breakdown,
                    premature_release=lost_grip, episode_effort=self.episode_effort, episode_step=self.steps,
                    used_arms=self.used_arms.copy(), carried=self.qualified, episode_lifted=self.episode_lifted,
                    collision_total=self.collision_total, success_hold_seconds=self.placement_hold,
                    episode_goal_progress=self.episode_goal_progress, episode_goal_reached=self.episode_goal_reached,
                    episode_placed=self.episode_placed, episode_released_in_goal=self.episode_released_in_goal,
                    episode_premature_releases=self.episode_premature_releases, lift_seconds=self.lift_hold)
        return (self._observation(), result.total, result.terminated,
                self.steps >= self.max_steps and not result.terminated, self._unified_info(info))

    def get_state(self):
        state = super().get_state()
        fields = ('case', 'warm_start', 'release_ready', 'airborne_gap', 'previous_progress',
                  'pickup_observed', 'pickup_progress', 'max_gripped_clearance', 'handoff_complete',
                  'previous_carrier', 'shared_grip', 'episode_torque', 'episode_gripper',
                  'first_lift_break', 'first_placement_break')
        if self.unified_milestones:
            fields += ('milestone_scores',)
        state['unified'] = {key: getattr(self, key) for key in fields}
        return state

    def set_state(self, state):
        for key, value in state['unified'].items():
            setattr(self, key, value)
        return super().set_state(state)


def _hold_break(state, placement=False):
    if placement:
        if not state.inside_goal or not state.table_support:
            return 'outside_goal_or_no_support'
        if state.robot_contacts:
            return 'robot_contact'
    else:
        if not any(present and seconds >= .1-1e-9
                   for present, seconds in zip(state.grasped, state.grasp_seconds)):
            return 'grip_loss'
        if state.clearance < .03 or state.table_support:
            return 'height_or_table_support'
    linear = .03 if placement else .1
    angular = .15 if placement else .5
    if state.linear_speed >= linear and state.angular_speed >= angular:
        return 'linear_and_angular_speed'
    if state.linear_speed >= linear:
        return 'linear_speed'
    if state.angular_speed >= angular:
        return 'angular_speed'
    return 'other'
