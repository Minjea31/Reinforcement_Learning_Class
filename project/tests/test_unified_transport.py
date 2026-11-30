from collections import Counter
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from evaluation.unified_preflight import select_success_bonus
from simulation.reward_design import RewardState, unified_progress, unified_reward
from simulation.unified_catalog import (
    ASSISTED_MIX, ASSISTED_START_BLOCK, RECORDING_OFFSETS, RECORDING_SEED, SCENARIO_WEIGHTS, SCENARIOS,
    TEST_COLD, VALIDATION_COLD, VALIDATION_WARM, assisted_training_slots, near_training_slots,
    select_case, training_slots,
)
from simulation.unified_transport import UnifiedTransportEnv


class UnifiedTransportTests(unittest.TestCase):
    def test_training_block_is_balanced_and_uses_all_cases_from_first_block(self):
        slots = training_slots(0)
        self.assertEqual(len(slots), 100)
        self.assertEqual(Counter(row[0] for row in slots), dict(solo=50, obstacle=30, handoff=20))
        self.assertEqual(sum(row[2] for row in slots), 20)
        for kind in ('solo', 'obstacle', 'handoff'):
            for warm in (False, True):
                self.assertEqual(slots.count((kind, 0, warm)), slots.count((kind, 1, warm)))
        self.assertNotEqual(slots, training_slots(1))

    def test_near_starts_replace_half_of_each_cold_group_only(self):
        slots = training_slots(0)
        near = near_training_slots(0)
        self.assertEqual(len(near), 40)
        self.assertTrue(all(not slots[index][2] for index in near))
        for group in Counter(slots):
            if not group[2]:
                self.assertEqual(sum(slots[index]==group for index in near), slots.count(group)//2)
        cases = [dict(kind=kind, side=side) for kind in ('solo','obstacle','handoff') for side in (0,1)]
        splits = dict(train=cases, validation=cases, test=cases)
        baseline = dict(splits=splits)
        variant = dict(splits=splits, near_pickup=dict(cold_fraction=.5))
        for seed in (VALIDATION_COLD, VALIDATION_COLD+1, VALIDATION_WARM):
            self.assertEqual(select_case(variant, seed), select_case(baseline, seed))
        for seed in near:
            case, warm = select_case(variant, seed)
            self.assertEqual((case['kind'],case['side'],warm), slots[seed])
            self.assertTrue(case['near_reset'])

    def test_pickup_and_carry_progress_are_symmetric_and_signed(self):
        state = RewardState((.01, .4), closing_alignments=(.9, 0.),
                            pregrasp_progress=(3., 1.), grasped=(True, False),
                            grasp_seconds=(.1, 0.), clearance=.03, table_support=False)
        mirrored = replace(state, hand_distances=state.hand_distances[::-1],
                           closing_alignments=state.closing_alignments[::-1],
                           pregrasp_progress=state.pregrasp_progress[::-1],
                           grasped=state.grasped[::-1], grasp_seconds=state.grasp_seconds[::-1])
        self.assertEqual(unified_progress(state, False), unified_progress(mirrored, False))
        self.assertAlmostEqual(unified_progress(state, False)['lift'], 12.)
        self.assertEqual(unified_progress(replace(state, table_support=True), False)['lift'], 0.)
        carry = replace(state, carry_qualified=True, initial_goal_distance=.4, goal_distance=.5)
        self.assertLess(unified_progress(carry, False)['transport'], 0.)
        self.assertGreater(unified_progress(replace(carry, goal_distance=.2), False)['transport'], 0.)

    def test_assisted_schedule_balances_each_start_mode_and_arm(self):
        schedule = assisted_training_slots(0)
        slots = Counter(schedule)
        for kind, weight in zip(SCENARIOS, SCENARIO_WEIGHTS):
            for side in range(2):
                for mode, share in ASSISTED_MIX.items():
                    self.assertEqual(slots[kind, side, mode], weight*share//50)
        expected = {mode:ASSISTED_START_BLOCK*share//100 for mode,share in ASSISTED_MIX.items()}
        for start in range(0, len(schedule), ASSISTED_START_BLOCK):
            self.assertEqual(Counter(row[2] for row in schedule[start:start+ASSISTED_START_BLOCK]), expected)

    def test_recordings_use_validation_layouts_and_preserve_legacy_seeds(self):
        def split(name, counts):
            return [dict(kind=kind, side=side, identifier=(name,kind,side,i))
                    for kind,count in zip(SCENARIOS,counts) for side in range(2) for i in range(count)]
        catalog = dict(splits=dict(validation=split('validation', (15, 9, 6)),
                                   test=split('test', (6, 4, 3))))
        for index in RECORDING_OFFSETS:
            self.assertEqual(select_case(catalog, RECORDING_SEED+index),
                             select_case(catalog, VALIDATION_COLD+index))
        self.assertEqual(select_case(catalog, 2_100_000_000), select_case(catalog, TEST_COLD))

    def test_assisted_handoff_and_released_credit_match_physical_completion(self):
        env = UnifiedTransportEnv(verification=True, unified_milestones=True, verify_assisted=True)
        try:
            env.reset(seed=91)
            env.case = dict(env.case, kind='handoff')
            env.qualified = env.release_ready = True
            supported = RewardState((.2,.2), clearance=.01, inside_goal=True, goal_distance=.02,
                                    carry_qualified=True, table_support=True)
            with (patch.object(env, '_advance_study_step', side_effect=lambda _: env.info()),
                  patch.object(env, 'reward_state', return_value=replace(supported, table_support=False))):
                self.assertFalse(env.step(np.zeros(14))[4]['episode_released_in_goal'])
            env.placement_hold = .98
            with (patch.object(env, '_advance_study_step', side_effect=lambda _: env.info()),
                  patch.object(env, 'reward_state', return_value=supported)):
                _, _, terminated, _, info = env.step(np.zeros(14))
                self.assertTrue(info['episode_released_in_goal'])
                self.assertFalse(terminated)
                env.handoff_complete = True
                self.assertTrue(env.step(np.zeros(14))[2])
        finally:
            env.close()

    def test_effort_uses_the_measured_force_even_while_holding_and_no_arm_count_cost(self):
        state = RewardState((.01, .01), grasped=(True, True), grasp_seconds=(.1, .1),
                            carry_qualified=True, table_support=False, clearance=.05)
        progress = unified_progress(state, False)
        opts = dict(success=False, lost_grip=False, bonus=120, gamma=.999, dt=.02)
        low = unified_reward(progress, progress, state, **opts)
        held = unified_reward(progress, progress, replace(state, torque_integral=.02, gripper_integral=.01), **opts)
        self.assertAlmostEqual(low.total-held.total, .30*.02+.025*.01)
        self.assertLess(low.total, 0.)
        self.assertAlmostEqual(sum(held.breakdown.values()), held.total)
        self.assertNotIn('second_arm', held.terms)

    def test_timeout_retains_physical_observation_and_reset_does_not_pay_pickup(self):
        env = UnifiedTransportEnv(verification=True, max_steps=1)
        try:
            obs, info = env.reset(seed=87)
            self.assertEqual(obs.shape, (105,))
            self.assertEqual(env.action_space.shape, (14,))
            self.assertFalse(any(info['grasped']))
            before = sum(env.previous_progress.values())
            obs, reward, terminated, truncated, info = env.step(np.zeros(14))
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertEqual(obs[-4], 1.)
            self.assertAlmostEqual(info['reward_terms']['shaping'], .999*sum(env.previous_progress.values())-before)
            self.assertAlmostEqual(reward, sum(info['reward_breakdown'].values()))
        finally:
            env.close()

    def test_milestone_credit_is_paid_once_and_restores_with_the_episode(self):
        env = UnifiedTransportEnv(verification=True, unified_milestones=True)
        try:
            obs, _ = env.reset(seed=87)
            np.testing.assert_array_equal(obs[-2:], [0., 0.])
            env.pickup_observed = True
            env.max_gripped_clearance = .015
            before = env.previous_progress
            self.assertAlmostEqual(env._credit_milestones(before), 13.)
            checkpoint = env.get_state()
            self.assertEqual(env._credit_milestones(before), 0.)
            env.max_gripped_clearance = .03
            env.episode_lifted = True
            self.assertAlmostEqual(env._credit_milestones(before), 12.)
            np.testing.assert_allclose(env.set_state(checkpoint)[-2:], [13./25., 0.])
            self.assertEqual(env._credit_milestones(before), 0.)
            obs, _ = env.reset(seed=87)
            np.testing.assert_array_equal(obs[-2:], [0., 0.])
        finally:
            env.close()

    def test_success_bonus_gate_tests_both_raw_and_discounted_return(self):
        complete = dict(success=True, reward=5., discounted_reward=-5., steps=2000)
        idle = dict(success=False, reward=1., discounted_reward=0.)
        trials = {'solo:0': {'cold': {'complete': complete, 'idle': idle}}}
        self.assertEqual(select_success_bonus(trials), 160)
        idle['success'] = True
        self.assertIsNone(select_success_bonus(trials))


if __name__ == '__main__':
    unittest.main()
