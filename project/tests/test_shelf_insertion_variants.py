from unittest import TestCase
from unittest.mock import patch

import numpy as np

from simulation.curriculum import make_env
import mujoco

from simulation.shelf_sorting import FLOORS, FRONT, TABLE, VALIDATION_SEED


class ShelfInsertionVariantTests(TestCase):
    def make_env(self, variant):
        env = make_env(dict(task_mode='shelf_sorting', mode='shelf_curriculum', stage=2,
                            tactile=True, goal_delta=True, **{variant: True}))
        self.addCleanup(env.close)
        env.reset(seed=17)
        return env

    def test_tall_slots_update_geometry_goal_and_clearance(self):
        config = dict(task_mode='shelf_sorting', mode='shelf_curriculum', stage=2, tactile=True,
                      goal_delta=True, centered_pickup=True, final_boss=True)
        normal = make_env(config)
        taller = make_env(dict(config, shelf_extra_height=.03))
        for env in (normal, taller):
            self.addCleanup(env.close)
        case = dict(color=1, start=[.18, -.195, .627])
        original, info = normal.reset(seed=31, options={'layout': case})
        increased, _ = taller.reset(seed=31, options={'layout': case})
        self.assertEqual(original.shape, increased.shape)
        np.testing.assert_allclose(taller.goal - normal.goal, [0., 0., .06])
        for i in range(3):
            bottom = taller.model.geom(f'shelf_board_{i}')
            top = taller.model.geom(f'shelf_board_{i+1}')
            floor = bottom.pos[2] + bottom.size[2]
            ceiling = top.pos[2] - top.size[2]
            self.assertAlmostEqual(floor, taller.floors[2-i])
            self.assertAlmostEqual(ceiling - floor, .258)
        opening = taller._opening(info['payload_position'], info['payload_extent'])
        prior = normal._opening(info['payload_position'], info['payload_extent'])
        self.assertAlmostEqual(opening[1] - prior[1], -.06)
        self.assertAlmostEqual(opening[2] - prior[2], .09)

    def test_final_boss_keeps_the_centered_grasp_reward_in_stage_one(self):
        env = make_env(dict(task_mode='shelf_sorting', mode='shelf_curriculum', stage=1, level=0,
                            pickup_goal='grasp', tactile=True, goal_delta=True, centered_pickup=True,
                            final_boss=True, placement_hold_seconds=0.))
        self.addCleanup(env.close)
        observation, info = env.reset(seed=31)
        self.assertEqual(observation.shape, (77,))
        self.assertFalse(info['grasped'][0])
        with (patch.object(env, '_advance', return_value=(0., 0.)),
              patch.object(env, 'info', return_value=dict(info, grasped=(True,))),
              patch('simulation.shelf_sorting.grasp_quality', return_value=.8)):
            for _ in range(4):
                self.assertFalse(env.step(np.zeros(7))[2])
            _, reward, terminated, truncated, result = env.step(np.zeros(7))
        self.assertTrue(terminated and result['is_success'])
        self.assertFalse(truncated)
        self.assertAlmostEqual(result['reward_terms']['centered_grip'], 2.4)
        self.assertAlmostEqual(reward, sum(result['reward_terms'].values()))

    def test_final_boss_retains_clear_insertion_observations_and_terminal_rewards(self):
        config = dict(task_mode='shelf_sorting', mode='shelf_curriculum', stage=2, tactile=True,
                      goal_delta=True, placement_hold_seconds=0.)
        baseline = make_env(dict(config, stage2_clear_insertion=True))
        final_boss = make_env(dict(config, final_boss=True, centered_pickup=True))
        for env in (baseline, final_boss):
            self.addCleanup(env.close)
        np.testing.assert_array_equal(baseline.reset(seed=31)[0], final_boss.reset(seed=31)[0])
        for touched in (False, True):
            results = []
            for env in (baseline, final_boss):
                env.episode_lifted = True
                info = dict(env.info(), placed=True, placed_color=env.color)
                with (patch.object(env, '_advance', return_value=(0., 0.)),
                      patch.object(env, 'info', return_value=info),
                      patch.object(env, '_arm_touching_shelf', return_value=touched)):
                    results.append(env.step(np.zeros(7)))
            expected, actual = results
            np.testing.assert_array_equal(actual[0], expected[0])
            self.assertEqual(actual[1:4], expected[1:4])
            self.assertTrue(actual[2])
            self.assertEqual(actual[4]['is_success'], not touched)
            self.assertEqual(actual[4]['reward_terms']['success'], 0. if touched else 120.)

    def test_clearance_rewards_insertion_only_with_room_and_lowering_after_the_rear_edge(self):
        env = self.make_env('stage2_clearance_progress')
        env.carried = True
        floor = FLOORS[env.color // 3]
        info = dict(placed=False, payload_position=np.array([env.goal[0], FRONT, floor + .09]),
                    payload_extent=np.array([.035, .052, .025]))
        env.data.qvel[env.payload_dof:env.payload_dof + 6] = 0.
        aligned = np.array([-.052, .023, .030, .040])
        blocked = aligned.copy()
        blocked[1] = -.001
        with (patch.object(env, '_horizontal_pose', return_value=1.),
              patch.object(env, '_gripper_bounds', return_value=(np.zeros((1, 3)), np.zeros((1, 3))))):
            safe = env._placement_potential(info, aligned)
            unsafe = env._placement_potential(info, blocked)
            self.assertGreater(safe[0], unsafe[0])
            self.assertGreater(safe[2], 0.)
            self.assertEqual(unsafe[2], 0.)
            self.assertEqual(safe[3], 0.)
            info['payload_position'][1:] = FRONT + .09, floor + .035
            after_rear_edge = env._placement_potential(info, np.array([-.142, 0., .030, .040]))
            self.assertGreater(after_rear_edge[3], 0.)

    def test_potential_has_no_discounted_loop_reward_and_clears_on_terminal_steps(self):
        env = self.make_env('stage2_clearance_progress')
        obs, info = env.reset(seed=3)
        opening = env._opening(info['payload_position'], info['payload_extent'])
        initial = np.array([1., 2., 0., 0.])
        env.placement_potential = initial.copy()
        with patch.object(env, '_placement_potential', side_effect=(initial * 3., initial)):
            terms = [env._placement_terms(info, opening, False, False, terminal)['transport']
                     for terminal in (False, False, True)]
        discounted = sum(env.reward_gamma**i * value for i, value in enumerate(terms))
        self.assertAlmostEqual(discounted, -initial[0])
        np.testing.assert_array_equal(env.placement_potential, np.zeros(4))
        self.assertEqual(obs.shape, (77,))

    def test_predictive_action_does_not_modify_live_physics(self):
        env = self.make_env('stage2_collision_preview')
        before = env.get_state()
        action = np.r_[[.55, -.33, .11, .8, -.9, .25], -.25]
        with (patch.object(env, '_collision_cost', wraps=env._collision_cost) as predict,
              patch.object(env, '_nearby_pairs', return_value=[(env.preview_geoms[0], env.shelf_indices[0])])):
            env._safe_action(action)
            self.assertGreaterEqual(predict.call_count, 1)
        after = env.get_state()
        np.testing.assert_array_equal(before['physics'], after['physics'])
        np.testing.assert_array_equal(before['task']['target_action'], after['task']['target_action'])

    def test_preview_and_reward_variants_replay_the_same_next_step_after_restore(self):
        for variant in ('stage2_clearance_progress', 'stage2_collision_preview',
                        'stage2_waypoint_insertion', 'stage2_straight_insertion', 'stage2_aligned_insertion'):
            with self.subTest(variant=variant):
                env = self.make_env(variant)
                action = np.linspace(-.21, .5, 7, dtype=np.float32)
                for _ in range(3):
                    env.step(action)
                saved = env.get_state()
                expected = env.step(action)
                env.set_state(saved)
                actual = env.step(action)
                np.testing.assert_allclose(actual[0], expected[0], atol=2.e-5, rtol=0)
                self.assertAlmostEqual(actual[1], expected[1], places=6)
                self.assertEqual(actual[2:4], expected[2:4])

    def test_aligned_insertion_credits_only_new_depth_traveled_in_the_valid_direction(self):
        env = self.make_env('stage2_aligned_insertion')
        env.carried = True
        opening = np.array([-.02, .02, .05, .05])
        tip = env.data.site_xpos[env.sites[0]].copy()
        info = dict(payload_position=np.array([0., .13, 1.]))
        env.best_insertion = 0.
        env._prior_payload_y = .12
        with patch.object(env, '_placement_progress', return_value=(0., .5, 0.)):
            env._entry_start = tip - [.01, .01, 0.]
            self.assertEqual(env._placement_terms(info, opening, False, False, False)['insertion'], 0.)
            self.assertEqual(env.best_insertion, 0.)

            env._entry_start = tip - [0., .01, 0.]
            self.assertEqual(env._placement_terms(info, opening, True, True, False)['insertion'], 0.)
            self.assertEqual(env.best_insertion, 0.)
            expected = 16. * .01 / env.insertion_depth
            self.assertAlmostEqual(env._placement_terms(info, opening, False, False, False)['insertion'], expected)
            self.assertEqual(env.best_insertion, .5)
            self.assertEqual(env._placement_terms(info, opening, False, False, False)['insertion'], 0.)

    def test_aligned_insertion_contact_bonus_preserves_strict_success(self):
        env = self.make_env('stage2_aligned_insertion')
        env.placement_hold_seconds = 0.
        action = np.zeros(7)
        for touch, bonus in ((False, 120.), (True, 40.)):
            env.reset(seed=31)
            env.episode_lifted = True
            info = dict(env.info(), placed=True, placed_color=env.color)
            with (patch.object(env, '_advance', return_value=(0., 0.)),
                  patch.object(env, '_safe_action', return_value=action),
                  patch.object(env, 'info', return_value=info),
                  patch.object(env, '_arm_touching_shelf', return_value=touch)):
                _, reward, terminated, truncated, result = env.step(action)
            self.assertTrue(terminated and result['settled_in_target'])
            self.assertFalse(truncated)
            self.assertEqual(result['is_success'], not touch)
            self.assertEqual(result['reward_terms']['success'], bonus)
            self.assertAlmostEqual(reward, sum(result['reward_terms'].values()))

    def test_tabletop_practice_only_changes_training_starts(self):
        env = self.make_env('stage2_aligned_insertion')
        home = env.target_action[:6].copy()
        env.cases = [dict(color=0, start=[.18, -.195, .627], home=home, grip_starts=[home] * 5)]
        with patch.object(env, 'recovery_start_fraction', 1.):
            _, info = env.reset(seed=0)
            self.assertTrue(info['recovery_start'])
            self.assertEqual(env.recovery_seconds, 0.)
            self.assertFalse(info['grasped'][0])
            env.split = 'validation'
            _, info = env.reset(seed=VALIDATION_SEED)
            self.assertFalse(info['recovery_start'])
            self.assertIsNone(env.recovery_seconds)

    def test_straight_insertion_requires_clear_aligned_forward_progress(self):
        env = self.make_env('stage2_straight_insertion')
        env.carried = True
        opening = np.array([-.02, .02, .05, .05])
        tip = env.data.site_xpos[env.sites[0]].copy()
        for delta, touch, aligned, expected in (
                ([0., .01, 0.], False, True, 8.),
                ([.01, .01, 0.], False, True, 0.),
                ([0., -.01, 0.], False, True, 0.),
                ([0., .01, 0.], True, True, 0.),
                ([0., .01, 0.], False, False, 0.)):
            with self.subTest(delta=delta, touch=touch, aligned=aligned):
                env._entry_start = tip - delta if aligned else None
                env.best_insertion = 0.
                with patch.object(env, '_placement_progress', return_value=(0., .5, 0.)):
                    terms = env._placement_terms({}, opening, touch, touch, False)
                    self.assertAlmostEqual(terms['insertion'], expected)
                    self.assertEqual(env._placement_terms({}, opening, touch, touch, False)['insertion'], 0.)

    def test_tabletop_drop_updates_observed_position_and_allows_recovery(self):
        env = self.make_env('stage2_straight_insertion')
        env.data.qpos[env.payload_qpos:env.payload_qpos+3] = [.23, -.27, TABLE + .075]
        env.episode_lifted = True
        mujoco.mj_forward(env.model, env.data)
        initial = env.info()['payload_position'].copy()
        action = np.zeros(7)
        for _ in range(50):
            obs, _, terminated, _, info = env.step(action)
            self.assertFalse(terminated)
            if info['table_drops']:
                break
        self.assertEqual(info['table_drops'], 1)
        self.assertLess(info['payload_position'][2], initial[2] - .03)
        first_payload_coordinate = env.payload_qpos + env.payload_dof + 3
        np.testing.assert_allclose(obs[first_payload_coordinate:first_payload_coordinate+3], info['payload_position'])
        np.testing.assert_allclose(obs[-11:-8], env.goal - info['payload_position'], atol=1.e-7)
        for _ in range(60):
            _, _, terminated, _, info = env.step(action)
            self.assertFalse(terminated)
        self.assertGreater(env.recovery_seconds, 1.)
        env.carried = True
        info = dict(info, payload_position=np.array([.23, -.27, TABLE + .045]), vertical_half_extent=.025)
        self.assertFalse(env._additional_failure(info))
        self.assertIsNotNone(env.recovery_seconds)
        info['payload_position'][2] += .015
        self.assertFalse(env._additional_failure(info))
        self.assertIsNone(env.recovery_seconds)
        self.assertEqual(env.table_recoveries, 1)
        env.carried = False
        env.recovery_seconds = env.recovery_limit - env.dt
        self.assertTrue(env._additional_failure(info))
        self.assertTrue(info['table_drop_timeout'])
