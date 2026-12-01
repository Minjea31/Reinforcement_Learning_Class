from unittest import TestCase
from unittest.mock import patch

import numpy as np

from simulation.curriculum import make_env
from simulation.shelf_sorting import FLOORS, FRONT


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
        for variant in ('stage2_clearance_progress', 'stage2_collision_preview', 'stage2_waypoint_insertion'):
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
