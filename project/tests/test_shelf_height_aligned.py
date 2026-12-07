from unittest import TestCase
from unittest.mock import patch

import numpy as np

from simulation.curriculum import make_env
from simulation.shelf_height_aligned import EARLY_OPEN_COST
from simulation.shelf_sorting import FLOORS, FRONT


class ShelfHeightAlignedTests(TestCase):
    def make_env(self, stage=2):
        env = make_env(dict(task_mode='shelf_sorting', mode='shelf_curriculum', stage=stage,
                            tactile=True, goal_delta=True, final_boss=True, centered_pickup=True,
                            height_aligned_placement=True, placement_hold_seconds=0.))
        self.addCleanup(env.close)
        env.reset(seed=31, options={'layout': dict(color=4, start=[.18, -.195, .627])})
        return env

    def test_transport_rewards_moving_clear_of_lip_and_rising(self):
        env = self.make_env()
        env.carried = True
        info = env.info()
        near_and_low = [.01, -.12, .18, .025]
        behind_lip = [-.02, -.12, .18, .025]
        free_to_rise = [.05, -.12, .18, .025]
        at_correct_height = [.05, .02, .04, .025]
        near = env._transport_potential(info, near_and_low)
        outside = env._transport_potential(info, free_to_rise)
        self.assertLess(env._transport_potential(info, behind_lip), near)
        self.assertLess(near, outside)
        self.assertLess(outside, env._transport_potential(info, at_correct_height))

    def test_opening_penalty_depends_on_target_support_geometry_and_keeps_termination(self):
        env = self.make_env()
        extent = np.array([.035, .05, .025])
        for safe_release, touched, success_bonus in ((False, False, 0.), (True, False, 120.), (True, True, 40.)):
            with self.subTest(safe_release=safe_release, touched=touched):
                env.reset(seed=31, options={'layout': dict(color=4, start=[.18, -.195, .627])})
                env.carried = env.episode_lifted = True
                env.target_action[6] = -.4
                z = FLOORS[1] + extent[2] + (.005 if safe_release else -.24)
                info = dict(env.info(), payload_position=np.array([0., FRONT + .06, z]), payload_extent=extent,
                            placed_color=4 if safe_release else -1, placed=safe_release)
                action = np.r_[np.zeros(6), 1.]
                with (patch.object(env, '_advance', return_value=(0., 0.)),
                      patch.object(env, '_safe_action', return_value=action),
                      patch.object(env, 'info', return_value=info),
                      patch.object(env, '_arm_touching_shelf', return_value=touched)):
                    _, reward, terminated, _, result = env.step(action)
                self.assertAlmostEqual(result['reward_terms']['premature_release'], 0. if safe_release else -EARLY_OPEN_COST)
                self.assertEqual(result['release_ready'], safe_release)
                self.assertEqual(terminated, safe_release)
                self.assertEqual(result['is_success'], safe_release and not touched)
                self.assertEqual(result['reward_terms']['success'], success_bonus)
                self.assertAlmostEqual(reward, sum(result['reward_terms'].values()))

    def test_stage_one_and_checkpoint_replay(self):
        env = self.make_env(stage=1)
        env.configure(1, 0, 'grasp')
        obs, info = env.reset(seed=31, options={'layout': dict(color=4, start=[.18, -.195, .627])})
        self.assertEqual(obs.shape, (77,))
        self.assertFalse(info['grasped'][0])
        with (patch.object(env, '_advance', return_value=(0., 0.)),
              patch.object(env, 'info', return_value=dict(info, grasped=(True,))),
              patch('simulation.shelf_sorting.grasp_quality', return_value=.8)):
            for _ in range(5):
                _, _, done, _, result = env.step(np.zeros(7))
        self.assertTrue(done and result['is_success'])
        self.assertAlmostEqual(result['reward_terms']['centered_grip'], 2.4)

        env.configure(2, 1)
        env.reset(seed=31)
        action = np.linspace(-.2, .3, 7)
        env.step(action)
        saved = env.get_state()
        expected = env.step(action)
        env.set_state(saved)
        replay = env.step(action)
        np.testing.assert_allclose(expected[0], replay[0], atol=2.e-5, rtol=0)
        self.assertAlmostEqual(expected[1], replay[1])
