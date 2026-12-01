import json
from unittest import TestCase
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from evaluation.shelf_evaluation import evaluate_shelf
from simulation.curriculum import Curriculum, make_env
from simulation.grasp_quality import face_centering, grasp_quality, pad_depth
from simulation.shelf_clear_insertion import CLEAR_INSERTION_OBS_DIM, ShelfStage2ClearInsertionEnv
from simulation.shelf_sorting import FRONT, LEGACY_OBS_DIM, OBS_DIM, PICKUP_GOALS, TABLE, ShelfSortingEnv, cell_center
from training.shelf_worker import configure, observe_curriculum


class ShelfSortingTests(TestCase):
    def setUp(self):
        self.env = ShelfSortingEnv()
        self.addCleanup(self.env.close)

    def test_seeded_color_channels_and_seven_actions(self):
        first,info = self.env.reset(seed=413)
        second,_ = self.env.reset(seed=413)
        np.testing.assert_array_equal(first,second)
        self.assertEqual(first.shape,(OBS_DIM,))
        self.assertEqual(self.env.action_space.shape,(7,))
        self.assertEqual(first[41:50].sum(),1.)
        self.assertEqual(np.argmax(first[41:50]),self.env.color)
        self.assertEqual(self.env.model.nmocap,0)
        self.assertEqual(mujoco.mj_name2id(self.env.model,mujoco.mjtObj.mjOBJ_GEOM,'obstacle'),-1)
        self.assertNotIn('obstacle_color',info)
        self.assertNotIn('obstacle_contacts',info)
        self.assertEqual(self.env.mass,1.)

    def test_saved_legacy_scene_keeps_its_obstacle_state(self):
        env = ShelfSortingEnv(shelf_version=1)
        self.addCleanup(env.close)
        observation,info = env.reset(seed=413)
        np.testing.assert_array_equal(env.set_state(env.get_state()),observation)
        self.assertEqual(env.model.nmocap,1)
        self.assertEqual(observation.shape,(LEGACY_OBS_DIM,))
        self.assertEqual(np.argmax(observation[56:65]),info['obstacle_color'])

    def test_tactile_observation_adds_independent_forces_to_the_same_state(self):
        env = make_env(dict(task_mode='shelf_sorting',tactile=True))
        self.addCleanup(env.close)
        baseline, _ = self.env.reset(seed=413)
        observation, _ = env.reset(seed=413)
        self.assertEqual(observation.shape,(OBS_DIM + 2,))
        np.testing.assert_array_equal(observation[:-2],baseline)
        np.testing.assert_array_equal(observation[-2:],[0.,0.])
        with patch.object(env,'_pad_forces',return_value=np.array([.5,200.])):
            measured = env.set_state(env.get_state())
        np.testing.assert_array_equal(measured[:-2],baseline)
        np.testing.assert_allclose(measured[-2:],[np.log1p(.5)/np.log1p(200.),1.])

    def test_centered_pickup_scores_pad_depth_and_requires_a_stable_grasp(self):
        env = make_env(dict(task_mode='shelf_sorting', mode='shelf_curriculum', tactile=True,
                            centered_pickup=True, stage=1, level=0, pickup_goal='lift_1cm'))
        self.addCleanup(env.close)
        env.reset(seed=31)
        pad = env.pads[0]
        center = env.data.geom_xpos[pad]
        axis = env.data.geom_xmat[pad].reshape(3, 3)[:, 2] * env.model.geom_size[pad, 2]
        self.assertAlmostEqual(pad_depth(env.model, env.data, pad, center - axis), 0.)
        self.assertAlmostEqual(pad_depth(env.model, env.data, pad, center), .8)
        self.assertAlmostEqual(pad_depth(env.model, env.data, pad, center + .25 * axis), 1.)
        self.assertEqual(grasp_quality(env.model, env.data, env.payload_geom, env.pads, depth=True), 0.)
        info = dict(env.info(), grasped=(True,))
        with patch.object(env, '_advance', return_value=(0., 0.)), patch.object(env, 'info', return_value=info):
            with patch('simulation.shelf_sorting.grasp_quality', side_effect=(.4, .1, .9, 1.)) as quality:
                for _ in range(4):
                    env.step(np.zeros(7))
                quality.assert_not_called()
                _, reward, _, _, result = env.step(np.zeros(7))
                self.assertAlmostEqual(result['reward_terms']['centered_grip'], 1.2)
                self.assertAlmostEqual(reward, sum(result['reward_terms'].values()))
                saved = env.get_state()
                self.assertEqual(env.step(np.zeros(7))[4]['reward_terms']['centered_grip'], 0.)
                self.assertAlmostEqual(env.step(np.zeros(7))[4]['reward_terms']['centered_grip'], 1.5)
                env.set_state(saved)
                self.assertAlmostEqual(env.step(np.zeros(7))[4]['reward_terms']['centered_grip'], 1.8)
                env.configure(2, 0)
                self.assertNotIn('centered_grip', env.step(np.zeros(7))[4]['reward_terms'])
        env.reset(seed=32)
        self.assertEqual(env.best_centered_grip, 0.)

    def test_cartesian_action_moves_up_and_restores_the_next_step(self):
        env = make_env(dict(task_mode='shelf_sorting', tactile=True, mode='shelf_curriculum',
                            cartesian_controller=True, stage=1, level=0, pickup_goal='grasp'))
        self.addCleanup(env.close)
        observation, _ = env.reset(seed=31)
        self.assertEqual(observation.shape, (68,))
        first_height = env.data.site_xpos[env.sites[0], 2]
        action = np.array([0., 0., 1., 0., 0., 0., 0.])
        for _ in range(5):
            env.step(action)
        self.assertGreater(env.data.site_xpos[env.sites[0], 2], first_height + .004)
        saved = env.get_state()
        before = env.step(action)
        env.set_state(saved)
        after = env.step(action)
        np.testing.assert_allclose(before[0], after[0], atol=1e-6)
        self.assertEqual(before[1:4], after[1:4])

    def test_cartesian_goal_delta_adds_target_offset_without_changing_existing_inputs(self):
        config = dict(task_mode='shelf_sorting', tactile=True, mode='shelf_curriculum',
                      cartesian_controller=True, stage=1, level=0, pickup_goal='grasp')
        baseline = make_env(config)
        env = make_env(dict(config, goal_delta=True))
        self.addCleanup(baseline.close)
        self.addCleanup(env.close)
        for seed in (31, 32, 413):
            old, _ = baseline.reset(seed=seed)
            observation, _ = env.reset(seed=seed)
            self.assertEqual(observation.shape, (71,))
            self.assertTrue(env.observation_space.contains(observation))
            np.testing.assert_array_equal(observation[:-3], old)
            expected = cell_center(env.color) - env.data.xpos[env.payload_id]
            np.testing.assert_allclose(observation[-3:], expected)
        saved = env.get_state()
        displacement = np.array([.01, -.02, .03])
        env.data.qpos[env.payload_qpos:env.payload_qpos + 3] += displacement
        mujoco.mj_forward(env.model, env.data)
        np.testing.assert_allclose(env._observation()[-3:], observation[-3:] - displacement, atol=1e-7)
        np.testing.assert_array_equal(env.set_state(saved), observation)

    def test_grasp_strength_scores_depth_and_the_weaker_pad_and_penalizes_shallow_contact(self):
        env = make_env(dict(task_mode='shelf_sorting', tactile=True, mode='shelf_curriculum',
                            cartesian_controller=True, grasp_strength=True, stage=1, level=0,
                            pickup_goal='lift_1cm'))
        self.addCleanup(env.close)
        observation, _ = env.reset(seed=31)
        self.assertEqual(observation.shape, (72,))
        self.assertTrue(env.observation_space.contains(observation))
        self.assertTrue(env._pickup_setup(env.data.xpos[env.payload_id]) >= 0.)
        self.assertEqual(env._pickup_setup(env.data.xpos[env.payload_id] + [1., 0., 0.]), 0.)
        saved = env.get_state()
        info = env.info()
        info['grasped'] = (True,)
        with (patch.object(env, '_advance', return_value=(0., 0.)),
              patch.object(env, 'info', return_value=info),
              patch.object(env, '_pad_forces', return_value=np.array([90., 3.])) as forces,
              patch('simulation.shelf_grasp_strength.grasp_quality', return_value=0.) as quality):
            action = np.zeros(7)
            for _ in range(2):
                _, _, _, _, result = env.step(action)
                self.assertEqual(result['reward_terms']['shallow_grip'], 0.)
            _, reward, ended, _, result = env.step(action)
            self.assertFalse(ended)
            self.assertAlmostEqual(result['reward_terms']['shallow_grip'], -.16)
            self.assertEqual(result['reward_terms']['grip_force'], 0.)
            self.assertAlmostEqual(reward, sum(result['reward_terms'].values()))

            quality.return_value = .45
            _, _, _, _, result = env.step(action)
            self.assertAlmostEqual(result['reward_terms']['grip_depth'], 10.)
            self.assertAlmostEqual(result['reward_terms']['grip_force'], 1.5)
            self.assertEqual(result['reward_terms']['shallow_grip'], 0.)
            forces.return_value = np.array([90., 12.])
            _, _, _, _, result = env.step(action)
            self.assertAlmostEqual(result['reward_terms']['grip_force'], 4.5)
            forces.return_value = np.array([120., 100.])
            _, _, _, _, result = env.step(action)
            self.assertEqual(result['reward_terms']['grip_force'], 0.)
            self.assertFalse(result['is_success'])
        np.testing.assert_array_equal(env.set_state(saved), observation)

    def test_clear_insertion_penalizes_contact_and_requires_a_clean_episode(self):
        config = dict(task_mode='shelf_sorting', mode='shelf_curriculum', stage=2, tactile=True,
                      stage2_clear_insertion=True, goal_delta=True)
        env = make_env(config)
        self.addCleanup(env.close)
        self.assertIsInstance(env, ShelfStage2ClearInsertionEnv)
        obs, info = env.reset(seed=31)
        self.assertEqual(obs.shape, (CLEAR_INSERTION_OBS_DIM,))
        action = np.zeros(7, dtype=np.float32)
        env.episode_lifted = True
        env.placement_cell = env.color
        saved = env.get_state()
        info.update(placed_color=-1, placed=False)
        with (patch.object(env, '_advance', return_value=(0., 0.)),
              patch.object(env, 'info', return_value=info),
              patch.object(env, '_arm_touching_shelf', side_effect=(True, True, False, True, False, False))):
            for cost in (-.50, -.05, 0., -.50):
                _, reward, ended, _, result = env.step(action)
                self.assertFalse(ended)
                self.assertEqual(result['reward_terms']['arm_shelf_contact'], cost)
                self.assertAlmostEqual(reward, sum(result['reward_terms'].values()))
            info.update(placed_color=env.color, placed=True)
            env.placement_hold = 1. - env.dt
            env.placement_cell = env.color
            _, _, ended, _, result = env.step(action)
            self.assertTrue(ended)
            self.assertTrue(result['settled_in_target'])
            self.assertFalse(result['is_success'])
            self.assertEqual(result['arm_shelf_contact_events'], 2)
            self.assertEqual(result['reward_terms']['success'], 0.)
            env.set_state(saved)
            env.placement_hold = 1. - env.dt
            _, _, ended, _, result = env.step(action)
            self.assertTrue(ended and result['is_success'])
            self.assertEqual(result['reward_terms']['success'], 120.)

    def test_stage2_alignment_rewards_a_new_best_near_the_entry_once(self):
        env = make_env(dict(task_mode='shelf_sorting', mode='shelf_curriculum', stage=2,
                            tactile=True, stage2_alignment=True))
        self.addCleanup(env.close)
        obs, info = env.reset(seed=31)
        self.assertEqual(obs.shape, (OBS_DIM + 2,))
        info['payload_position'] = np.array([env.goal[0], FRONT - .06, env.goal[2] + .02])
        info['grasped'] = (True,)
        rotation = env.data.xmat[env.payload_id].reshape(3, 3)
        diagonal = np.sqrt(.5)
        rotation[:] = [[diagonal, -diagonal, 0.], [diagonal, diagonal, 0.], [0., 0., 1.]]
        self.assertAlmostEqual(env._entry_alignment(info), 0.)
        rotation[:] = np.eye(3)
        self.assertAlmostEqual(env._entry_alignment(info), 1.)
        self.assertAlmostEqual(env._entry_alignment(dict(info, grasped=(False,))), 0.)
        with patch.object(env, '_advance', return_value=(0., 0.)), patch.object(env, 'info', return_value=info):
            _, reward, _, _, first = env.step(np.zeros(7))
            first_bonus = first['reward_terms']['entry_alignment']
            _, _, _, _, second = env.step(np.zeros(7))
        self.assertAlmostEqual(first_bonus, 2.)
        self.assertAlmostEqual(second['reward_terms']['entry_alignment'], 0.)
        self.assertGreater(reward, 1.)
        saved = env.get_state()
        env.reset(seed=31)
        env.set_state(saved)
        self.assertAlmostEqual(env.best_alignment, 1.)

    def test_alignment_training_finishes_at_stage2_level4(self):
        config = dict(env_config={'stage2_alignment': True}, level_pass_steps={})
        controller = Curriculum(stage=2, level=4)
        self.assertFalse(observe_curriculum(config, controller, .8, 10))
        self.assertFalse(observe_curriculum(config, controller, .8, 20))
        self.assertTrue(controller.stage_complete)
        self.assertEqual((controller.stage, controller.level), (2, 4))
        self.assertEqual(config['level_pass_steps'], {'2:4': 20})

    def test_stage2_partial_entry_rewards_the_payload_edge_before_its_center(self):
        config = dict(task_mode='shelf_sorting', mode='shelf_curriculum', stage=2, tactile=True)
        baseline = make_env(config)
        variant = make_env(dict(config, stage2_partial_insertion=True))
        for env in (baseline, variant):
            self.addCleanup(env.close)
            env.reset(seed=31)
            env.grasp_seconds, env.episode_lifted = .1, True
        info = variant.info()
        info['grasped'] = (True,)
        info['payload_position'] = np.array([variant.goal[0], FRONT - .02, variant.goal[2] + .01])
        rewards = []
        for env in (baseline, variant):
            with patch.object(env, '_advance', return_value=(0., 0.)), patch.object(env, 'info', return_value=info):
                _, _, finished, _, first = env.step(np.zeros(7))
                rewards.append(first['reward_terms']['insertion'])
                _, _, _, _, second = env.step(np.zeros(7))
            self.assertFalse(finished)
            self.assertFalse(first['is_success'])
            self.assertAlmostEqual(second['reward_terms']['insertion'], 0.)
        self.assertAlmostEqual(rewards[0], 0.)
        self.assertGreater(rewards[1], 0.)
        outside = dict(info, payload_position=info['payload_position'] + [.22, 0., 0.])
        self.assertAlmostEqual(variant._progress(outside)[4], 0.)

    def grasp_recovery_env(self):
        env = make_env(dict(task_mode='shelf_sorting', mode='shelf_curriculum', stage=2,
                            tactile=True, stage2_grasp_recovery=True))
        self.addCleanup(env.close)
        env.reset(seed=31)
        env.episode_lifted = True
        return env

    def test_table_drop_times_out_a_second_after_contact(self):
        env = self.grasp_recovery_env()
        env.data.qpos[env.payload_qpos:env.payload_qpos+3] = [.70, -.40, TABLE + .027]
        mujoco.mj_forward(env.model, env.data)
        action = np.zeros(7)
        for _ in range(10):
            _, _, terminated, _, info = env.step(action)
            self.assertFalse(terminated)
            self.assertFalse(info['fallen'])
            if env.recovery_seconds is not None:
                break
        self.assertEqual(env.recovery_seconds, 0.)
        for _ in range(25):
            self.assertFalse(env.step(action)[2])
        saved = env.get_state()
        env.set_state(saved)
        self.assertAlmostEqual(env.recovery_seconds, .5)
        for _ in range(24):
            self.assertFalse(env.step(action)[2])
        _, _, terminated, truncated, info = env.step(action)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertTrue(info['table_drop_timeout'])
        self.assertEqual(info['reward_terms']['failure'], -25.)

    def test_regrasp_clears_timeout_and_centered_face_scores_higher(self):
        env = self.grasp_recovery_env()
        env.recovery_seconds = .99
        env.grasp_seconds = .08
        info = dict(env.info(), grasped=(True,))
        with patch.object(env, '_advance', return_value=(0., 0.)), patch.object(env, 'info', return_value=info):
            self.assertFalse(env.step(np.zeros(7))[2])
        self.assertIsNone(env.recovery_seconds)

        geom = env.payload_geom
        rotation = env.data.geom_xmat[geom].reshape(3, 3)
        half_size = env.model.geom_size[geom]
        normal = rotation[:, 1]
        center = env.data.geom_xpos[geom] + half_size[1] * normal
        edge = center + .9 * half_size[0] * rotation[:, 0]
        self.assertAlmostEqual(face_centering(env.model, env.data, geom, center, normal), 1.)
        self.assertAlmostEqual(face_centering(env.model, env.data, geom, edge, normal), .1)

    def test_correct_shelf_release_can_settle_without_starting_recovery(self):
        env = self.grasp_recovery_env()
        env.data.qpos[env.payload_qpos:env.payload_qpos+3] = env.goal + [0., 0., .001]
        mujoco.mj_forward(env.model, env.data)
        for _ in range(100):
            _, _, terminated, _, info = env.step(np.zeros(7))
            self.assertIsNone(env.recovery_seconds)
            if terminated:
                break
        self.assertTrue(info['is_success'])

    def settled_trial(self, color, lifted):
        env = self.env
        env.reset(seed=31,options={'layout':dict(color=3,start=[.18,-.195,.627])})
        point = cell_center(color)
        env.data.qpos[env.payload_qpos:env.payload_qpos+3] = point+[0.,0.,.001]
        env.episode_lifted = lifted
        mujoco.mj_forward(env.model,env.data)
        for _ in range(100):
            _,_,done,_,info = env.step(np.zeros(7))
            if done:
                break
        return info

    def test_correct_slot_requires_a_prior_lift_and_physical_release(self):
        unlifted = self.settled_trial(3,False)
        self.assertFalse(unlifted['is_success'])
        correct = self.settled_trial(3,True)
        self.assertTrue(correct['is_success'])
        self.assertEqual(correct['placed_color'],3)
        self.assertGreaterEqual(correct['success_hold_seconds'],1.)
        wrong = self.settled_trial(4,True)
        self.assertFalse(wrong['is_success'])
        self.assertTrue(wrong['wrong_color'])
        self.assertLess(wrong['episode_return'],correct['episode_return'])

    def test_immediate_completion_requires_a_valid_released_placement(self):
        for variant in ({}, {'tactile': True, 'cartesian_controller': True},
                        {'tactile': True, 'stage2_clear_insertion': True, 'goal_delta': True}):
            with self.subTest(variant=variant):
                env = make_env(dict(task_mode='shelf_sorting', mode='shelf_curriculum',
                                    stage=2, level=0, placement_hold_seconds=0., **variant))
                self.addCleanup(env.close)
                env.reset(seed=31)
                action = np.zeros(7)
                info = dict(env.info(), placed=False, placed_color=-1)
                with (patch.object(env, '_advance', return_value=(0., 0.)),
                      patch.object(env, 'info', return_value=info)):
                    self.assertFalse(env.step(action)[2])
                    info.update(placed=True, placed_color=env.color)
                    self.assertFalse(env.step(action)[2])  # No prior lift.
                    env.episode_lifted = True
                    _, reward, ended, truncated, result = env.step(action)
                    self.assertTrue(ended and result['is_success'])
                    self.assertFalse(truncated)
                    self.assertAlmostEqual(result['success_hold_seconds'], env.dt)
                    self.assertEqual(result['reward_terms']['success'], 120.)
                    self.assertAlmostEqual(reward, sum(result['reward_terms'].values()))

    def test_supported_overhang_in_the_target_cell_ends_immediately(self):
        for enabled, color, inset, expected in (
                (False, 1, .028, False), (True, 1, .028, True),
                (True, 2, .028, False), (True, 1, .005, False)):
            with self.subTest(enabled=enabled, color=color, inset=inset):
                env = make_env(dict(task_mode='shelf_sorting', mode='shelf_curriculum',
                                    stage=2, level=0, placement_hold_seconds=0.,
                                    placement_allow_overhang=enabled))
                self.addCleanup(env.close)
                env.reset(seed=31, options={'layout': dict(color=1, start=[.18, -.195, .627])})
                position = cell_center(color)
                position[1] = .10 + inset
                env.data.qpos[env.payload_qpos:env.payload_qpos + 3] = position + [0., 0., .001]
                env.episode_lifted = True
                mujoco.mj_forward(env.model, env.data)
                for _ in range(30):
                    _, _, terminated, _, info = env.step(np.zeros(7))
                    if terminated:
                        break
                self.assertEqual(info['is_success'], expected)
                if expected:
                    self.assertTrue(terminated)
                    self.assertAlmostEqual(info['success_hold_seconds'], env.dt)

    def test_roundtrip_preserves_the_next_physical_step(self):
        self.env.reset(seed=41)
        action = np.linspace(-.2,.2,7)
        self.env.step(action)
        saved = self.env.get_state()
        first = self.env.step(action)
        self.env.set_state(saved)
        replay = self.env.step(action)
        np.testing.assert_allclose(replay[0],first[0],atol=1.e-6)
        self.assertAlmostEqual(replay[1],first[1],places=7)

    def test_pickup_goals_require_distinct_grasp_lift_and_hold_thresholds(self):
        env = make_env(dict(task_mode='shelf_sorting', tactile=True, mode='shelf_curriculum',
                            stage=1, level=0))
        self.addCleanup(env.close)
        for goal, clearance, hold, expected in (
            ('grasp', 0., 0., True),
            ('lift_1cm', .009, 0., False),
            ('lift_1cm', .01, 0., True),
            ('lift_3cm', .029, 0., False),
            ('lift_3cm', .03, 0., True),
            ('hold_1s', .03, 0., False),
            ('hold_1s', .03, 1. - env.dt, True),
        ):
            with self.subTest(goal=goal, clearance=clearance, hold=hold):
                env.configure(1, 0, goal)
                env.reset(seed=31)
                env.grasp_seconds, env.lift_hold = .1, hold
                info = env.info()
                info['grasped'] = [True]
                info['payload_position'] = info['payload_position'].copy()
                info['payload_position'][2] = TABLE + info['vertical_half_extent'] + clearance
                with patch.object(env, '_advance', return_value=(0., 0.)), patch.object(env, 'info', return_value=info):
                    _, _, terminated, _, result = env.step(np.zeros(7))
                self.assertEqual(result['is_success'], expected)
                self.assertEqual(terminated, expected)

    def test_pickup_promotion_roundtrips_before_normal_level_promotion(self):
        controller = Curriculum(stage=1, level=0)
        config = dict(env_config={}, split_pickup=True, pickup_goal=PICKUP_GOALS[0], level_pass_steps={})
        for index, goal in enumerate(PICKUP_GOALS):
            configure(config, controller)
            self.assertEqual(config['env_config']['pickup_goal'], goal)
            self.assertFalse(observe_curriculum(config, controller, .8, index * 10 + 1))
            self.assertFalse(observe_curriculum(config, controller, .6, index * 10 + 2))
            self.assertFalse(observe_curriculum(config, controller, .8, index * 10 + 3))
            configure(config, controller)
            config = json.loads(json.dumps(config))
            controller = Curriculum(**config['level_controller'])
            self.assertTrue(observe_curriculum(config, controller, .8, index * 10 + 4))
        configure(config, controller)
        self.assertEqual((controller.stage, controller.level), (1, 1))
        self.assertNotIn('pickup_goal', config['env_config'])
        self.assertEqual(config['level_pass_steps'], {'1:0:grasp': 4, '1:0:lift_1cm': 14,
                                                      '1:0:lift_3cm': 24, '1:0': 34})

    def test_validation_serializes_lifted_episodes(self):
        class Policy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))

            def sample(self, observation, deterministic=False):
                return torch.zeros((len(observation),7)), None, None, None

        base_step = self.env.step

        def step(action):
            obs,reward,done,truncated,info = base_step(action)
            info['episode_lifted'] = np.bool_(True)
            return obs,reward,done,truncated,info

        with patch('evaluation.shelf_evaluation.make_env',return_value=self.env),patch.object(self.env,'step',step):
            result = evaluate_shelf(Policy(),lambda obs:obs,1,41,2,.999,env_config={})
        self.assertTrue(json.loads(json.dumps(result))['records'][0]['lifted'])
