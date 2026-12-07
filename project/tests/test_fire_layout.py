"""Regression checks for the ceiling grid and the occluding partition."""
import unittest
from unittest.mock import patch

import numpy as np

from simulation.fire_layout import RAIL_LINES, ROOM_HEIGHT, WALL_HEIGHT, partition_hit, rail_move, rail_routes
from simulation.fire_suppression import CeilingFireNozzle
from simulation.fire_warehouse_damaged_rails import (
    SEGMENT_BREAKS, WarehouseDamagedRailsEnv, WarehouseWideRailRecoveryEnv, rail_network,
)
from simulation.fire_warehouse_rail_escape import WarehouseWideFireRailEscapeEnv
from simulation.fire_warehouse_spray_preview import (
    WarehouseObstaclePenaltyEnv, WarehouseSprayGateEnv, WarehouseSprayPreviewEnv, WarehouseSprayReaimEnv,
)
from simulation.fire_warehouse_transition import STAGES as TRANSITION_STAGES, WarehouseWideFireTransitionEnv


class FireLayoutTest(unittest.TestCase):
    def test_rail_escape_pays_for_actual_retreat_and_one_detour_entry(self):
        env = WarehouseWideFireRailEscapeEnv(TRANSITION_STAGES[0])
        self.addCleanup(env.close)
        env.reset(seed=14, options={"obstacle_count": 0})
        state = env.get_state()
        state["first_fire_seconds"] = 1.
        state["intensity"][1 - env.target] = 0.
        state["damage_ids"] = (0,)
        env.set_state(state)
        env.data.mocap_pos[0, :2] = [-3.9, -5.3]
        env.reachable_stations[env.target] = np.array([[0., -5.3]])
        env._aim_potential()
        forward = np.r_[1., np.zeros(8)]
        for _ in range(env.blocked_steps_to_arm):
            info = env.step(forward)[4]
            self.assertEqual(info["reward_terms"]["damaged_rail"], -.15)
            self.assertEqual(info["reward_terms"]["rail_escape_retreat"], 0.)
        self.assertEqual(info["rail_escape_entries"], 1)
        np.testing.assert_allclose(env.escape_junction, [-6.4, -5.3])

        self.assertGreater(env.step(-forward)[4]["reward_terms"]["rail_escape_retreat"], 0.)
        self.assertEqual(env.step(forward)[4]["reward_terms"]["rail_escape_retreat"], 0.)
        self.assertEqual(env.step(-forward)[4]["reward_terms"]["rail_escape_retreat"], 0.)
        for _ in range(20):
            if np.allclose(env.data.mocap_pos[0, :2], env.escape_junction):
                break
            env.step(-forward)
        np.testing.assert_allclose(env.data.mocap_pos[0, :2], env.escape_junction)
        self.assertAlmostEqual(env.escape_retreat_paid, env.retreat_limit)
        _, reward, _, _, info = env.step(np.r_[0., 1., np.zeros(7)])
        self.assertEqual(reward, sum(info["reward_terms"].values()))
        self.assertEqual(info["reward_terms"]["rail_escape_turn"], env.junction_reward)
        self.assertEqual(env.step(np.r_[0., 1., np.zeros(7)])[4]["reward_terms"]["rail_escape_turn"], 0.)

        restored = WarehouseWideFireRailEscapeEnv()
        self.addCleanup(restored.close)
        restored.set_state(env.get_state())
        self.assertEqual(restored._info()["rail_escape_turns"], 1)

    def test_next_fire_transition_reward_tracks_detour_and_counts_effective_hits_once(self):
        env = WarehouseWideFireTransitionEnv(TRANSITION_STAGES[0])
        self.addCleanup(env.close)
        env.reset(seed=14, options={"obstacle_count": 0})
        self.assertEqual(env.fire_count, 2)
        self.assertEqual(len(env.damage_ids), 1)
        state = env.get_state()
        state["first_fire_seconds"] = 1.
        state["intensity"][1 - env.target] = 0.
        state["damage_ids"] = (0,)
        env.set_state(state)
        env.data.mocap_pos[0, :2] = [-3.9, -5.3]
        env.reachable_stations[env.target] = np.array([[0., -5.3]])
        env._aim_potential()
        forward = np.r_[1., np.zeros(8)]
        blocked = env.step(forward)[4]["reward_terms"]
        self.assertAlmostEqual(blocked["rail_approach"], 0.)
        self.assertEqual(blocked["damaged_rail"], -.15)
        detour = env.step(-forward)[4]["reward_terms"]
        self.assertGreater(detour["rail_approach"], 0.)
        retreat = env.step(forward)[4]["reward_terms"]
        self.assertAlmostEqual(retreat["rail_approach"], -detour["rail_approach"])

        def cool_target(_water, _trajectory):
            env.intensity[env.target, 0] -= .09

        spray = np.r_[np.zeros(8), .5]
        with (patch.object(env, "_estimated_hit_rate", return_value=.2),
              patch.object(WarehouseSprayPreviewEnv, "_apply_spray", side_effect=cool_target)):
            earned = [env.step(spray)[4]["reward_terms"]["next_fire_hit"] for _ in range(3)]
        self.assertEqual(earned, [0., .50, 0.])
        restored = WarehouseWideFireTransitionEnv()
        self.addCleanup(restored.close)
        restored.set_state(env.get_state())
        self.assertEqual(restored.next_fire_hits, {env.target})
        self.assertEqual(restored.scenario, TRANSITION_STAGES[0])
        self.assertEqual(restored._info()["next_fire_hits"], 1)

    def test_damaged_span_routes_around_gap_and_blocks_crossing(self):
        network = rail_network((0,))
        start = np.array([-6.4, -5.3])
        distances, waypoints = network.routes(start, [[0., -5.3]])
        np.testing.assert_allclose(distances, [17.])
        np.testing.assert_allclose(waypoints, [[-6.4, 0.]])
        clipped, blocked = network.clamp_move(np.array([-3.60, -5.3]), np.array([-3.44, -5.3]))
        self.assertTrue(blocked)
        np.testing.assert_allclose(clipped, [-3.55, -5.3])
        _, blocked = network.clamp_move(clipped, np.array([-3.71, -5.3]))
        self.assertFalse(blocked)

    def test_broken_crossing_is_closed_along_both_axes(self):
        network = rail_network((len(SEGMENT_BREAKS) + 4,))
        for start, end in [([-.40, 0.], [-.24, 0.]), ([0., -.40], [0., -.24])]:
            _, blocked = network.clamp_move(np.asarray(start), np.asarray(end))
            self.assertTrue(blocked)
        distances, _ = network.routes(np.array([-6.4, 0.]), [[0., 0.], [6.4, 0.]])
        self.assertTrue(np.isinf(distances[0]))
        self.assertAlmostEqual(distances[1], 23.4)

    def test_three_wide_breaks_preserve_detours_and_stop_earlier(self):
        network = rail_network((0, 2, len(SEGMENT_BREAKS) + 4), 1.4)
        self.assertEqual(len(network.gaps), 4)
        np.testing.assert_allclose([hi - lo for _, _, lo, hi in network.gaps], [1.4] * 4)
        clipped, blocked = network.clamp_move(np.array([-3.95, -5.3]), np.array([-3.79, -5.3]))
        self.assertTrue(blocked)
        np.testing.assert_allclose(clipped, [-3.9, -5.3])
        distances, _ = network.routes(np.array([-6.4, -5.3]), [[0., -5.3]])
        self.assertGreater(distances[0], 6.4)
        self.assertTrue(np.isfinite(distances[0]))

    def test_damage_step_charges_for_forward_attempt_and_allows_backtracking(self):
        env = WarehouseDamagedRailsEnv("near_route")
        try:
            env.reset(seed=14)
            saved = env.get_state()
            saved["damage_ids"] = (0,)
            env.set_state(saved)
            env.data.mocap_pos[0, :2] = [-3.60, -5.3]
            action = np.r_[1., np.zeros(8)]
            obs, _, _, _, info = env.step(action)
            np.testing.assert_allclose(env.data.mocap_pos[0, :2], [-3.55, -5.3])
            self.assertEqual(info["reward_terms"]["damaged_rail"], -env.damage_cost)
            self.assertEqual(info["rail_break_attempts"], 1)
            self.assertIs(info["rail_break_attempt"], True)
            self.assertEqual(obs[-21:].sum(), 1.)
            _, _, _, _, back = env.step(-action)
            self.assertLess(env.data.mocap_pos[0, 0], -3.55)
            self.assertFalse(back["rail_break_attempt"])
            self.assertEqual(back["reward_terms"]["damaged_rail"], 0.)
        finally:
            env.close()

    def test_wide_rail_backtracking_and_hit_earn_separate_one_time_rewards(self):
        env = WarehouseWideRailRecoveryEnv("near_route")
        self.addCleanup(env.close)
        env.reset(seed=14, options={"fire_count": 1, "obstacle_count": 0})
        saved = env.get_state()
        saved["damage_ids"] = (0,)
        env.set_state(saved)
        env.data.mocap_pos[0, :2] = [-3.9, -5.3]
        env.shooting_stations[0] = [0., -5.3]
        forward = np.r_[1., np.zeros(8)]
        wait = np.zeros(9)
        with patch.object(env, "_target_can_be_sprayed", return_value=False):
            for action in [wait, wait] + [forward] * 7:
                info = env.step(action)[4]
                self.assertEqual(info["reward_terms"]["rail_recovery"], 0.)
            self.assertIsNone(env.recovery_distance)
            env.step(forward)
            self.assertIsNotNone(env.recovery_distance)

        anchor = env.recovery_distance
        rewards = [env.step(-forward)[4]["reward_terms"]["rail_recovery"] for _ in range(4)]
        self.assertEqual(sum(rewards), .25)
        self.assertGreaterEqual(anchor - env.route_error, .25)
        self.assertEqual(env.step(-forward)[4]["reward_terms"]["rail_recovery"], 0.)
        self.assertEqual(env.step(wait)[4]["reward_terms"]["spray_recovery"], 0.)
        saved = env.get_state()
        self.assertEqual(saved["routed_targets"], (0,))
        env.reset(seed=14)
        env.set_state(saved)
        self.assertEqual(env.recovery_distance, anchor)
        self.assertEqual(tuple(env.recovery_blocks), saved["recovery_blocks"])

        spray = np.r_[np.zeros(8), .5]
        with patch.object(env, "_estimated_hit_rate", return_value=.2):
            with patch.object(WarehouseSprayPreviewEnv, "_apply_spray"):
                self.assertEqual(env.step(spray)[4]["reward_terms"]["spray_recovery"], 0.)

            def cool_target(_water, _trajectory):
                env.intensity[env.target] *= .9

            with patch.object(WarehouseSprayPreviewEnv, "_apply_spray", side_effect=cool_target):
                info = env.step(spray)[4]
                self.assertEqual(info["reward_terms"]["spray_recovery"], .50)
                self.assertEqual(info["reaim_recoveries"], 1)
                self.assertEqual(env.step(spray)[4]["reward_terms"]["spray_recovery"], 0.)

    def test_turn_exactly_at_an_intersection(self):
        point = np.array([3.14, -2.65])
        arrival, wrong = rail_move(point, [1., 1.], .1)
        np.testing.assert_array_equal(arrival, [3.2, -2.65])
        self.assertEqual(wrong, 1.)
        arrival, wrong = rail_move(arrival, [0., 1.], .1)
        np.testing.assert_allclose(arrival, [3.2, -2.55])
        self.assertEqual(wrong, 0.)

    def test_route_between_parallel_rails_uses_the_nearest_crossing(self):
        lines = 2 * RAIL_LINES
        distance, waypoint = rail_routes(np.array([0., 2.]), [[6.4, 2.], [0., 3.], [6.4, 5.3]], lines)
        np.testing.assert_allclose(distance, [10.4, 1., 9.7])
        np.testing.assert_allclose(waypoint, [[0., 0.], [0., 3.], [0., 5.3]])

    def test_water_hits_wall_or_passes_above_its_finite_top(self):
        position = np.array([1.2, 0., WALL_HEIGHT + .1])
        velocity = np.array([[6., 0., 0.], [6., 0., -4.], [0., 4., 0.]])
        first, face, miss = partition_hit(position, velocity, 9.81, 1)
        self.assertTrue(np.isinf(first))
        self.assertAlmostEqual(face, (1.49 - .115 - 1.2) / 6.)
        self.assertTrue(np.isinf(miss))

    def test_partition_does_not_stop_the_carriage(self):
        env = CeilingFireNozzle("single")
        try:
            obs, info = env.reset(seed=14, options={"layout": 1, "fire_count": 1})
            self.assertEqual(obs.shape, (91,))
            self.assertTrue(info["hidden_fire"])
            self.assertEqual(env.view_scene()["rail_lines"], RAIL_LINES.tolist())
            for _ in range(25):
                _, _, _, _, info = env.step(np.r_[1., np.zeros(8)])
            self.assertGreater(env.data.mocap_pos[0, 0], 1.61)
            self.assertEqual(info["reward_terms"]["wrong_rail"], 0.)
            checkpoint = env.get_state()
            action = np.r_[1., 0., .1, -.2, .2, -.1, .2, 0., .7]
            first = env.step(action)
            env.set_state(checkpoint)
            again = env.step(action)
            np.testing.assert_array_equal(first[0], again[0])
            self.assertEqual(first[1:], again[1:])
        finally:
            env.close()

    def test_random_generation_includes_all_three_layout_classes(self):
        env = CeilingFireNozzle("mixed")
        try:
            modes = set()
            for seed in range(42):
                _, info = env.reset(seed=seed)
                modes.add((info["obstructed"], info["hidden_fire"]))
            self.assertEqual(modes, {(False, False), (True, False), (True, True)})
        finally:
            env.close()

    def test_spray_gate_checks_pressure_without_charging_for_blocked_water(self):
        env = WarehouseSprayGateEnv("near_route")
        try:
            env.reset(seed=14, options={"fire_count": 1, "obstacle_count": 0})
            action = np.r_[np.zeros(8), .6]
            initial = env.water
            with patch.object(env, "_estimated_hit_rate", return_value=.09):
                _, _, _, _, blocked = env.step(action)
            self.assertTrue(blocked["spray_gated"])
            self.assertEqual(blocked["pressure"], 0.)
            self.assertEqual(blocked["water_remaining"], initial)
            self.assertEqual(blocked["missed_water"], 0.)
            self.assertAlmostEqual(blocked["blocked_spray_water"], .6 * env.rate * env.dt)
            checkpoint = env.get_state()
            with patch.object(env, "_estimated_hit_rate", return_value=.10):
                _, _, _, _, allowed = env.step(action)
            self.assertFalse(allowed["spray_gated"])
            self.assertAlmostEqual(allowed["water_remaining"], initial - .6 * env.rate * env.dt)
            self.assertEqual(allowed["blocked_spray_water"], blocked["blocked_spray_water"])
            env.set_state(checkpoint)
            self.assertTrue(env.spray_gated)
            self.assertEqual(env.blocked_spray_water, blocked["blocked_spray_water"])
        finally:
            env.close()

    def test_obstacle_charge_uses_only_emitted_water_that_hits_walls_or_racks(self):
        env = WarehouseObstaclePenaltyEnv("near_route")
        try:
            env.reset(seed=14, options={"fire_count": 1, "obstacle_count": 0})
            origin = np.r_[env.fire_xy[0], ROOM_HEIGHT - .8]
            gravity = -env.model.opt.gravity[2]
            velocity = np.zeros((5, 3))
            velocity[1, 2] = (.8 + .5 * gravity * .1**2) / .1
            trajectory = (origin, velocity, np.full(5, .1), np.array([True, False, False, False, True]))
            action = np.r_[np.zeros(8), .6]
            emitted = .6 * env.rate * env.dt

            with patch.object(env, "_jet", return_value=trajectory):
                _, reward, _, _, info = env.step(action)
                self.assertFalse(info["spray_gated"])
                self.assertAlmostEqual(info["ceiling_water"], .15 * emitted)
                self.assertAlmostEqual(info["obstacle_water"], .30 * emitted)
                self.assertAlmostEqual(info["missed_water"], .45 * emitted)
                self.assertAlmostEqual(info["reward_terms"]["obstacle_water"], -.20 * .30 * emitted)
                self.assertAlmostEqual(reward, sum(info["reward_terms"].values()))

                saved = env.get_state()
                with patch.object(env, "_estimated_hit_rate", return_value=.09):
                    _, _, _, _, blocked = env.step(action)
                self.assertTrue(blocked["spray_gated"])
                self.assertEqual(blocked["obstacle_water"], info["obstacle_water"])
                self.assertEqual(blocked["reward_terms"]["obstacle_water"], 0.)

            env.reset(seed=14)
            self.assertEqual(env.obstacle_water, 0.)
            env.set_state(saved)
            self.assertAlmostEqual(env.obstacle_water, .30 * emitted)
        finally:
            env.close()

    def test_reaim_requires_blocking_then_travel_and_reachable_target_only_once(self):
        env = WarehouseSprayReaimEnv("near_route")
        try:
            env.reset(seed=14, options={"fire_count": 1, "obstacle_count": 0})
            env.data.mocap_pos[0, :2] = 0.
            request = np.r_[np.zeros(8), .6]
            wait = np.zeros(9)
            move = np.r_[1., np.zeros(8)]
            with patch.object(env, "_estimated_hit_rate", return_value=.09):
                for _ in range(env.reaim_blocked_steps - 1):
                    env.step(request)
                self.assertIsNone(env.reaim_anchor)
                self.assertEqual(env.step(wait)[4]["blocked_spray_streak"], 0)
                for _ in range(env.reaim_blocked_steps):
                    env.step(request)
                np.testing.assert_array_equal(env.reaim_anchor, np.zeros(2))
                saved = env.get_state()

                for _ in range(3):
                    self.assertEqual(env.step(move)[4]["reward_terms"]["spray_recovery"], 0.)
                self.assertGreater(np.linalg.norm(env.data.mocap_pos[0, :2]), env.reaim_min_travel)

            with patch.object(env, "_estimated_hit_rate", return_value=.15):
                info = env.step(wait)[4]
                self.assertEqual(info["reward_terms"]["spray_recovery"], env.reaim_reward)
                self.assertEqual(info["reaim_recoveries"], 1)
                awarded = env.get_state()
                env.set_state(saved)
                self.assertEqual(env.step(wait)[4]["reward_terms"]["spray_recovery"], 0.)
                env.set_state(awarded)

            with patch.object(env, "_estimated_hit_rate", return_value=.09):
                for _ in range(env.reaim_blocked_steps):
                    env.step(request)
                self.assertIsNone(env.reaim_anchor)
            with patch.object(env, "_estimated_hit_rate", return_value=.15):
                info = env.step(move)[4]
                self.assertEqual(info["reward_terms"]["spray_recovery"], 0.)
                self.assertEqual(info["reaim_recoveries"], 1)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
