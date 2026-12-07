"""Deterministic per-color evaluation on held-out shelf layouts."""

from collections import Counter

import mujoco
import numpy as np
import torch

from simulation.curriculum import make_env
from simulation.shelf_sorting import TABLE
from simulation.shelf_tactile import FORCE_REFERENCE_N, STAGE2_ALIGNED_INSERTION, STAGE2_CLEAR_VARIANTS, STAGE2_REWARD_VERSIONS

EPISODES = 18


class AirborneGraspLoss:
    """Count sustained pad contact losses before the object is supported."""

    def __init__(self, env, info):
        self.env = env
        self.table = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, 'table')
        self.force = np.empty(6)
        self.held_seconds = env.grasp_seconds
        self.missing_seconds = 0.
        self.previous_airborne = self.airborne(info)
        self.events = 0

    def airborne(self, info):
        env = self.env
        bottom = info['payload_position'][2] - info['vertical_half_extent']
        if bottom <= TABLE + .01:
            return False
        for index, contact in enumerate(env.data.contact[:env.data.ncon]):
            if contact.geom1 == env.payload_geom:
                other = contact.geom2
            elif contact.geom2 == env.payload_geom:
                other = contact.geom1
            else:
                continue
            if other == self.table or (other in env.boards and bottom >= env.floors[env.boards.index(other)] - .004):
                mujoco.mj_contactForce(env.model, env.data, index, self.force)
                if self.force[0] > .1:
                    return False
        return True

    def update(self, info):
        dt, airborne = self.env.dt, self.airborne(info)
        if info['grasped'][0]:
            self.held_seconds += dt
            self.missing_seconds = 0.
        else:
            if airborne and (self.missing_seconds > 0. or (self.previous_airborne and self.held_seconds >= .1 - 1e-9)):
                before = self.missing_seconds
                self.missing_seconds += dt
                if before < .06 - 1e-9 <= self.missing_seconds:
                    self.events += 1
            else:
                self.missing_seconds = 0.
            self.held_seconds = 0.
        self.previous_airborne = airborne


def evaluate_shelf(policy, normalizer, episodes, seed, max_steps, gamma, *, env_config,
                   stop_requested=None, progress_callback=None, frame_callback=None, measure_grasp=False):
    env = make_env(env_config, max_steps=max_steps, reward_gamma=gamma)
    device = next(policy.parameters()).device
    previous_mode = policy.training
    policy.eval()
    records = []
    clear_insertion = (any(env_config.get(flag) for flag in STAGE2_CLEAR_VARIANTS)
                       or (env_config.get('final_boss') and env.stage > 1))
    measure_grasp = (measure_grasp or env_config.get('cartesian_controller')
                     or env_config.get('final_boss')
                     or any(env_config.get(key) for key in STAGE2_REWARD_VERSIONS))
    try:
        for episode in range(episodes):
            if stop_requested is not None and stop_requested():
                return None
            if progress_callback is not None:
                progress_callback(episode+1, episodes)
            observation, info = env.reset(seed=seed + episode)
            grasp = AirborneGraspLoss(env, info) if measure_grasp else None
            discount, discounted = 1., 0.
            inside = False
            for _ in range(max_steps):
                if stop_requested is not None and stop_requested():
                    return None
                with torch.no_grad():
                    action = policy.sample(torch.as_tensor(normalizer(observation)[None], device=device),
                                           deterministic=True)[0][0].cpu().numpy()
                observation, reward, terminated, truncated, info = env.step(action)
                if frame_callback is not None:
                    frame_callback(env, info, episode + 1, episodes)
                if grasp is not None:
                    grasp.update(info)
                discounted += discount * reward
                discount *= gamma
                inside |= info['placed']
                if terminated or truncated:
                    break
            success = bool(info['is_success'])
            grasped, lifted = bool(info['pickup_observed']), bool(info['episode_lifted'])
            failure = ('success' if success else 'wrong_color' if info['wrong_color'] else
                       'fall' if info['fallen'] else 'table_drop_timeout' if info.get('table_drop_timeout') else
                       'arm_shelf_contact' if info.get('settled_in_target') else
                       'approach' if env.peaks[0] < .65 and not grasped else
                       'grasp' if not grasped else 'lift' if not lifted else
                       'hold' if env.stage == 1 else 'settle' if inside else 'insert')
            record = dict(episode=episode+1, seed=seed+episode, color=env.color, success=success,
                                grasped=grasped, lifted=lifted, placed=inside,
                                goal_progress=float(env.peaks[4]), episode_return=env.episode_return,
                                discounted_return=discounted, steps=env.steps, failure=failure,
                                episode_torque=env.episode_torque*65.,
                                collisions=env.collision_total)
            if env.has_obstacle:
                record.update(obstacle_color=env.obstacle_color, obstacle_contacts=env.obstacle_total)
            if grasp is not None:
                record.update(airborne_grasp_losses=grasp.events, duration_seconds=env.steps*env.dt,
                              gripper_force_time_ns=float(info['episode_gripper'])*FORCE_REFERENCE_N)
            if clear_insertion:
                record.update(settled_in_target=bool(info['settled_in_target']),
                              arm_shelf_contact_steps=info['arm_shelf_contact_steps'],
                              arm_shelf_contact_events=info['arm_shelf_contact_events'],
                              first_arm_shelf_contact=info['first_arm_shelf_contact'],
                              safe_insertion_progress=info['safe_insertion_progress'])
            for key in ('preview_checks', 'preview_interventions', 'preview_unresolved',
                        'table_drops', 'table_recoveries', 'entry_aligned', 'advanced_straight',
                        'release_ready', 'premature_open_steps'):
                if key in info:
                    record[key] = info[key]
            records.append(record)
    finally:
        env.close()
        policy.train(previous_mode)
    successes = [record for record in records if record['success']]

    def average(key, subset=records):
        return float(np.mean([record[key] for record in subset]))

    by_color = []
    for color in range(9):
        subset = [record for record in records if record['color'] == color]
        by_color.append(dict(color=color, episodes=len(subset), successes=sum(row['success'] for row in subset)))
    contacts = (dict(mean_obstacle_contacts=average('obstacle_contacts')) if env.has_obstacle
                else dict(mean_shelf_contacts=average('collisions')))
    if records and 'table_recoveries' in records[0]:
        contacts.update(table_drops=sum(record['table_drops'] for record in records),
                        table_recoveries=sum(record['table_recoveries'] for record in records))
    if records and 'entry_aligned' in records[0]:
        rows = []
        for row in range(3):
            subset = [record for record in records if record['color'] // 3 == row]
            rows.append(dict(row=row, episodes=len(subset),
                             entry_aligned=sum(record['entry_aligned'] for record in subset),
                             advanced_straight=sum(record.get('advanced_straight', False) for record in subset),
                             first_contact_board=sum(
                                 (record['first_arm_shelf_contact'] or {}).get('shelf', '').startswith('shelf_board_')
                                 for record in subset),
                             settled=sum(record['settled_in_target'] for record in subset),
                             successes=sum(record['success'] for record in subset)))
        contacts['by_shelf_row'] = rows
        if 'release_ready' in records[0]:
            for row in rows:
                subset = [record for record in records if record['color'] // 3 == row['row']]
                row['release_ready'] = sum(record['release_ready'] for record in subset)
                row['premature_open_steps'] = sum(record['premature_open_steps'] for record in subset)
    if measure_grasp:
        contacts.update(airborne_grasp_loss_episodes=sum(row['airborne_grasp_losses'] > 0 for row in records),
                        airborne_grasp_loss_events=sum(row['airborne_grasp_losses'] for row in records),
                        mean_gripper_force_n=average('gripper_force_time_ns')/average('duration_seconds'),
                        mean_gripper_force_time_ns=average('gripper_force_time_ns'))
    if clear_insertion:
        contacts.update(settled_rate=average('settled_in_target'),
                        arm_contact_free_rate=sum(r['arm_shelf_contact_steps'] == 0 for r in records) / episodes,
                        mean_arm_shelf_contact_steps=average('arm_shelf_contact_steps'),
                        mean_safe_insertion_progress=average('safe_insertion_progress'),
                        first_arm_shelf_contact_phases=dict(Counter(
                            row['first_arm_shelf_contact']['phase'] for row in records
                            if row['first_arm_shelf_contact'] is not None)))
    return dict(env_config=env_config, episodes=episodes, records=records, by_color=by_color,
                success_rate=len(successes)/episodes, grasp_rate=average('grasped'),
                lift_rate=average('lifted'), placement_rate=average('placed'),
                mean_goal_progress=average('goal_progress'), mean_return=average('episode_return'),
                successful_torque=average('episode_torque', successes) if successes else None,
                failure_counts=dict(Counter(row['failure'] for row in records if not row['success'])),
                **contacts)


def rank(result):
    if result['success_rate'] > 0.:
        effort_score = (-result['successful_torque'], -result['mean_shelf_contacts']) if 'mean_shelf_contacts' in result else (
            -result['mean_obstacle_contacts'], -result['successful_torque'])
        return (result['success_rate'], *effort_score, result['mean_return'], result['steps'])
    config = result.get('env_config', {})
    if config.get(STAGE2_ALIGNED_INSERTION) or (config.get('height_aligned_placement') and config.get('stage', 1) > 1):
        return (0., result['settled_rate'], result['mean_safe_insertion_progress'],
                result['arm_contact_free_rate'], result['mean_return'], result['steps'])
    if any(config.get(flag) for flag in STAGE2_CLEAR_VARIANTS[1:]):
        return (0., result['arm_contact_free_rate'], result['mean_safe_insertion_progress'],
                result['settled_rate'], -result['mean_arm_shelf_contact_steps'], result['steps'])
    return (0., result['lift_rate'], result['grasp_rate'], result['mean_goal_progress'],
            result['mean_return'], result['steps'])
