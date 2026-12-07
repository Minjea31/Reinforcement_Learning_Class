"""Deterministic evaluation on seeds never used for training resets."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from simulation.curriculum import make_env, STAGE_NAMES
from simulation.reward_design import LIFT_SUCCESS_CLEARANCE, PREGRASP_REWARD_SCHEMES, UNIFIED_SCHEME
from training.ppo import ActorCritic, RunningNorm, load_checkpoint, resolve_device
from simulation.viewer import TrainingViewer

# Training uses seeds below this boundary; validation and final test are disjoint.
VALIDATION_SEED = 1_000_000_000
TEST_SEED = 2_000_000_000


def evaluate_policy(policy, normalizer, episodes, seed, max_steps, gamma=.999, viewer=None, stop_requested=None, progress_label='Evaluation', env_config=None, *, progress_callback=None, frame_callback=None):
    config = env_config or {}
    if config.get('task_mode') == 'shelf_sorting':
        from evaluation.shelf_evaluation import evaluate_shelf
        return evaluate_shelf(policy, normalizer, episodes, seed, max_steps, gamma,
                              env_config=config, stop_requested=stop_requested, progress_callback=progress_callback,
                              frame_callback=frame_callback)
    env = make_env(env_config,max_steps=max_steps,reward_gamma=gamma)
    unified = config.get('reward_scheme') == UNIFIED_SCHEME
    track_lift_height = config.get('stage') == 1 and config.get('reward_scheme') in PREGRASP_REWARD_SCHEMES
    track_start_side = bool(config.get('arm_mask')) or track_lift_height
    records = []
    device = next(policy.parameters()).device
    was_training = policy.training
    policy.eval()
    started = time.monotonic()
    if progress_label:
        print(f'{progress_label}' + (f' stage {env_config["stage"]} ({STAGE_NAMES[env_config["stage"]]})' if env_config else '') + f': starting {episodes} episodes (up to {env.max_steps:,} steps each)...', flush=True)
    try:
        for episode in range(episodes):
            if stop_requested is not None and stop_requested():
                return None
            if progress_callback is not None:
                progress_callback(episode+1, episodes)
            obs, _ = env.reset(seed=seed+episode)
            reached=released=placed=False
            progress=0.
            release_losses=0
            max_gripped_clearance = 0.
            discounted_return, discount = 0., 1.
            for step in range(env.max_steps):
                if stop_requested is not None and stop_requested():
                    return None
                with torch.no_grad():
                    action = policy.sample(torch.as_tensor(normalizer(obs)[None],device=device), deterministic=True)[0][0].cpu().numpy()
                obs, reward, terminated, truncated, info = env.step(action)
                if unified:
                    discounted_return += discount*reward
                    discount *= gamma
                reached|=bool(info['carried'] and info['inside_goal'])
                released|=bool(info['carried'] and info['inside_goal'] and info.get('payload_robot_contacts',info['gripping_arms'])==0)
                placed|=bool(info['carried'] and info['placed'])
                progress=max(progress,info.get('episode_goal_progress',0.))
                release_losses+=int(info.get('premature_release',False))
                if (track_lift_height and not info['table_support'] and not info['fallen']
                        and (env.grasp_seconds >= .1-1e-9).any()):
                    clearance = float(info['payload_position'][2]-info['vertical_half_extent']-.6)
                    max_gripped_clearance = max(max_gripped_clearance, clearance)
                if viewer is not None and viewer.ready():
                    viewer.send(env.get_state(), f'Evaluation seed {seed+episode}\nStep {step+1}  reward {reward:.3f}\nSuccess {info["is_success"]}  used arms {info["used_arms"].astype(int)}\nEffort {info["episode_effort"]:.3f}\nTorques Nm {np.round(info["motor_torque"],1)}\nGripper N {np.round(info["gripper_force"],1)}')
                if frame_callback is not None:
                    frame_callback(env, info, episode + 1, episodes)
                if terminated or truncated:
                    break
            records.append(dict(episode=episode+1,seed=seed+episode, success=bool(info['is_success']),
                                used_arms=int(info['used_arms'].sum()), effort=float(info['episode_effort']),
                                episode_return=float(info['episode_return']), steps=step+1,
                                grasped=bool(info['used_arms'].any()),lifted=bool(info['episode_lifted']),
                                goal_reached=reached,released_in_goal=released,placed=placed,
                                goal_progress=progress,premature_releases=release_losses,
                                pickup_steps=info.get('pickup_steps',0)))
            if track_start_side:
                records[-1]['initial_side'] = 'left' if env.initial_side == 0 else 'right'
            if track_lift_height:
                records[-1].update(max_gripped_clearance=max_gripped_clearance,
                                   reached_lift_height=max_gripped_clearance >= LIFT_SUCCESS_CLEARANCE-1e-9)
            if unified:
                records[-1].update(
                    {key: info[key] for key in ('scenario', 'initial_side', 'start_mode', 'pickup_progress',
                                               'first_lift_break', 'first_placement_break', 'handoff_complete',
                                               'episode_torque', 'episode_gripper', 'collision_total',
                                               'max_gripped_clearance')},
                    grasped=info['pickup_observed'], lifted=info['episode_lifted'],
                    goal_reached=info['episode_goal_reached'], released_in_goal=info['episode_released_in_goal'],
                    placed=info['episode_placed'], discounted_return=discounted_return,
                    termination='success' if info['is_success'] else 'fall' if info['fallen'] else 'timeout')
            completed = episode+1
            if progress_label and (completed % 5 == 0 or completed == episodes):
                successes = sum(r['success'] for r in records)
                print(f'{progress_label}: {completed}/{episodes} episodes  '
                      f'success {successes/completed:.1%}  '
                      f'elapsed {time.monotonic()-started:.0f}s', flush=True)
    finally:
        env.close()
        policy.train(was_training)
    successes = [r for r in records if r['success']]
    result = dict(env_config=env_config,episodes=episodes,
                  grasp_rate=float(np.mean([r['grasped'] for r in records])),
                  lift_rate=float(np.mean([r['lifted'] for r in records])), success_rate=len(successes)/episodes,
                  goal_reach_rate=float(np.mean([r['goal_reached'] for r in records])),
                  release_rate=float(np.mean([r['released_in_goal'] for r in records])),
                  placement_rate=float(np.mean([r['placed'] for r in records])),
                  mean_goal_progress=float(np.mean([r['goal_progress'] for r in records])),
                  mean_premature_releases=float(np.mean([r['premature_releases'] for r in records])),
                  successful_used_arms=float(np.mean([r['used_arms'] for r in successes])) if successes else None,
                  successful_effort=float(np.mean([r['effort'] for r in successes])) if successes else None,
                  mean_return=float(np.mean([r['episode_return'] for r in records])), records=records)
    if track_lift_height:
        result['lift_height_rate'] = float(np.mean([r['reached_lift_height'] for r in records]))
    if track_start_side:
        for side in ('left', 'right'):
            cases = [r for r in records if r['initial_side'] == side]
            if cases:
                result[f'{side}_success_rate'] = float(np.mean([r['success'] for r in cases]))
                result[f'{side}_grasp_rate'] = float(np.mean([r['grasped'] for r in cases]))
    if unified:
        result['successful_torque'] = float(np.mean([r['episode_torque'] for r in successes])) if successes else None
        result['by_side'] = {side: _transport_summary([r for r in records if r['initial_side'] == side])
                             for side in ('left', 'right')}
        result['by_scenario'] = {scenario: _transport_summary([r for r in records if r['scenario'] == scenario])
                                 for scenario in ('solo', 'obstacle', 'handoff')}
    return result


def _transport_summary(records):
    return dict(episodes=len(records), successes=sum(r['success'] for r in records),
                grasps=sum(r['grasped'] for r in records), lifts=sum(r['lifted'] for r in records),
                handoffs=sum(r['handoff_complete'] for r in records))


def evaluate_unified(policy, normalizer, max_steps, env_config, *, stop_requested=None, test=False,
                     progress_callback=None, frame_callback=None):
    from simulation.unified_catalog import (
        SPLIT_COUNTS, TEST_COLD, TEST_WARM, VALIDATION_COLD, VALIDATION_WARM,
        VALIDATION_EPISODES, WARM_VALIDATION_EPISODES,
    )
    cold_count = 2*sum(SPLIT_COUNTS['test']) if test else VALIDATION_EPISODES
    total = cold_count + WARM_VALIDATION_EPISODES
    options = dict(stop_requested=stop_requested, progress_label=None, env_config=env_config)
    cold_progress = (lambda episode, _: progress_callback(episode, total)) if progress_callback else None
    warm_progress = (lambda episode, _: progress_callback(cold_count+episode, total)) if progress_callback else None
    cold_frame = (lambda env, info, episode, _: frame_callback(env, info, episode, total)) if frame_callback else None
    warm_frame = (lambda env, info, episode, _: frame_callback(env, info, cold_count + episode, total)) if frame_callback else None
    cold = evaluate_policy(policy, normalizer, cold_count, TEST_COLD if test else VALIDATION_COLD, max_steps,
                           progress_callback=cold_progress, frame_callback=cold_frame, **options)
    if cold is None:
        return None
    warm = evaluate_policy(policy, normalizer, WARM_VALIDATION_EPISODES,
                           TEST_WARM if test else VALIDATION_WARM, max_steps, progress_callback=warm_progress,
                           frame_callback=warm_frame, **options)
    if warm is None:
        return None
    cold['warm_evaluation'] = warm
    return cold


def unified_ranking(result):
    # Compare the common cold validation first. Keep a promising handler when
    # no policy has managed a complete pick and place yet.
    if result['success_rate'] > 0:
        return (result['success_rate'], -result['successful_torque'], result['mean_return'])
    return (0., result['release_rate'], result['goal_reach_rate'], result['lift_rate'],
            result['grasp_rate'], result['mean_goal_progress'], result['mean_return'])


def ranking(result):
    return (result['success_rate'], -(result['successful_used_arms'] or 0),
            -(result['successful_effort'] or 0), result['mean_return'])


def curriculum_ranking(result,stage,task_version=1):
    if stage==4:return ranking(result)
    if task_version==2 and stage==1:
        # Before the first complete success, retain real pickup progress rather
        # than preferring a stationary timeout with a less negative raw return.
        return (result['success_rate'],result.get('lift_rate',0.),
                result.get('grasp_rate',0.),result['mean_return'])
    if task_version==2 and stage>=2:
        return (result['success_rate'],result['placement_rate'],result['release_rate'],
                result['goal_reach_rate'],result['mean_goal_progress'],result['mean_return'])
    return (result['success_rate'],0.,0.,result['mean_return'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='runs/ppo/best.pt')
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--seed', type=int, default=TEST_SEED)
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--output', default=None)
    parser.add_argument('--stage',type=int,choices=(1,2,3,4),help='Evaluate a curriculum model on this stage at full difficulty')
    parser.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    torch.set_num_threads(1)
    try:
        device = resolve_device(args.device)
    except RuntimeError as error:
        parser.error(str(error))
    print(f'Evaluation device: {device}',flush=True)
    checkpoint = load_checkpoint(args.checkpoint)
    policy = ActorCritic(checkpoint['obs_dim'])
    policy.load_state_dict(checkpoint['policy'])
    policy.to(device)
    norm = RunningNorm((checkpoint['obs_dim'],))
    norm.load_state_dict(checkpoint['normalizer'])
    env_config = checkpoint.get('env_config')
    if args.stage is not None:
        if env_config is None:
            parser.error('--stage requires a curriculum checkpoint')
        env_config = dict(env_config,stage=args.stage,difficulty=1.,effort_scale=1. if args.stage==4 else 0.)
    viewer = TrainingViewer(args.viewer, 'PPO: actual evaluation trajectory')
    try:
        result = evaluate_policy(policy, norm, args.episodes, args.seed,
                                 checkpoint['config']['max_steps'], checkpoint['config']['gamma'], viewer,env_config=env_config)
        output = Path(args.output or str(Path(args.checkpoint).parent/'evaluation.json'))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k != 'records'}, indent=2))
        print(f'Results: {output}')
    finally:
        viewer.close()


if __name__ == '__main__':
    main()
