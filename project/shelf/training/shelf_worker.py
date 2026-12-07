"""Train and evaluate one shelf policy in an independently resumable run."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

from stable_baselines3 import A2C, PPO
from stable_baselines3.common.logger import configure as configure_logger
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch

from evaluation.shelf_evaluation import EPISODES, evaluate_shelf, rank
from simulation.curriculum import Curriculum, make_env
from simulation.grasp_quality import CENTERED_PICKUP_SUFFIX
from simulation.shelf_cartesian import CARTESIAN_OBS_DIM, CARTESIAN_REWARD_VERSION
from simulation.shelf_clear_insertion import CLEAR_INSERTION_EXTRA_OBS, FINAL_BOSS_REWARD_VERSION
from simulation.shelf_grasp_strength import GRASP_STRENGTH_OBS_DIM, GRASP_STRENGTH_REWARD_VERSION
from simulation.shelf_sorting import LEGACY_OBS_DIM, OBS_DIM, PICKUP_GOALS, SHELF_VERSION, TASK, TEST_SEED, VALIDATION_SEED
from simulation.shelf_tactile import (
    GOAL_OFFSET_DIM, STAGE2_CLEAR_VARIANTS, STAGE2_REVERSE_INSERTION, STAGE2_REWARD_VERSIONS, TACTILE_OBS_DIM,
)
from training.algorithms import EpisodeSeeds, EvaluationPolicy, build_model
from training.history import TrainingHistory, atomic_json, reconcile_unified_history
from training.study_budget import learn_exact, stage_progress
from training.study_checkpoint import (
    RESUME_STATE, capture_rollout_state, recover_unified_bundle, restore_rollout_state, save_bundle,
)
from training.study_monitor import StudyMonitor
from web.live_training import LiveTrainingFeed

PROMOTION_THRESHOLD = .8
PROMOTION_VALIDATIONS = 2


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


def placement_rule(env_config):
    return env_config.get('placement_hold_seconds', 1.), env_config.get('placement_allow_overhang', False)


def configure(config, controller):
    config.update(stage=controller.stage, level=controller.level, level_controller=controller.state_dict())
    env_config = dict(config['env_config'], stage=controller.stage, level=controller.level)
    if config.get('split_pickup') and (controller.stage, controller.level) == (1, 0):
        env_config['pickup_goal'] = config['pickup_goal']
    else:
        env_config.pop('pickup_goal', None)
    config['env_config'] = env_config


def observe_curriculum(config, controller, success_rate, steps):
    goal = config['env_config'].get('pickup_goal')
    if goal in PICKUP_GOALS[:-1]:
        controller.passes = controller.passes + 1 if success_rate >= PROMOTION_THRESHOLD else 0
        if controller.passes < PROMOTION_VALIDATIONS:
            return False
        config['level_pass_steps'][f'1:0:{goal}'] = steps
        config['pickup_goal'] = PICKUP_GOALS[PICKUP_GOALS.index(goal) + 1]
        controller.passes = 0
        return True
    stage, level = controller.stage, controller.level
    locked_stage = 2 if any(config['env_config'].get(key) for key in STAGE2_REWARD_VERSIONS) else None
    advanced = controller.observe(success_rate, steps, threshold=PROMOTION_THRESHOLD,
                                  required=PROMOTION_VALIDATIONS, min_steps=0, locked_stage=locked_stage)
    if advanced or controller.completed or (locked_stage is not None and controller.stage_complete):
        config['level_pass_steps'][f'{stage}:{level}'] = steps
    return advanced


def open_live(run, args):
    if not args.stream_port and not getattr(args, 'web_snapshots', False):
        return LiveTrainingFeed(None, None, run)
    from web.live_access import ensure_history_watcher, read_credentials
    access = read_credentials(args.connection_dir)
    live = LiveTrainingFeed(access['origin'], access['site_token'], run, args.stream_port,
                            access['stream_token'], scene='shelf')
    try:
        ensure_history_watcher(run, args.connection_dir, os.getpid())
        with (run/'mission_replays.log').open('ab', buffering=0) as log:
            subprocess.Popen([sys.executable, '-B', '-m', 'web.algorithm_replays', '--run-dir', str(run),
                              '--connection-dir', args.connection_dir, '--training-pid', str(os.getpid())],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                             env=dict(os.environ, MUJOCO_GL='egl', LP_NUM_THREADS='1'))
    except BaseException:
        live.close()
        raise
    return live


def train(args):
    torch.set_num_threads(1)
    run = args.run_dir.resolve()
    catalog = args.catalog.resolve()
    staged = args.mode == 'curriculum'
    stage2_reward = getattr(args, 'stage2_reward', None)
    cartesian = getattr(args, 'cartesian_controller', False)
    goal_delta = getattr(args, 'goal_delta', False)
    grasp_strength = getattr(args, 'grasp_strength', False)
    final_boss = getattr(args, 'final_boss', False)
    height_aligned = getattr(args, 'height_aligned', False)
    mixed_starts = getattr(args, 'mixed_shelf_starts', False)
    pickup_checkpoint = getattr(args, 'pickup_transfer', None)
    shelf_extra_height = getattr(args, 'shelf_extra_height', 0.)
    if mixed_starts and (not final_boss or height_aligned or args.start_stage not in (1, 2)
                         or not 0. < args.cpu_fraction <= 1.):
        raise ValueError('Mixed shelf starts require a CPU PPO curriculum from Stage 1 or 2')
    if pickup_checkpoint is not None and not (mixed_starts and args.start_stage == 2):
        raise ValueError('A pickup checkpoint initializes the mixed shelf curriculum at Stage 2')
    if final_boss and not (staged and args.algorithm == 'ppo' and args.tactile and goal_delta
                           and args.physics_backend == 'cpu' and not (cartesian or stage2_reward or grasp_strength)):
        raise ValueError('Final Boss requires tactile PPO with goal offsets and joint control')
    if goal_delta and not (final_boss or cartesian or stage2_reward in ('stage2_grasp_recovery', *STAGE2_CLEAR_VARIANTS)):
        raise ValueError('Goal offsets require the Cartesian or Stage 2 grasp recovery environment')
    clear_insertion = final_boss or stage2_reward in STAGE2_CLEAR_VARIANTS
    if clear_insertion and not goal_delta:
        raise ValueError('Clear insertion requires goal offsets')
    mink_python = getattr(args, 'mink_python', None)
    centered_pickup = final_boss or getattr(args, 'centered_pickup', False)
    mode = 'shelf_' + args.mode
    catalog_data = catalog.read_bytes()
    shelf_version = json.loads(catalog_data)['version']
    if shelf_version not in (1, SHELF_VERSION):
        raise ValueError('Unsupported shelf layout catalog version')
    observation_dim = LEGACY_OBS_DIM if shelf_version == 1 else OBS_DIM
    if args.tactile:
        if shelf_version != SHELF_VERSION:
            raise ValueError('The tactile shelf uses the obstacle-free layout catalog')
        observation_dim = TACTILE_OBS_DIM
    config = dict(
        algorithm=args.algorithm, framework='sb3', run_dir=str(run), resume=str(run/'latest') if args.resume else None,
        total_steps=args.total_steps, rollout_steps=args.rollout_steps, max_steps=args.max_steps,
        stage_start_steps=0, stage_max_steps=None, num_envs=1, task_version=2, payload_mass=1.,
        task_mode=mode, reward_version=f'shelf_sorting_v{shelf_version}', observation_dim=observation_dim, action_dim=7,
        layout_mode=mode, physics_backend=args.physics_backend, device=args.device,
        eval_every=args.eval_every, eval_episodes=EPISODES, seed=args.seed,
        shelf_catalog_sha256=hashlib.sha256(catalog_data).hexdigest(),
        web_run_name=args.study_id+'_'+args.algorithm, study_id=args.study_id, stream_port=args.stream_port,
        auto_levels=staged, auto_stages=staged, level_pass_steps={},
        env_config=dict(task_mode=TASK, mode=mode, shelf_catalog=str(catalog), shelf_version=shelf_version,
                        physics_backend=args.physics_backend, placement_hold_seconds=0.,
                        placement_allow_overhang=True),
    )
    if args.tactile:
        config['env_config']['tactile'] = True
    if shelf_extra_height:
        config['env_config']['shelf_extra_height'] = shelf_extra_height
    if cartesian:
        config.update(observation_dim=CARTESIAN_OBS_DIM, reward_version=CARTESIAN_REWARD_VERSION,
                      action_mode='cartesian_7')
        config['env_config']['cartesian_controller'] = True
        if mink_python:
            config['ik_controller'] = 'mink'
            config['env_config']['mink_python'] = str(mink_python.absolute())
    if stage2_reward:
        config['reward_version'] = STAGE2_REWARD_VERSIONS[stage2_reward]
        config['auto_stages'] = False
        config['env_config'][stage2_reward] = True
    if final_boss:
        config['reward_version'] = FINAL_BOSS_REWARD_VERSION
        config['env_config']['final_boss'] = True
        if height_aligned:
            from simulation.shelf_height_aligned import HEIGHT_ALIGNED_REWARD_VERSION
            config['reward_version'] = HEIGHT_ALIGNED_REWARD_VERSION
            config['env_config']['height_aligned_placement'] = True
        if mixed_starts:
            from simulation.shelf_mixed_starts import MIXED_STARTS_REWARD_VERSION
            config.update(reward_version=MIXED_STARTS_REWARD_VERSION, hidden_sizes=list(args.hidden_sizes),
                          initial_stage=args.start_stage, cpu_fraction=args.cpu_fraction)
            config['env_config']['mixed_shelf_starts'] = True
    if goal_delta:
        config['observation_dim'] += GOAL_OFFSET_DIM
        config['env_config']['goal_delta'] = True
    if clear_insertion:
        config['observation_dim'] += CLEAR_INSERTION_EXTRA_OBS
    if stage2_reward == STAGE2_REVERSE_INSERTION:
        config['env_config']['reverse_starts'] = str(args.reverse_starts)
        config['reverse_starts_sha256'] = hashlib.sha256(args.reverse_starts.read_bytes()).hexdigest()
    if grasp_strength:
        config.update(reward_version=GRASP_STRENGTH_REWARD_VERSION, observation_dim=GRASP_STRENGTH_OBS_DIM)
        config['env_config']['grasp_strength'] = True
    previous = recover_unified_bundle(run) if args.resume else None
    saved = previous['config'] if previous else {}
    source_policy = None
    if pickup_checkpoint is not None:
        if previous:
            origin = saved.get('pickup_transfer', {})
            if origin.get('checkpoint') != str(pickup_checkpoint):
                raise ValueError('The saved run was initialized from a different pickup checkpoint')
        else:
            from training.shelf_pickup_transfer import read_pickup_policy
            source_policy, origin = read_pickup_policy(pickup_checkpoint, args.hidden_sizes)
        config['pickup_transfer'] = origin
    saved_centered = bool(saved.get('env_config', {}).get('centered_pickup'))
    centered_pickup |= saved_centered
    migrate_centered = bool(previous and centered_pickup and not saved_centered)
    base_reward = config['reward_version']
    if centered_pickup:
        config['reward_version'] += CENTERED_PICKUP_SUFFIX
        config['env_config']['centered_pickup'] = True
        config['centered_pickup_start_steps'] = saved.get('centered_pickup_start_steps',
                                                         previous['steps'] if previous else 0)
    migrate_pickup = False
    migrate_placement = False
    if previous:
        fixed = ('algorithm','task_mode','physics_backend','device','shelf_catalog_sha256','seed',
                 'action_dim','observation_dim','rollout_steps','max_steps','eval_every')
        expected_reward = base_reward if migrate_centered else config['reward_version']
        if (any(config[key] != saved[key] for key in fixed) or expected_reward != saved['reward_version']
                or (mixed_starts and any(config[key] != saved.get(key) for key in ('initial_stage', 'hidden_sizes')))
                or config.get('reverse_starts_sha256') != saved.get('reverse_starts_sha256')
                or config.get('ik_controller') != saved.get('ik_controller')
                or shelf_extra_height != saved['env_config'].get('shelf_extra_height', 0.)
                or (args.total_steps is not None and previous['steps'] > args.total_steps)):
            raise ValueError('The shelf checkpoint has an incompatible device, layout, or training configuration')
        controller = Curriculum(**saved['level_controller'])
        migrate_placement = (controller.stage > 1 and
                             placement_rule(saved['env_config']) != placement_rule(config['env_config']))
        if migrate_placement:
            controller.passes = 0
            config['placement_rule_start_steps'] = previous['steps']
        elif 'placement_rule_start_steps' in saved:
            config['placement_rule_start_steps'] = saved['placement_rule_start_steps']
        if migrate_centered and controller.stage == 1:
            controller.passes = 0
        if stage2_reward:
            config['forked_from'] = saved['forked_from']
        if final_boss and 'forked_from' in saved:
            config['forked_from'] = saved['forked_from']
        config.update(stage_start_steps=saved['stage_start_steps'], level_pass_steps=saved['level_pass_steps'])
        if saved.get('split_pickup'):
            config.update(split_pickup=True, pickup_goal=saved['pickup_goal'])
        elif args.split_pickup:
            if (controller.stage, controller.level) != (1, 0):
                raise ValueError('--split-pickup starts from the saved first level of stage 1')
            config.update(split_pickup=True, pickup_goal=PICKUP_GOALS[0])
            controller.passes = 0
            migrate_pickup = True
        reconcile_unified_history(run, previous['steps'])
    else:
        controller = Curriculum(stage=args.start_stage if mixed_starts else 1 if staged else 4,
                                level=0 if staged else 4)
        if controller.stage == 1 and (centered_pickup or cartesian) and args.tactile:
            config.update(split_pickup=True, pickup_goal='lift_1cm' if grasp_strength else PICKUP_GOALS[0])
    configure(config, controller)
    atomic_json(run/'config.json', config)
    env = make_env(config['env_config'], max_steps=args.max_steps)
    env.reset(seed=args.seed)
    raw = EpisodeSeeds(env, previous['next_reset_seed'] if previous else args.seed)
    vec = DummyVecEnv([lambda:raw])
    normalizer = VecNormalize.load(run/'latest/normalization.pkl', vec) if previous else VecNormalize(
        vec, norm_obs=False, norm_reward=False)
    cls = PPO if args.algorithm == 'ppo' else A2C
    model = cls.load(run/'latest/model.zip',env=normalizer,device=args.device) if previous else build_model(
        args.algorithm, normalizer, args)
    if source_policy is not None:
        from training.shelf_pickup_transfer import initialize_pickup_policy
        initialize_pickup_policy(model, source_policy)
    normalizer.seed(raw.next_seed)
    if previous:
        restore_rollout_state(run/'latest'/RESUME_STATE, model, normalizer, raw)
        if migrate_pickup or (migrate_centered and controller.stage == 1):
            model._last_obs = None
    journal = TrainingHistory(run, config, model.num_timesteps)
    live = open_live(run, args)
    stopping = False
    phase = 'error'

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,request_stop)
    monitor = StudyMonitor(journal,raw,live,config,lambda:stopping)
    model.set_logger(configure_logger(format_strings=[]))
    monitor.init_callback(model)
    monitor.num_timesteps = model.num_timesteps
    monitor.initial_steps = model.num_timesteps
    policy = EvaluationPolicy(model,args.algorithm)

    def checkpoint(due):
        return save_bundle(run,model,normalizer,config,raw.next_seed,'latest',
                           state=capture_rollout_state(model,normalizer,raw), jobs={'validate':due})

    def validate(meta):
        if not meta['jobs']['validate']:
            return
        steps = meta['steps']
        status = dict(phase='evaluating', steps=steps, **stage_progress(config,steps))
        journal.status('evaluating',steps)
        live.status(status)
        if live.ready():
            live.send(env.get_state(),dict(monitor.metrics(env.info()),**status))
        path = run/f'validation_{steps}.json'
        value = read_json(path)
        validation_env = dict(config['env_config'],split='validation')
        goal = validation_env.get('pickup_goal')
        if (value is None or value.get('checkpoint_model_sha256') != meta['files']['model.zip']
                or value.get('env_config', {}).get('pickup_goal') != goal
                or bool(value.get('env_config', {}).get('centered_pickup')) != centered_pickup
                or bool(value.get('env_config', {}).get('cartesian_controller')) != cartesian
                or bool(value.get('env_config', {}).get('goal_delta')) != goal_delta
                or (controller.stage > 1 and placement_rule(value.get('env_config', {}))
                    != placement_rule(validation_env))
                or (stage2_reward is not None and not value.get('env_config', {}).get(stage2_reward))
                or bool(value.get('env_config', {}).get('grasp_strength')) != grasp_strength
                or bool(value.get('env_config', {}).get('height_aligned_placement')) != height_aligned
                or bool(value.get('env_config', {}).get('mixed_shelf_starts')) != mixed_starts
                or value.get('env_config', {}).get('mink_python') != config['env_config'].get('mink_python')):
            value = evaluate_shelf(policy,normalizer.normalize_obs,EPISODES,VALIDATION_SEED,args.max_steps,model.gamma,
                                   env_config=validation_env,stop_requested=lambda:stopping,
                                   progress_callback=journal.evaluation_progress(steps),
                                   frame_callback=monitor.evaluation_frames(steps))
            if value is None:
                return
            value.update(steps=steps,checkpoint_model_sha256=meta['files']['model.zip'])
            atomic_json(path,value)
        stage,level = controller.stage,controller.level
        folder = run/'level_checkpoints'/f'stage-{stage}'
        score_path = folder/f'level-{level}_score.json'
        name = f'level-{level}'
        if goal in PICKUP_GOALS[:-1]:
            folder = run/'pickup_checkpoints'
            name = goal
            score_path = folder/f'{goal}_score.json'
        best = read_json(score_path)
        if (stage > 1 and best is not None
                and placement_rule(best.get('env_config', {})) != placement_rule(validation_env)):
            archive = run/'previous_placement_rule'/f"steps-{best['steps']}"/folder.relative_to(run)
            if (folder/name).is_dir():
                shutil.copytree(folder/name, archive/name, dirs_exist_ok=True)
            archive.mkdir(parents=True, exist_ok=True)
            shutil.copy2(score_path, archive/score_path.name)
            best = None
        if best is None or rank(value) > rank(best):
            folder.mkdir(parents=True, exist_ok=True)
            save_bundle(folder,model,normalizer,config,raw.next_seed,name,include_buffer=False)
            atomic_json(score_path,value)
        comparison = {key:value[key] for key in ('success_rate','grasp_rate','lift_rate','mean_return','by_color')}
        if goal is not None:
            comparison['pickup_goal'] = goal
        if stage2_reward or cartesian or final_boss:
            comparison['validation_grip'] = {key:value[key] for key in (
                'episodes', 'airborne_grasp_loss_episodes', 'mean_gripper_force_n', 'mean_shelf_contacts')}
            if stage2_reward in ('stage2_grasp_recovery', *STAGE2_CLEAR_VARIANTS) or cartesian or final_boss:
                comparison['validation_grip']['table_drop_timeouts'] = value['failure_counts'].get('table_drop_timeout', 0)
        if clear_insertion and stage > 1:
            comparison.update(settled_rate=value['settled_rate'], arm_contact_free_rate=value['arm_contact_free_rate'],
                              mean_arm_shelf_contact_steps=value['mean_arm_shelf_contact_steps'])
        if (height_aligned or mixed_starts) and stage > 1:
            comparison['by_shelf_row'] = value['by_shelf_row']
        atomic_json(run/'comparison_status.json',dict(comparison,algorithm=args.algorithm,steps=steps,
                    stage=stage,validation_level=level,**stage_progress(config,steps)))
        live.status(dict(validation_level=level,validation_success_rate=value['success_rate'],
                         validation_grasp_rate=value['grasp_rate'],validation_lift_rate=value['lift_rate']))
        if stage2_reward or cartesian or final_boss:
            live.status(dict(validation_grip=comparison['validation_grip']))
        if staged:
            advanced = observe_curriculum(config,controller,value['success_rate'],steps)
            configure(config,controller)
            if advanced:
                if controller.stage != stage:
                    config['stage_start_steps'] = steps
                env.configure(controller.stage,controller.level,config['env_config'].get('pickup_goal'))
                model._last_obs = None
            atomic_json(run/'config.json',config)
        checkpoint(False)
        goal_label = f' · {goal}' if goal else ''
        print(f'{args.mode}/{args.algorithm} · {steps:,} · {stage}/{level}{goal_label} · {value["success_rate"]:.1%}',flush=True)

    def send_scene():
        if live.ready():
            live.send(env.get_state(),monitor.metrics(env.info()))

    try:
        send_scene()
        if migrate_placement:
            # An evaluation queued under the previous rule stays in that record.
            meta = checkpoint(False)
        elif migrate_pickup or migrate_centered:
            meta = checkpoint(bool(not migrate_pickup and previous['jobs']['validate']))
        else:
            meta = previous or checkpoint(False)
        if not stopping:
            validate(meta)
        while (not stopping and not controller.completed and not (stage2_reward and controller.stage_complete)
               and (args.total_steps is None or model.num_timesteps < args.total_steps)):
            steps = model.num_timesteps
            journal.status('training',steps)
            live.status(dict(phase='training',stage=config['stage'],level=config['level'],**stage_progress(config,steps)))
            boundary = min((steps//args.eval_every+1)*args.eval_every,
                           (steps//args.save_every+1)*args.save_every)
            if args.total_steps is not None:
                boundary = min(boundary,args.total_steps)
            while model.num_timesteps < boundary and not stopping:
                length = min(args.rollout_steps,boundary - model.num_timesteps)
                learn_exact(model,length,monitor,lambda:stopping,log_interval=None)
            monitor.log(force=True)
            steps = model.num_timesteps
            due = steps > 0 and (steps == args.total_steps or steps % args.eval_every == 0)
            meta = checkpoint(due)
            if not stopping:
                validate(meta)
        if not stopping and not stage2_reward:
            journal.status('evaluating',model.num_timesteps)
            live.status(dict(phase='evaluating',steps=model.num_timesteps))
            path = run/('final_unlimited_test.json' if args.total_steps is None else 'final_test.json')
            result = read_json(path)
            if result is None or result['steps'] != model.num_timesteps:
                final = dict(config['env_config'],split='test',stage=4,level=4)
                final.pop('pickup_goal', None)
                result = evaluate_shelf(policy,normalizer.normalize_obs,EPISODES,TEST_SEED,args.max_steps,.999,
                                        env_config=final,stop_requested=lambda:stopping)
                if result is not None:
                    atomic_json(path,dict(result,steps=model.num_timesteps,algorithm=args.algorithm,mode=args.mode))
        phase = 'stopped' if stopping else 'finished'
    finally:
        monitor.close()
        journal.finish(phase,model.num_timesteps)
        live.status(dict(phase=phase,steps=model.num_timesteps))
        live.close()
        normalizer.close()
    return 130 if stopping else 0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--catalog',type=Path,required=True)
    p.add_argument('--mode',choices=('curriculum','unified'),required=True)
    p.add_argument('--algorithm',choices=('ppo','a2c'),required=True)
    p.add_argument('--physics-backend',choices=('cpu','warp'),required=True)
    p.add_argument('--device',choices=('cpu','cuda'),required=True)
    p.add_argument('--study-id',required=True)
    p.add_argument('--connection-dir',default='runtime/web_connection')
    p.add_argument('--stream-port',type=int,default=0)
    p.add_argument('--tactile',action='store_true',help='Observe the payload contact force on each gripper pad')
    p.add_argument('--seed',type=int,default=31)
    p.add_argument('--max-steps',type=int,default=2000)
    budget = p.add_mutually_exclusive_group()
    budget.add_argument('--total-steps',type=int,default=65_536)
    budget.add_argument('--unlimited',dest='total_steps',action='store_const',const=None)
    p.add_argument('--rollout-steps',type=int,default=2048)
    p.add_argument('--eval-every',type=int,default=32_768)
    p.add_argument('--save-every',type=int,default=8192)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--split-pickup',action='store_true',help='Split the first tactile curriculum level into pickup goals')
    p.add_argument('--centered-pickup',action='store_true',help='Reward centered, deep grasps in stage one')
    p.add_argument('--cartesian-controller',action='store_true',help='Use the Cartesian shelf controller and its rewards')
    variant = p.add_mutually_exclusive_group()
    variant.add_argument('--goal-delta',action='store_true',help='Observe the goal position relative to the payload')
    variant.add_argument('--grasp-strength',action='store_true',help='Reward deep and strong grips in Stage 1')
    p.add_argument('--mink-python',type=Path,help='Python in the separate Mink IK environment')
    args = p.parse_args()
    if args.cartesian_controller and (args.physics_backend != 'cpu' or not args.tactile
                                      or args.mode != 'curriculum' or args.centered_pickup or args.split_pickup):
        p.error('--cartesian-controller requires the tactile CPU curriculum with its own reward version')
    if (args.goal_delta or args.grasp_strength) and (
            not args.cartesian_controller or args.mink_python or args.algorithm != 'ppo'):
        p.error('This shelf variant requires the in-house Cartesian controller with PPO')
    if args.mink_python and (not args.cartesian_controller or not args.mink_python.is_file()):
        p.error('--mink-python requires --cartesian-controller and a Mink environment Python executable')
    if args.centered_pickup and args.mode != 'curriculum':
        p.error('--centered-pickup requires --mode curriculum')
    if args.split_pickup and (not args.resume or not args.tactile or args.mode != 'curriculum'):
        p.error('--split-pickup requires --resume --tactile --mode curriculum')
    if args.rollout_steps < 2 or args.max_steps < 1 or any(
            steps < args.rollout_steps or steps % args.rollout_steps
            for steps in (args.total_steps,args.eval_every,args.save_every) if steps is not None):
        p.error('Step budgets must be positive multiples of the rollout size')
    return args


def main():
    args = parse_args()
    args.run_dir.mkdir(parents=True,exist_ok=True)
    with (args.run_dir/'.trainer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not args.resume and any(path != Path(lock.name) for path in args.run_dir.iterdir()):
            raise ValueError('Use --resume to continue an existing shelf run')
        return train(args)


if __name__ == '__main__':
    raise SystemExit(main())
