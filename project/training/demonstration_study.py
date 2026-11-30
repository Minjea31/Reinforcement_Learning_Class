"""Run isolated, unlimited PPO and A2C curricula with verified demonstrations."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = ROOT/'runs/demonstration_study'
SHELF_CATALOG = ROOT/'runtime/shelf_sorting_tactile/catalog.json'
DOMAINS = ('tactile-shelf', 'dual-arm')
ALGORITHMS = ('ppo', 'a2c')
ROLLOUT = 2048
SAVE_EVERY = 8192
EVAL_EVERY = 32768
WAITING_FOR_DEMOS = 75


def json_data(path):
    return json.loads(path.read_text())


def stop_flag():
    import threading

    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    return stopped.is_set


def configure_goal(config, controller, root):
    if config['domain'] == 'tactile-shelf':
        from training.shelf_worker import configure

        configure(config, controller)
    else:
        from training.algorithm_study import apply_curriculum_config

        apply_curriculum_config(config, controller, root/'dual-arm/stage-one')
    goal = config['env_config'].get('pickup_goal')
    config['objective'] = f'stage-{controller.stage}/level-{controller.level}' + (f'-{goal}' if goal else '')


def initial_config(domain, algorithm):
    config = dict(domain=domain, algorithm=algorithm, framework='sb3', seed=31,
                  device='cpu', physics_backend='cpu', task_version=2, payload_mass=1.,
                  total_steps=None, stage_max_steps=None, stage_start_steps=0,
                  objective_start_steps=0, level_pass_steps={}, rollout_steps=ROLLOUT,
                  max_steps=2000, report=False, demonstration_sha256=None,
                  num_envs=1, study_id=f'demonstration-{domain}',
                  web_run_name=f'demonstration-{domain}_{algorithm}', auto_stages=True)
    if domain == 'tactile-shelf':
        from simulation.shelf_sorting import PICKUP_GOALS

        config.update(task_mode='shelf_curriculum', layout_mode='shelf_curriculum',
                      split_pickup=True, pickup_goal=PICKUP_GOALS[0],
                      catalog_sha256=hashlib.sha256(SHELF_CATALOG.read_bytes()).hexdigest(),
                      env_config=dict(task_mode='shelf_sorting', mode='shelf_curriculum', tactile=True,
                                      shelf_catalog=str(SHELF_CATALOG), shelf_version=2))
    else:
        config.update(layout_mode='progressive',
                      env_config=dict(layout_mode='progressive', reward_scheme='lift_progress',
                                      payload_mass=1., task_version=2))
    return config


def clone_policy(model, normalizer, batch, stopping):
    import numpy as np
    import torch

    observations, actions, _ = batch
    if normalizer.norm_obs:
        normalizer.obs_rms.update(observations)
    x = torch.as_tensor(normalizer.normalize_obs(observations), device=model.device)
    y = torch.as_tensor(actions, device=model.device)
    optimizer = torch.optim.Adam(model.policy.parameters(), lr=3e-4)
    model.policy.set_training_mode(True)
    for _ in range(20):
        for rows in torch.randperm(len(x)).split(256):
            if stopping():
                return False
            predicted, _, _ = model.policy(x[rows], deterministic=True)
            loss = torch.nn.functional.mse_loss(predicted, y[rows])
            if not np.isfinite(loss.item()):
                raise ValueError('Non-finite behavior-cloning loss')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.)
            optimizer.step()
    model._last_obs = None
    return True


def preserve_stage_one(root, model, normalizer, config, next_seed):
    from training.study_checkpoint import checked_bundle, save_bundle

    parent = root/'dual-arm'
    target = parent/'stage-one'
    with (parent/'.stage-one.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.is_dir():
            checked_bundle(target)
        else:
            save_bundle(parent, model, normalizer, config, next_seed, target.name)


def train(root, domain, algorithm, stopping, *, centered_pickup=False):
    from stable_baselines3 import A2C, PPO
    from stable_baselines3.common.logger import configure as configure_logger
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import torch

    from evaluation.evaluate import evaluate_policy
    from simulation.curriculum import Curriculum, make_env
    from training.algorithms import EpisodeSeeds, EvaluationPolicy, build_model
    from training.demonstration_data import DEMO_SEED_START, DemonstrationsUnavailable, load_batch
    from training.history import TrainingHistory, atomic_json, reconcile_unified_history
    from training.shelf_worker import observe_curriculum
    from training.study_budget import learn_exact
    from training.study_checkpoint import RESUME_STATE, capture_rollout_state, recover_unified_bundle, restore_rollout_state, save_bundle
    from training.study_monitor import StudyMonitor
    from training.study_normalization import ContextNormalize
    from web.demonstration_pose import PoseSender

    torch.set_num_threads(1)
    run = root/domain/algorithm
    config = initial_config(domain, algorithm)
    previous = None
    if any((run/name).is_dir() for name in ('latest', 'latest.previous')):
        previous = recover_unified_bundle(run)
        saved = previous['config']
        for key in ('domain', 'algorithm', 'catalog_sha256', 'rollout_steps', 'max_steps'):
            if saved.get(key) != config.get(key):
                raise ValueError(f'Checkpoint has incompatible {key}')
        config = saved
        controller = Curriculum(**config['level_controller'])
        reconcile_unified_history(run, previous['steps'])
    else:
        controller = Curriculum(stage=1, level=0, task_version=2)
        configure_goal(config, controller, root)

    migrate_centered = bool(previous and centered_pickup and not config['env_config'].get('centered_pickup'))
    if centered_pickup:
        config['env_config']['centered_pickup'] = True
        config.setdefault('centered_pickup_start_steps', previous['steps'] if previous else 0)
    if migrate_centered and controller.stage == 1:
        controller.passes = 0
        configure_goal(config, controller, root)

    if controller.completed or stopping():
        return 130 if stopping() else 0

    shelf = domain == 'tactile-shelf'
    physical = make_env(config['env_config'], max_steps=config['max_steps'], reward_gamma=.999)
    raw = EpisodeSeeds(physical, previous['next_reset_seed'] if previous else config['seed'],
                       seed_limit=DEMO_SEED_START)
    vec = DummyVecEnv([lambda: raw])
    if previous:
        normalizer = VecNormalize.load(run/'latest/normalization.pkl', vec)
    elif shelf:
        normalizer = VecNormalize(vec, norm_obs=False, norm_reward=False)
    else:
        normalizer = ContextNormalize(vec, norm_obs=True, norm_reward=False, clip_obs=10.)
    try:
        if previous:
            model = {'ppo': PPO, 'a2c': A2C}[algorithm].load(run/'latest/model.zip', env=normalizer, device='cpu')
            if model.num_timesteps != previous['steps']:
                raise ValueError('Checkpoint model step count differs from its metadata')
            restore_rollout_state(run/'latest'/RESUME_STATE, model, normalizer, raw)
            if migrate_centered and controller.stage == 1:
                model._last_obs = None
        else:
            model = build_model(algorithm, normalizer, SimpleNamespace(**config))
            normalizer.seed(raw.next_seed)
            normalizer.reset()
        journal = TrainingHistory(run, config, model.num_timesteps)
        live = PoseSender(run)
        monitor = StudyMonitor(journal, raw, live, config, stopping)
        model.set_logger(configure_logger(format_strings=[]))
        monitor.init_callback(model)
        monitor.num_timesteps = model.num_timesteps
        label = f'{domain}/{algorithm}'
        policy = EvaluationPolicy(model, algorithm)
        phase = 'error'

        def checkpoint(validate=False):
            metadata = save_bundle(run, model, normalizer, config, raw.next_seed, 'latest',
                                   state=capture_rollout_state(model, normalizer, raw),
                                   jobs={'validate': validate})
            atomic_json(run/'config.json', config)
            return metadata

        def evaluate(path):
            if path.is_file():
                return json_data(path)
            journal.status('evaluating', model.num_timesteps)
            env_config = dict(config['env_config'])
            if shelf:
                env_config['split'] = 'validation'
            seed = (1_200_000_000 if shelf else 1_000_000_000
                    + controller.stage*1_000_000 + controller.level*10_000)
            result = evaluate_policy(policy, normalizer.normalize_obs, 18 if shelf else 50, seed,
                                     config['max_steps'], progress_label=None, env_config=env_config,
                                     stop_requested=stopping,
                                     progress_callback=journal.evaluation_progress(model.num_timesteps),
                                     frame_callback=monitor.evaluation_frames(model.num_timesteps))
            if result is not None:
                result.update(steps=model.num_timesteps, objective=config['objective'])
                atomic_json(path, result)
                print(f'{label} · {config["objective"]} · {path.stem} · {result["success_rate"]:.1%}', flush=True)
            return result

        try:
            meta = checkpoint() if migrate_centered else previous or checkpoint()
            while not stopping() and not controller.completed:
                folder = run/'validation'/config['objective']
                directory = root/domain/'demonstrations'/config['objective']
                if not config['demonstration_sha256']:
                    journal.status('preparing_demonstrations', model.num_timesteps)
                    print(f'{label} · {config["objective"]} · preparing five successful demonstrations', flush=True)
                    batch = load_batch(config, directory, stopping)
                    if batch is None or stopping() or evaluate(folder/'before-cloning.json') is None:
                        break
                    if not clone_policy(model, normalizer, batch, stopping):
                        break
                    config['demonstration_sha256'] = batch[2]
                    meta = checkpoint()
                    (run/'waiting_demonstrations.json').unlink(missing_ok=True)
                if stopping() or evaluate(folder/'after-cloning.json') is None:
                    break

                if not meta['jobs']['validate']:
                    journal.status('training', model.num_timesteps)
                    elapsed = model.num_timesteps - config['objective_start_steps']
                    learn_exact(model, SAVE_EVERY - elapsed % SAVE_EVERY, monitor, stopping)
                    monitor.log(force=True)
                    elapsed = model.num_timesteps - config['objective_start_steps']
                    due = elapsed > 0 and elapsed % EVAL_EVERY == 0
                    meta = checkpoint(validate=due)
                    continue

                steps = model.num_timesteps
                result = evaluate(folder/f'after-training-{steps}.json')
                if result is None or stopping():
                    break
                stage, level = controller.stage, controller.level
                advanced = observe_curriculum(config, controller, result['success_rate'], steps)
                if advanced:
                    if stage != controller.stage:
                        if not shelf and stage == 1:
                            preserve_stage_one(root, model, normalizer, config, raw.next_seed)
                        config['stage_start_steps'] = steps
                    config.update(demonstration_sha256=None, objective_start_steps=steps)
                configure_goal(config, controller, root)
                if advanced:
                    env_config = config['env_config']
                    if shelf:
                        physical.configure(controller.stage, controller.level, env_config.get('pickup_goal'))
                    else:
                        physical.configure(env_config)
                    model._last_obs = None
                meta = checkpoint()

            phase = 'stopped' if stopping() else 'finished'
            return 130 if stopping() else 0
        except DemonstrationsUnavailable as error:
            phase = 'waiting_demonstrations'
            atomic_json(run/'waiting_demonstrations.json',
                        dict(objective=config['objective'], steps=model.num_timesteps, reason=str(error)))
            print(f'{label} · {error}', flush=True)
            return WAITING_FOR_DEMOS
        finally:
            live.close()
            monitor.close()
            journal.finish(phase, model.num_timesteps)
    finally:
        normalizer.close()


def launch(root, resume, *, centered_pickup=False):
    from training.history import atomic_json

    if root.resolve().is_relative_to(ROOT/'runs/studies'):
        raise ValueError('The demonstration study needs a separate output path')
    if resume and not (root/'study.json').is_file():
        raise ValueError(f'No demonstration study to resume in {root}')
    root.mkdir(parents=True, exist_ok=True)
    with (root/'.study.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = root/'study.json'
        study = dict(version=1, domains=list(DOMAINS), algorithms=list(ALGORITHMS))
        if resume:
            if json_data(marker) != study:
                raise ValueError(f'Invalid demonstration study in {root}')
        else:
            if any(path.name != '.study.lock' for path in root.iterdir()):
                raise ValueError(f'{root} already contains data. Use --resume for this demonstration study.')
            atomic_json(marker, study)
        stopping = stop_flag()
        workers = []
        forwarded = set()
        try:
            for domain in DOMAINS:
                for algorithm in ALGORITHMS:
                    if stopping():
                        break
                    run = root/domain/algorithm
                    run.mkdir(parents=True, exist_ok=True)
                    cmd = [sys.executable, '-B', '-m', 'training.demonstration_study', '--unlimited',
                           '--run-root', str(root), '--worker', domain, algorithm]
                    if centered_pickup:
                        cmd.append('--centered-pickup')
                    with (run/'training.log').open('ab', buffering=0) as log:
                        worker = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                                  stdin=subprocess.DEVNULL, start_new_session=True)
                    workers.append((domain, algorithm, worker))
                    print(f'{domain}/{algorithm} · PID {worker.pid} · {run/"training.log"}', flush=True)

            active = list(workers)
            while active:
                for row in active[:]:
                    domain, algorithm, worker = row
                    code = worker.poll()
                    if code is not None:
                        print(f'{domain}/{algorithm} exited {code}', flush=True)
                        active.remove(row)
                    elif stopping() and worker.pid not in forwarded:
                        worker.terminate()
                        forwarded.add(worker.pid)
                if active:
                    time.sleep(.3)
        finally:
            for _, _, worker in workers:
                if worker.poll() is None and worker.pid not in forwarded:
                    worker.terminate()
            for _, _, worker in workers:
                worker.wait()
        if stopping():
            return 130
        return int(any(worker.returncode != 0 for _, _, worker in workers))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--unlimited', action='store_true', required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--centered-pickup', action='store_true', help='Reward centered, deep grasps in stage one')
    p.add_argument('--run-root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--worker', nargs=2, metavar=('DOMAIN', 'ALGORITHM'), help=argparse.SUPPRESS)
    args = p.parse_args()
    root = args.run_root.resolve()
    if args.worker:
        domain, algorithm = args.worker
        if domain not in DOMAINS or algorithm not in ALGORITHMS or not (root/'study.json').is_file():
            p.error('Invalid demonstration worker')
        stopping = stop_flag()
        run = root/domain/algorithm
        with (run/'.worker.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return train(root, domain, algorithm, stopping, centered_pickup=args.centered_pickup)
    return launch(root, args.resume, centered_pickup=args.centered_pickup)


if __name__ == '__main__':
    raise SystemExit(main())
