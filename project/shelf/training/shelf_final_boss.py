"""Launch independent long-running shelf PPO curricula starting at Stage 1 or 2."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import sleep

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch

from simulation.curriculum import Curriculum, make_env
from simulation.grasp_quality import CENTERED_PICKUP_SUFFIX
from simulation.shelf_clear_insertion import (
    CLEAR_INSERTION_OBS_DIM, FINAL_BOSS_REWARD_VERSION, ShelfStage2ClearInsertionEnv,
)
from simulation.shelf_height_aligned import HEIGHT_ALIGNED_REWARD_VERSION
from simulation.shelf_tactile import STAGE2_ALIGNED_INSERTION, STAGE2_CLEAR_INSERTION, STAGE2_REWARD_VERSIONS
from training.algorithms import EpisodeSeeds
from training.history import atomic_json
from training.shelf_stage2_alignment import train_with_web
from training.shelf_worker import train
from training.study_checkpoint import RESUME_STATE, capture_rollout_state, checked_bundle, recover_unified_bundle, save_bundle
from web.study_connection import read_credentials, request_json


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'runs/experiments/shelf_stage2_clear_insertion/ppo/level_checkpoints/stage-2/level-0'
TALL_SOURCE = ROOT/'runs/experiments/shelf_final_boss_stage2/ppo/level_checkpoints/stage-2/level-0'
ALIGNED_SOURCE = ROOT/'runs/experiments/shelf_stage2_aligned_insertion/ppo/level_checkpoints/stage-2/level-1'
TALL_EXTRA_HEIGHT = .03
REWARD_VERSION = FINAL_BOSS_REWARD_VERSION + CENTERED_PICKUP_SUFFIX
ALIGNED_REWARD_VERSION = HEIGHT_ALIGNED_REWARD_VERSION + CENTERED_PICKUP_SUFFIX


def save_tall_catalog(source, destination):
    base = source.read_bytes()
    catalog = json.loads(base)
    env = ShelfStage2ClearInsertionEnv(mode='shelf_curriculum', stage=2, shelf_extra_height=TALL_EXTRA_HEIGHT)
    splits = {}
    try:
        for split, cases in catalog['splits'].items():
            accepted = []
            for case in cases:
                for level in range(5):
                    env.configure(2, level)
                    _, info = env.reset(seed=31, options={'layout': case})
                    if not info['grasped'][0] or env._arm_touching_shelf():
                        if split != 'train':
                            raise ValueError(f"Incompatible {split} start {case['id']} at Level {level}")
                        break
                else:
                    # The original completion proofs belong to the original geometry.
                    accepted.append({k: case[k] for k in ('id', 'color', 'start', 'home', 'grip_starts', 'held')})
            if {case['color'] for case in accepted} != set(range(9)):
                raise ValueError(f'The taller shelf needs all nine colors in {split}')
            splits[split] = accepted
    finally:
        env.close()
    destination.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(destination, dict(version=catalog['version'], success_bonus=catalog['success_bonus'],
                                  source_sha256=hashlib.sha256(base).hexdigest(),
                                  shelf_extra_height=TALL_EXTRA_HEIGHT, splits=splits))


def fork_stage2(source, run, study_id, *, tall_shelf=False, height_aligned=False):
    with TemporaryDirectory(prefix='shelf-final-boss-') as directory:
        snapshot = Path(directory)
        # The active source may publish a new best checkpoint while these files are copied.
        for attempt in range(6):
            try:
                for name in ('metadata.json', 'model.zip', 'normalization.pkl'):
                    copyfile(source/name, snapshot/name)
                if 'jobs' in json.loads((snapshot/'metadata.json').read_text()):
                    copyfile(source/RESUME_STATE, snapshot/RESUME_STATE)
                meta = checked_bundle(snapshot)
                break
            except (OSError, KeyError, ValueError):
                if attempt == 5:
                    raise
                sleep(.1)
        config, env = meta['config'], meta['env_config']
        clear_source = (env.get(STAGE2_CLEAR_INSERTION)
                        and config['reward_version'] == STAGE2_REWARD_VERSIONS[STAGE2_CLEAR_INSERTION])
        final_boss_source = env.get('final_boss') and config['reward_version'] == REWARD_VERSION
        aligned_source = (env.get(STAGE2_ALIGNED_INSERTION)
                          and config['reward_version'] == STAGE2_REWARD_VERSIONS[STAGE2_ALIGNED_INSERTION])
        source_matches = aligned_source if height_aligned else (clear_source or final_boss_source)
        expected_level = 1 if height_aligned else 0
        if (config['algorithm'] != 'ppo' or config['observation_dim'] != CLEAR_INSERTION_OBS_DIM
                or not source_matches or not env.get('goal_delta')
                or env.get('shelf_extra_height', 0.) != 0. or (env['stage'], env['level']) != (2, expected_level)):
            raise ValueError(f'The source must be a compatible Stage 2 Level {expected_level} shelf PPO checkpoint')

        steps = meta['steps']
        env = dict(env, final_boss=True, centered_pickup=True, placement_hold_seconds=0.,
                   placement_allow_overhang=True)
        env.pop(STAGE2_CLEAR_INSERTION, None)
        if height_aligned:
            env.pop(STAGE2_ALIGNED_INSERTION)
            env['height_aligned_placement'] = True
        if tall_shelf:
            runtime_catalog = ROOT/'runtime'/study_id/'catalog.json'
            save_tall_catalog(Path(env['shelf_catalog']), runtime_catalog)
            env.update(shelf_catalog=str(runtime_catalog), shelf_extra_height=TALL_EXTRA_HEIGHT)
            config['shelf_catalog_sha256'] = hashlib.sha256(runtime_catalog.read_bytes()).hexdigest()
        origin = dict(run=config['run_dir'], checkpoint=str(source), steps=steps,
                      sha256=meta['files']['model.zip'])
        config.update(env_config=env, run_dir=str(run), resume=str(run/'latest'),
                      reward_version=ALIGNED_REWARD_VERSION if height_aligned else REWARD_VERSION,
                      study_id=study_id, web_run_name=f'{study_id}_ppo', total_steps=None,
                      stage_start_steps=steps, level_pass_steps={}, auto_levels=True, auto_stages=True,
                      level_controller=Curriculum(stage=2, level=expected_level, level_start_steps=steps).state_dict(),
                      centered_pickup_start_steps=steps, forked_from=origin)
        raw = EpisodeSeeds(make_env(env, max_steps=config['max_steps']), meta['next_reset_seed'])
        vec = DummyVecEnv([lambda: raw])
        try:
            normalizer = VecNormalize.load(snapshot/'normalization.pkl', vec)
            model = PPO.load(snapshot/'model.zip', env=normalizer, device=config['device'])
            model._last_obs = normalizer.reset()
            model._last_original_obs = normalizer.get_original_obs()
            model._last_episode_starts = np.ones(vec.num_envs, dtype=bool)
            return save_bundle(run, model, normalizer, config, raw.next_seed, 'latest',
                               state=capture_rollout_state(model, normalizer, raw), jobs={'validate': False})
        finally:
            vec.close()


def start(args, run, study_id):
    existing = any((run/name).exists() for name in ('latest', 'latest.previous'))
    if not existing and any(path.name != '.trainer.lock' for path in run.iterdir()):
        raise ValueError('The Final Boss directory contains files without a checkpoint')
    meta = recover_unified_bundle(run) if existing else None
    if meta is None and args.start_stage == 2:
        source = args.source or (ALIGNED_SOURCE if args.height_aligned else TALL_SOURCE if args.tall_shelf else SOURCE)
        meta = fork_stage2(source.resolve(), run, study_id, tall_shelf=args.tall_shelf, height_aligned=args.height_aligned)
    saved = meta['config'] if meta else {}
    version = ALIGNED_REWARD_VERSION if args.height_aligned else REWARD_VERSION
    if saved and (saved['reward_version'] != version or saved['study_id'] != study_id):
        raise ValueError('The experiment directory contains an incompatible checkpoint')
    options = argparse.Namespace(
        run_dir=run, catalog=Path(saved.get('env_config', {}).get('shelf_catalog',
                                    ROOT/'runtime/shelf_sorting_tactile/catalog.json')),
        mode='curriculum', algorithm='ppo', tactile=True, resume=meta is not None, split_pickup=False,
        final_boss=True, height_aligned=args.height_aligned, goal_delta=True, physics_backend='cpu',
        device=saved.get('device', 'cpu'),
        shelf_extra_height=TALL_EXTRA_HEIGHT if args.tall_shelf else 0.,
        seed=saved.get('seed', 31), max_steps=saved.get('max_steps', 2000), total_steps=None,
        rollout_steps=saved.get('rollout_steps', 2048), eval_every=saved.get('eval_every', 32768),
        save_every=8192, stream_port=0, study_id=study_id, connection_dir=args.connection_dir)
    if not args.web:
        return train(options)
    access = read_credentials(options.connection_dir)
    entry = dict(name='ppo', run_name=f'{study_id}_ppo', stage=saved.get('stage', args.start_stage),
                 level=saved.get('level', 0), starting_steps=saved.get('forked_from', {}).get('steps', 0),
                 total_steps=None)
    label = ('책장 · 칸 높이 +3cm · 최종보스 2단계 PPO' if args.tall_shelf
             else f'책장 · 최종보스 · {args.start_stage}단계 시작 PPO')
    if args.height_aligned:
        label = f'책장 · 목표 높이 정렬·파지 유지 · {args.start_stage}단계 시작 PPO'
    study = dict(id=study_id, label=label, task_mode='shelf_curriculum',
                 shelf_version=2, tactile=True, algorithms=[entry])
    response = request_json(access, '/api/studies', study)
    if not response.get('ok') or response.get('id') != study_id:
        raise RuntimeError('The Site did not register Final Boss')
    print(f"{label} · {access['origin']}/?study={study_id}", flush=True)
    return train_with_web(options, access)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('start_stage', type=int, choices=(1, 2), help='Starting stage of this experiment')
    parser.add_argument('--source', type=Path, help='Stage 2 source checkpoint')
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--tall-shelf', action='store_true', help='Start a separate run with 3 cm taller shelf slots')
    variant.add_argument('--height-aligned', action='store_true', help='Use outside height alignment and an early-opening cost')
    parser.add_argument('--connection-dir', type=Path, default=ROOT/'runtime/web_connection')
    parser.add_argument('--web', action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.tall_shelf and args.start_stage != 2:
        parser.error('--tall-shelf starts from Stage 2')
    torch.set_num_threads(1)
    study_id = f'shelf_final_boss_stage{args.start_stage}'
    if args.tall_shelf:
        study_id += '_tall'
    if args.height_aligned:
        study_id = f'shelf_height_aligned_stage{args.start_stage}'
    run = ROOT/'runs/experiments'/study_id/'ppo'
    run.mkdir(parents=True, exist_ok=True)
    with (run/'.trainer.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This Final Boss experiment is already running')
        return start(args, run, study_id)


if __name__ == '__main__':
    raise SystemExit(main())
