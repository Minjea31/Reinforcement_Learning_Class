"""Expand observations when branching an existing Stage 2 PPO checkpoint."""

import pickle
import hashlib
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from simulation.curriculum import make_env
from simulation.shelf_clear_insertion import CLEAR_INSERTION_OBS_DIM
from simulation.shelf_tactile import GOAL_OFFSET_DIM, STAGE2_CLEAR_INSERTION, STAGE2_REWARD_VERSIONS, TACTILE_OBS_DIM
from training.algorithms import EpisodeSeeds
from training.study_checkpoint import capture_rollout_state, checked_bundle, recover_unified_bundle, save_bundle

STUDY_ID = 'shelf_stage2_grasp_recovery_goal_delta'
CLEAR_INSERTION_STUDY_ID = 'shelf_stage2_clear_insertion'
INPUT_WEIGHTS = ('mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight')


def expand_ppo_inputs(model, normalizer):
    before = model.observation_space.shape[0]
    width = normalizer.observation_space.shape[0] - before
    if width <= 0:
        raise ValueError('Expected additional PPO observation channels')
    parameters = model.get_parameters()
    optimizer = parameters['policy.optimizer']
    saved_ids = {id(param): index for group, saved in zip(model.policy.optimizer.param_groups,
                                                         optimizer['param_groups'], strict=True)
                 for param, index in zip(group['params'], saved['params'], strict=True)}
    for name in INPUT_WEIGHTS:
        weight = model.policy.get_parameter(name)
        if weight.shape[1] != before:
            raise ValueError('The source policy does not use the expected tactile observation')
        # Zero columns preserve the pretrained actions and values until PPO updates them.
        parameters['policy'][name] = torch.nn.functional.pad(weight.detach(), (0, width))
        state = optimizer['state'].get(saved_ids[id(weight)], {})
        for key, value in state.items():
            if torch.is_tensor(value) and value.shape == weight.shape:
                state[key] = torch.nn.functional.pad(value, (0, width))
    model.observation_space = normalizer.observation_space
    model.set_env(normalizer)
    model._last_original_obs = None
    model._setup_model()
    model.set_parameters(parameters)


def prepare_goal_delta_checkpoint(source, run, *, clear_insertion=False, followup=None, reverse_starts=None):
    study_id = f'shelf_{followup}' if followup else CLEAR_INSERTION_STUDY_ID if clear_insertion else STUDY_ID
    base_variant = 'stage2_grasp_recovery'
    target_variant = followup or (STAGE2_CLEAR_INSERTION if clear_insertion else base_variant)
    source_variant = STAGE2_CLEAR_INSERTION if followup else base_variant
    reward = STAGE2_REWARD_VERSIONS[target_variant]
    offset_dim = TACTILE_OBS_DIM + GOAL_OFFSET_DIM
    source_dim = CLEAR_INSERTION_OBS_DIM if followup else offset_dim if clear_insertion else TACTILE_OBS_DIM
    target_dim = CLEAR_INSERTION_OBS_DIM if followup or clear_insertion else offset_dim
    if (run/'latest').exists() or (run/'latest.previous').exists():
        metadata = recover_unified_bundle(run)
        if (metadata['config']['reward_version'] != reward or not metadata['env_config'].get('goal_delta')
                or metadata['config']['study_id'] != study_id):
            raise ValueError('The experiment directory contains an incompatible checkpoint')
        return metadata
    if any(path.name != '.trainer.lock' for path in run.iterdir()):
        raise ValueError('The experiment directory contains files without a checkpoint')

    with TemporaryDirectory(prefix='shelf-stage2-checkpoint-') as directory:
        snapshot = Path(directory)
        for attempt in range(4):
            try:
                for filename in ('metadata.json', 'model.zip', 'normalization.pkl'):
                    copyfile(source/filename, snapshot/filename)
                metadata = checked_bundle(snapshot)
                break
            except (OSError, ValueError, KeyError):
                if attempt == 3:
                    raise
        config = metadata['config']
        env_config = metadata['env_config']
        if (config['algorithm'] != 'ppo' or config['reward_version'] != STAGE2_REWARD_VERSIONS[source_variant]
                or env_config['stage'] != 2 or config['observation_dim'] != source_dim
                or not env_config.get(source_variant)
                or bool(env_config.get('goal_delta')) != bool(followup or clear_insertion)):
            raise ValueError(f'Choose a Stage 2 {source_variant} PPO checkpoint with {source_dim} inputs')
        torch.set_num_threads(1)
        model = PPO.load(snapshot/'model.zip', device=config['device'])
        with (snapshot/'normalization.pkl').open('rb') as file:
            normalizer = pickle.load(file)
        if normalizer.norm_obs:
            raise ValueError('The source checkpoint must use the original unnormalized tactile observations')

    steps = metadata['steps']
    env_config = dict(env_config, goal_delta=True)
    env_config.pop(source_variant)
    env_config[target_variant] = True
    if reverse_starts is not None:
        env_config['reverse_starts'] = str(reverse_starts)
        config['reverse_starts_sha256'] = hashlib.sha256(reverse_starts.read_bytes()).hexdigest()
    source_run = config['run_dir']
    config.update(env_config=env_config, observation_dim=target_dim, total_steps=None, reward_version=reward,
                  run_dir=str(run), resume=str(run/'latest'), study_id=study_id, web_run_name=f'{study_id}_ppo',
                  stage_start_steps=steps, level_pass_steps={},
                  forked_from=dict(run=source_run, checkpoint=str(source), steps=steps,
                                   sha256=metadata['files']['model.zip']))
    config['level_controller'].update(passes=0, level_start_steps=steps, completed=False, stage_complete=False)
    raw = EpisodeSeeds(make_env(env_config, max_steps=config['max_steps'], reward_gamma=model.gamma),
                       metadata['next_reset_seed'])
    vec = DummyVecEnv([lambda: raw])
    try:
        normalizer.observation_space = vec.observation_space
        normalizer.set_venv(vec)
        if target_dim > source_dim:
            expand_ppo_inputs(model, normalizer)
        else:
            model.set_env(normalizer)
        normalizer.seed(raw.next_seed)
        model._last_obs = normalizer.reset()
        model._last_original_obs = normalizer.get_original_obs()
        model._last_episode_starts = np.ones(vec.num_envs, dtype=bool)
        return save_bundle(run, model, normalizer, config, raw.next_seed, 'latest',
                           state=capture_rollout_state(model, normalizer, raw), jobs={'validate': False})
    finally:
        vec.close()
