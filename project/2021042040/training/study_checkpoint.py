"""Save comparison checkpoints and recover unified studies at rollout boundaries."""
import hashlib
import json
import os
import pickle
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from training.history import atomic_json


RESUME_STATE = 'rollout_state.pkl'
INPUT_WEIGHTS = ('mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight')


def expand_ppo_inputs(model, normalizer):
    """Preserve the pretrained policy and Adam state when adding observations."""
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
            raise ValueError('The source policy does not use the expected observations')
        # Zero columns preserve the original actions and values until PPO updates them.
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


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sync_tree(path):
    for item in path.iterdir():
        if item.is_dir():
            sync_tree(item)
        else:
            with item.open('rb') as stream:
                os.fsync(stream.fileno())
    sync_directory(path)


def save_bundle(run, model, normalizer, config, reset_seed, name, include_buffer=True, *,
                state=None, jobs=None):
    """Keep a verified previous generation for unified training checkpoints."""
    durable = state is not None or config.get('task_mode') == 'unified_transport'
    temporary = run/(name+'.partial')
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    model.save(temporary/'model.zip')
    normalizer.save(temporary/'normalization.pkl')
    if config['algorithm'] == 'sac' and include_buffer:
        model.save_replay_buffer(temporary/'replay_buffer.pkl')
    filenames = ['model.zip', 'normalization.pkl']
    if state is not None:
        with (temporary/RESUME_STATE).open('wb') as stream:
            pickle.dump(state, stream, protocol=pickle.HIGHEST_PROTOCOL)
        filenames.append(RESUME_STATE)
    files = {filename: hashlib.sha256((temporary/filename).read_bytes()).hexdigest()
             for filename in filenames}
    metadata = dict(format='stable_baselines3', steps=model.num_timesteps, next_reset_seed=reset_seed,
                    config=config.copy(), env_config=config['env_config'].copy(), files=files)
    if jobs is not None:
        metadata['jobs'] = jobs
    atomic_json(temporary/'metadata.json', metadata)
    if durable:
        sync_tree(temporary)
    target, backup = run/name, run/(name+'.previous')
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        os.replace(target, backup)
        if durable:
            sync_directory(run)
    os.replace(temporary, target)
    if durable:
        sync_directory(run)
    elif backup.exists():
        shutil.rmtree(backup)
    return metadata


def checked_bundle(folder):
    metadata = json.loads((folder/'metadata.json').read_bytes())
    files = metadata['files']
    for filename in ('model.zip', 'normalization.pkl', *([RESUME_STATE] if 'jobs' in metadata else [])):
        if hashlib.sha256((folder/filename).read_bytes()).hexdigest() != files[filename]:
            raise ValueError(f'Checkpoint hash mismatch for {folder.name}/{filename}')
    return metadata


def bundle_digest(folder):
    folder = Path(folder)
    raw = (folder/'metadata.json').read_bytes()
    metadata = json.loads(raw)
    digest = hashlib.sha256()
    for filename in ('model.zip', 'normalization.pkl'):
        value = (folder/filename).read_bytes()
        expected = metadata.get('files', {}).get(filename)
        if expected and hashlib.sha256(value).hexdigest() != expected:
            raise RuntimeError('Checkpoint is being replaced')
        digest.update(value)
    digest.update(raw)
    return digest.hexdigest()


def recover_unified_bundle(run, name='latest'):
    target = run/name
    try:
        return checked_bundle(target)
    except (OSError, ValueError, KeyError, TypeError) as primary:
        backup = run/(name+'.previous')
        try:
            metadata = checked_bundle(backup)
        except (OSError, ValueError, KeyError, TypeError) as fallback:
            raise ValueError(f'No valid unified checkpoint ({primary}, {fallback})') from fallback
        if target.exists():
            os.replace(target, run/f'{name}.damaged-{time.time_ns()}')
        os.replace(backup, target)
        sync_directory(run)
        print(f'Recovered the previous checkpoint at {metadata["steps"]:,} steps.', flush=True)
        return metadata


def capture_rollout_state(model, normalizer, raw):
    vec = normalizer.venv
    return dict(
        version=1, physics=raw.unwrapped.get_state(), episode_seed=raw.current_seed,
        last_obs=model._last_obs, last_original_obs=model._last_original_obs,
        last_episode_starts=model._last_episode_starts,
        vec=dict(seeds=vec._seeds, options=vec._options, reset_infos=vec.reset_infos),
        normalization=dict(returns=normalizer.returns, old_obs=getattr(normalizer, 'old_obs', None),
                           old_reward=normalizer.old_reward),
        rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                 action=raw.action_space.np_random.bit_generator.state,
                 cuda=torch.cuda.get_rng_state_all() if model.device.type == 'cuda' else None),
    )


def restore_rollout_state(file, model, normalizer, raw):
    with file.open('rb') as stream:
        state = pickle.load(stream)
    if state['version'] != 1:
        raise ValueError('Unsupported unified rollout state version')
    raw.unwrapped.set_state(state['physics'])
    raw.current_seed = state['episode_seed']
    vec = normalizer.venv
    vec._seeds, vec._options = state['vec']['seeds'], state['vec']['options']
    vec.reset_infos = state['vec']['reset_infos']
    model._last_obs = state['last_obs']
    model._last_original_obs = state['last_original_obs']
    model._last_episode_starts = state['last_episode_starts']
    for field, value in state['normalization'].items():
        setattr(normalizer, field, value)
    rng = state['rng']
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch'])
    raw.action_space.np_random.bit_generator.state = rng['action']
    if rng['cuda'] is not None:
        torch.cuda.set_rng_state_all(rng['cuda'])
