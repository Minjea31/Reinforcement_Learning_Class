"""Shared, physically replay-checked training batches for a single objective."""
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

from evaluation.demonstration_experts import dual_actions, replay, shelf_actions
from evaluation.shelf_preflight import UnverifiedLayout
from evaluation.unified_preflight import UnverifiedCase
from simulation.curriculum import make_env
from simulation.shelf_sorting import PICKUP_GOALS
from training.history import atomic_json
from training.study_checkpoint import sync_tree, sync_directory

DEMO_COUNT = 5
DEMO_SEED_START = 500_000
ATTEMPTS = 100


class DemonstrationsUnavailable(RuntimeError):
    pass


def shelf_case(env):
    """Resolve the exact catalog layout sampled by the training reset."""
    return next(case for case in env.cases if case['color'] == env.color
                and np.array_equal(case['start'], env.start))


def create_batch(config, destination, failures_path, stopping):
    env_config = config['env_config']
    metadata = dict(env_config=env_config, max_steps=config['max_steps'],
                    catalog_sha256=config.get('catalog_sha256'))
    first_seed = DEMO_SEED_START + config['stage'] * 100_000 + config['level'] * 10_000
    if env_config.get('pickup_goal'):
        first_seed += PICKUP_GOALS.index(env_config['pickup_goal']) * 137
    failure_counts = Counter()
    cases = []
    env = make_env(env_config, max_steps=config['max_steps'], reward_gamma=.999)
    try:
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix='recording-') as tmp:
            partial = Path(tmp)/'batch'
            partial.mkdir()
            layouts = set()
            for seed in range(first_seed, first_seed + ATTEMPTS):
                if stopping():
                    return
                try:
                    env.reset(seed=seed)
                    case = shelf_case(env) if config['domain'] == 'tactile-shelf' else None
                    layout = case['id'] if case else tuple(np.r_[env.start, env.goal])
                    if layout in layouts:
                        continue
                    actions = shelf_actions(env, seed, case) if case else dual_actions(env)
                    data = replay(env, seed, actions, stopping=stopping)
                    if data is None:
                        failure_counts['replay did not reach the objective'] += 1
                        continue
                except (UnverifiedCase, UnverifiedLayout, RuntimeError, ValueError) as error:
                    failure_counts[str(error)] += 1
                    continue
                observations, actions = data
                layouts.add(layout)
                path = partial/f'demo-{len(cases) + 1}.npz'
                np.savez_compressed(path, observations=observations, actions=actions)
                cases.append(dict(seed=seed, layout_id=case['id'] if case else None,
                                  color=env.color if case else None,
                                  initial_side=None if case else ('left', 'right')[env.initial_side],
                                  start=env.start.tolist(), goal=env.goal.tolist(),
                                  steps=len(actions), success=True, file=path.name,
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                if len(cases) == DEMO_COUNT:
                    atomic_json(partial/'manifest.json', dict(metadata, episodes=cases))
                    sync_tree(partial)
                    os.replace(partial, destination)
                    sync_directory(destination.parent)
                    return
    finally:
        env.close()
    if stopping():
        return
    atomic_json(failures_path, dict(metadata, successes=len(cases), required=DEMO_COUNT,
                                   failures=dict(failure_counts)))
    raise DemonstrationsUnavailable(f'{len(cases)}/{DEMO_COUNT} verified. See {failures_path}')


def load_batch(config, directory, stopping):
    directory.parent.mkdir(parents=True, exist_ok=True)
    failure_path = directory.with_suffix('.failures.json')
    with directory.with_suffix('.lock').open('a') as lock:
        while not stopping():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(.2)
        else:
            return None
        if not directory.is_dir():
            create_batch(config, directory, failure_path, stopping)
        if stopping():
            return None
        failure_path.unlink(missing_ok=True)
        manifest_raw = (directory/'manifest.json').read_bytes()
        manifest = json.loads(manifest_raw)
        # Centering only changes reward. The recorded observations and actions are compatible.
        saved_env = {key: value for key, value in manifest['env_config'].items() if key != 'centered_pickup'}
        current_env = {key: value for key, value in config['env_config'].items() if key != 'centered_pickup'}
        if (saved_env != current_env or manifest['max_steps'] != config['max_steps']
                or manifest['catalog_sha256'] != config.get('catalog_sha256')
                or len(manifest['episodes']) != DEMO_COUNT):
            raise ValueError(f'Demonstrations do not match the environment in {directory}')
        observations, actions = [], []
        for episode in manifest['episodes']:
            path = directory/episode['file']
            if hashlib.sha256(path.read_bytes()).hexdigest() != episode['sha256']:
                raise ValueError(f'Damaged demonstration {path}')
            with np.load(path) as data:
                observations.append(data['observations'])
                actions.append(data['actions'])
        return np.concatenate(observations), np.concatenate(actions), hashlib.sha256(manifest_raw).hexdigest()
