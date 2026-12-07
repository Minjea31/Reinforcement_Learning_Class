"""Initialize the standard shelf PPO from a validated last-level pickup policy."""

import json
import pickle

import torch
from stable_baselines3.common.save_util import load_from_zip_file

from simulation.shelf_tactile import TACTILE_OBS_DIM
from training.bounded_policy import BoundedActorCriticPolicy
from training.shelf_goal_delta import INPUT_WEIGHTS
from training.study_checkpoint import checked_bundle


def read_pickup_policy(checkpoint, hidden_sizes):
    meta = checked_bundle(checkpoint)
    config, env = meta['config'], meta['env_config']
    run = checkpoint.parents[2]
    score = json.loads((checkpoint.parent/'level-4_score.json').read_text())
    history = json.loads((run/'config.json').read_text())
    if (checkpoint.name != 'level-4' or checkpoint.parent.name != 'stage-1'
            or config['algorithm'] != 'ppo' or config['task_mode'] != 'shelf_curriculum'
            or (env['stage'], env['level']) != (1, 4) or not env.get('tactile')
            or env.get('shelf_version') != 2 or config['observation_dim'] != TACTILE_OBS_DIM
            or config['action_dim'] != 7 or history['level_pass_steps'].get('1:4') is None
            or score['steps'] != meta['steps'] or score['success_rate'] < .8):
        raise ValueError('Choose a tactile shelf PPO checkpoint that passed the final pickup level')
    with (checkpoint/'normalization.pkl').open('rb') as stream:
        if pickle.load(stream).norm_obs:
            raise ValueError('The pickup policy must use the original tactile observation scaling')
    data, parameters, _ = load_from_zip_file(checkpoint/'model.zip', device='cpu')
    if (data['policy_class'] is not BoundedActorCriticPolicy
            or tuple(data['policy_kwargs']['net_arch']) != tuple(hidden_sizes)):
        raise ValueError('The pickup and placement policies must have the same hidden layers and action distribution')
    origin = dict(checkpoint=str(checkpoint), source_steps=meta['steps'],
                  model_sha256=meta['files']['model.zip'], source_observations=TACTILE_OBS_DIM,
                  success_rate=score['success_rate'], validation_episodes=score['episodes'])
    return parameters['policy'], origin


def initialize_pickup_policy(model, source_state):
    target_state = model.policy.state_dict()
    if target_state.keys() != source_state.keys():
        raise ValueError('The pickup and placement policies use different parameter sets')
    parameters = source_state.copy()
    for name in INPUT_WEIGHTS:
        weight = parameters[name]
        out, width = target_state[name].shape
        if weight.shape != (out, TACTILE_OBS_DIM) or width <= TACTILE_OBS_DIM:
            raise ValueError('The pickup policy does not match the tactile observation prefix')
        # The new goal and opening channels initially leave the pretrained policy unchanged.
        parameters[name] = torch.nn.functional.pad(weight, (0, width - TACTILE_OBS_DIM))
    model.policy.load_state_dict(parameters, strict=True)
