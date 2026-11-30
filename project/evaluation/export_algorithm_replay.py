"""Render frozen SB3 policies using their own saved observation normalization."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import pickle
import shutil
import time

os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('LP_NUM_THREADS','2')
import torch

from evaluation.evaluate import evaluate_policy
from evaluation.export_replay import export_scenario,select_scenarios
from simulation.reward_design import UNIFIED_SCHEME
from training.algorithms import EvaluationPolicy
from training.history import atomic_json
from training.study_checkpoint import bundle_digest


def load_bundle(folder):
    from stable_baselines3 import PPO,A2C,SAC
    folder=Path(folder);metadata=json.loads((folder/'metadata.json').read_text());config=metadata['config']
    if config.get('reward_version')=='reviewed_v3':
        raise ValueError('First-trial bundles must be evaluated with their archived source, not the v4 environment')
    algorithm=config['algorithm'];model={'ppo':PPO,'a2c':A2C,'sac':SAC}[algorithm].load(folder/'model.zip',device='cpu')
    with (folder/'normalization.pkl').open('rb') as stream:normalizer=pickle.load(stream)
    config=dict(config,gamma=.999,max_steps=config.get('max_steps',2000))
    env_config=metadata['env_config']
    checkpoint=dict(config=config,steps=metadata['steps'],obs_dim=model.observation_space.shape[0],env_config=env_config,
                    control_mode='incremental_targets',algorithm=algorithm)
    return checkpoint,EvaluationPolicy(model,algorithm),normalizer.normalize_obs


def export(bundle,output,top_k=10,episodes=50,record_only=False,*,validated=None):
    torch.set_num_threads(1);bundle=Path(bundle);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    digest=bundle_digest(bundle);checkpoint,policy,normalizer=load_bundle(bundle);config=checkpoint['config'];stage=config['stage'];level=config['level']
    unified = checkpoint['env_config'].get('reward_scheme') == UNIFIED_SCHEME
    shelf = checkpoint['env_config'].get('task_mode') == 'shelf_sorting'
    if shelf:
        from simulation.shelf_sorting import VALIDATION_SEED
        from evaluation.shelf_evaluation import EPISODES
        checkpoint['env_config'] = dict(checkpoint['env_config'],split='validation')
        episodes = EPISODES
    evaluation=None
    if record_only:
        if unified:
            from simulation.unified_catalog import RECORDING_OFFSETS, RECORDING_SEED
            base, offsets = RECORDING_SEED, RECORDING_OFFSETS
        else:
            base, offsets = 2_100_000_000, tuple(range(top_k))
        selected=[dict(seed=base+offsets[i%len(offsets)],episode=i+1,episode_return=None)
                  for i in range(top_k)]
    else:
        if checkpoint['env_config'].get('arm_mask'):
            episodes = config.get('eval_episodes', episodes)
            top_k = min(top_k, episodes)
        seed=1_000_000_000+stage*1_000_000+level*10_000
        if unified:
            from simulation.unified_catalog import VALIDATION_COLD, VALIDATION_EPISODES
            episodes,seed=VALIDATION_EPISODES,VALIDATION_COLD
        if shelf:
            seed=VALIDATION_SEED
        evaluation=validated if (unified or shelf) and validated is not None else evaluate_policy(
            policy,normalizer,episodes,seed,config.get('max_steps',2000),.999,
            env_config=checkpoint['env_config'],progress_label=None)
        atomic_json(output/'evaluation.json',evaluation);selected=select_scenarios(evaluation,None,top_k)
    args=argparse.Namespace(fps=25 if shelf else 50,run_name=config['web_run_name'],save_scenes=True)
    entries=[]
    for rank,scenario in enumerate(selected,1):
        folder=f'rank-{rank:02d}'
        metadata=export_scenario(args,checkpoint,digest,evaluation,scenario,rank,output/folder,policy,normalizer,torch.device('cpu'))
        entry={key:metadata[key] for key in ('rank','seed','episode','episode_return','success','duration_seconds','motion')}
        if unified:
            entry.update(scenario=metadata['scenario'],start_mode=metadata['start_mode'])
        if shelf:
            entry.update({key:metadata[key] for key in ('color','placed_color','obstacle_color') if key in metadata})
        entry.update(video=folder+'/replay.mp4',poster=folder+'/poster.jpg',metadata=folder+'/replay.json');entries.append(entry)
    public_config = {key:value for key,value in checkpoint['env_config'].items()
                     if key not in ('unified_catalog','shelf_catalog','mink_python')}
    manifest=dict(run_name=config['web_run_name'],algorithm=config['algorithm'],study_id=config['study_id'],
        checkpoint_sha256=digest,checkpoint_steps=checkpoint['steps'],env_config=public_config,stage=stage,level=level,
        policy_selection='best_validation_checkpoint',source_checkpoint='best/model.zip',task_version=2,reward_scheme=checkpoint['env_config'].get('reward_scheme'),
        run_profile=dict(task_version=2,physics_backend=config.get('physics_backend','cpu'),num_envs=1,layout_mode=config.get('task_mode',config['layout_mode']),algorithm=config['algorithm'],study_id=config['study_id']),
        asset_base=f'/api/mission-assets/stage-{stage}/{digest}/',fps=args.fps,selection='ranked_validation_episode_return',
        validation_episodes=episodes if evaluation else None,validation_success_rate=evaluation['success_rate'] if evaluation else None,
        entries=entries,generated_at=metadata['generated_at'])
    if unified and record_only:
        manifest.update(policy_selection='scheduled_checkpoint', source_checkpoint='checkpoint/model.zip',
                        selection='scheduled_validation_layouts')
    atomic_json(output/'replays.json',manifest)
    return output,manifest


def export_recoverable_recording(bundle, output, episodes):
    from training.study_checkpoint import sync_directory, sync_tree
    from training.unified_study import recording_complete

    bundle, output = Path(bundle).resolve(), Path(output).resolve()
    if output != bundle.parent/'videos':
        raise ValueError('A recoverable recording must use the checkpoint folder’s videos directory')
    with (output.parent/'.video.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        steps = json.loads((bundle/'metadata.json').read_bytes())['steps']
        digest = bundle_digest(bundle)
        if recording_complete(output, steps, episodes, digest):
            return
        temporary = output.with_name('videos.partial')
        if temporary.exists():
            shutil.rmtree(temporary)
        export(bundle, temporary, top_k=episodes, record_only=True)
        sync_tree(temporary)
        if output.exists():
            os.replace(output, output.with_name(f'videos.incomplete-{time.time_ns()}'))
        os.replace(temporary, output)
        sync_directory(output.parent)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',required=True);p.add_argument('--output',required=True)
    p.add_argument('--record-only',action='store_true');p.add_argument('--episodes',type=int,default=5)
    p.add_argument('--recover-output', action='store_true')
    args=p.parse_args()
    if args.episodes < 1:
        p.error('--episodes must be positive')
    if args.recover_output:
        if not args.record_only:
            p.error('--recover-output requires --record-only')
        export_recoverable_recording(args.bundle, args.output, args.episodes)
    else:
        export(args.bundle,args.output,top_k=args.episodes,episodes=50,record_only=args.record_only)


if __name__=='__main__':main()
