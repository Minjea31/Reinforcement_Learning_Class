"""Export ranked validation scenarios of one frozen policy for web replay."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
import torch
from simulation.curriculum import make_env
from evaluation.evaluate import evaluate_policy, VALIDATION_SEED
from training.ppo import ActorCritic, RunningNorm, resolve_device


def select_scenarios(validation, seed, top_k):
    if seed is not None:
        if top_k != 1:
            raise ValueError('--seed selects one scenario; use --top-k 1')
        return [dict(seed=seed,episode_return=None)]
    if validation is None or not validation['records']:
        raise ValueError('Matching validation results missing; provide --seed for a specific replay')
    if top_k > len(validation['records']):
        raise ValueError('--top-k exceeds the number of validation scenarios')
    numbered = [dict(record,episode=index+1) for index,record in enumerate(validation['records'])]
    return sorted(numbered,key=lambda record:(-record['episode_return'],-record['episode']))[:top_k]


def export_scenario(args, checkpoint, checkpoint_hash, validation, selected, rank, output,
                    policy, normalizer, device):
    output.mkdir(parents=True,exist_ok=True)
    config = checkpoint['config']
    env = make_env(checkpoint.get('env_config'),max_steps=config['max_steps'],reward_gamma=config['gamma'])
    shelf = (checkpoint.get('env_config') or {}).get('task_mode') == 'shelf_sorting'
    obs, info = env.reset(seed=selected['seed'])
    initial_state = dict(grasped=list(info['grasped']), carried=bool(info['carried']),
                         hand_distances_m=np.linalg.norm(env.data.site_xpos[env.sites]-info['payload_position'],axis=1).tolist())
    reference=(env.data.xpos[env.payload_id].copy() if (checkpoint.get('env_config') or {}).get('task_version')==2
               and checkpoint['env_config']['stage']==2 else env.start.copy())
    width, height = (640, 400) if shelf else (960, 600)
    renderer = mujoco.Renderer(env.model,height=height,width=width)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = [0,0,.78]
    camera.distance,camera.azimuth,camera.elevation = 2.45,90,-40
    scene_option = None
    if shelf:
        from simulation.shelf_sorting import shelf_camera, shelf_scene_options
        shelf_camera(env.model,camera)
        scene_option = shelf_scene_options()
    stride = round(1/(env.dt*args.fps))
    fps = 1/(env.dt*stride)
    video = output/'replay.mp4'
    temporary = output/'replay.partial.mp4'
    command = ['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24',
               '-video_size',f'{width}x{height}','-framerate',str(fps),'-i','pipe:0','-an',
               '-c:v','libx264','-preset','ultrafast' if shelf else 'fast','-crf','23','-pix_fmt','yuv420p',
               '-threads','2','-movflags','+faststart',str(temporary)]
    encoder = subprocess.Popen(command,stdin=subprocess.PIPE)
    samples = []
    initial_hands = env.data.site_xpos[env.sites].copy()
    previous_hands = initial_hands.copy()
    hand_path = np.zeros(len(env.sites))
    late_hand_path = np.zeros(len(env.sites))
    max_hand_displacement = np.zeros(len(env.sites))
    max_object_xy_displacement = 0.
    max_object_z_displacement = 0.
    grasp_seconds = 0.
    carried_seconds = 0.
    reward_totals = {}
    scene_frames={};peak_height=-float('inf')
    def frame(reward, info):
        nonlocal peak_height
        renderer.update_scene(env.data,camera=camera,scene_option=scene_option)
        image=renderer.render();encoder.stdin.write(image.tobytes())
        if getattr(args,'save_scenes',False):
            if 'start' not in scene_frames:scene_frames['start']=image.copy()
            scene_frames['end']=image.copy()
            if info['payload_position'][2]>peak_height:
                peak_height=info['payload_position'][2];scene_frames['maximum_height']=image.copy()
        samples.append(dict(time=round(env.data.time,3),step=env.steps,
            reward=round(float(reward),5),episode_return=round(env.episode_return,5),
            goal_distance=round(info['goal_distance'],4),
            max_torque=round(float(np.abs(info['motor_torque']).max()),2),
            max_gripper_force=round(float(np.abs(info['gripper_force']).max()),2),
            object_xy_displacement=round(float(np.linalg.norm(info['payload_position'][:2]-reference[:2])),6),
            object_z_displacement=round(float(info['payload_position'][2]-reference[2]),6),
            used_arms=env.used_arms.astype(int).tolist(),grasped=list(info['grasped']),
            carried=env.carried))
    print(f'Rank {rank}: checkpoint {checkpoint["steps"]:,}, seed {selected["seed"]}, device {device}',flush=True)
    try:
        frame(0.,info)
        for step in range(env.max_steps):
            with torch.no_grad():
                action = policy.sample(torch.as_tensor(normalizer(obs)[None],device=device),deterministic=True)[0][0].cpu().numpy()
            obs,reward,terminated,truncated,info = env.step(action)
            hands = env.data.site_xpos[env.sites].copy()
            movement = np.linalg.norm(hands-previous_hands,axis=1)
            hand_path += movement
            if env.data.time > 2.:
                late_hand_path += movement
            previous_hands = hands
            max_hand_displacement = np.maximum(max_hand_displacement,np.linalg.norm(hands-initial_hands,axis=1))
            max_object_xy_displacement = max(max_object_xy_displacement,float(np.linalg.norm(info['payload_position'][:2]-reference[:2])))
            max_object_z_displacement = max(max_object_z_displacement,float(info['payload_position'][2]-reference[2]))
            grasp_seconds += env.dt if any(info['grasped']) else 0.
            carried_seconds += env.dt if info['carried'] else 0.
            for key,value in info['reward_terms'].items():
                reward_totals[key] = reward_totals.get(key,0.)+value
            if (step+1)%stride == 0 or terminated or truncated:
                frame(reward,info)
            if terminated or truncated:
                break
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError('Video encoding failed')
        os.replace(temporary,video)
        subprocess.run(['ffmpeg','-v','error','-y','-ss','0','-i',str(video),'-frames:v','1',
                        '-threads','1',str(output/'poster.jpg')],check=True)
        if not (output/'poster.jpg').is_file():
            raise RuntimeError('Video poster was not generated')
        if scene_frames:
            from PIL import Image
            for name,image in scene_frames.items():Image.fromarray(image).save(output/(name+'.png'))
        env_profile = checkpoint.get('env_config')
        if env_profile:
            env_profile = {key:value for key,value in env_profile.items()
                           if key not in ('unified_catalog','shelf_catalog','mink_python')}
        metadata = dict(env_config=env_profile,control_mode=checkpoint.get('control_mode','absolute_targets'),
            title='한 팔 책장 · 평가 영상' if shelf else '두 팔 로봇 · 보상 상위 시나리오',rank=rank,
            run_name=getattr(args,'run_name',Path(config.get('run_dir') or 'unknown').name),motion_reference=reference.tolist(),
            generated_at=datetime.now(timezone.utc).isoformat(),checkpoint_steps=checkpoint['steps'],
            checkpoint_sha256=checkpoint_hash,algorithm=checkpoint.get('algorithm'),seed=selected['seed'],episode=selected.get('episode'),
            selection='ranked_validation_episode_return' if selected.get('episode_return') is not None else 'specified_seed',
            validation_episodes=validation['episodes'] if validation else None,
            validation_success_rate=validation['success_rate'] if validation else None,
            expected_return=selected.get('episode_return'),episode_return=float(info['episode_return']),
            success=bool(info['is_success']),effort=float(info['episode_effort']),used_arms=int(env.used_arms.sum()),
            duration_seconds=float(env.data.time),steps=env.steps,fps=fps,payload_mass=env.mass,
            total_training_steps=config['total_steps'],initial_state=initial_state,poster_time_seconds=0.,start=env.start.tolist(),goal=env.goal.tolist(),
            motion=dict(hand_path_m=hand_path.tolist(),hand_path_after_2s_m=late_hand_path.tolist(),
                        max_hand_displacement_m=max_hand_displacement.tolist(),
                        max_object_xy_displacement_m=max_object_xy_displacement,
                        max_object_z_displacement_m=max_object_z_displacement,
                        grasp_seconds=grasp_seconds,carried_seconds=carried_seconds),
            reward_totals=reward_totals,samples=samples)
        if not shelf or env.has_obstacle:
            metadata.update(obstacle_position=env.obstacle_position.tolist(),
                            obstacle_size=(2*env.model.geom_size[env.obstacle_geom]).tolist())
        if 'scenario' in info:
            metadata.update(scenario=info['scenario'],start_mode=info['start_mode'],
                            handoff_complete=info['handoff_complete'])
        if shelf:
            metadata.update(color=env.color,placed_color=info['placed_color'])
            if env.has_obstacle:
                metadata.update(obstacle_color=env.obstacle_color,obstacle_contacts=env.obstacle_total)
            else:
                metadata['shelf_contacts'] = env.collision_total
        temp_json = output/'replay.partial.json'
        temp_json.write_text(json.dumps(metadata,ensure_ascii=False,separators=(',',':'))+'\n')
        os.replace(temp_json,output/'replay.json')
        print(f'Rank {rank} exported: return {info["episode_return"]:.6f}, success {info["is_success"]}, '
              f'object XY movement {max_object_xy_displacement*1000:.3f}mm, '
              f'hand path after 2s {np.round(late_hand_path,3)}m, grasp {grasp_seconds:.2f}s',flush=True)
        return metadata
    finally:
        if encoder.poll() is None:
            encoder.stdin.close()
            encoder.terminate()
            encoder.wait()
        renderer.close()
        env.close()


def export(args):
    torch.set_num_threads(1)
    device = resolve_device(args.device)
    checkpoint_path = Path(args.checkpoint)
    checkpoint_bytes = checkpoint_path.read_bytes()
    checkpoint = torch.load(io.BytesIO(checkpoint_bytes),map_location='cpu',weights_only=False)
    checkpoint_hash = hashlib.sha256(checkpoint_bytes).hexdigest()
    validation_path = checkpoint_path.parent/f'validation_{checkpoint["steps"]}.json'
    validation = json.loads(validation_path.read_text()) if validation_path.exists() else None
    if validation is not None and validation.get('env_config') != checkpoint.get('env_config'):
        validation = None
    policy = ActorCritic(checkpoint['obs_dim']).to(device)
    policy.load_state_dict(checkpoint['policy'])
    policy.eval()
    normalizer = RunningNorm((checkpoint['obs_dim'],))
    normalizer.load_state_dict(checkpoint['normalizer'])
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    if args.evaluate:
        if args.seed is not None:
            raise ValueError('--evaluate cannot be combined with a single --seed')
        validation=evaluate_policy(policy,normalizer,args.eval_episodes,args.eval_seed,
            checkpoint['config']['max_steps'],checkpoint['config']['gamma'],
            env_config=checkpoint.get('env_config'),progress_label='Replay evaluation')
        validation.update(checkpoint_steps=checkpoint['steps'],checkpoint_sha256=checkpoint_hash)
        (output/'evaluation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
    scenarios = select_scenarios(validation,args.seed,args.top_k)
    entries = []
    for rank, selected in enumerate(scenarios,1):
        folder = f'rank-{rank:02d}' if args.top_k > 1 else ''
        metadata = export_scenario(args,checkpoint,checkpoint_hash,validation,selected,rank,output/folder,
                                   policy,normalizer,device)
        entries.append({key:metadata[key] for key in ('rank','seed','episode','episode_return','success','duration_seconds','motion')})
        entries[-1].update(video=f'{folder}/replay.mp4'.lstrip('/'),poster=f'{folder}/poster.jpg'.lstrip('/'),
                           metadata=f'{folder}/replay.json'.lstrip('/'))
    manifest = dict(generated_at=datetime.now(timezone.utc).isoformat(),checkpoint_steps=checkpoint['steps'],
                    checkpoint_sha256=checkpoint_hash,env_config=checkpoint.get('env_config'),
                    selection='ranked_validation_episode_return',fps=args.fps,
                    validation_episodes=validation['episodes'] if validation else None,
                    validation_success_rate=validation['success_rate'] if validation else None,entries=entries)
    if validation:
        manifest.update({key:validation.get(key) for key in ('grasp_rate','lift_rate','goal_reach_rate','release_rate','placement_rate','mean_goal_progress','mean_return')})
    partial = output/'replays.partial.json'
    partial.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    os.replace(partial,output/'replays.json')
    print(f'Exported {len(entries)} scenarios to {output}',flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',default='runs/ppo_100m/best.pt')
    parser.add_argument('--output',default='replay_site/public/assets')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--top-k',type=int,default=1)
    parser.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
    parser.add_argument('--fps',type=int,choices=(10,25,50),default=25)
    parser.add_argument('--evaluate',action='store_true',help='Evaluate this frozen checkpoint before selecting the highest-return scenarios')
    parser.add_argument('--eval-episodes',type=int,default=50)
    parser.add_argument('--eval-seed',type=int,default=VALIDATION_SEED)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error('--top-k must be positive')
    if args.eval_episodes<args.top_k and args.evaluate:
        parser.error('--eval-episodes must be at least --top-k')
    export(args)


if __name__=='__main__':main()
