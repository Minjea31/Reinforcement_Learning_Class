"""Prepare and train independent PPO reward experiments at shelf Stage 2."""

import argparse
import fcntl
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from time import sleep

from simulation.grasp_quality import CENTERED_PICKUP_SUFFIX
from simulation.shelf_tactile import (
    STAGE2_ALIGNED_INSERTION, STAGE2_CLEARANCE_PROGRESS, STAGE2_CLEAR_INSERTION,
    STAGE2_CLEAR_VARIANTS, STAGE2_COLLISION_PREVIEW,
    STAGE2_REVERSE_INSERTION, STAGE2_REWARD_VERSIONS, STAGE2_STRAIGHT_INSERTION, STAGE2_WAYPOINT_INSERTION,
)
from training.history import atomic_json
from training.shelf_worker import train
from training.study_checkpoint import RESUME_STATE, checked_bundle, recover_unified_bundle
from web.study_connection import close_connections, connect_algorithm_stream, read_credentials, request_json


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'runs/studies/shelf_tactile/ppo_a2c_shelf_curriculum/ppo'
FOLLOWUP_SOURCE = ROOT/'runtime/shelf_stage2_followups/source'
COLLISION_PREVIEW_SOURCE = ROOT/'runs/experiments/shelf_stage2_collision_preview/ppo/level_checkpoints/stage-2/level-1'
EXPERIMENT_LABELS = {
    'stage2_alignment': '책장 · 2단계 각도 정렬 PPO',
    'stage2_partial_insertion': '책장 · 2단계 부분 삽입 PPO',
    'stage2_grasp_recovery': '책장 · 2단계 중앙 파지·낙하 복구 PPO',
    STAGE2_CLEAR_INSERTION: '책장 · 2단계 무충돌 정렬·삽입 PPO',
    STAGE2_CLEARANCE_PROGRESS: '책장 · 2단계 여유 거리 보상 PPO',
    STAGE2_COLLISION_PREVIEW: '책장 · 2단계 충돌 예측 PPO',
    STAGE2_REVERSE_INSERTION: '책장 · 2단계 역순 삽입 PPO',
    STAGE2_WAYPOINT_INSERTION: '책장 · 2단계 칸별 경유점 보상 PPO',
    STAGE2_STRAIGHT_INSERTION: '책장 · 2단계 직각 삽입·낙하 복구 PPO',
    STAGE2_ALIGNED_INSERTION: '책장 · 2단계 입구 정렬·직각 삽입 PPO',
}


def prepare_checkpoint(source, run, variant):
    version = STAGE2_REWARD_VERSIONS[variant]
    study_id = f'shelf_{variant}'
    if source.resolve() == run.resolve():
        raise ValueError('Choose a separate directory for the Stage 2 experiment')
    if (run/'latest').exists() or (run/'latest.previous').exists():
        metadata = recover_unified_bundle(run)
        if metadata['config']['reward_version'] != version:
            raise ValueError('The experiment directory belongs to a different reward version')
        return metadata
    if any(path.name != '.trainer.lock' for path in run.iterdir()):
        raise ValueError('The experiment directory contains files without a checkpoint')

    with TemporaryDirectory(prefix='fork-', dir=run) as directory:
        temporary = Path(directory)/'checkpoint'
        temporary.mkdir()
        for _ in range(8):
            for source_name in ('latest', 'latest.previous'):
                try:
                    for file in ('metadata.json', 'model.zip', 'normalization.pkl', RESUME_STATE):
                        copyfile(source/source_name/file, temporary/file)
                    metadata = checked_bundle(temporary)
                except (OSError, ValueError, KeyError):
                    # The source worker may replace a generation while it is copied.
                    continue
                config, env = metadata['config'], metadata['env_config']
                source_reward = 'shelf_sorting_v2' + (CENTERED_PICKUP_SUFFIX if env.get('centered_pickup') else '')
                if (config['algorithm'] != 'ppo' or not env.get('tactile') or env['stage'] != 2
                        or config['reward_version'] != source_reward):
                    continue
                steps = metadata['steps']
                env.pop('centered_pickup', None)
                env[variant] = True
                config.update(env_config=env.copy(), run_dir=str(run), resume=str(run/'latest'),
                              study_id=study_id, web_run_name=f'{study_id}_ppo',
                              auto_stages=False, stage_start_steps=steps, level_pass_steps={},
                              reward_version=version,
                              forked_from=dict(run=str(source), steps=steps, sha256=metadata['files']['model.zip']))
                config.pop('split_pickup', None)
                config.pop('pickup_goal', None)
                config.pop('centered_pickup_start_steps', None)
                config['level_controller'].update(passes=0, level_start_steps=steps,
                                                  completed=False, stage_complete=False)
                metadata['jobs']['validate'] = False
                atomic_json(temporary/'metadata.json', metadata)
                os.replace(temporary, run/'latest')
                return metadata
            sleep(.1)
    raise ValueError('A readable tactile PPO checkpoint at Stage 2 is required')


def worker_options(run, metadata, additional_steps, variant):
    config = metadata['config']
    total = None if additional_steps is None else metadata['steps'] + additional_steps
    return argparse.Namespace(
        run_dir=run, catalog=Path(metadata['env_config']['shelf_catalog']), mode='curriculum',
        algorithm='ppo', tactile=True, resume=True, split_pickup=False, stage2_reward=variant,
        goal_delta=bool(metadata['env_config'].get('goal_delta')),
        reverse_starts=Path(metadata['env_config']['reverse_starts']) if variant == STAGE2_REVERSE_INSERTION else None,
        physics_backend=config['physics_backend'], device=config['device'], seed=config['seed'],
        max_steps=config['max_steps'], total_steps=total, rollout_steps=config['rollout_steps'],
        eval_every=config['eval_every'], save_every=8192, stream_port=0, study_id=config['study_id'])


def publish_study(metadata, credentials, total_steps, variant):
    config = metadata['config']
    label, starting_steps = EXPERIMENT_LABELS[variant], metadata['steps']
    if variant in STAGE2_CLEAR_VARIANTS:
        starting_steps = config['forked_from']['steps']
    elif metadata['env_config'].get('goal_delta'):
        label = '책장 · 2단계 목표 칸 위치 입력 · PPO'
        starting_steps = config['forked_from']['steps']
    study = dict(id=config['study_id'], label=label,
                 task_mode='shelf_curriculum', shelf_version=2, tactile=True,
                 algorithms=[dict(name='ppo', run_name=config['web_run_name'], stage=config['stage'],
                                  level=config['level'], starting_steps=starting_steps, total_steps=total_steps)])
    response = request_json(credentials, '/api/studies', study)
    if not response.get('ok') or response.get('id') != study['id']:
        raise RuntimeError('The Site did not register the Stage 2 experiment')


def train_with_web(options, credentials):
    connections = {}
    try:
        try:
            connections['ppo'] = connect_algorithm_stream(options.study_id, 'ppo', options.connection_dir, credentials)
            options.stream_port = connections['ppo']['port']
        except (OSError, ValueError, RuntimeError):
            options.web_snapshots = True
            print('웹 영상 터널 연결 대기 · 학습 화면을 스냅샷으로 전송합니다.', flush=True)
        return train(options)
    finally:
        close_connections(connections)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument('--prepare', action='store_true', help='Copy the checkpoint without starting training')
    budget.add_argument('--steps', type=int, help='Additional environment steps for this invocation')
    budget.add_argument('--unlimited', action='store_true', help='Continue until Stage 2 is complete')
    parser.add_argument('--variant', choices=tuple(key for key in EXPERIMENT_LABELS if key not in STAGE2_CLEAR_VARIANTS),
                        default='stage2_alignment')
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument('--goal-delta', action='store_true',
                         help='Continue the best Stage 2 grasp recovery policy with target slot offsets')
    variant.add_argument('--clear-insertion', action='store_true',
                         help='Branch from the Stage 2 goal offset PPO for collision-free insertion')
    variant.add_argument('--followup', choices=STAGE2_CLEAR_VARIANTS[1:],
                         help='Branch from an existing Stage 2 insertion policy')
    parser.add_argument('--source', type=Path)
    parser.add_argument('--reverse-starts', type=Path, default=ROOT/'runtime/shelf_reverse_insertion/catalog.json')
    parser.add_argument('--run-dir', type=Path, help='Use a separate directory for offline verification')
    parser.add_argument('--web', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--connection-dir', type=Path, default=ROOT/'runtime/web_connection')
    args = parser.parse_args()
    run = ROOT/'runs/experiments'/f'shelf_{args.variant}'/'ppo'
    if args.followup:
        if args.followup in (STAGE2_STRAIGHT_INSERTION, STAGE2_ALIGNED_INSERTION):
            default_source = COLLISION_PREVIEW_SOURCE
        else:
            default_source = FOLLOWUP_SOURCE
        source_checkpoint = (args.source or default_source).resolve()
        args.variant = args.followup
        run = ROOT/'runs/experiments'/f'shelf_{args.followup}'/'ppo'
    elif args.goal_delta or args.clear_insertion:
        if args.variant != 'stage2_grasp_recovery':
            parser.error('This shelf fork requires --variant stage2_grasp_recovery')
        from training.shelf_goal_delta import CLEAR_INSERTION_STUDY_ID, STUDY_ID, prepare_goal_delta_checkpoint
        if args.clear_insertion:
            run = ROOT/'runs/experiments'/STUDY_ID/'ppo'
            args.variant = STAGE2_CLEAR_INSERTION
        source_checkpoint = run/'level_checkpoints/stage-2/level-0'
        study_id = CLEAR_INSERTION_STUDY_ID if args.clear_insertion else STUDY_ID
        run = ROOT/'runs/experiments'/study_id/'ppo'
    if args.run_dir:
        if args.web:
            parser.error('--run-dir requires --no-web')
        run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run/'.trainer.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This Stage 2 experiment is already running')
        if args.goal_delta or args.clear_insertion or args.followup:
            from training.shelf_goal_delta import prepare_goal_delta_checkpoint
            reverse_starts = args.reverse_starts.resolve() if args.variant == STAGE2_REVERSE_INSERTION else None
            metadata = prepare_goal_delta_checkpoint(source_checkpoint, run, clear_insertion=args.clear_insertion,
                                                     followup=args.followup, reverse_starts=reverse_starts)
        else:
            metadata = prepare_checkpoint(SOURCE, run, args.variant)
        config = metadata['config']
        if args.steps is not None and (args.steps < config['rollout_steps'] or args.steps % config['rollout_steps']):
            parser.error(f"--steps must be a positive multiple of {config['rollout_steps']}")
        print(f"2단계 난도 {config['level']} · 체크포인트 {metadata['steps']:,} 스텝 · {run}", flush=True)
        training = args.steps is not None or args.unlimited
        options = worker_options(run, metadata, args.steps, args.variant)
        options.connection_dir = args.connection_dir.resolve()
        if args.web:
            try:
                credentials = read_credentials(options.connection_dir)
                publish_study(metadata, credentials, options.total_steps if training else config['total_steps'], args.variant)
            except (OSError, ValueError, RuntimeError) as error:
                parser.error(f'웹 등록 실패 ({type(error).__name__}). ./reconnect_web.sh로 연결을 확인하세요.')
            print(f"웹 {credentials['origin']}/?study={config['study_id']}", flush=True)
        if not training:
            return 0
        return train_with_web(options, credentials) if args.web else train(options)


if __name__ == '__main__':
    raise SystemExit(main())
