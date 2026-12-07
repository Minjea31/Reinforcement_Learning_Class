"""Train one member of the shelf curriculum and PPO architecture comparison."""

import argparse
import fcntl
import json
from pathlib import Path

from training.shelf_stage2_alignment import train_with_web
from training.shelf_worker import train
from training.study_checkpoint import recover_unified_bundle
from web.study_connection import read_credentials, request_json


ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT/'runtime/shelf_mixed_starts/catalog.json'
ARCHITECTURES = {'standard': (256, 256), 'narrow': (128, 128), 'deep': (256, 256, 256)}
SEEDS = (31, 41, 51)


def worker_options(run, study_id, stage, architecture, seed, connection, catalog=CATALOG):
    resume = any((run/name).exists() for name in ('latest', 'latest.previous'))
    if not resume and any(path.name != '.trainer.lock' for path in run.iterdir()):
        raise ValueError('The run directory contains files without a checkpoint')
    if resume:
        saved = recover_unified_bundle(run)['config']
        if saved['study_id'] != study_id or saved.get('initial_stage') != stage:
            raise ValueError('The checkpoint belongs to another experiment')
    geometry = json.loads(catalog.read_text())
    return argparse.Namespace(
        run_dir=run, study_id=study_id, catalog=catalog, connection_dir=connection,
        algorithm='ppo', mode='curriculum', final_boss=True, mixed_shelf_starts=True,
        start_stage=stage, hidden_sizes=ARCHITECTURES[architecture], seed=seed, cpu_fraction=.25,
        goal_delta=True, tactile=True, physics_backend='cpu', device='cpu', resume=resume,
        total_steps=None, rollout_steps=2048, max_steps=2000, save_every=8192,
        eval_every=32768, split_pickup=False, stream_port=0,
        shelf_extra_height=geometry.get('shelf_extra_height', 0.))


def start(options, *, web):
    if not web:
        return train(options)
    credentials = read_credentials(options.connection_dir)
    saved = recover_unified_bundle(options.run_dir)['config'] if options.resume else {}
    variant = '1단계 파지 정책 이전' if getattr(options, 'pickup_transfer', None) else '혼합 시작'
    label = (f'책장 · {variant} · {options.start_stage}단계 시작 · PPO '
             f'{"×".join(map(str, options.hidden_sizes))} · 시드 {options.seed}')
    study = dict(id=options.study_id, label=label, task_mode='shelf_curriculum', shelf_version=2, tactile=True,
                 algorithms=[dict(name='ppo', run_name=f'{options.study_id}_ppo',
                                  stage=saved.get('stage', options.start_stage),
                                  level=saved.get('level', 0), starting_steps=0, total_steps=None)])
    # Workers share the Site index. Serialize registrations while launching the batch.
    with (options.connection_dir/'.shelf_study_registration.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        response = request_json(credentials, '/api/studies', study)
    if not response.get('ok') or response.get('id') != options.study_id:
        raise RuntimeError('The Site did not register this shelf comparison')
    print(f"{label} · {credentials['origin']}/?study={options.study_id}", flush=True)
    return train_with_web(options, credentials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=int, choices=(1, 2))
    parser.add_argument('architecture', choices=ARCHITECTURES)
    parser.add_argument('seed', type=int, choices=SEEDS)
    parser.add_argument('--pickup-checkpoint', type=Path, help='Initialize Stage 2 with a passed tactile pickup policy')
    parser.add_argument('--web', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--connection-dir', type=Path, default=ROOT/'runtime/web_connection')
    parser.add_argument('--cpu-fraction', type=float, default=.25)
    args = parser.parse_args()
    if not 0 < args.cpu_fraction <= 1:
        parser.error('--cpu-fraction must be greater than zero and at most one')
    if args.pickup_checkpoint is not None and (args.stage != 2 or args.architecture != 'standard'):
        parser.error('--pickup-checkpoint starts a standard 256×256 PPO at Stage 2')
    transfer = '_pickup' if args.pickup_checkpoint is not None else ''
    study_id = f'shelf_mixed_stage{args.stage}{transfer}_{args.architecture}_{args.seed}'
    run = ROOT/'runs/experiments'/study_id/'ppo'
    run.mkdir(parents=True, exist_ok=True)
    with (run/'.trainer.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('This shelf comparison member is already running')
        options = worker_options(run, study_id, args.stage, args.architecture, args.seed,
                                 args.connection_dir.resolve())
        options.cpu_fraction = args.cpu_fraction
        if args.pickup_checkpoint is not None:
            options.pickup_transfer = args.pickup_checkpoint.resolve()
        return start(options, web=args.web)


if __name__ == '__main__':
    raise SystemExit(main())
