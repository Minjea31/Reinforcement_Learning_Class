"""Run the independent curriculum and unified single-arm shelf comparisons."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from evaluation.shelf_preflight import catalog_fingerprint, compile_catalog, verify_case
from simulation.shelf_sorting import DEFAULT_CATALOG, SHELF_VERSION, ShelfSortingEnv
from training.history import atomic_json
from training.shelf_benchmark import COMBINATIONS, benchmark
from web.study_connection import (
    close_connections, connect_algorithm_stream, free_port, read_credentials, register_study, study_identity,
)

TACTILE_CATALOG = Path('runtime/shelf_sorting_tactile/catalog.json')
TACTILE_RUN_ROOT = Path('runs/studies/shelf_tactile')
CENTERED_PICKUP_CATALOG = Path('runtime/shelf_sorting_centered_pickup/catalog.json')
CENTERED_PICKUP_RUN_ROOT = Path('runs/studies/shelf_centered_pickup')
CENTERED_PICKUP_LABEL = '책장 · 단계별 · 중앙 깊은 파지'
CARTESIAN_CATALOG = Path('runtime/shelf_sorting_cartesian/catalog.json')
CARTESIAN_RUN_ROOT = Path('runs/studies/shelf_cartesian')
CARTESIAN_LABEL = '책장 · 전체 팔 제어 · 깊은 파지'
GOAL_DELTA_CATALOG = Path('runtime/shelf_sorting_goal_delta/catalog.json')
GOAL_DELTA_RUN_ROOT = Path('runs/studies/shelf_goal_delta')
GOAL_DELTA_LABEL = '책장 · 목표 칸 위치 입력 · PPO'
GRASP_STRENGTH_CATALOG = Path('runtime/shelf_sorting_grasp_strength/catalog.json')
GRASP_STRENGTH_RUN_ROOT = Path('runs/studies/shelf_grasp_strength')
GRASP_STRENGTH_LABEL = '책장 · 깊은 파지와 양쪽 접촉력 · PPO'
MINK_CATALOG = Path('runtime/shelf_sorting_mink/catalog.json')
MINK_RUN_ROOT = Path('runs/studies/shelf_mink')
MINK_LABEL = '책장 · Mink 팔 제어 · 깊은 파지'


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else None


def study_combinations(args):
    return [(mode, algorithm) for mode, algorithm in COMBINATIONS
            if args.mode in ('both', mode) and args.algorithm in (None, algorithm)
            and (not single_learner(args) or algorithm == 'ppo')]


def single_learner(args):
    return args.goal_delta or args.grasp_strength


def study_folder(args, mode):
    prefix = 'ppo_shelf' if single_learner(args) else 'ppo_a2c_shelf'
    return args.run_root / f'{prefix}_{mode}'


def require_finished_pilot(args):
    for mode, algorithm in study_combinations(args):
        run = study_folder(args, mode) / algorithm
        final = read_json(run/'final_test.json')
        if (not final or final.get('mode')!=mode or final.get('algorithm')!=algorithm
                or len(final.get('records',[]))!=18):
            raise ValueError(f'{mode}/{algorithm} needs its completed short evaluation')
        latest = read_json(run/'latest/metadata.json')
        if (not latest or latest['steps']!=final['steps']
                or latest['config']['total_steps']!=final['steps']):
            raise ValueError(f'{mode}/{algorithm} has already started long training or needs its final short checkpoint')


def ensure_catalog(path, refresh=False, *, reuse=None):
    catalog = read_json(path)
    if catalog and catalog['version'] != SHELF_VERSION:
        raise ValueError('Use a separate catalog path for the obstacle-free shelf study')
    if not refresh:
        fingerprint = catalog_fingerprint()
        if catalog and catalog.get('model_fingerprint') == fingerprint:
            return catalog
        if reuse is not None:
            existing = read_json(reuse)
            if (existing and existing.get('version') == SHELF_VERSION
                    and existing.get('model_fingerprint') == fingerprint):
                atomic_json(path, existing)
                return existing
    return compile_catalog(path)


def check_cuda_catalog(catalog):
    env = ShelfSortingEnv(physics_backend='warp')
    try:
        for color in range(9):
            options = [case for case in catalog['splits']['validation'] if case['color'] == color]
            for case in options:
                try:
                    verify_case(env, case, 31, thorough=True)
                    break
                except ValueError:
                    continue
            else:
                raise RuntimeError(f'CUDA shelf placement failed for color {color}')
    finally:
        env.close()


def choose_device(args, catalog):
    stamp = args.catalog.parent/'device.json'
    previous = read_json(stamp)
    digest = hashlib.sha256(args.catalog.read_bytes()).hexdigest()
    if args.resume:
        if not previous or previous['catalog_sha256'] != digest:
            raise ValueError('The saved shelf launch/device configuration is required to resume')
        if args.physics_backend not in ('auto',previous['selected']['physics_backend']):
            raise ValueError('Resume uses the original shelf physics backend')
        return previous['selected']
    if args.physics_backend == 'cpu':
        selected = dict(physics_backend='cpu',device='cpu',parallel=2)
    else:
        cache = args.catalog.parent/'benchmark.json'
        measured = read_json(cache)
        if (not measured or measured['catalog_sha256'] != digest or measured.get('render') != args.web
                or measured.get('tactile', False) != args.tactile
                or not any(trial['physics_backend']=='warp' for trial in measured['trials'])):
            measured = benchmark(args.catalog,cache,render=args.web,backend=args.physics_backend,tactile=args.tactile)
        eligible = [trial for trial in measured['trials'] if trial['usable'] and
                    args.physics_backend in ('auto',trial['physics_backend'])]
        selected = None
        cuda_checked = None
        for trial in sorted(eligible,key=lambda trial:-trial['steps_per_second']):
            if trial['physics_backend']=='warp' and cuda_checked is None:
                try:
                    check_cuda_catalog(catalog)
                    cuda_checked = True
                except (RuntimeError,ValueError) as error:
                    print(f'CUDA placement verification failed: {error}',flush=True)
                    cuda_checked = False
            if trial['physics_backend']=='cpu' or cuda_checked:
                selected = trial
                break
        if selected is None:
            raise RuntimeError('No shelf device passed physical verification')
    atomic_json(stamp,dict(catalog_sha256=digest,selected=selected))
    return selected


def open_ended_schedule(args, selected):
    if args.total_steps is not None:
        return selected
    required = len(study_combinations(args))
    if selected['physics_backend']=='warp' and selected['parallel']<required:
        measured = read_json(args.catalog.parent/'benchmark.json')
        alternatives = [trial for trial in (measured or {}).get('trials',[])
                        if trial['physics_backend']=='warp' and trial['usable'] and trial['parallel']>=required]
        if not alternatives:
            raise RuntimeError('CUDA memory validation does not allow all selected long-running shelf models to start together')
        selected = max(alternatives,key=lambda trial:trial['steps_per_second'])
    # All learners must start because unified training can run indefinitely.
    return dict(selected,parallel=required)


def study(args, selected, shelf_version):
    requested = study_combinations(args)
    modes = dict.fromkeys(combo[0] for combo in requested)
    algorithms = tuple(dict.fromkeys(algorithm for _, algorithm in requested))
    roots = {mode:study_folder(args, mode).resolve() for mode in modes}
    identities = {mode:study_identity(root) for mode,root in roots.items()}
    label = None
    if args.grasp_strength:
        label = GRASP_STRENGTH_LABEL
    elif args.goal_delta:
        label = GOAL_DELTA_LABEL
    elif args.mink_python:
        label = MINK_LABEL
    elif args.cartesian_controller:
        label = CARTESIAN_LABEL
    elif args.run_root == CENTERED_PICKUP_RUN_ROOT:
        label = CENTERED_PICKUP_LABEL
    stages = {mode:dict.fromkeys(algorithms,1 if mode=='curriculum' else 4) for mode in modes}
    args.connection_dir = str(Path(args.connection_dir).resolve())
    access = read_credentials(args.connection_dir) if args.web else None
    for mode,root in roots.items():
        for algorithm in algorithms:
            run = root/algorithm
            if args.split_pickup:
                if not any((run/name/'metadata.json').is_file() for name in ('latest', 'latest.previous')):
                    raise ValueError(f'{run} needs a saved checkpoint for --split-pickup')
                with (run/'.trainer.lock').open('a') as worker_lock:
                    try:
                        fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as error:
                        raise ValueError(f'{run} is still running. Wait for its saved shutdown.') from error
            if run.is_dir() and any(run.iterdir()) and not args.resume:
                raise ValueError(f'{run} already has training records. Use --resume.')
            status = read_json(run/'run_status.json')
            if status and args.resume:
                stages[mode][algorithm] = status['stage']
    for mode,root in roots.items():
        root.mkdir(parents=True,exist_ok=True)
        # Existing learners use separate run directories, ports, and Site run names.
        atomic_json(root/'study.json',dict(id=identities[mode],algorithms=list(algorithms),task_mode='shelf_'+mode,
                                          shelf_version=shelf_version,tactile=args.tactile))
    stopping = False
    running = {}
    connections = {}
    stream_ports = {}
    retry_stream_at = {}
    registered_stages = {}
    retry_registration_at = dict.fromkeys(modes, 0.)
    pending_registration = None
    pending_stream = None
    web_executor = ThreadPoolExecutor(max_workers=1) if args.web else None
    viewers = []
    outcomes = {}
    signaled = set()
    unlimited = args.total_steps is None
    final_result = 'final_unlimited_test.json' if unlimited else 'final_test.json'
    tracking = time.monotonic()

    def stop(*_):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,stop)
    try:
        if args.local_viewer and os.environ.get('DISPLAY'):
            for row,root in enumerate(roots.values()):
                command = [sys.executable,'-B','-m','web.local_viewer','--run-dir',str(root),
                           '--connection-dir',args.connection_dir,'--wait','60','--algorithms',*algorithms,
                           '--row',str(row),'--rows',str(len(roots))]
                with (root/'local_viewer.log').open('ab',buffering=0) as log:
                    viewers.append(subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                                                    start_new_session=True))
        elif args.local_viewer:
            print('로컬 학습 창을 보려면 그래픽 데스크톱의 터미널에서 실행하세요.',flush=True)
        while running or requested:
            while requested and len(running)<selected['parallel'] and not stopping:
                mode,algorithm = key = requested.pop(0)
                root,identity = roots[mode],identities[mode]
                run = root/algorithm
                if args.resume and (run/final_result).is_file():
                    final = read_json(run/final_result)
                    if unlimited or final['steps'] == args.total_steps:
                        outcomes[key] = 0
                        continue
                port = 0
                if args.web:
                    port = free_port()
                    stream_ports[key] = port
                    retry_stream_at[key] = 0.
                command = [sys.executable,'-B','-m','training.shelf_worker','--run-dir',str(run),
                           '--catalog',str(args.catalog),'--mode',mode,'--algorithm',algorithm,'--study-id',identity,
                           '--physics-backend',selected['physics_backend'],'--device',selected['device'],
                           '--connection-dir',args.connection_dir,'--stream-port',str(port)]
                command.extend(['--unlimited'] if unlimited else ['--total-steps',str(args.total_steps)])
                if args.tactile:
                    command.append('--tactile')
                if args.centered_pickup:
                    command.append('--centered-pickup')
                if args.cartesian_controller:
                    command.append('--cartesian-controller')
                if args.goal_delta:
                    command.append('--goal-delta')
                if args.grasp_strength:
                    command.append('--grasp-strength')
                if args.mink_python:
                    command.extend(['--mink-python', str(args.mink_python)])
                if args.split_pickup:
                    command.append('--split-pickup')
                if args.resume and ((run/'latest/metadata.json').is_file() or (run/'latest.previous/metadata.json').is_file()):
                    command.append('--resume')
                with (root/f'{algorithm}.log').open('ab',buffering=0) as log:
                    running[key] = subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=log,
                                                    start_new_session=True)
                print(f'{mode}/{algorithm} started PID {running[key].pid}',flush=True)
            for key, process in list(running.items()):
                if process.poll() is not None:
                    outcomes[key] = process.returncode
                    running.pop(key)
                    retry_stream_at.pop(key,None)
                    stream_ports.pop(key,None)
                    if key in connections:
                        close_connections({key:connections.pop(key)})
                    print(f'{key[0]}/{key[1]} exited {process.returncode}',flush=True)
            now = time.monotonic()
            if pending_registration is not None and pending_registration[2].done():
                mode, submitted_stages, job = pending_registration
                pending_registration = None
                try:
                    job.result()
                except (OSError, ValueError, RuntimeError) as error:
                    retry_registration_at[mode] = now + 30.
                    print(f'{mode} 웹 등록 재시도 대기 중 ({type(error).__name__}) · 로컬 3D 계속', flush=True)
                else:
                    registered_stages[mode] = submitted_stages
                    retry_registration_at[mode] = now
            if pending_stream is not None and pending_stream[1].done():
                key, job = pending_stream
                pending_stream = None
                try:
                    connection = job.result()
                except (OSError,RuntimeError,ValueError):
                    if key in running:
                        retry_stream_at[key] = now + 40.
                        print(f'{key[0]}/{key[1]} 웹 영상 터널 재시도 대기 중',flush=True)
                else:
                    if not stopping and key in running:
                        connections[key] = connection
                    else:
                        close_connections({key:connection})
            if args.web and now >= tracking:
                for mode,root in roots.items():
                    stages[mode] = {
                        name: (read_json(root/name/'run_status.json') or {}).get('stage', stage)
                        for name, stage in stages[mode].items()
                    }
                tracking = now + 10.
            if web_executor is not None and not stopping and running and pending_stream is None and pending_registration is None:
                mode = next((mode for mode in modes if stages[mode] != registered_stages.get(mode)
                             and now >= retry_registration_at[mode]), None)
                if mode is not None:
                    current = stages[mode]
                    job = web_executor.submit(register_study, roots[mode], identities[mode], algorithms, access,
                                              current, args.total_steps, task_mode='shelf_'+mode,
                                              shelf_version=shelf_version, tactile=args.tactile,
                                              label=label)
                    pending_registration = mode, current, job
                else:
                    key = next((key for key,due in retry_stream_at.items()
                                if key[0] in registered_stages and now >= due), None)
                    if key is not None:
                        mode, name = key
                        retry_stream_at.pop(key)
                        job = web_executor.submit(connect_algorithm_stream, identities[mode], name, args.connection_dir,
                                                  access, port=stream_ports[key], timeout=15)
                        pending_stream = key, job
            if stopping:
                requested.clear()
                for process in running.values():
                    if process.pid not in signaled:
                        process.send_signal(signal.SIGTERM)
                        signaled.add(process.pid)
            if running:
                time.sleep(.5)
    finally:
        for process in running.values():
            if process.pid not in signaled:
                process.send_signal(signal.SIGTERM)
        for process in running.values():
            process.wait()
        for viewer in viewers:
            if viewer.poll() is None:
                viewer.terminate()
                try:
                    viewer.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    viewer.kill()
                    viewer.wait()
        if web_executor is not None:
            web_executor.shutdown(cancel_futures=True)
        if pending_stream is not None:
            key, job = pending_stream
            if not job.cancelled() and job.exception() is None:
                connections[key] = job.result()
        close_connections(connections)
    models = []
    for (mode,algorithm),code in outcomes.items():
        path = roots[mode]/algorithm/final_result
        final = read_json(path)
        entry = dict(mode=mode,algorithm=algorithm,exit_code=code,study_id=identities[mode],path=str(path))
        if final:
            entry.update({key:final[key] for key in ('steps','success_rate','grasp_rate','lift_rate','placement_rate',
                        'mean_return','by_color','failure_counts','mean_obstacle_contacts','mean_shelf_contacts',
                        'successful_torque') if key in final})
        models.append(entry)
    summary = 'long_results.json' if unlimited else 'pilot_results.json'
    if args.split_pickup:
        summary = 'curriculum_' + summary
    atomic_json(args.catalog.parent/summary,dict(device=selected,models=models))
    return 130 if stopping else int(any(outcomes.values()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('both','curriculum','unified'),default='both')
    p.add_argument('--algorithm', choices=('ppo','a2c'), help='Launch only this algorithm in the existing study folder')
    p.add_argument('--physics-backend',choices=('auto','cpu','warp'),default='auto')
    p.add_argument('--catalog',type=Path)
    p.add_argument('--run-root',type=Path)
    p.add_argument('--tactile',action='store_true',help='Train new shelf models with per-pad contact force inputs')
    p.add_argument('--connection-dir',default='runtime/web_connection')
    budget = p.add_mutually_exclusive_group()
    budget.add_argument('--total-steps',type=int,default=65_536)
    budget.add_argument('--unlimited',dest='total_steps',action='store_const',const=None,
                        help='Train without a total environment step ceiling')
    budget.add_argument('--after-pilot',action='store_true',
                        help='Wait for the short comparison and then resume without a step ceiling')
    p.add_argument('--web',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--local-viewer',action='store_true',help='Show each model in a local MuJoCo training window')
    p.add_argument('--verify',action='store_true')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--split-pickup',action='store_true',help='Split the first tactile curriculum level into pickup goals')
    p.add_argument('--centered-pickup',action='store_true',help='Start a separate tactile study with centered pickup rewards')
    p.add_argument('--cartesian-controller',action='store_true',help='Train the Cartesian shelf controller curriculum')
    variant = p.add_mutually_exclusive_group()
    variant.add_argument('--goal-delta',action='store_true',help='Train only PPO with the goal position relative to the payload')
    variant.add_argument('--grasp-strength',action='store_true',help='Train PPO with deep grasp and force rewards')
    p.add_argument('--mink-python',type=Path,help='Python in the separate Mink IK environment')
    args = p.parse_args()
    if args.local_viewer and not args.web:
        p.error('--local-viewer uses the live stream and requires --web')
    if args.after_pilot:
        if args.verify:
            p.error('--after-pilot resumes training after short evaluation')
        args.resume, args.total_steps = True, None
    if args.split_pickup and (not args.tactile or args.mode != 'curriculum' or not args.resume
                              or args.verify or args.after_pilot):
        p.error('--split-pickup requires --tactile --mode curriculum --resume')
    if args.centered_pickup and args.mode != 'curriculum':
        p.error('--centered-pickup requires --mode curriculum')
    if args.cartesian_controller and (args.physics_backend != 'cpu' or not args.tactile
                                      or args.mode != 'curriculum' or args.centered_pickup or args.split_pickup):
        p.error('--cartesian-controller requires --mode curriculum --physics-backend cpu --tactile')
    if single_learner(args) and (not args.cartesian_controller or args.mink_python):
        p.error('This shelf variant requires the in-house Cartesian controller')
    if single_learner(args) and args.algorithm == 'a2c':
        p.error('This shelf variant requires PPO')
    if args.mink_python:
        args.mink_python = args.mink_python.absolute()
        if not args.cartesian_controller or not args.mink_python.is_file():
            p.error('--mink-python requires --cartesian-controller and a Mink environment Python executable')
    if args.total_steps is not None and (args.total_steps<2048 or args.total_steps%2048):
        p.error('The shelf step budget must be a positive multiple of 2048')
    if args.grasp_strength:
        default_root, default_catalog = GRASP_STRENGTH_RUN_ROOT, GRASP_STRENGTH_CATALOG
    elif args.goal_delta:
        default_root, default_catalog = GOAL_DELTA_RUN_ROOT, GOAL_DELTA_CATALOG
    elif args.mink_python:
        default_root, default_catalog = MINK_RUN_ROOT, MINK_CATALOG
    elif args.cartesian_controller:
        default_root, default_catalog = CARTESIAN_RUN_ROOT, CARTESIAN_CATALOG
    elif args.centered_pickup and not args.resume:
        default_root, default_catalog = CENTERED_PICKUP_RUN_ROOT, CENTERED_PICKUP_CATALOG
    elif args.tactile:
        default_root, default_catalog = TACTILE_RUN_ROOT, TACTILE_CATALOG
    else:
        default_root, default_catalog = Path('runs/studies/shelf_no_obstacles'), DEFAULT_CATALOG
    args.run_root = args.run_root or default_root
    args.catalog = (args.catalog or default_catalog).resolve()
    args.catalog.parent.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        if not args.split_pickup:
            lock = locks.enter_context((args.catalog.parent/'.shelf_study.lock').open('a'))
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                if not args.after_pilot:
                    raise
                print('Waiting for the shelf pilot to finish saving and evaluating.',flush=True)
                fcntl.flock(lock,fcntl.LOCK_EX)
        if args.tactile and args.mode in ('both', 'curriculum') and not args.verify:
            # A curriculum-only restart can share the catalog with the existing unified workers.
            args.run_root.mkdir(parents=True, exist_ok=True)
            lock = locks.enter_context((args.run_root/'.curriculum.lock').open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                p.error('The tactile shelf curriculum is already running')
        if args.after_pilot:
            require_finished_pilot(args)
        config_paths = [study_folder(args, mode) / algorithm / 'config.json'
                        for mode, algorithm in study_combinations(args)]
        saved_runs = [path for path in config_paths if path.is_file()]
        if not (args.resume or args.verify) and saved_runs:
            p.error('Use --resume for the existing shelf results or choose a fresh --run-root')
        if args.resume and not saved_runs:
            p.error('No saved shelf run in this location. Start without --resume.')
        if args.resume and any(bool(read_json(path)['env_config'].get('tactile')) != args.tactile for path in saved_runs):
            p.error('Resume with the same tactile setting as the saved run.')
        if args.verify and args.catalog.is_file():
            # A run and its replay exporters refer to the original catalog bytes.
            with tempfile.TemporaryDirectory(prefix='shelf-layout-check-') as folder:
                catalog = compile_catalog(Path(folder)/'catalog.json')
                if args.physics_backend=='warp':
                    check_cuda_catalog(catalog)
            return 0
        if args.resume:
            if args.verify:
                p.error('Use --verify for a separate run or --resume for the saved catalog')
            catalog = read_json(args.catalog)
            if catalog is None:
                p.error('The original shelf catalog is required to resume')
        else:
            reuse = (CARTESIAN_CATALOG if args.mink_python or single_learner(args) else
                     CENTERED_PICKUP_CATALOG if args.cartesian_controller else
                     TACTILE_CATALOG if args.centered_pickup else None)
            if args.catalog == TACTILE_CATALOG.resolve():
                reuse = DEFAULT_CATALOG
            catalog = ensure_catalog(args.catalog,refresh=args.verify,reuse=reuse)
        if args.verify:
            if args.physics_backend=='warp':
                check_cuda_catalog(catalog)
            return 0
        if args.tactile and catalog['version'] != SHELF_VERSION:
            p.error('The tactile shelf uses the obstacle-free layout catalog.')
        selected = open_ended_schedule(args,choose_device(args,catalog))
        print(f'Shelf physics {selected["physics_backend"]}, PyTorch {selected["device"]}, parallel {selected["parallel"]}',flush=True)
        return study(args,selected,catalog['version'])


if __name__ == '__main__':
    raise SystemExit(main())
