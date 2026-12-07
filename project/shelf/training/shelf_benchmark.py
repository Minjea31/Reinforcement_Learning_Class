"""Measure end-to-end shelf policy updates before choosing the rollout device."""

import argparse
import hashlib
import importlib.util
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time
from types import SimpleNamespace

from training.history import atomic_json

TRIAL_STEPS = 1024
WARM_STEPS = 256
COMBINATIONS = (('curriculum','ppo'), ('unified','ppo'), ('curriculum','a2c'), ('unified','a2c'))


def gpu_memory():
    try:
        value = subprocess.check_output(['nvidia-smi','--query-gpu=memory.free',
                                         '--format=csv,noheader,nounits'],text=True,timeout=3)
        return int(value.splitlines()[0])
    except (OSError,ValueError,IndexError,subprocess.SubprocessError):
        return None


def _measure(catalog, backend, mode, algorithm, ready, go, render, tactile):
    os.environ.setdefault('MUJOCO_GL','egl')
    os.environ.setdefault('LP_NUM_THREADS','1')
    import numpy as np
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    import torch
    from simulation.curriculum import make_env
    from training.algorithms import EpisodeSeeds, build_model

    class FrameCost(BaseCallback):
        def __init__(self):
            super().__init__()
            self.next_frame = 0.

        def _on_step(self):
            if render and time.monotonic() >= self.next_frame:
                from PIL import Image
                import io
                Image.fromarray(env.render()).save(io.BytesIO(), format='JPEG', quality=72)
                self.next_frame = time.monotonic()+.05
            return True

    try:
        torch.set_num_threads(1)
        device = 'cuda' if backend == 'warp' else 'cpu'
        stage,level = (1,0) if mode == 'curriculum' else (4,4)
        env = make_env(dict(task_mode='shelf_sorting',mode='shelf_'+mode,stage=stage,level=level,
                            shelf_catalog=catalog,physics_backend=backend,tactile=tactile),max_steps=256)
        raw = EpisodeSeeds(env,31)
        vec = VecNormalize(DummyVecEnv([lambda:raw]),norm_obs=False,norm_reward=False)
        try:
            model = build_model(algorithm,vec,SimpleNamespace(device=device,seed=31,rollout_steps=WARM_STEPS))
            callback = FrameCost()
            model.learn(WARM_STEPS,callback=callback)
            ready.send(dict(ready=True))
            if not go.wait(120):
                raise TimeoutError('Benchmark start barrier timed out')
            start = time.monotonic()
            model.learn(TRIAL_STEPS,reset_num_timesteps=False,callback=callback)
            end = time.monotonic()
            if backend == 'warp':
                assert env.physics.substeps == 10*(WARM_STEPS+TRIAL_STEPS)
            assert np.isfinite(env.data.qpos).all() and model.num_timesteps==WARM_STEPS+TRIAL_STEPS
            ready.send(dict(start=start,end=end,mode=mode,algorithm=algorithm))
        finally:
            vec.close()
    except Exception as error:
        ready.send(dict(error=f'{type(error).__name__}: {error}'))
    finally:
        ready.close()


def measure_wave(catalog, backend, combinations, render, tactile=False):
    context = mp.get_context('spawn')
    go = context.Event()
    work = []
    minimum = gpu_memory() if backend=='warp' else None
    started = time.monotonic()
    try:
        for mode,algorithm in combinations:
            inbox,outbox = context.Pipe(duplex=False)
            process = context.Process(target=_measure,args=(catalog,backend,mode,algorithm,outbox,go,render,tactile))
            process.start()
            outbox.close()
            work.append((process,inbox))
        waiting = {inbox for _,inbox in work}
        while waiting:
            if time.monotonic()-started > 100:
                raise TimeoutError('Benchmark warm-up did not finish')
            for inbox in tuple(waiting):
                if inbox.poll(.1):
                    message = inbox.recv()
                    if not message.get('ready'):
                        raise RuntimeError(message['error'])
                    waiting.remove(inbox)
            if backend == 'warp':
                free = gpu_memory()
                if free is not None:
                    minimum = min(minimum,free) if minimum is not None else free
        go.set()
        results = []
        waiting = {inbox for _,inbox in work}
        while waiting:
            if time.monotonic()-started > 240:
                raise TimeoutError('Benchmark did not finish')
            for inbox in tuple(waiting):
                if inbox.poll(.1):
                    message = inbox.recv()
                    if 'error' in message:
                        raise RuntimeError(message['error'])
                    results.append(message)
                    waiting.remove(inbox)
            if backend == 'warp':
                free = gpu_memory()
                if free is not None:
                    minimum = min(minimum,free) if minimum is not None else free
        elapsed = max(row['end'] for row in results)-min(row['start'] for row in results)
        return elapsed,minimum
    finally:
        for process,inbox in work:
            inbox.close()
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=3)
            if process.is_alive():
                process.kill()
                process.join()


def benchmark(catalog, output, *, render=False, backend='auto', tactile=False):
    viable_cuda = importlib.util.find_spec('mujoco_warp') is not None and gpu_memory() is not None
    configurations = []
    if backend in ('cpu','auto'):
        configurations.extend([('cpu',2),('cpu',1)])
    if backend in ('warp','auto') and viable_cuda:
        configurations.extend([('warp',1),('warp',2),('warp',4)])
    if not configurations:
        raise RuntimeError('No usable benchmark device')
    trials = []
    for engine,slots in configurations:
        result = dict(physics_backend=engine,device='cuda' if engine=='warp' else 'cpu',parallel=slots)
        try:
            elapsed, reserves = 0., []
            for offset in range(0,len(COMBINATIONS),slots):
                seconds, minimum = measure_wave(str(catalog),engine,COMBINATIONS[offset:offset+slots],render,tactile)
                elapsed += seconds
                if minimum is not None:
                    reserves.append(minimum)
            result.update(steps_per_second=len(COMBINATIONS)*TRIAL_STEPS/elapsed,
                          min_free_mib=min(reserves) if reserves else None,
                          usable=engine=='cpu' or bool(reserves and min(reserves)>=1024))
        except (EOFError,OSError,ValueError,RuntimeError) as error:
            result.update(usable=False,error=str(error))
        trials.append(result)
        print(result,flush=True)
    candidates = [trial for trial in trials if trial['usable']]
    if not candidates:
        raise RuntimeError('No training configuration completed the benchmark')
    selected = max(candidates,key=lambda trial:trial['steps_per_second'])
    report = dict(catalog_sha256=hashlib.sha256(Path(catalog).read_bytes()).hexdigest(),
                  render=render, tactile=tactile, trials=trials, selected=dict(selected))
    atomic_json(output,report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--backend',choices=('cpu','warp','auto'),default='auto')
    parser.add_argument('--render',action='store_true')
    parser.add_argument('--tactile',action='store_true')
    args = parser.parse_args()
    benchmark(args.catalog,args.output,render=args.render,backend=args.backend,tactile=args.tactile)


if __name__ == '__main__':
    main()
