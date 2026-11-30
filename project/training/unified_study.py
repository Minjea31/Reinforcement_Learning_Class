"""Run the single-stage comparison and finish work attached to saved checkpoints."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from stable_baselines3.common.logger import configure

from evaluation.evaluate import evaluate_unified, unified_ranking
from training.algorithms import EvaluationPolicy
from training.history import atomic_json
from training.study_budget import learn_exact, stage_deadline, stage_progress, step_label
from training.study_checkpoint import (
    bundle_digest, capture_rollout_state, recover_unified_bundle, save_bundle, sync_directory, sync_tree,
)


def recording_complete(output, steps, episodes, digest=None):
    try:
        manifest = json.loads((output/'replays.json').read_bytes())
        entries = manifest['entries']
        return (manifest['checkpoint_steps'] == steps and len(entries) == episodes
                and (digest is None or manifest['checkpoint_sha256'] == digest)
                and all((output/entry[key]).stat().st_size
                        for entry in entries for key in ('video', 'poster', 'metadata')))
    except (OSError, ValueError, KeyError, TypeError):
        return False


class Recordings:
    """Keep an immutable checkpoint for a video job before training advances."""
    def __init__(self, run):
        self.run = run
        self.process = None
        self.attempts = {}
        self.committed_steps = 0

    def enqueue(self, steps, episodes):
        folder = self.run/'recordings'/f'step_{steps:09d}'
        folder.mkdir(parents=True, exist_ok=True)
        archive, job = folder/'checkpoint', folder/'job.json'
        source = self.run/'latest'
        digest = bundle_digest(source)
        description = dict(steps=steps, episodes=episodes, checkpoint_sha256=digest)
        try:
            existing = bundle_digest(archive)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError):
            existing = None
        if existing == digest and job.is_file():
            try:
                if json.loads(job.read_bytes()) == description:
                    return
            except (OSError, ValueError):
                pass
        with (folder/'.video.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if archive.exists() and existing != digest:
                old = folder/f'previous-{time.time_ns()}'
                old.mkdir()
                for path in (archive, job, folder/'videos'):
                    if path.exists():
                        os.replace(path, old/path.name)
                sync_directory(old)
                self.attempts.pop(folder, None)
            if not archive.exists():
                partial = folder/'checkpoint.partial'
                if partial.exists():
                    shutil.rmtree(partial)
                shutil.copytree(source, partial)
                sync_tree(partial)
                os.replace(partial, archive)
            # Publish the job before any later checkpoint can replace its source.
            atomic_json(job, description)
            with job.open('rb') as stream:
                os.fsync(stream.fileno())
            sync_directory(folder)
            sync_directory(folder.parent)

    def pending(self):
        jobs = []
        for path in sorted((self.run/'recordings').glob('step_*/job.json')):
            job = json.loads(path.read_bytes())
            folder = path.parent
            if job['steps'] <= self.committed_steps and not recording_complete(
                    folder/'videos', job['steps'], job['episodes'], job.get('checkpoint_sha256')):
                jobs.append((folder, job))
        return jobs

    def tick(self):
        if self.process is not None and self.process.poll() is None:
            return
        self.process = None
        for folder, job in self.pending():
            if self.attempts.get(folder, 0) >= 2:
                continue
            self.attempts[folder] = self.attempts.get(folder, 0)+1
            with (folder/'recording.log').open('ab', buffering=0) as log:
                self.process = subprocess.Popen(
                    [sys.executable, '-B', '-m', 'evaluation.export_algorithm_replay',
                     '--bundle', str(folder/'checkpoint'), '--output', str(folder/'videos'),
                     '--record-only', '--recover-output', '--episodes', str(job['episodes'])],
                    cwd=Path(__file__).resolve().parents[1], stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    env=dict(os.environ, MUJOCO_GL='egl', OMP_NUM_THREADS='1',
                             OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1'))
            break

    def finish(self, stopping):
        while not stopping() and self.pending():
            self.tick()
            if self.process is None and self.pending():
                raise RuntimeError('Milestone recording is pending. See recordings/*/recording.log and resume.')
            time.sleep(.25)

    def close(self):
        if self.process is not None and self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait()
            except ProcessLookupError:
                self.process.wait()


def read_report(path):
    try:
        result = json.loads(path.read_bytes())
        return result if isinstance(result, dict) else {}
    except (OSError, ValueError):
        return {}


def validate_checkpoint(meta, model, normalizer, monitor):
    run, config = monitor.journal.run, monitor.config
    steps = meta['steps']
    source = meta['files']['model.zip']
    output = run/f'validation_{steps}.json'
    result = read_report(output)
    if result.get('checkpoint_model_sha256') != source:
        monitor.journal.status('evaluating', steps)
        monitor.live.status(dict(phase='evaluating', steps=steps, total_steps=config['total_steps'],
                                 **stage_progress(config, steps)))
        if monitor.live.ready():
            scene = monitor.raw.unwrapped
            monitor.live.send(scene.get_state(), dict(monitor.metrics(scene.info()), phase='evaluating'))
        result = evaluate_unified(EvaluationPolicy(model, config['algorithm']), normalizer.normalize_obs,
                                  config['max_steps'], config['env_config'], stop_requested=monitor.stopping,
                                  progress_callback=monitor.journal.evaluation_progress(steps),
                                  frame_callback=monitor.evaluation_frames(steps))
        if result is None:
            return
        result.update(algorithm=config['algorithm'], steps=steps, checkpoint_model_sha256=source,
                      **stage_progress(config, steps))
        atomic_json(output, result)
    if steps == 0:
        return

    comparison_path = run/'comparison_status.json'
    comparison = read_report(comparison_path)
    best_path = run/'best_validation.json'
    try:
        best_steps = recover_unified_bundle(run, 'best')['steps']
        previous = read_report(run/f'validation_{best_steps}.json') if best_steps <= steps else {}
    except ValueError:
        previous = {}
    if not previous or unified_ranking(result) > unified_ranking(previous):
        save_bundle(run, model, normalizer, config, monitor.raw.next_seed, 'best', include_buffer=False)
        previous = result
    if read_report(best_path) != previous:
        atomic_json(best_path, previous)
    if comparison.get('checkpoint_model_sha256') == source:
        return
    elapsed = time.monotonic()-monitor.started
    progress = stage_progress(config, steps)
    atomic_json(comparison_path, dict(algorithm=config['algorithm'], steps=steps, checkpoint_model_sha256=source,
                success_rate=result['success_rate'], grasp_rate=result['grasp_rate'], lift_rate=result['lift_rate'],
                warm_success_rate=result['warm_evaluation']['success_rate'], mean_return=result['mean_return'],
                elapsed_seconds=elapsed, fps=(steps-monitor.initial_steps)/max(elapsed, .001),
                action_mode=config['action_mode'], validation_level=0, stage=config['stage'],
                updated_at=datetime.now(timezone.utc).isoformat(), **progress))
    monitor.live.status(dict(validation_level=0, validation_success_rate=result['success_rate'],
                             validation_grasp_rate=result['grasp_rate'], validation_lift_rate=result['lift_rate']))
    print(f'{config["algorithm"].upper()}: {step_label(steps, config["total_steps"])} success {result["success_rate"]:.1%}',
          flush=True)


def run_unified(model, normalizer, monitor, previous):
    config, run, stopping = monitor.config, monitor.journal.run, monitor.stopping
    deadline = stage_deadline(config)
    rollout = model.n_steps
    interval = max(rollout, config['eval_every']//rollout*rollout)
    save_interval = max(rollout, config['save_every']//rollout*rollout)
    record_every = config['record_every']
    model.set_logger(configure(format_strings=[]))
    monitor.init_callback(model)
    monitor.num_timesteps = model.num_timesteps
    monitor.initial_steps = model.num_timesteps
    recordings = Recordings(run)

    def checkpoint(validate, recording=0):
        return save_bundle(run, model, normalizer, config, monitor.raw.next_seed, 'latest',
                           state=capture_rollout_state(model, normalizer, monitor.raw),
                           jobs=dict(validate=validate, record_episodes=recording))

    def settle(meta):
        jobs = meta['jobs']
        steps = meta['steps']
        recordings.committed_steps = steps
        episodes = jobs['record_episodes']
        if not episodes and steps and record_every and steps % record_every == 0:
            episodes = config['record_episodes']
        if episodes:
            recordings.enqueue(steps, episodes)
        if not stopping():
            recordings.tick()
            if jobs['validate'] or steps == deadline:
                validate_checkpoint(meta, model, normalizer, monitor)

    try:
        if previous is None:
            previous = checkpoint(validate=True)
        elif 'jobs' not in previous:
            # Migrate older unified pilots at the next complete checkpoint.
            steps = model.num_timesteps
            old_budget = stage_deadline(previous['config'])
            was_due = any(steps >= limit for limit in (deadline, old_budget) if limit is not None)
            previous = checkpoint(validate=steps % interval == 0 or was_due)
        settle(previous)

        while not stopping() and (deadline is None or model.num_timesteps < deadline):
            steps = model.num_timesteps
            next_eval = (steps//interval+1)*interval
            next_record = (steps//record_every+1)*record_every if record_every else None
            boundary = min(value for value in (steps+save_interval, next_eval, next_record, deadline)
                           if value is not None)
            monitor.journal.status('training', steps)
            monitor.live.status(dict(phase='training', steps=steps, **stage_progress(config, steps)))
            while model.num_timesteps < boundary and not stopping():
                # A stop takes effect after one fully trained rollout. A reserved
                # milestone may use the existing exact-budget short rollout.
                length = min(rollout, boundary-model.num_timesteps)
                learn_exact(model, length, monitor, stopping, log_interval=None)
            if model.num_timesteps == steps:
                break
            steps = model.num_timesteps
            monitor.log(force=True)
            meta = checkpoint(steps in (next_eval, deadline),
                              config['record_episodes'] if steps == next_record else 0)
            settle(meta)
        if not stopping() and recordings.pending():
            monitor.journal.status('evaluating', model.num_timesteps)
            monitor.live.status(dict(phase='evaluating', steps=model.num_timesteps))
            recordings.finish(stopping)
    finally:
        recordings.close()
