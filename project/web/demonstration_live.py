"""Connect an existing demonstration study to the local and Sites dashboards."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
import pickle
import signal
import socket
import threading
import time
from pathlib import Path

import numpy as np

from training.history import atomic_json, launch_report, report_process
from web.demonstration_pose import receive_pose, socket_path
from web.live_training import LiveTrainingFeed
from web.local_viewer import read_json, trainer_alive
from web.study_connection import close_connections, connect_algorithm_stream, free_port, read_credentials, request_json
from web.training_history import HistoryFeed, publish


LABELS = {'tactile-shelf':'모방+강화학습 · 센서 책장','dual-arm':'모방+강화학습 · 양팔'}


def latest_validation(run, objective):
    folder = run/'validation'/objective
    paths = list(folder.glob('after-training-*.json'))
    paths.sort(key=lambda path:int(path.stem.rsplit('-',1)[1]),reverse=True)
    for path in (*paths,folder/'after-cloning.json'):
        result = read_json(path)
        if result:
            return {key:result[key] for key in ('steps','success_rate','grasp_rate','lift_rate','by_color') if key in result}
    return {}


def saved_pose(run, seen):
    for name in ('latest','latest.previous'):
        bundle = run/name
        metadata = read_json(bundle/'metadata.json')
        expected = metadata.get('files',{}).get('rollout_state.pkl')
        if not expected:
            continue
        if seen and expected==seen[0]:
            return None
        path = bundle/'rollout_state.pkl'
        try:
            captured_at = path.stat().st_mtime
            if seen and captured_at<=seen[1]:
                continue
            blob = path.read_bytes()
        except OSError:
            continue
        if hashlib.sha256(blob).hexdigest()==expected:
            return expected,metadata,pickle.loads(blob)['physics'],captured_at
    return None


class RunView:
    def __init__(self, run, credentials, connection_dir):
        self.run,self.connection_dir = run,connection_dir
        self.credentials = credentials
        self.config = read_json(run/'config.json')
        self.shelf = self.config['domain']=='tactile-shelf'
        self.history = HistoryFeed(run)
        self.report_cache = {}
        self.report_steps = None
        self.next_report = 0.
        self.seen = None
        self.capture_mode = 'checkpoint'
        self.frame_steps = -1
        self.connection = None
        self.next_tunnel = 0.
        self.guard = threading.Lock()
        self.stopped = threading.Event()
        self.path = socket_path(run)
        self.path.unlink(missing_ok=True)
        self.receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        previous = os.umask(0o177)
        try:
            self.receiver.bind(os.fspath(self.path))
        finally:
            os.umask(previous)
        self.receiver.settimeout(.2)
        self.port = free_port()
        self.feed = LiveTrainingFeed(credentials['origin'],credentials['site_token'],run,
                                     self.port,credentials['stream_token'],
                                     scene='shelf' if self.shelf else 'dual')
        self.write_stream()
        self.reader = threading.Thread(target=self.forward_poses, daemon=True)
        self.reader.start()

    def write_stream(self):
        atomic_json(self.run/'dashboard_stream.json',
                    dict(stream_port=self.port,capture_mode=self.capture_mode))

    def forward_poses(self):
        while not self.stopped.is_set():
            try:
                captured_at, state, metrics = receive_pose(self.receiver)
                with self.guard:
                    if self.capture_mode != 'live':
                        self.capture_mode = 'live'
                        self.write_stream()
                    if self.feed.ready():
                        self.frame_steps = metrics['steps']
                        metrics.update(capture_mode='live', demonstration=True,
                                       stream_enabled=self.connection is not None)
                        self.feed.send(state, metrics, captured_at=captured_at)
            except TimeoutError:
                continue
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(self.run.parent.name, self.run.name, type(error).__name__, flush=True)
                self.stopped.wait(.2)

    def update_video(self, video):
        with self.guard:
            video.update(capture_mode=self.capture_mode, stream_enabled=self.connection is not None)
            if self.capture_mode == 'live':
                if video['steps'] >= self.frame_steps:
                    self.feed.status(video)
                return
            self.feed.status(video)
            pose = saved_pose(self.run,self.seen) if self.feed.ready() else None
            if pose:
                digest,metadata,state,captured_at = pose
                task = state['task']
                payload = dict(video,steps=metadata['steps'],episode_step=int(task['steps']),
                               episode_return=float(task['episode_return']),lifted=bool(task['episode_lifted']),
                               grasped=(np.atleast_1d(task['grasp_seconds'])>0.).tolist())
                if self.shelf:
                    payload.update(shelf_color=int(task['color']),shelf_version=2)
                self.feed.send(state,payload,captured_at=captured_at)
                self.seen = digest,captured_at

    def connect_video(self, now):
        if self.capture_mode != 'live' or self.connection or now < self.next_tunnel:
            return
        self.next_tunnel = now + 40.
        try:
            self.connection = connect_algorithm_stream(
                self.config['study_id'], self.run.name, self.connection_dir,
                self.credentials, port=self.port, timeout=10)
        except (OSError, ValueError, RuntimeError) as error:
            print(self.run.parent.name, self.run.name, '웹 영상 연결 재시도', type(error).__name__, flush=True)

    def refresh(self):
        alive = trainer_alive(self.run)
        config = read_json(self.run/'config.json')
        data = self.history.snapshot(alive=alive)
        phase = data['phase']
        data['phase'] = {'preparing_demonstrations':'evaluating','waiting_demonstrations':'stopped'}.get(phase,phase)
        validation = latest_validation(self.run,config['objective'])
        if validation:
            data['validation'] = validation
        identity = {key:data[key] for key in ('run_name','study_id','algorithm','phase','steps','stage','level','total_steps')}
        video = dict(identity,demonstration=True,task_version=2,
                     num_envs=1,physics_backend='cpu',payload_mass=1.,
                     layout_mode=config['layout_mode'],validation_success_rate=validation.get('success_rate'),
                     validation_grasp_rate=validation.get('grasp_rate'),validation_lift_rate=validation.get('lift_rate'),
                     validation_level=data['level'])
        if data['updates']:
            video.update({key:data['updates'][-1][key] for key in ('updates','fps')})
        self.update_video(video)
        now = time.monotonic()
        if alive:
            self.connect_video(now)
        if now>=self.next_report and self.report_steps!=data['steps'] and not report_process(self.run):
            launch_report(self.run,live=alive)
            self.report_steps,self.next_report = data['steps'],now+120
        self.report_cache = publish(self.run,self.connection_dir,data,self.report_cache)

    def close(self):
        self.stopped.set()
        self.reader.join()
        self.receiver.close()
        self.path.unlink(missing_ok=True)
        self.feed.close()
        if self.connection:
            close_connections({self.run.name:self.connection})
        path = self.run/'dashboard_stream.json'
        if read_json(path).get('stream_port')==self.port:
            path.unlink(missing_ok=True)


def register(root, connection):
    for domain,label in LABELS.items():
        configs = [read_json(root/domain/name/'config.json') for name in ('ppo','a2c')]
        identity = f'demonstration-{domain}'
        if any(c.get('study_id')!=identity for c in configs):
            raise ValueError('Unexpected demonstration study identity')
        data = dict(id=identity,label=label,demonstration=True,algorithms=[
            dict(name=c['algorithm'],run_name=c['web_run_name'],stage=c['stage'],total_steps=c['total_steps'])
            for c in configs])
        if domain=='tactile-shelf':
            data.update(task_mode='shelf_curriculum',shelf_version=2)
        result = request_json(connection,'/api/studies',data)
        if not result.get('ok'):
            raise RuntimeError('Site registration failed')


def run_bridge(root, connection_dir, stopped):
    access = read_credentials(connection_dir)
    register(root,access)
    views = []
    try:
        for domain in LABELS:
            for name in ('ppo','a2c'):
                views.append(RunView(root/domain/name,access,connection_dir))
        with ThreadPoolExecutor(max_workers=4) as pool:
            while not stopped.is_set():
                rounds = [(view,pool.submit(view.refresh)) for view in views]
                for view,result in rounds:
                    try:
                        result.result()
                    except (OSError,ValueError,KeyError,RuntimeError) as exc:
                        print(view.run.parent.name,view.run.name,type(exc).__name__,flush=True)
                stopped.wait(5.)
    finally:
        for view in views:
            view.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,default=Path('runs/demonstration_study'))
    parser.add_argument('--connection-dir',default='runtime/web_connection')
    args = parser.parse_args()
    root = args.run_root.resolve()
    stopped = threading.Event()
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,lambda *_:stopped.set())
    with (root/'.dashboard.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run_bridge(root,args.connection_dir,stopped)


if __name__=='__main__':
    main()
