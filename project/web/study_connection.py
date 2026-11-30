"""Register a comparison experiment and separate authenticated video tunnels."""
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
from urllib import request

from web.live_access import read_credentials
from web.reconnect import NoRedirect, start_tunnel, tunnel_pid


def study_identity(root):
    root=Path(root).resolve()
    label=re.sub(r'[^A-Za-z0-9_-]','_',root.name).strip('_-')[:55] or 'comparison'
    return label+'-'+hashlib.sha256(str(root).encode()).hexdigest()[:8]


def request_json(credentials,path,data,method='POST'):
    req=request.Request(credentials['origin']+path,data=None if data is None else json.dumps(data).encode(),method=method,
        headers={'OAI-Sites-Authorization':'Bearer '+credentials['site_token'],'Content-Type':'application/json'})
    with request.build_opener(NoRedirect()).open(req,timeout=30) as response:
        return json.load(response)


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));return sock.getsockname()[1]


def register_study(root,study_id,algorithms,credentials,stage,total_steps,*,task_mode=None,shelf_version=None,tactile=False,label=None):
    entries=[dict(name=name,run_name=f'{study_id}_{name}',
                  stage=stage[name] if isinstance(stage,dict) else stage,
                  total_steps=total_steps) for name in algorithms]
    name = Path(root).name
    labels = {'three_models_1kg_v3': 'three_models_1kg',
              'three_models_1kg_masked': '한 팔 마스크 · 단기 시험',
              'three_models_1kg_masked_full': '한 팔 마스크 · 장시간 학습'}
    data=dict(id=study_id,label=labels.get(name, name),algorithms=entries)
    if task_mode=='unified_transport':
        unified_label = {'ppo_a2c_unified_near_pickup': 'PPO·A2C · 근거리 파지 비교',
                         'ppo_a2c_unified_milestones': 'PPO·A2C · 통합 운반 보조 시작'}.get(name, 'PPO·A2C · 통합 운반')
        data.update(task_mode=task_mode,label=unified_label)
    if task_mode in ('shelf_curriculum', 'shelf_unified'):
        data.update(task_mode=task_mode,label='책장 · 단계별' if task_mode=='shelf_curriculum' else '책장 · 통합')
        if shelf_version == 2:
            data.update(label=data['label']+' · 장애물 없음', shelf_version=shelf_version)
            if tactile:
                data.update(label=data['label']+' · 접촉력 센서', tactile=True)
    if label is not None:
        data['label'] = label
    response = request_json(credentials,'/api/studies',data)
    if not response.get('ok') or response.get('id') != study_id:
        raise RuntimeError('The Site did not register this study')
    return entries


def connect_algorithm_stream(study_id, name, connection_dir, credentials, *, port=None, timeout=40):
    folder = Path(connection_dir).resolve()/'studies'/study_id/name
    folder.mkdir(parents=True,exist_ok=True)
    port_file = folder/'stream_port'
    if port is None:
        previous_port = int(port_file.read_text()) if port_file.exists() else 0
        port = previous_port if previous_port and tunnel_pid(folder,previous_port) else free_port()
    port_file.write_text(f'{port}\n')
    origin, pid = start_tunnel(folder,timeout=timeout,port=port)
    connection = dict(port=port,pid=pid,folder=folder)
    try:
        request_json(credentials,f'/api/live-connection?run={study_id}_{name}',
                     dict(origin=origin,token=credentials['stream_token']),'PUT')
    except BaseException:
        close_connections({name:connection})
        raise
    return connection


def connect_study(root,study_id,algorithms,connection_dir,stage,total_steps,active=None,*,task_mode=None,shelf_version=None):
    credentials=read_credentials(connection_dir)
    registered = False
    try:
        register_study(root,study_id,algorithms,credentials,stage,total_steps,task_mode=task_mode,
                       shelf_version=shelf_version)
    except (OSError, ValueError, RuntimeError) as error:
        print(f'웹 실험 등록 실패 ({type(error).__name__}) · 로컬 실시간 3D로 계속합니다.', flush=True)
    else:
        registered = True
    connections={}
    try:
        for name in algorithms:
            if active is not None and name not in active:
                continue
            if registered:
                try:
                    connections[name] = connect_algorithm_stream(study_id,name,connection_dir,credentials)
                    continue
                except (OSError, ValueError, RuntimeError) as error:
                    print(f'{name.upper()} 웹 영상 연결 실패 ({type(error).__name__}) · 로컬 실시간 3D로 계속합니다.',
                          flush=True)
            connections[name] = dict(port=free_port())
    except BaseException:
        close_connections(connections);raise
    return connections


def close_connections(connections):
    for item in connections.values():
        if 'pid' in item and tunnel_pid(item['folder'],item['port'])==item['pid']:
            try:os.kill(item['pid'],signal.SIGTERM)
            except ProcessLookupError:pass


def reconnect_unified(root, connection_dir):
    """Restore a unified run's existing stream ports and data publishers."""
    import subprocess
    import sys
    from web.live_access import ensure_history_watcher

    root, connection_dir = Path(root).resolve(), Path(connection_dir).resolve()
    credentials = read_credentials(connection_dir)
    study_id = study_identity(root)
    configs = {name: json.loads((root/name/'config.json').read_text())
               for name in ('ppo', 'a2c') if (root/name/'config.json').is_file()}
    if not configs or any(c.get('task_mode')!='unified_transport' for c in configs.values()):
        raise ValueError('The unified study must have started before reconnecting')
    limits = [config['total_steps'] for config in configs.values()]
    total = None if None in limits else max(limits)
    entries = register_study(root, study_id, ('ppo', 'a2c'), credentials, 3, total,
                             task_mode='unified_transport')
    for entry in entries:
        name = entry['name']
        if name not in configs:
            continue
        run = root/name
        status = json.loads((run/'run_status.json').read_text())
        training_pid = status.get('pid', 0)
        if not _running_unified_trainer(training_pid, run):
            training_pid = 0
        port = configs[name].get('stream_port')
        if training_pid and port:
            folder = connection_dir/'studies'/study_id/name
            folder.mkdir(parents=True,exist_ok=True)
            origin, _ = start_tunnel(folder, port=port)
            request_json(credentials, '/api/live-connection?run='+entry['run_name'],
                         dict(origin=origin, token=credentials['stream_token']), 'PUT')
        ensure_history_watcher(run, connection_dir, training_pid)
        replay_pid = run/'replay_feed.pid'
        try:
            pid = int(replay_pid.read_text())
            command = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            alive = b'web.algorithm_replays' in command and os.fsencode(run) in command
        except (OSError, ValueError):
            alive = False
        if not alive:
            with (run/'mission_replays.log').open('ab',buffering=0) as log:
                subprocess.Popen([sys.executable,'-B','-m','web.algorithm_replays','--run-dir',str(run),
                                  '--connection-dir',str(connection_dir),'--training-pid',str(training_pid)],
                    cwd=Path(__file__).resolve().parents[1], stdin=subprocess.DEVNULL, stdout=log,
                    stderr=log, start_new_session=True, env=dict(os.environ,MUJOCO_GL='egl',LP_NUM_THREADS='1'))
    return credentials['origin']+'/?study='+study_id


def _running_unified_trainer(pid, run):
    try:
        command = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except OSError:
        return False
    return b'training.algorithm_study' in command and os.fsencode(run) in command


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Reconnect the unified transport dashboard')
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--connection-dir', default='runtime/web_connection')
    args = parser.parse_args()
    print(reconnect_unified(args.run_dir, args.connection_dir))
