"""Durable episode records and reproducible presentation material metadata."""
import csv
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

from training.study_budget import stage_progress

EPISODE_FIELDS=['episode','env_id','steps','stage','level','reward','success','grasped','lifted',
                'used_arms','effort','collisions','goal_distance','episode_steps','termination','time_utc']
TRANSPORT_FIELDS=('scenario','initial_side','start_mode','pickup_progress','max_gripped_clearance',
                  'first_lift_break','first_placement_break','handoff_complete','episode_torque','episode_gripper')
SHELF_FIELDS=('shelf_color','placed_color','episode_torque','insertion_progress')
LEGACY_SHELF_FIELDS=('shelf_color','obstacle_color','placed_color','obstacle_total','episode_torque','insertion_progress')


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    os.replace(temporary,path)


def reconcile_unified_history(run, checkpoint_steps):
    """Drop progress after the last committed checkpoint on crash recovery."""
    for filename in ('episodes.csv','metrics.csv'):
        path = run/filename
        if not path.is_file():
            continue
        with path.open(newline='') as source:
            reader = csv.DictReader(source)
            fields = reader.fieldnames
            rows = list(reader)
        if not fields:
            continue
        retained = [row for row in rows if (row.get('steps') or '').isdigit()
                    and int(row['steps']) <= checkpoint_steps]
        if len(retained)!=len(rows):
            temporary = path.with_suffix('.partial')
            with temporary.open('w', newline='') as stream:
                writer=csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(retained)
            os.replace(temporary, path)
    events = run/'training_events.jsonl'
    if events.is_file():
        retained = []
        lines = events.read_text().splitlines(keepends=True)
        for line in lines:
            try:
                if int(json.loads(line)['steps']) <= checkpoint_steps:
                    retained.append(line.rstrip()+'\n')
            except (ValueError, TypeError, KeyError):
                continue
        if retained != lines:
            temporary = events.with_suffix('.partial')
            temporary.write_text(''.join(retained))
            os.replace(temporary, events)
    # Keep artifacts from a discarded checkpoint out of the comparison and
    # its graphs, while leaving them available for diagnosis.
    later = [file for file in run.glob('validation_*.json')
             if file.stem.removeprefix('validation_').isdigit()
             and int(file.stem.removeprefix('validation_')) > checkpoint_steps]
    for name in ('comparison_status.json', 'best_validation.json', 'best/metadata.json'):
        file = run/name
        if file.is_file():
            try:
                stale = int(json.loads(file.read_bytes())['steps']) > checkpoint_steps
            except (ValueError, TypeError, KeyError):
                stale = True
            if stale:
                later.append(run/'comparison_status.json' if name == 'comparison_status.json' else run/'best')
                if name != 'comparison_status.json':
                    later.append(run/'best_validation.json')
    if later:
        recovered = run/f'rolled_back-{time.time_ns()}'
        recovered.mkdir()
        for file in set(later):
            if file.exists():
                os.replace(file, recovered/file.name)


def report_process(run_dir):
    run=Path(run_dir).resolve();pid_file=run/'reports/generation.pid'
    if pid_file.exists():
        try:
            pid=int(pid_file.read_text());command=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            if b'evaluation.training_report' in command and str(run).encode() in command:return pid
        except (OSError,ValueError):pass
    return None


def launch_report(run_dir,live=False):
    run=Path(run_dir).resolve();folder=run/'reports';folder.mkdir(exist_ok=True)
    pid_file=folder/'generation.pid'
    active=report_process(run)
    if active:return active
    env=dict(os.environ,MPLBACKEND='Agg',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    with (folder/'generation.log').open('ab',buffering=0) as log:
        command=[sys.executable,'-B','-m','evaluation.training_report','--run-dir',str(run)]
        if live:command.append('--live')
        process=subprocess.Popen(command,
            cwd=Path(__file__).resolve().parents[1],env=env,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    pid_file.write_text(str(process.pid)+'\n')
    return process.pid


class TrainingHistory:
    def __init__(self,run_dir,config,steps):
        import gymnasium,mujoco,numpy,torch
        self.run=Path(run_dir).resolve();self.config=config
        self.run.mkdir(parents=True,exist_ok=True)
        self.episode_count=0
        path=self.run/'episodes.csv'
        if path.exists():
            with path.open() as stream:
                for row in csv.DictReader(stream):self.episode_count=max(self.episode_count,int(row['episode']))
        self.transport = config.get('task_mode') == 'unified_transport'
        env_config = config.get('env_config', {})
        self.shelf = env_config.get('task_mode') == 'shelf_sorting'
        self.shelf_fields = ()
        if self.shelf:
            self.shelf_fields = LEGACY_SHELF_FIELDS if env_config.get('shelf_version', 1) == 1 else SHELF_FIELDS
            if env_config.get('mixed_shelf_starts'):
                self.shelf_fields += ('start_variant',)
        self.transport_fields = TRANSPORT_FIELDS if self.transport else ()
        if self.transport and config.get('unified_near_pickup'):
            self.transport_fields += ('cold_setup',)
        if self.transport and config.get('unified_assisted'):
            self.transport_fields += ('training_seed', 'layout_seed', 'handoff_at_start',
                                      'episode_goal_reached', 'episode_released_in_goal', 'episode_placed')
        fields = [*EPISODE_FIELDS, *self.transport_fields, *self.shelf_fields]
        self.stream=path.open('a',newline='');self.writer=csv.DictWriter(self.stream,fieldnames=fields)
        if self.stream.tell()==0:self.writer.writeheader();self.stream.flush()
        metadata_path=self.run/'artifacts/run_metadata.json'
        if not metadata_path.exists():
            parent=Path(config['resume']).resolve().parent if config.get('resume') else None
            metadata=dict(run_name=self.run.name,started_at=datetime.now(timezone.utc).isoformat(),
                initial_steps=steps,parent_run=str(parent) if parent and parent!=self.run else None,
                parent_cutoff_steps=steps if parent and parent!=self.run else None,
                python=platform.python_version(),versions=dict(torch=torch.__version__,mujoco=mujoco.__version__,numpy=numpy.__version__,gymnasium=gymnasium.__version__),
                observation_dim=config.get('observation_dim',105 if config.get('curriculum') else 89),
                action_dim=config.get('action_dim',14),payload_kg=config.get('payload_mass',1.),config=config.copy())
            atomic_json(metadata_path,metadata)
            from project_paths import DOMAINS, ROOT as root, source_files

            manifest=[]
            files=[*source_files('simulation','training','evaluation','web'),root/'project_paths.py',
                   root/'models/dual_reacher.xml',root/'docs/reward.md',root/'docs/additional_study.md',
                   root/'environment.yml',root/'requirements.txt']
            for domain in DOMAINS:
                files.extend((root/domain/'models').glob('*.xml'))
            if self.shelf:
                files.append(root/'models/single_arm_shelf.xml')
            for source in files:
                if not source.is_file():continue
                relative=source.relative_to(root);target=self.run/'artifacts/source'/relative
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
                manifest.append(dict(path=str(relative),sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
            atomic_json(self.run/'artifacts/source_manifest.json',manifest)
        self.status('training',steps)

    def status(self,phase,steps):
        atomic_json(self.run/'run_status.json',dict(phase=phase,steps=steps,total_steps=self.config['total_steps'],
            stage=self.config.get('stage'),level=self.config.get('level'),
            updated_at=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
            **stage_progress(self.config,steps)))

    def evaluation_progress(self, steps):
        """Report the active validation episode to the web publisher."""
        path = self.run/'validation_progress.json'
        pid = os.getpid()

        def report(episode, total):
            try:
                atomic_json(path, dict(pid=pid, steps=steps, episode=episode, total_episodes=total))
            except OSError:
                # Progress telemetry should never prevent evaluation from completing.
                pass

        return report

    def episode(self,info,steps,env_id,stage,level,terminated):
        self.episode_count+=1
        transport = {key:info[key] for key in self.transport_fields}
        if self.transport:
            transport['handoff_complete'] = int(transport['handoff_complete'])
        for flag in ('handoff_at_start', 'episode_goal_reached', 'episode_released_in_goal', 'episode_placed'):
            if flag in transport:
                transport[flag] = int(transport[flag])
        transport.update({key:info[key] for key in self.shelf_fields})
        termination = ('success' if info['is_success'] else 'fall' if info.get('fallen') else
                       'wrong_color' if info.get('wrong_color') else
                       'table_drop_timeout' if info.get('table_drop_timeout') else
                       'pickup_no_progress_timeout' if info.get('pickup_no_progress_timeout') else
                       'terminated' if terminated else 'timeout')
        self.writer.writerow(dict(episode=self.episode_count,env_id=env_id,steps=steps,stage=stage,level=level,
            reward=info['episode_return'],success=int(info['is_success']),
            grasped=int(info['pickup_observed'] if self.transport else info['used_arms'].any()),
            lifted=int(info['episode_lifted']),used_arms=int(info['used_arms'].sum()),effort=info['episode_effort'],
            collisions=info.get('collision_total',0),goal_distance=info['goal_distance'],
            episode_steps=info.get('episode_step',0),termination=termination,
            time_utc=datetime.now(timezone.utc).isoformat(), **transport))
        self.stream.flush()

    def update(self,row):
        event=dict(row,event='update',time_utc=datetime.now(timezone.utc).isoformat())
        with (self.run/'training_events.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
        self.status('training',row['steps'])

    def finish(self,phase,steps):
        self.stream.close();self.status(phase,steps)
        if self.config.get('report',True):return launch_report(self.run)
