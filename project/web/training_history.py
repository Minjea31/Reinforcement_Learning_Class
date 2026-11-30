"""Publish learning history and periodically refresh overall/per-stage figures."""
import argparse
from collections import deque
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
from urllib import request

from training.history import atomic_json,launch_report,report_process
from web.live_access import read_credentials


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None


class CSVTail:
    def __init__(self,limit=200):
        self.rows=deque(maxlen=limit);self.position=0;self.header=None;self.file_identity=None

    def clear(self):
        self.rows.clear()
        self.position=0

    def append(self,row):
        self.rows.append(row)

    def read(self,path):
        path=Path(path)
        if not path.exists():return list(self.rows)
        with path.open() as stream:
            stat=os.fstat(stream.fileno())
            identity=(path,stat.st_dev,stat.st_ino)
            if self.file_identity!=identity or stat.st_size<self.position:
                self.clear()
                self.file_identity=identity
            if self.position==0:self.header=next(csv.reader([stream.readline()]));self.position=stream.tell()
            stream.seek(self.position)
            while True:
                start=stream.tell();line=stream.readline()
                if not line:break
                if not line.endswith('\n'):stream.seek(start);break
                values=next(csv.reader([line]))
                if len(values)==len(self.header):self.append(dict(zip(self.header,values)))
                self.position=stream.tell()
        return list(self.rows)


class EpisodeHistory(CSVTail):
    def __init__(self):
        super().__init__(200)
        self.levels={}
        self.total_episodes=0

    def clear(self):
        super().clear()
        self.levels.clear()
        self.total_episodes=0

    def append(self,row):
        super().append(row)
        try:
            episode=int(row['episode'])
            self.total_episodes=max(self.total_episodes,episode)
            key=int(row['stage']),int(row['level'])
            start_steps=int(row['steps'])-int(row['episode_steps'])
        except (KeyError,ValueError):
            return
        progress=self.levels.setdefault(key,dict(episodes=0,total_episodes=episode,start_steps=start_steps))
        progress['episodes']+=1
        progress['total_episodes']=episode

    def progress(self,run,config,stage,level,steps):
        current=(stage,level)
        controller=config.get('level_controller',{})
        pass_steps=config.get('level_pass_steps',{})
        passed=[]
        for (past_stage,past_level),progress in sorted(self.levels.items()):
            previous=(past_stage,past_level)
            reached_later_level=config.get('auto_levels') and previous<current
            passed_at=pass_steps.get(f'{past_stage}:{past_level}')
            if passed_at is None and reached_later_level:
                following=(past_stage,past_level+1) if past_level<4 else (past_stage+1,0)
                if following==current:
                    passed_at=controller.get('level_start_steps') or None
                elif config.get('num_envs',1)==1 and following in self.levels:
                    candidate=self.levels[following]['start_steps']
                    validation_path=run/f'validation_{candidate}.json'
                    if validation_path.is_file():
                        validation=json.loads(validation_path.read_text())
                        env_config=validation.get('env_config',{})
                        if (env_config.get('stage')==past_stage and env_config.get('difficulty')==past_level/4
                                and validation.get('success_rate',0)>=.8):
                            passed_at=candidate
            elif passed_at is None and previous==current and controller.get('completed'):
                if (run/f'validation_{steps}.json').is_file():
                    passed_at=steps
            if reached_later_level or (passed_at is not None and passed_at<=steps):
                passed.append(dict(stage=past_stage,level=past_level,episodes=progress['episodes'],
                                   total_episodes=progress['total_episodes'],steps=passed_at))
        return dict(stage=stage,level=level,level_episodes=self.levels.get(current,{}).get('episodes',0),
                    total_episodes=self.total_episodes,passed_levels=passed)


def number(value):
    try:
        result=float(value) if value not in ('',None) else None
        return result if result is not None and math.isfinite(result) else None
    except (TypeError,ValueError):return None


def evaluation_status(run, config, status, phase):
    """Count recorded rounds and attach the current episode when reported by the trainer."""
    validating = phase == 'evaluating'
    steps = status.get('steps')
    if config.get('objective'):
        folders = (run/'validation').glob('stage-*/level-*')
        names = ('before-cloning.json', 'after-cloning.json')
        completed = sum(sum((folder/name).is_file() for name in names)
                        + sum(1 for _ in folder.glob('after-training-*.json')) for folder in folders)
        folder = run/'validation'/config['objective']
        matching = [folder/name for name in (*names, f'after-training-{steps}.json')]
        total = 18 if config['domain'] == 'tactile-shelf' else 50
    else:
        completed = sum(path.stem.removeprefix('validation_').isdigit()
                        for path in run.glob('validation_*.json'))
        matching = [run/f'validation_{steps}.json']
        total = config.get('eval_episodes')
    progress = dict(completed=completed, active=False)
    if not validating:
        return progress

    try:
        started = datetime.fromisoformat(status['updated_at']).timestamp()
        if any(path.is_file() and path.stat().st_mtime >= started for path in matching):
            return progress
    except (KeyError, TypeError, ValueError, OSError):
        started = None

    progress.update(active=True, round=completed+1, total_episodes=total)
    path = run/'validation_progress.json'
    try:
        with path.open() as stream:
            captured = os.fstat(stream.fileno()).st_mtime
            current = json.load(stream)
        if (isinstance(current, dict) and started is not None and captured >= started and current.get('steps') == steps
                and current.get('pid') == status.get('pid')):
            progress.update(episode=current['episode'], total_episodes=current['total_episodes'])
    except (OSError, ValueError, KeyError):
        pass
    return progress


class HistoryFeed:
    def __init__(self,run):
        self.run=Path(run).resolve();self.metrics=CSVTail(300);self.episodes=EpisodeHistory()

    def snapshot(self,alive=True):
        config=json.loads((self.run/'config.json').read_text())
        unified=config.get('task_mode')=='unified_transport'
        shelf=config.get('task_mode') in ('shelf_curriculum','shelf_unified')
        shelf_version=config.get('env_config',{}).get('shelf_version',1)
        episodes_path=self.run/'episodes.csv'
        metrics_path=self.run/'metrics_v2.csv'
        if not metrics_path.exists():metrics_path=self.run/'metrics.csv'
        updates=self.metrics.read(metrics_path);episodes=self.episodes.read(episodes_path)
        last=updates[-1] if updates else {};steps=int(number(last.get('steps')) or 0)
        status_path=self.run/'run_status.json';status=json.loads(status_path.read_text()) if status_path.exists() else {}
        if not status and (self.run/'live_status.json').exists():status=json.loads((self.run/'live_status.json').read_text())
        steps=max(steps,int(number(status.get('steps')) or 0),max((int(number(row.get('steps')) or 0) for row in episodes),default=0))
        controller=config.get('level_controller',{})
        stage=int(controller.get('stage') or number(status.get('stage')) or number(last.get('stage')) or config.get('stage') or 1)
        level=next((int(value) for value in (controller.get('level'),number(status.get('level')),
                   number(last.get('level')),config.get('level')) if value is not None),None)
        progress={}
        if shelf:
            progress['shelf_version']=shelf_version
            progress['pickup_goal']=config.get('env_config',{}).get('pickup_goal')
        if episodes_path.exists() and level is not None and 1<=stage<=4 and 0<=level<=4:
            progress['episode_progress']=self.episodes.progress(self.run,config,stage,level,steps)
        phase = status.get('phase', 'training')
        if not alive and phase not in ('finished','stopped','error'):
            limit = config['total_steps']
            phase = 'finished' if limit is not None and steps >= limit else 'stopped'
        progress['validation_progress'] = evaluation_status(self.run, config, status, phase)
        rows=[]
        for raw in episodes:
            row={key:number(raw.get(key)) for key in ('episode','env_id','steps','stage','level','reward','success','lifted','effort','episode_steps')}|{'termination':raw.get('termination')}
            if unified:
                start_mode=raw.get('start_mode')
                if start_mode in ('prelift','preplace'):
                    start_mode='warm'
                row.update(scenario=raw.get('scenario'),start_mode=start_mode,
                           torque=number(raw.get('episode_torque')),handoff=number(raw.get('handoff_complete')))
                if config.get('unified_assisted'):
                    row.update(grasped=number(raw.get('grasped')), handoff_at_start=number(raw.get('handoff_at_start')),
                               goal_reached=number(raw.get('episode_goal_reached')),
                               placed=number(raw.get('episode_placed')))
            if shelf:
                fields = ('shelf_color','placed_color','episode_torque')
                if shelf_version == 1:
                    fields += ('obstacle_color','obstacle_total')
                row.update({key:number(raw.get(key)) for key in fields})
            rows.append(row)
        if unified or shelf:
            comparison_path=self.run/'comparison_status.json'
            if comparison_path.exists():
                comparison=json.loads(comparison_path.read_text())
                progress['validation']={key:comparison[key] for key in ('steps','success_rate','grasp_rate','lift_rate','warm_success_rate','by_color','validation_grip')
                                        if key in comparison}
        return dict(run_name=config.get('web_run_name',self.run.name),algorithm=config.get('algorithm'),study_id=config.get('study_id'),updated_at=time.time(),phase=phase,steps=steps,total_steps=config['total_steps'],
            last_update_at=metrics_path.stat().st_mtime if metrics_path.exists() else None,
            stage=stage,level=level,graph_refresh_seconds=60,**progress,
            payload_mass=config.get('payload_mass',1.),reward_version=config.get('reward_version'),task_version=config.get('task_version') or 1,layout_mode=config.get('task_mode') or config.get('layout_mode') or 'fixed',
            episode_mode='exact' if episodes_path.exists() else 'update_average',
            episodes=rows,updates=[{key:number(row.get(key)) for key in ('steps','updates','fps','episodes','mean_return','training_success_rate','stage','level','policy_loss','value_loss','actor_loss','critic_loss','temperature','entropy','action_saturation','action_std')} for row in updates])


class ReportScheduler:
    def __init__(self,run,interval=60):
        self.run=Path(run);self.interval=interval;self.next_at=0.;self.last_steps=None

    def tick(self,data,alive,now=None):
        now=time.monotonic() if now is None else now
        config=json.loads((self.run/'config.json').read_text())
        if not config.get('report',True):return
        if report_process(self.run):return
        if alive:
            if now<self.next_at or data['steps']==self.last_steps:return
            launch_report(self.run,live=True)
            self.next_at=now+self.interval;self.last_steps=data['steps']
        elif not self.final_ready(data):launch_report(self.run)

    def final_ready(self,data):
        path=self.run/'reports/index.json'
        if not path.exists():return False
        index=json.loads(path.read_text())
        return not index.get('live',True) and index.get('status')==data['phase'] and index.get('steps',0)>=data['steps']


def publish(run,connection_dir,data,previous_report=None):
    credentials=read_credentials(connection_dir or run);client=request.build_opener(NoRedirect())
    headers={'OAI-Sites-Authorization':'Bearer '+credentials['site_token']}
    req=request.Request(credentials['origin']+'/api/training-history',data=json.dumps(data,separators=(',',':')).encode(),
                        method='POST',headers=dict(headers,**{'Content-Type':'application/json'}))
    with client.open(req,timeout=8) as response:
        if response.status!=200:raise RuntimeError('History upload rejected')
    previous_report=previous_report or {}
    slots=[('report',Path(run)/'reports',data['run_name'],None)]
    slots.extend(('stage_reports',Path(run)/f'reports/stage{stage}',data['run_name'],str(stage)) for stage in range(1,5))
    for field,folder,report_run,stage in slots:
        summary=folder/'summary.json'
        cache_key=field+(stage or '')
        if not summary.exists() or summary.stat().st_mtime_ns==previous_report.get(cache_key):continue
        stamp=summary.stat().st_mtime_ns
        report=json.loads(summary.read_text())
        report['asset_base']=f'/api/training-assets/{report_run}/{report["generation"]}/'
        for name in report['figures']:
            path=folder/'figures'/name
            raw=path.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=report['figure_hashes'][name]:raise RuntimeError('Report generation is still in progress')
            req=request.Request(credentials['origin']+report['asset_base']+name,data=raw,
                method='PUT',headers=dict(headers,**{'Content-Type':'image/png'}))
            with client.open(req,timeout=20) as response:
                if response.status!=200:raise RuntimeError('Figure upload rejected')
        value={stage:report} if stage else report
        req=request.Request(credentials['origin']+'/api/training-history',data=json.dumps(dict(data,**{field:value}),separators=(',',':')).encode(),
            method='POST',headers=dict(headers,**{'Content-Type':'application/json'}))
        with client.open(req,timeout=8) as response:
            if response.status!=200:raise RuntimeError('Report publication rejected')
        previous_report[cache_key]=stamp
    return previous_report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',required=True);parser.add_argument('--connection-dir')
    parser.add_argument('--training-pid',type=int,required=True);parser.add_argument('--once',action='store_true')
    args=parser.parse_args();run=Path(args.run_dir).resolve();run.mkdir(parents=True,exist_ok=True)
    try:os.nice(10)
    except OSError:pass
    (run/'history_feed.pid').write_text(str(os.getpid())+'\n')
    feed=HistoryFeed(run);scheduler=ReportScheduler(run);stopped=False;generated=False;last_report=None
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    while not stopped:
        alive=Path(f'/proc/{args.training_pid}').exists()
        try:
            data=feed.snapshot(alive)
            if not alive and not generated:
                config=json.loads((run/'config.json').read_text())
                path=run/'run_status.json'
                status=json.loads(path.read_text()) if path.exists() else {}
                status.update(phase=data['phase'],steps=data['steps'],total_steps=data['total_steps'])
                atomic_json(path,status)
                generated=True
            scheduler.tick(data,alive)
            last_report=publish(run,args.connection_dir,data,last_report)
            atomic_json(run/'history_health.json',dict(status='connected',updated_at=time.time(),steps=data['steps'],episode_mode=data['episode_mode']))
            if not alive and (not config.get('report',True) or scheduler.final_ready(data)):break
        except Exception as ex:
            atomic_json(run/'history_health.json',dict(status='retrying',error=type(ex).__name__,updated_at=time.time()))
        if args.once:break
        for _ in range(25):
            if stopped:break
            time.sleep(.2)


if __name__=='__main__':main()
