"""Save per-algorithm scientific figures and source CSVs without invented data."""
import csv
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil

os.environ.setdefault('MPLBACKEND','Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from training.history import atomic_json


FIGURES=('training_overview','reward_curve','success_rate','effort_curve','ppo_diagnostics','learning_speed')


def rows(path):
    if not path.exists():return []
    with path.open() as stream:return list(csv.DictReader(stream))


def series(records,key):
    points=[]
    for row in records:
        try:points.append((float(row['steps'])/1e6,float(row[key])))
        except (KeyError,ValueError,TypeError):pass
    return np.array(points).reshape(-1,2)


def curve(axis,records,key,label):
    data=series(records,key)
    if len(data):axis.plot(data[:,0],data[:,1],label=label,linewidth=1.,marker='o' if len(data)==1 else None)
    axis.grid(alpha=.25);axis.set_xlabel('Environment steps (millions)');axis.set_title(label)
    if len(data):axis.legend(fontsize=7)
    else:axis.text(.5,.5,'No recorded data yet',ha='center',va='center',transform=axis.transAxes)
    if key=='success_rate':
        axis.set_ylim(-.05,1.05)
        axis.yaxis.set_major_formatter(PercentFormatter(1.))


def generate(run,live=False):
    run = Path(run).resolve()
    reports = run/'reports'
    reports.mkdir(parents=True, exist_ok=True)
    with (reports/'.study_report.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _generate(run, live)


def _generate(run,live):
    config=json.loads((run/'config.json').read_text())
    status=json.loads((run/'run_status.json').read_text()) if (run/'run_status.json').exists() else dict(phase='training',steps=0)
    metrics=rows(run/'metrics.csv');episodes=rows(run/'episodes.csv')
    validation=[]
    validation_paths = ((int(path.stem.removeprefix('validation_')), path)
                        for path in run.glob('validation_*.json')
                        if path.stem.removeprefix('validation_').isdecimal())
    for steps,path in sorted(validation_paths):
        value=json.loads(path.read_text());validation.append(dict(value,steps=value.get('steps',steps)))
    if config.get('domain') in ('tactile-shelf','dual-arm'):
        for path in run.glob('validation/stage-*/level-*/after-training-*.json'):
            value=json.loads(path.read_text())
            validation.append(value)
        validation.sort(key=lambda value:value['steps'])
    latest=int(status.get('steps',0));algorithm=config['algorithm'].upper();generation_time=datetime.now(timezone.utc).isoformat()
    unified=config.get('task_mode')=='unified_transport'
    shelf=config.get('task_mode') in ('shelf_curriculum','shelf_unified')
    warm_validation=[dict(steps=value['steps'], **value['warm_evaluation']) for value in validation
                     if 'warm_evaluation' in value]
    # Publish summaries only after the full batch exists. The history uploader
    # verifies file hashes, so it never uploads a mixed generation.
    destinations=[(run/'reports',None)]
    if config.get('task_mode')=='shelf_curriculum':
        stages={config['stage']}|{int(row['stage']) for row in metrics if row.get('stage') in ('1','2','3','4')}
        destinations.extend((run/f'reports/stage{stage}',stage) for stage in sorted(stages))
    elif not unified and config.get('task_mode')!='shelf_unified':
        destinations.append((run/f'reports/stage{config["stage"]}',config['stage']))
    for folder,stage in destinations:
        stage_metrics,stage_episodes,stage_validation=metrics,episodes,validation
        if shelf and stage is not None:
            stage_metrics=[row for row in metrics if row.get('stage')==str(stage)]
            stage_episodes=[row for row in episodes if row.get('stage')==str(stage)]
            stage_validation=[row for row in validation if row['env_config']['stage']==stage]
        figures=folder/'figures';figures.mkdir(parents=True,exist_ok=True)
        same_data = stage is not None and (
            len(stage_metrics), len(stage_episodes), len(stage_validation)
        ) == (len(metrics), len(episodes), len(validation))
        # Stage rows are ordered subsets of the overall rows. Reuse the
        # rendered figures when the subsets contain every source row.
        for name in FIGURES:
            if same_data:
                for ext in ('png','svg'):
                    temporary=figures/(name+'.partial.'+ext)
                    shutil.copyfile(run/'reports'/'figures'/(name+'.'+ext),temporary)
                    os.replace(temporary,figures/(name+'.'+ext))
                continue
            if name=='training_overview':
                fig,axes=plt.subplots(2,2,figsize=(11,6));plots=[(stage_episodes,'reward','Episode return'),(stage_validation,'success_rate','Validation success'),(stage_metrics,'mean_effort','Physical effort'),(stage_metrics,'fps','Training FPS')]
                for axis,(data,key,label) in zip(axes.flat,plots):curve(axis,data,key,label)
            elif name=='ppo_diagnostics':
                fig,axes=plt.subplots(1,2,figsize=(11,3))
                keys=('actor_loss','critic_loss') if config['algorithm']=='sac' else ('policy_loss','value_loss')
                for axis,key in zip(axes,keys):curve(axis,stage_metrics,key,key.replace('_',' ').title())
            else:
                fig,axis=plt.subplots(figsize=(10,3.5))
                data,key,label={'reward_curve':(stage_episodes,'reward','Episode total return'),'success_rate':(stage_validation,'success_rate','Held-out validation success'),
                    'effort_curve':(stage_episodes,'effort','Motor and gripper effort'),'learning_speed':(stage_metrics,'fps','Training throughput')}[name]
                curve(axis,data,key,label)
                if unified and name=='success_rate':
                    warm=series(warm_validation,'success_rate')
                    if len(warm):
                        axis.plot(warm[:,0],warm[:,1],label='Already holding at reset',marker='o' if len(warm)==1 else None)
                        axis.legend(fontsize=7)
            fig.suptitle(algorithm);fig.tight_layout()
            for ext in ('png','svg'):
                temporary=figures/(name+'.partial.'+ext);fig.savefig(temporary,dpi=300);os.replace(temporary,figures/(name+'.'+ext))
            plt.close(fig)
        for source,target,data in [('metrics.csv','training_metrics.csv',stage_metrics),('episodes.csv','episodes.csv',stage_episodes)]:
            if (run/source).exists():
                if shelf and stage is not None and data:
                    with (folder/target).open('w',newline='') as stream:
                        writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)
                else:
                    shutil.copyfile(run/source,folder/target)
        with (folder/'validation.csv').open('w',newline='') as stream:
            fields=['steps','success_rate','grasp_rate','lift_rate','mean_return']
            if unified:fields+=['warm_success_rate','successful_torque']
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
            for value in stage_validation:
                row={key:value.get(key) for key in fields}
                if unified:row['warm_success_rate']=value.get('warm_evaluation',{}).get('success_rate')
                writer.writerow(row)
        if unified and not live:
            source_images = sorted((run/'mission_replays').glob('stage-3/*/assets/rank-*/*.png'))
            source_images += sorted((run/'recordings').glob('*/videos/rank-*/*.png'))
            for image in source_images:
                destination=folder/'materials'/image.parents[2].name/image.parent.name/image.name
                destination.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(image,destination)
        hashes={name+'.png':hashlib.sha256((figures/(name+'.png')).read_bytes()).hexdigest() for name in FIGURES}
        first_recorded_step=min((int(row['steps']) for data in (stage_metrics,stage_episodes,stage_validation)
                                 for row in data if str(row.get('steps','')).isdigit()),default=latest)
        summary=dict(run_name=config['web_run_name'],algorithm=config['algorithm'],stage=stage,last_steps=latest,status=status['phase'],live=live,
            first_recorded_step=first_recorded_step,
            generated_at=generation_time,figures=list(hashes),figure_hashes=hashes,generation=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
            payload_mass=config['payload_mass'],task_version=2,layout_mode=config.get('task_mode',config['layout_mode']))
        atomic_json(folder/'summary.json',summary)
        reward = {'lift_progress_v1': '초기 들기 보상', 'grasp_progress_v1': '접근·파지 준비 보상', 'reviewed_v4': '수정 보상 v4',
                  'reviewed_v3': '새 보상 v3'}.get(config.get('reward_version'), '기존 보상 v2')
        if shelf:
            notes = (f'# {algorithm} 단일 팔 책장\n\n'
                     f'- 누적 {latest:,}스텝 · 1kg · 관측 {config.get("observation_dim",66 if config["env_config"].get("tactile") else 64)}개 · 행동 7개\n'
                     f'- 물리 {config["physics_backend"]} · PyTorch {config["device"]}\n'
                     '- 각 검증에서 9색을 두 번씩 평가한다. final_test.json은 전체 과제 결과다.\n'
                     '- figures/에 300dpi PNG와 SVG를 저장한다.\n'
                     '- ../mission_replays에 검증 보상 상위 10개 영상을 저장한다.\n')
        elif unified:
            notes = f'# {algorithm} 통합 운반\n\n- 누적 {latest:,}스텝 · 1kg · 관측 105개 · 행동 14개\n- 빈 집게 평가 60회와 파지 상태 평가 20회는 별도로 집계한다.\n- figures/에 300dpi PNG와 SVG를 저장한다.\n- validation.csv에 최종 안착률·성공한 에피소드의 토크를 기록한다.\n- materials/에 영상의 시작·최대 높이·종료 장면을 모은다.\n'
        else:
            notes = f'# {algorithm} 학습 자료\n\n- 환경 1개, 물체 {config["payload_mass"]}kg, 관측 105개·연속 행동 14개\n- 단계 {config["stage"]}, 난도 {config["level"]}/4, {reward}\n- 누적 {latest:,}스텝, 상태 {status["phase"]}\n- figures: 300dpi PNG·SVG, 원본 CSV 동봉\n- ../mission_replays: 평가 50회 중 상위 10개 영상·시작·최대 높이·종료 장면·보상 시계열\n- ../recordings: 설정한 주기별 평가 영상\n- 다른 모델의 승급과 독립적이다. 서로 다른 난도의 총보상이나 성공률은 같은 조건의 직접 비교가 아니다.\n- 보상만으로 성공을 판단하지 말고 검증 성공률·실제 잡기·들기·안착을 함께 확인한다.\n'
        (folder/'presentation_notes.md').write_text(notes)
    atomic_json(run/'reports/index.json',dict(steps=latest,status=status['phase'],live=live,algorithm=config['algorithm'],generated_at=generation_time))
