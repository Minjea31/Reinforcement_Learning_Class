"""Publish each algorithm's own frozen best-model top ten, then finish cleanly."""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import time

os.environ.setdefault('LP_NUM_THREADS','2')

from evaluation.export_algorithm_replay import bundle_digest,export
from evaluation.export_replay import select_scenarios
from web.mission_replays import publish
from training.history import atomic_json


def prepare(run, source=None):
    run=Path(run);source=source or run/'best';digest=bundle_digest(source)
    metadata=json.loads((source/'metadata.json').read_text());stage=metadata['config']['stage']
    folder=run/'mission_replays'/f'stage-{stage}'/digest;frozen=folder/'checkpoint'
    if not frozen.exists():
        temporary=folder/'checkpoint.partial';temporary.mkdir(parents=True,exist_ok=True)
        for name in ('model.zip','normalization.pkl','metadata.json'):shutil.copyfile(source/name,temporary/name)
        if bundle_digest(temporary)!=digest:shutil.rmtree(temporary);raise RuntimeError('Best policy changed during snapshot')
        os.replace(temporary,frozen)
    assets=folder/'assets'
    manifest_path=assets/'replays.json'
    evaluation_path=assets/'evaluation.json'
    if manifest_path.is_file() and evaluation_path.is_file():
        manifest=json.loads(manifest_path.read_text())
        evaluation=json.loads(evaluation_path.read_text())
        ranked=select_scenarios(evaluation,None,len(manifest['entries']))
        if [entry['seed'] for entry in manifest['entries']]==[record['seed'] for record in ranked]:
            return assets,manifest
    validation = None
    if metadata['config'].get('task_mode') in ('unified_transport','shelf_curriculum','shelf_unified'):
        source_validation = run/f"validation_{metadata['steps']}.json"
        if source_validation.is_file():
            validation = json.loads(source_validation.read_text())
            if 'warm_evaluation' in validation:
                validation = {key:value for key,value in validation.items() if key!='warm_evaluation'}
    return export(frozen,assets,top_k=10,episodes=50,validated=validation)


def mission_sources(run):
    sources = {}
    candidates = [run/'best', *(run/'level_checkpoints').glob('stage-*/level-*'),
                  *(run/'stage_checkpoints').glob('stage-*')]
    for source in candidates:
        if source.name.endswith('.partial') or not (source/'metadata.json').is_file():
            continue
        metadata = json.loads((source/'metadata.json').read_text())
        config = metadata['config']
        key = f'{config["stage"]}:{config["level"]}'
        if key not in sources or metadata['steps'] > sources[key][0]:
            sources[key] = (metadata['steps'],source)
    return {key:source for key,(_,source) in sources.items()}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True);p.add_argument('--connection-dir',required=True)
    p.add_argument('--training-pid',required=True,type=int);p.add_argument('--once',action='store_true');args=p.parse_args()
    try:os.nice(10)
    except OSError:pass
    run=Path(args.run_dir);state_path=run/'mission_replays/published.json';state=json.loads(state_path.read_text()) if state_path.exists() else {}
    (run/'replay_feed.pid').write_text(str(os.getpid())+'\n')
    published = state.get('levels', {})
    legacy = state.get('stages', {})
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    while not stopped:
        alive=Path(f'/proc/{args.training_pid}').exists()
        try:
            sources = mission_sources(run)
            for key, source in sources.items():
                digest=bundle_digest(source)
                fallback=legacy.get(key.split(':')[0], state)
                old=published.get(key, fallback if fallback.get('hash')==digest else {})
                if digest==old.get('hash') or (alive and time.time()-old.get('published_at',0)<=300):
                    if digest==old.get('hash'):
                        published[key]=old
                    continue
                output,manifest=prepare(run, source)
                if stopped:break
                publish(run,output,manifest,args.connection_dir)
                actual_key=f"{manifest['stage']}:{manifest['level']}"
                published[actual_key]=dict(hash=manifest['checkpoint_sha256'],published_at=time.time(),steps=manifest['checkpoint_steps'])
                atomic_json(state_path,dict(state,levels=published))
            if not alive and all(bundle_digest(source)==published.get(key,{}).get('hash') for key,source in sources.items()):
                break
        except Exception as exc:
            atomic_json(run/'replay_health.json',dict(status='retrying',error=type(exc).__name__,updated_at=time.time()))
            if args.once:raise
        if args.once:break
        for _ in range(100):
            if stopped:break
            time.sleep(.2)


if __name__=='__main__':main()
