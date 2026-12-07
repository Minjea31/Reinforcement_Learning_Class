"""Local training history and checkpoint recovery."""
import csv
import json
import os
from pathlib import Path
import time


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
