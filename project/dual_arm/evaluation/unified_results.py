"""Compare pilot milestones and optionally score the selected held-out policies."""
import argparse
from collections import Counter
import csv
import fcntl
import json
from pathlib import Path

from evaluation.evaluate import evaluate_policy, evaluate_unified
from evaluation.export_algorithm_replay import bundle_digest, load_bundle
from simulation.unified_catalog import VALIDATION_COLD, VALIDATION_EPISODES
from training.history import atomic_json


def summarize(result):
    records = result['records']
    failed = [row for row in records if not row['success']]
    return {
        'steps': result['steps'], 'successes': sum(row['success'] for row in records),
        'episodes': len(records), 'by_side': result['by_side'], 'by_scenario': result['by_scenario'],
        'grasped': sum(row['grasped'] for row in records),
        'lifted': sum(row['lifted'] for row in records),
        'handoffs': sum(row['handoff_complete'] for row in records),
        'placed': sum(row['placed'] for row in records),
        'successful_torque': result['successful_torque'],
        'warm_successes': sum(row['success'] for row in result['warm_evaluation']['records']),
        'warm_episodes': result['warm_evaluation']['episodes'],
        'pickup_progress_of_failures': dict(Counter(row['pickup_progress'] for row in failed)),
        'first_lift_breaks': dict(Counter(row['first_lift_break'] for row in failed if row['first_lift_break'])),
        'first_placement_breaks': dict(Counter(row['first_placement_break'] for row in failed if row['first_placement_break'])),
    }


def regression_probe(run):
    best, best_policy, best_norm = load_bundle(run/'best')
    latest, latest_policy, latest_norm = load_bundle(run/'latest')
    env_config = latest['env_config']
    metrics = {}
    for name, policy, norm in (('best_weights_latest_norm', best_policy, latest_norm),
                               ('latest_weights_best_norm', latest_policy, best_norm)):
        result = evaluate_policy(policy, norm, VALIDATION_EPISODES, VALIDATION_COLD, latest['config']['max_steps'],
                                 progress_label=None, env_config=env_config)
        metrics[name] = dict(success_rate=result['success_rate'], by_side=result['by_side'])
    return dict(best_steps=best['steps'], latest_steps=latest['steps'], **metrics)


def paired_baseline(result, baseline):
    current = {row['seed']:row for row in result['records']}
    previous = {row['seed']:row for row in baseline['records']}
    if current.keys() != previous.keys():
        raise ValueError('Near-pickup comparisons require the original validation cases')
    comparison = {}
    for key in ('grasped','lifted','success'):
        changes = [(previous[seed][key],row[key]) for seed,row in current.items()]
        comparison[key] = dict(
            previous=sum(old for old,_ in changes), current=sum(new for _,new in changes),
            gained=sum(new and not old for old,new in changes), lost=sum(old and not new for old,new in changes))
    return comparison


def training_by_start(path):
    groups = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            mode = (row.get('cold_setup') or 'original') if row['start_mode'] == 'cold' else row['start_mode']
            group = groups.setdefault(mode, Counter())
            group.update(episodes=1, grasps=int(row['grasped']), lifts=int(row['lifted']),
                         successes=int(row['success']), placements=int(row.get('episode_placed') or 0),
                         handoffs=int(row['handoff_complete'])-int(row.get('handoff_at_start') or 0))
    return {key:dict(value) for key,value in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--pilot-steps', type=int, default=262_144)
    parser.add_argument('--baseline-run', type=Path)
    args = parser.parse_args()
    with (args.run_dir/'.summary.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return write_summary(args)


def write_summary(args):
    outputs = {}
    for name in ('ppo', 'a2c'):
        run = args.run_dir/name
        if args.test:
            best = run/'best'
            digest = bundle_digest(best)
            output = run/'held_out_test.json'
            result = json.loads(output.read_bytes()) if output.is_file() else {}
            if result.get('checkpoint_sha256') != digest:
                checkpoint, policy, normalizer = load_bundle(best)
                result = evaluate_unified(policy, normalizer, checkpoint['config']['max_steps'],
                                          checkpoint['env_config'], test=True)
                if bundle_digest(best) != digest:
                    raise RuntimeError('Best checkpoint changed during the final test')
                result.update(steps=checkpoint['steps'], algorithm=name, checkpoint_sha256=digest)
                atomic_json(output, result)
            outputs[name] = summarize(result)
            continue
        steps = sorted(int(path.stem.split('_')[1]) for path in run.glob('validation_*.json')
                       if path.stem.split('_')[1].isdigit())
        if 0 not in steps or args.pilot_steps not in steps:
            raise RuntimeError(f'{name.upper()} is missing a baseline or the {args.pilot_steps:,}-step validation')
        milestones = [json.loads((run/f'validation_{step}.json').read_text())
                      for step in steps if step <= args.pilot_steps]
        latest = milestones[-1]
        both_sides = all(row['successes'] for row in latest['by_side'].values())
        regression = max(result['success_rate'] for result in milestones[:-1])-latest['success_rate']
        outputs[name] = dict(milestones=[summarize(result) for result in milestones],
                             recommend_long=both_sides and latest['success_rate'] >= .05 and regression <= .05)
        if (run/'episodes.csv').is_file():
            outputs[name]['training_by_start'] = training_by_start(run/'episodes.csv')
        if args.baseline_run:
            baseline_path = args.baseline_run/name/f'validation_{args.pilot_steps}.json'
            if baseline_path.is_file():
                outputs[name]['paired_baseline'] = paired_baseline(latest,json.loads(baseline_path.read_text()))
        if regression >= .10:
            outputs[name]['regression_probe'] = regression_probe(run)
    output = args.run_dir/('test_summary.json' if args.test else 'pilot_summary.json')
    atomic_json(output, dict(status='complete', models=outputs))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
