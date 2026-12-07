"""Train the warehouse algorithm, network and curriculum comparison."""
import argparse
from collections import Counter
import csv
import fcntl
from itertools import product
import json
import multiprocessing as mp
from pathlib import Path
import signal
from statistics import mean
import time

import numpy as np
from stable_baselines3 import A2C, PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import torch

from simulation.fire_warehouse_ablation import (
    DOMAIN_LABELS, FULL_SCENARIO, WarehouseAblationEnv, WarehouseTransitionAblationEnv, full_evaluation_cases,
)
from simulation.fire_warehouse_route import ROUTE_STAGES
from training.algorithms import EpisodeSeeds
from training.bounded_policy import BoundedActorCriticPolicy
from training.history import atomic_json, reconcile_unified_history
from training.study_checkpoint import RESUME_STATE, capture_rollout_state, recover_unified_bundle, restore_rollout_state, save_bundle
from web.fire_ablation_live import SceneCapture


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "runs/experiments/fire_ablation_seed41"
TRANSITION_RUN = ROOT / "runs/experiments/fire_ablation_next_fire_seed41"
ALGORITHMS = {"ppo": PPO, "a2c": A2C, "sac": SAC}
ARCHITECTURES = {"128x2": (128, 128), "64x2": (64, 64), "256x2": (256, 256), "128x3": (128, 128, 128)}
REGIMES = ("curriculum", "unified")
SEED = 41
CHUNK = 2048
CHECKPOINT_EVERY = 65536
STOP_REQUEST = ".stop_requested"
REWARD_TERMS = ("extinguishing", "spread", "fire_out", "completion", "water", "missed_water", "ceiling_water",
                "rail_approach", "nozzle_aim", "wrong_rail", "damaged_rail", "rail_recovery", "spray_recovery", "time")
EPISODE_METRICS = ("reward", "success", "fire_count", "fires_remaining", "fire_intensity", "fires_extinguished",
                   "episode_seconds", "first_fire", "first_fire_seconds", "timeout", "after_first_timeout",
                   "out_of_water", "water_used", "water_hit", "water_hit_rate", "missed_water", "ceiling_water",
                   "obstacle_water", "blocked_spray_water", "rack_count", "rail_breaks", "rail_break_attempts",
                   "blocked_steps", "longest_blocked_run", "rail_recoveries", "reaim_recoveries")
EPISODE_COLUMNS = ("steps", "stage", "episode", "seed", "domain", "termination",
                   *EPISODE_METRICS, *("reward_" + name for name in REWARD_TERMS))
TRANSITION_COLUMNS = ("next_fire_hits", "reward_next_fire_hit")
DIAGNOSTICS = ("policy_gradient_loss", "policy_loss", "value_loss", "entropy_loss", "approx_kl", "clip_fraction",
               "explained_variance", "actor_loss", "critic_loss", "ent_coef", "ent_coef_loss", "learning_rate", "std")
UPDATE_COLUMNS = ("steps", "stage", "episodes", "updates", "fps", "wall_seconds", *DIAGNOSTICS)


def append_rows(path, columns, rows):
    if not rows:
        return
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def episode_metrics(info, terms, length):
    used = info["water_capacity"] - info["water_remaining"]
    hit = max(0., used - info["missed_water"])
    remaining = info["fires_remaining"]
    first = info["first_fire_seconds"]
    reason = info["termination_reason"]
    detail = {name: info[name] for name in EPISODE_METRICS if name in info}
    detail.update(domain=("obstacles" if info["obstructed"] else "open") +
                         ("_damaged" if info["rail_breaks"] else "_intact"),
                  termination=reason, reward=sum(terms.values()), success=int(info["is_success"]),
                  fires_extinguished=info["fire_count"] - remaining, episode_seconds=length * .05,
                  first_fire=int(first is not None), timeout=int(reason == "timeout"),
                  after_first_timeout=int(reason == "timeout" and first is not None),
                  out_of_water=int(reason == "out_of_water"), water_used=used, water_hit=hit,
                  water_hit_rate=hit / used if used > 1e-8 else None)
    detail.update({"reward_" + name: terms.get(name, 0.) for name in REWARD_TERMS})
    if "next_fire_hits" in info:
        detail.update(rail_recoveries=0, next_fire_hits=info["next_fire_hits"],
                      reward_next_fire_hit=terms.get("next_fire_hit", 0.))
    return detail


class EpisodeLog(BaseCallback):
    def __init__(self, state, raw, camera):
        super().__init__()
        self.state = state
        self.raw = raw
        self.camera = camera
        self.pending = []

    def _on_step(self):
        info = self.locals["infos"][0]
        self.state["terms"] = add_terms(self.state["terms"], info["reward_terms"])
        self.state["episode_steps"] += 1
        if self.locals["dones"][0]:
            self.state["episodes"] += 1
            self.pending.append(dict(episode_metrics(info, self.state["terms"], self.state["episode_steps"]),
                                     steps=self.num_timesteps, stage=self.state["stage"],
                                     episode=self.state["episodes"], seed=info["training_seed"]))
            self.state.update(terms={}, episode_steps=0)
        self.camera.capture(self.raw.unwrapped, phase="training", steps=self.num_timesteps,
                            stage=self.state["stage"], episode=self.state["episodes"] + 1)
        return True


def add_terms(current, reward_terms):
    for name, value in reward_terms.items():
        current[name] = current.get(name, 0.) + float(value)
    return current


def make_model(algorithm, widths, env):
    common = dict(env=env, seed=SEED, device="cpu", gamma=WarehouseAblationEnv.gamma,
                  policy_kwargs=dict(net_arch=list(widths), activation_fn=torch.nn.Tanh))
    if algorithm == "sac":
        return SAC("MlpPolicy", **common, learning_rate=3e-4, buffer_size=65536, learning_starts=2048,
                   batch_size=128, train_freq=4, gradient_steps=1)
    common["policy_kwargs"]["log_std_init"] = -.3
    common.update(gae_lambda=.97, ent_coef=.003)
    if algorithm == "a2c":
        return A2C(BoundedActorCriticPolicy, **common, learning_rate=2e-4, n_steps=128)
    return PPO(BoundedActorCriticPolicy, **common, learning_rate=3e-4, n_steps=CHUNK, batch_size=256,
               n_epochs=6, target_kl=.025)


def mean_metrics(records):
    transition = TRANSITION_COLUMNS if records and "next_fire_hits" in records[0] else ()
    return {name: mean(values) if (values := [row[name] for row in records if row[name] is not None]) else None
            for name in (*EPISODE_METRICS, *("reward_" + term for term in REWARD_TERMS), *transition)}


def evaluate(model, env, cases, stop, stage, camera):
    rows = []
    for index, (seed, options) in enumerate(cases, 1):
        obs, _ = env.reset(seed=seed, options=options)
        terms = {}
        for length in range(1, env.horizon + 1):
            if stop.is_set():
                return None
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, truncated, info = env.step(action)
            add_terms(terms, info["reward_terms"])
            camera.capture(env, phase="evaluating", steps=model.num_timesteps, stage=stage, episode=index)
            if done or truncated:
                break
        rows.append(dict(episode_metrics(info, terms, length), episode=index, seed=seed))
    return rows


def promotion_cases(env, stage):
    for i in range(1, 13):
        options = env.validation_options(i)
        options["damaged"] = stage in (3, 4) and i % 2 == 0
        yield 1_650_000_000 + stage * 1000 + i, options


def reset_for_stage(model, env, raw, stage):
    raw.unwrapped.scenario = ROUTE_STAGES[stage - 1]
    model._last_obs = env.reset()
    model._last_original_obs = env.get_original_obs()
    model._last_episode_starts = np.ones(1, dtype=bool)


def status(run, state, steps, phase, **extra):
    atomic_json(run / "run_status.json", dict(state, steps=steps, phase=phase, updated_at=time.time(), **extra))


def train(run, job, settings, stop):
    algorithm, architecture, regime = job
    widths = ARCHITECTURES[architecture]
    transition = settings.get("reward") == "transition"
    environment = WarehouseTransitionAblationEnv if transition else WarehouseAblationEnv
    env_id = "WarehouseTransitionAblation" if transition else "WarehouseAblation"
    reward_version = "warehouse_wide_fire_transition_v1" if transition else "spray_gate_rail_recovery_v1"
    episode_columns = EPISODE_COLUMNS + (TRANSITION_COLUMNS if transition else ())
    config = dict(algorithm=algorithm, seed=SEED, architecture=architecture,
                  hidden_sizes=list(widths), regime=regime, task_mode="fire_ablation",
                  env_config=dict(env_id=env_id, reward_version=reward_version,
                                  rail_grid=3, gap_width_m=1.4, max_breaks=3),
                  steps=settings["steps"], eval_every=settings["eval_every"],
                  eval_per_domain=settings["eval_per_domain"], train_device="cpu")
    state = dict(stage=1 if regime == "curriculum" else len(ROUTE_STAGES), episodes=0, episode_steps=0,
                 terms={}, validation_round=0, promotion_streak=0, promotions=[], best=None, wall_seconds=0.)
    resumed = (run / "latest").exists() or (run / "latest.previous").exists()
    if resumed:
        saved = recover_unified_bundle(run)
        if saved["config"] != config:
            raise ValueError(f"Resume settings changed for {run}")
        state = saved["jobs"]
        reconcile_unified_history(run, saved["steps"])
    scenario = ROUTE_STAGES[state["stage"] - 1]
    raw = EpisodeSeeds(environment(scenario), SEED, log_seed=True)
    vec = DummyVecEnv([lambda: raw])
    if resumed:
        raw.next_seed = saved["next_reset_seed"]
        vec = VecNormalize.load(run / "latest/normalization.pkl", vec)
        model = ALGORITHMS[algorithm].load(run / "latest/model.zip", env=vec, device="cpu")
        if algorithm == "sac":
            model.load_replay_buffer(run / "latest/replay_buffer.pkl")
        restore_rollout_state(run / "latest" / RESUME_STATE, model, vec, raw)
        print(f"Resumed {'/'.join(job)} from {model.num_timesteps} steps.", flush=True)
    else:
        vec = VecNormalize(vec, norm_obs=False, norm_reward=False)
        model = make_model(algorithm, widths, vec)
    atomic_json(run / "config.json", dict(config, policy_parameters=sum(p.numel() for p in model.policy.parameters()),
                                        observation_size=raw.observation_space.shape[0],
                                        action_size=raw.action_space.shape[0]))
    camera = SceneCapture(run)
    monitor = EpisodeLog(state, raw, camera)
    eval_env = environment(FULL_SCENARIO)

    def checkpoint():
        save_bundle(run, model, vec, config, raw.next_seed, "latest",
                    state=capture_rollout_state(model, vec, raw), jobs=state)

    def validate_boundary(steps, recorded=None):
        stage = state["stage"]
        status(run, state, steps, "evaluating")
        started = time.monotonic()
        if recorded is None:
            eval_env.scenario = FULL_SCENARIO
            records = evaluate(model, eval_env, full_evaluation_cases(config["eval_per_domain"]), stop, stage, camera)
            if records is None:
                return False
            full = mean_metrics(records)
            grouped = {name: [item for item in records if item["domain"] == name] for name in DOMAIN_LABELS}
            result = dict(steps=steps, stage=stage, overall=full, results=records,
                          by_domain={name: dict(mean_metrics(cases), episodes=len(cases))
                                     for name, cases in grouped.items()})
        else:
            result = recorded

        if stage < len(ROUTE_STAGES):
            eval_env.scenario = ROUTE_STAGES[stage - 1]
            stage_rows = evaluate(model, eval_env, promotion_cases(eval_env, stage), stop, stage, camera)
            if stage_rows is None:
                return False
            score = mean_metrics(stage_rows)
            result["promotion"] = dict(score, episodes=len(stage_rows), results=stage_rows)
            state["promotion_streak"] = state["promotion_streak"] + 1 if score["success"] >= .8 else 0
            if state["promotion_streak"] >= 2:
                state["promotions"].append(dict(steps=steps, previous_stage=stage, next_stage=stage+1))
                state.update(stage=stage+1, promotion_streak=0, terms={}, episode_steps=0)
                reset_for_stage(model, vec, raw, stage+1)

        state["wall_seconds"] += time.monotonic() - started
        if recorded is None:
            state["validation_round"] += 1
            result["round"] = state["validation_round"]
            full = result["overall"]
            score = [full["success"], full["water_hit_rate"] or 0., -full["rail_break_attempts"]]
            if state["best"] is None or score > state["best"]:
                save_bundle(run, model, vec, config, raw.next_seed, "best", include_buffer=False)
                state["best"] = score
        atomic_json(run / f"validation_{steps}.json", result)
        return True

    try:
        last_saved = model.num_timesteps if resumed else 0
        status(run, state, last_saved, "training")
        if last_saved and last_saved % config["eval_every"] == 0 and not stop.is_set():
            validation_path = run / f"validation_{last_saved}.json"
            previous = json.loads(validation_path.read_bytes()) if validation_path.is_file() else None
            if previous is None or previous["round"] > state["validation_round"]:
                if validate_boundary(last_saved):
                    checkpoint()
            elif state["stage"] < len(ROUTE_STAGES) and "promotion" not in previous:
                if validate_boundary(last_saved, recorded=previous):
                    checkpoint()
        while not stop.is_set() and (config["steps"] is None or model.num_timesteps < config["steps"]):
            stage = state["stage"]
            started = time.monotonic()
            model.learn(CHUNK, reset_num_timesteps=False, callback=monitor, log_interval=None)
            elapsed = time.monotonic() - started
            steps = model.num_timesteps
            state["wall_seconds"] += elapsed
            append_rows(run / "episodes.csv", episode_columns, monitor.pending)
            monitor.pending.clear()
            diagnostics = model.logger.name_to_value
            row = dict(steps=steps, stage=stage, episodes=state["episodes"], updates=model._n_updates,
                       fps=CHUNK / elapsed, wall_seconds=state["wall_seconds"])
            row.update({name: float(diagnostics["train/" + name]) for name in DIAGNOSTICS if "train/" + name in diagnostics})
            append_rows(run / "metrics.csv", UPDATE_COLUMNS, [row])
            validated = steps % config["eval_every"] == 0 and not stop.is_set() and validate_boundary(steps)
            if validated or steps == CHUNK or steps % CHECKPOINT_EVERY == 0:
                checkpoint()
                last_saved = steps
            status(run, state, steps, "training")
        if model.num_timesteps > last_saved:
            checkpoint()
        status(run, state, model.num_timesteps, "stopped" if stop.is_set() else "finished")
    finally:
        eval_env.close()
        vec.close()


class WorkerStop:
    def __init__(self, study_stop, marker):
        self.study_stop = study_stop
        self.marker = marker
        self.next_check = 0.
        self.requested = False

    def is_set(self):
        if self.requested or self.study_stop.is_set():
            return True
        now = time.monotonic()
        if now >= self.next_check:
            self.next_check = now + .25
            self.requested = self.marker.is_file()
        return self.requested


def worker(run, job, settings, stop):
    marker = run / STOP_REQUEST
    run.mkdir(parents=True, exist_ok=True)
    try:
        if marker.is_file():
            if (run / "latest").is_dir() or (run / "latest.previous").is_dir():
                saved = recover_unified_bundle(run)
                status(run, saved["jobs"], saved["steps"], "stopped")
            return
        torch.set_num_threads(1)
        train(run, job, settings, WorkerStop(stop, marker))
    except Exception as exc:
        path = run / "run_status.json"
        previous = json.loads(path.read_bytes()) if path.is_file() else {}
        steps = previous.pop("steps", 0)
        previous.pop("phase", None)
        previous.pop("updated_at", None)
        previous.pop("error", None)
        status(run, previous, steps, "error", error=f"{type(exc).__name__}: {exc}")
        raise


def render_reports(root):
    from evaluation.fire_ablation_report import generate_reports
    generate_reports(root)


def run_study(root, jobs, settings):
    mp.set_forkserver_preload(["numpy", "torch", "stable_baselines3", "simulation.fire_warehouse_ablation"])
    context = mp.get_context("forkserver")
    stop = context.Event()

    def request_stop(*_):
        stop.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    running = {}
    attempts = Counter()
    terminal = {}
    report = None
    next_report = time.monotonic() + 90
    for job in jobs:
        running[job] = None
    while running:
        for job, process in list(running.items()):
            folder = root.joinpath(*job)
            if process is not None and process.is_alive():
                continue
            if process is not None:
                process.join()
                if process.exitcode == 0 or stop.is_set() or attempts[job] >= 3:
                    terminal["/".join(job)] = process.exitcode
                    del running[job]
                    continue
            if stop.is_set():
                del running[job]
                continue
            learner = context.Process(target=worker, args=(folder, job, settings, stop), name="/".join(job))
            learner.start()
            attempts[job] += 1
            running[job] = learner
        if time.monotonic() >= next_report and (report is None or not report.is_alive()) and not stop.is_set():
            if report is not None:
                report.join()
            report = context.Process(target=render_reports, args=(root,), name="fire-ablation-reports")
            report.start()
            next_report = time.monotonic() + 600
        atomic_json(root / "study_status.json", dict(updated_at=time.time(),
                    live={"/".join(job): process.pid for job, process in running.items() if process is not None},
                    exited=terminal))
        if running:
            time.sleep(3)
    if report is not None:
        report.join()
    render_reports(root)
    if any(code != 0 for code in terminal.values()) and not stop.is_set():
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--reward", choices=("recovery", "transition"), default="recovery")
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    parser.add_argument("--exclude-algorithms", nargs="*", choices=ALGORITHMS,
                        help="Set which algorithms to skip on this and later launches; pass no values to clear")
    parser.add_argument("--architectures", nargs="+", choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=list(REGIMES))
    parser.add_argument("--steps", type=int, help="Optional total step limit for each model")
    parser.add_argument("--eval-every", type=int, default=CHECKPOINT_EVERY)
    parser.add_argument("--eval-per-domain", type=int, default=10)
    options = parser.parse_args()
    if any(x < CHUNK or x % CHUNK for x in (options.steps or CHUNK, options.eval_every)):
        parser.error(f"Step limits and evaluation intervals must be multiples of {CHUNK}")
    if options.eval_per_domain < 1:
        parser.error("--eval-per-domain must be positive")
    jobs = list(dict.fromkeys(product(options.algorithms, options.architectures, options.regimes)))
    default_run = TRANSITION_RUN if options.reward == "transition" else DEFAULT_RUN
    root = (options.run_dir or default_run).resolve()
    root.mkdir(parents=True, exist_ok=True)
    settings = {name: getattr(options, name) for name in ("steps", "eval_every", "eval_per_domain")}
    if options.reward == "transition":
        settings["reward"] = options.reward
    with (root / ".study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("This study is already running")
        manifest = root / "study.json"
        spec = dict(jobs=[list(job) for job in jobs], seed=SEED, settings=settings, domains=DOMAIN_LABELS)
        excluded = []
        if manifest.exists():
            previous = json.loads(manifest.read_bytes())
            excluded = previous.pop("excluded_algorithms", [])
            if previous != spec:
                parser.error("This directory contains a different experiment configuration")
        if options.exclude_algorithms is not None:
            excluded = sorted(set(options.exclude_algorithms))
        active = [job for job in jobs if job[0] not in excluded]
        if not active:
            parser.error("Keep at least one algorithm active")
        if excluded:
            spec["excluded_algorithms"] = excluded
        atomic_json(manifest, spec)
        run_study(root, active, settings)


if __name__ == "__main__":
    main()
