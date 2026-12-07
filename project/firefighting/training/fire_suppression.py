"""Train a standalone curriculum or mixed-scenario PPO on the ceiling nozzle."""
import argparse
from collections import deque
import csv
import fcntl
import json
from pathlib import Path
from shutil import copyfile
import signal
from tempfile import TemporaryDirectory
import threading
import time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import numpy as np
import torch

from evaluation.fire_replays import rankings, upload_fire_rankings
from simulation.fire_suppression import ENV_ID, FIRE_VERSION, CeilingFireNozzle
from training.algorithms import EpisodeSeeds
from training.bounded_policy import BoundedActorCriticPolicy
from training.history import atomic_json, reconcile_unified_history
from training.study_checkpoint import (
    RESUME_STATE, capture_rollout_state, checked_bundle, expand_ppo_inputs, recover_unified_bundle,
    restore_rollout_state, save_bundle,
)
from web.live_training import LiveTrainingFeed
from web.study_connection import close_connections, connect_algorithm_stream, free_port, read_credentials, request_json

ROOT = Path(__file__).resolve().parents[2]
STAGES = {1: "near", 2: "single", 3: "mixed"}
WATER_CONSERVATION_MODE = "warehouse_route_preview_conservation_curriculum"
MISS_PENALTY_MODES = ("warehouse_route_preview_miss35_curriculum", "warehouse_route_preview_miss35_unified")
SPRAY_GATE_MODES = ("warehouse_route_preview_gate10_curriculum", "warehouse_route_preview_gate10_unified")
OBSTACLE_PENALTY_MODES = ("warehouse_route_preview_gate10_wall_curriculum", "warehouse_route_preview_gate10_wall_unified")
REAIM_MODES = ("warehouse_route_preview_gate10_reaim_curriculum", "warehouse_route_preview_gate10_reaim_unified")
DAMAGED_RAIL_MODE = "warehouse_route_preview_gate10_reaim_damaged_unified"
WIDE_DAMAGED_RAIL_MODE = "warehouse_route_preview_gate10_reaim_damaged_wide_unified"
WIDE_RAIL_RECOVERY_MODE = "warehouse_route_preview_gate10_reaim_damaged_wide_recovery_unified"
TRANSITION_MODES = tuple(f"warehouse_route_preview_gate10_reaim_damaged_wide_transition_{regime}"
                         for regime in ("curriculum", "unified"))
ESCAPE_MODES = tuple(f"warehouse_route_preview_gate10_reaim_damaged_wide_transition_escape_{regime}"
                     for regime in ("curriculum", "unified"))
ESCAPE_SCRATCH_MODES = tuple(mode.replace("_escape_", "_escape_scratch_") for mode in ESCAPE_MODES)
LABELS = {"curriculum": "소방 · 격자 레일 · 단계별 PPO", "unified": "소방 · 격자 레일 · 전체 배치 PPO",
          "followup": "소방 · 다음 화재 전환 · PPO",
          "warehouse_curriculum": "소방 · 대형 물류창고 · 단계별 PPO",
          "warehouse_unified": "소방 · 대형 물류창고 · 전체 배치 PPO",
          "warehouse_route_curriculum": "소방 · 레일 접근·조준 · 단계별 PPO",
          "warehouse_route_unified": "소방 · 레일 접근·조준 · 전체 배치 PPO",
          "warehouse_route_preview_curriculum": "소방 · 예상 적중률 입력 · 단계별 PPO",
          "warehouse_route_preview_unified": "소방 · 예상 적중률 입력 · 전체 배치 PPO",
          WATER_CONSERVATION_MODE: "소방 · 빗나감·천장 감점 강화 · 단계별 PPO",
          MISS_PENALTY_MODES[0]: "소방 · 빗나감 −0.35 · 단계별 PPO",
          MISS_PENALTY_MODES[1]: "소방 · 빗나감 −0.35 · 전체 배치 PPO",
          SPRAY_GATE_MODES[0]: "소방 · 적중률 10% 분사 제한 · 단계별 PPO",
          SPRAY_GATE_MODES[1]: "소방 · 적중률 10% 분사 제한 · 전체 배치 PPO",
          OBSTACLE_PENALTY_MODES[0]: "소방 · 벽·장애물 분사 감점 · 단계별 PPO",
          OBSTACLE_PENALTY_MODES[1]: "소방 · 벽·장애물 분사 감점 · 전체 배치 PPO",
          REAIM_MODES[0]: "소방 · 분사 차단 후 이동·재조준 · 단계별 PPO",
          REAIM_MODES[1]: "소방 · 분사 차단 후 이동·재조준 · 전체 배치 PPO",
          DAMAGED_RAIL_MODE: "소방 · 끊어진 레일 우회 · 전체 배치 PPO",
          WIDE_DAMAGED_RAIL_MODE: "소방 · 넓게 끊어진 레일 여러 곳 우회 · 전체 배치 PPO",
          WIDE_RAIL_RECOVERY_MODE: "소방 · 넓은 레일 단절 · 우회·적중 복구 · PPO",
          TRANSITION_MODES[0]: "소방 · 어블레이션 · 단계별 PPO",
          TRANSITION_MODES[1]: "소방 · 어블레이션 · 전체 배치 PPO",
          ESCAPE_MODES[0]: "소방 · 레일 끝 후진·우회 보상 · 단계별 PPO",
          ESCAPE_MODES[1]: "소방 · 레일 끝 후진·우회 보상 · 전체 배치 PPO",
          ESCAPE_SCRATCH_MODES[0]: "소방 · 레일 끝 후진·우회 보상 · 0스텝 시작 · 단계별 PPO",
          ESCAPE_SCRATCH_MODES[1]: "소방 · 레일 끝 후진·우회 보상 · 0스텝 시작 · 전체 배치 PPO"}
STUDY_PREFIX = "fire_grid_"
FOLLOWUP_SOURCE = ROOT / "runs/experiments/fire_grid_curriculum/ppo/best_stage_3"
WAREHOUSE_ROUTE_SOURCE = ROOT / "runs/experiments/fire_warehouse_curriculum/ppo/best_stage_1"
ROUTE_COLUMNS = ("first_fire_seconds", "water_hit_rate", "route_layout")
ESCAPE_COLUMNS = ("rail_escape_entries", "rail_escape_turns")
ROUTE_UPDATE_COLUMNS = ("evaluation_first_fire_rate", "evaluation_first_fire_seconds", "evaluation_water_hit_rate")
EPISODE_COLUMNS = ("episode", "steps", "stage", "level", "reward", "success", "episode_steps",
                   "termination", "fire_count", "remaining", "water_used", "wrong_rail_cost", "obstructed", "hidden_fire")
UPDATE_COLUMNS = ("updates", "steps", "stage", "level", "episodes", "mean_return", "training_success_rate",
                  "evaluation_success_rate", "fps", "policy_loss", "value_loss", "entropy", "approx_kl")


def study_name(mode):
    return ("fire_" if mode.startswith("warehouse_") else STUDY_PREFIX) + mode


def snapshot_preview_source(options, run, grid_size):
    from_wide_best = options.mode in (WIDE_RAIL_RECOVERY_MODE, *TRANSITION_MODES, *ESCAPE_MODES)
    if options.mode in ESCAPE_MODES:
        from simulation.fire_warehouse_transition import ENV_ID as BASE_ENV_ID
        base_mode = TRANSITION_MODES[1]
    elif from_wide_best:
        from simulation.fire_warehouse_damaged_rails import WIDE_ENV_ID as BASE_ENV_ID
        base_mode = WIDE_DAMAGED_RAIL_MODE
    elif options.mode == WIDE_DAMAGED_RAIL_MODE:
        from simulation.fire_warehouse_damaged_rails import ENV_ID as BASE_ENV_ID
        base_mode = DAMAGED_RAIL_MODE
    elif options.mode == DAMAGED_RAIL_MODE:
        from simulation.fire_warehouse_spray_preview import REAIM_ENV_ID as BASE_ENV_ID
        base_mode = REAIM_MODES[1]
    elif options.mode in (*OBSTACLE_PENALTY_MODES, *REAIM_MODES):
        from simulation.fire_warehouse_spray_preview import SPRAY_GATE_ENV_ID as BASE_ENV_ID
        base_mode = SPRAY_GATE_MODES[0]
    elif options.mode in (*MISS_PENALTY_MODES, *SPRAY_GATE_MODES):
        from simulation.fire_warehouse_spray_preview import CONSERVATION_ENV_ID as BASE_ENV_ID
        base_mode = WATER_CONSERVATION_MODE
    elif options.mode == WATER_CONSERVATION_MODE:
        from simulation.fire_warehouse_spray_preview import ENV_ID as BASE_ENV_ID
        base_mode = "warehouse_route_preview_curriculum"
    else:
        from simulation.fire_warehouse_route import ENV_ID as BASE_ENV_ID
        base_mode = options.mode.replace("route_preview_", "route_")
    default_run = ROOT / "runs/experiments" / study_name(base_mode) / "ppo"
    if options.source:
        candidates = [options.source]
    elif from_wide_best:
        candidates = [default_run / f"best_stage_1_{grid_size}x{grid_size}"]
    else:
        candidates = [default_run / "latest", default_run / "latest.previous"]
    target = run / "source_checkpoint"
    expected = dict(env_id=BASE_ENV_ID, mode=base_mode, version=1, rail_grid=grid_size)
    with TemporaryDirectory(prefix="spray-source-", dir=run) as folder:
        if target.exists():
            snapshot = target
            metadata = checked_bundle(snapshot)
        else:
            snapshot = Path(folder) / "checkpoint"
            snapshot.mkdir()
            for attempt in range(12):
                source = candidates[attempt % len(candidates)]
                try:
                    copyfile(source / "metadata.json", snapshot / "metadata.json")
                    copied_metadata = json.loads((snapshot / "metadata.json").read_bytes())
                    files = ("model.zip", "normalization.pkl")
                    if not from_wide_best or "jobs" in copied_metadata:
                        files += (RESUME_STATE,)
                    for file in files:
                        copyfile(source / file, snapshot / file)
                    metadata = checked_bundle(snapshot)
                    break
                except (OSError, KeyError, ValueError):
                    if attempt == 11:
                        raise
                    time.sleep(.05)
        if metadata["env_config"] != expected or metadata["config"]["algorithm"] != "ppo":
            raise ValueError("Choose a compatible route PPO checkpoint on the same rail grid")
        if snapshot != target:
            snapshot.rename(target)
    return target, metadata


def log_row(path, columns, row):
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in columns})


def previous_rows(path, size):
    if not path.is_file():
        return deque(maxlen=size)
    with path.open(newline="") as stream:
        return deque(({key: None if value == "" else value if key == "termination" else float(value)
                       for key, value in row.items()} for row in csv.DictReader(stream)), maxlen=size)


class SiteHistory:
    def __init__(self, credentials, run_name):
        self.credentials = credentials
        self.run_name = run_name
        self.pending = None
        self.pending_rankings = None
        self.wake = threading.Event()
        self.lock = threading.Lock()
        self.closed = False
        self.thread = threading.Thread(target=self.publish, daemon=True)
        if credentials:
            self.thread.start()

    def send(self, value):
        if self.credentials:
            with self.lock:
                self.pending = value
                self.wake.set()

    def send_rankings(self, value):
        if self.credentials:
            with self.lock:
                self.pending_rankings = value
                self.wake.set()

    def publish(self):
        while True:
            self.wake.wait()
            with self.lock:
                value, self.pending = self.pending, None
                ranking, self.pending_rankings = self.pending_rankings, None
                if self.closed and value is None and ranking is None:
                    return
                if not self.closed:
                    self.wake.clear()
            if value is not None:
                try:
                    request_json(self.credentials, "/api/training-history", value)
                except (OSError, ValueError):
                    pass
            if ranking is not None:
                try:
                    upload_fire_rankings(self.credentials, self.run_name, ranking)
                except (OSError, ValueError):
                    with self.lock:
                        if not self.closed and self.pending_rankings is None:
                            self.pending_rankings = ranking

    def close(self):
        with self.lock:
            self.closed = True
            self.wake.set()
        if self.credentials:
            self.thread.join(timeout=3)


class FireMonitor(BaseCallback):
    def __init__(self, run, config, raw, live, site_history, state):
        super().__init__()
        self.run, self.config, self.raw = run, config, raw
        self.live, self.site_history = live, site_history
        self.state = state
        self.episodes = previous_rows(run / "episodes.csv", 200)
        self.updates = previous_rows(run / "metrics.csv", 300)
        self.pending = []
        self.started = time.monotonic()
        self.initial_steps = state["steps"]
        self.next_history = 0.
        self.phase = "training"
        self.episode_columns = EPISODE_COLUMNS + (("retarget_start",) if config.get("retarget") else ())
        if config.get("warehouse"):
            self.episode_columns += ("missed_water",)
        if config.get("warehouse_route"):
            self.episode_columns += ROUTE_COLUMNS
        if config.get("spray_preview"):
            self.episode_columns += ("ceiling_water",)
        if config.get("spray_gate_min") is not None:
            self.episode_columns += ("blocked_spray_water",)
        if "obstacle" in config.get("water_penalties", {}):
            self.episode_columns += ("obstacle_water",)
        if config.get("spray_reaim") or config.get("rail_recovery"):
            self.episode_columns += ("reaim_recoveries",)
        if config.get("rail_damage"):
            self.episode_columns += ("rail_breaks", "rail_break_attempts")
        if config.get("rail_recovery"):
            self.episode_columns += ("rail_recoveries",)
        if config.get("transition_reward"):
            self.episode_columns += ("next_fire_hits",)
        if config.get("rail_escape"):
            self.episode_columns += ESCAPE_COLUMNS
        self.validation_progress = dict(active=False, completed=state["round"])

    def _on_rollout_start(self):
        self.phase = "training"

    def _on_step(self):
        info = self.locals["infos"][0]
        self.state["return"] += float(self.locals["rewards"][0])
        self.state["wrong_rail_cost"] -= info["reward_terms"]["wrong_rail"]
        metrics = self.frame_metrics(info, self.state["return"])
        if self.locals["dones"][0]:
            self.state["episodes"] += 1
            self.state["stage_episodes"] += 1
            row = dict(episode=self.state["episodes"], steps=self.num_timesteps, stage=self.state["stage"], level=0,
                       reward=self.state["return"], success=int(info["is_success"]), episode_steps=info["step_count"],
                       termination=info["termination_reason"], fire_count=info["fire_count"], remaining=info["fires_remaining"],
                       water_used=self.raw.unwrapped.capacity - info["water_remaining"], wrong_rail_cost=self.state["wrong_rail_cost"],
                       obstructed=int(info["obstructed"]), hidden_fire=int(info["hidden_fire"]))
            self.pending.append(row)
            if self.config.get("retarget"):
                row["retarget_start"] = int(info["retarget_start"])
            if self.config.get("warehouse"):
                row["missed_water"] = info["missed_water"]
            if self.config.get("warehouse_route"):
                row.update({key: info[key] for key in ROUTE_COLUMNS})
            if self.config.get("spray_preview"):
                row["ceiling_water"] = info["ceiling_water"]
            if self.config.get("spray_gate_min") is not None:
                row["blocked_spray_water"] = info["blocked_spray_water"]
            if "obstacle_water" in info:
                row["obstacle_water"] = info["obstacle_water"]
            if "reaim_recoveries" in info:
                row["reaim_recoveries"] = info["reaim_recoveries"]
            if "rail_breaks" in info:
                row.update(rail_breaks=info["rail_breaks"], rail_break_attempts=info["rail_break_attempts"])
            if "rail_recoveries" in info:
                row["rail_recoveries"] = info["rail_recoveries"]
            if "next_fire_hits" in info:
                row["next_fire_hits"] = info["next_fire_hits"]
            row.update({key: info[key] for key in ESCAPE_COLUMNS if key in info})
            log_row(self.run / "episodes.csv", self.episode_columns, row)
            self.episodes.append(row)
            self.state.update({"return": 0., "wrong_rail_cost": 0.})
            # SB3 has already reset. Pair frame metrics with the new simulator state.
            metrics = self.frame_metrics(self.raw.unwrapped._info(), 0.)
        if self.live.ready():
            self.live.send(self.raw.unwrapped.get_state(), metrics)
        if time.monotonic() >= self.next_history:
            self.history()
        return True

    def fps(self):
        return int((self.num_timesteps - self.initial_steps) / max(.01, time.monotonic() - self.started))

    def frame_metrics(self, info, reward):
        progress = self.validation_progress
        return dict(phase=self.phase, frame_kind="validation" if progress["active"] else "training",
                    validation_frame_episode=progress.get("episode"), validation_frame_total=progress.get("total_episodes"),
                    algorithm="ppo", study_id=self.config["study_id"], run_name=self.config["web_run_name"],
                    layout_mode=self.config["task_mode"], task_version=FIRE_VERSION, physics_backend="cpu", num_envs=1,
                    steps=self.num_timesteps, total_steps=None, updates=self.model._n_updates, fps=self.fps(),
                    stage=self.state["stage"], level=0, stage_steps=self.num_timesteps - self.state["stage_start"],
                    stage_total_steps=None, episode_step=info["step_count"], episode_return=reward,
                    training_episode=self.state["episodes"] + 1, reward_delta=sum(info["reward_terms"].values()),
                    reward_breakdown=info["reward_terms"], success=info["is_success"],
                    validation_success_rate=(self.state["validation"] or {}).get("success_rate"),
                    water_remaining=info["water_remaining"], fire_count=info["fire_count"],
                    fires_remaining=info["fires_remaining"], burning_patches=info["burning_patches"],
                    pressure=info["pressure"], obstructed=info["obstructed"], hidden_fire=info["hidden_fire"],
                    retarget_start=info.get("retarget_start", False), rack_count=info.get("rack_count"),
                    water_capacity=info.get("water_capacity"), horizon_seconds=info.get("horizon_seconds"),
                    rail_grid=self.config["env_config"].get("rail_grid"),
                    target_fire=info.get("target_fire"), missed_water=info.get("missed_water"),
                    **{key: info[key] for key in (*ROUTE_COLUMNS, "route_distance", "aim_error",
                                                 "predicted_hit_rates", "ceiling_water", "spray_gated",
                                                 "blocked_spray_water", "obstacle_water", "blocked_spray_streak",
                                                 "reaim_recoveries", "rail_breaks", "rail_break_attempts", "rail_break_attempt",
                                                 "rail_recoveries", "next_fire_hits", *ESCAPE_COLUMNS)
                          if key in info})

    def update_row(self, validation):
        values = self.model.logger.name_to_value
        row = dict(updates=self.model._n_updates, steps=self.num_timesteps, stage=self.state["stage"], level=0,
                   episodes=len(self.pending), mean_return=mean(self.pending, "reward"),
                   training_success_rate=mean(self.pending, "success"),
                   evaluation_success_rate=validation["success_rate"] if validation else None, fps=self.fps(),
                   policy_loss=float(values["train/policy_gradient_loss"]), value_loss=float(values["train/value_loss"]),
                   approx_kl=float(values["train/approx_kl"]), entropy=float(values["train/entropy_loss"]))
        self.pending.clear()
        columns = UPDATE_COLUMNS
        if self.config.get("warehouse_route"):
            row.update({key: validation.get(key.removeprefix("evaluation_")) if validation else None
                        for key in ROUTE_UPDATE_COLUMNS})
            columns += ROUTE_UPDATE_COLUMNS
        log_row(self.run / "metrics.csv", columns, row)
        self.updates.append(row)

    def history(self):
        self.next_history = time.monotonic() + 5
        state = self.state
        progress = dict(stage=state["stage"], level=0, level_episodes=state["stage_episodes"],
                        total_episodes=state["episodes"], passed_levels=state["promotions"])
        history = dict(run_name=self.config["web_run_name"], steps=self.num_timesteps, total_steps=None,
                       stage=state["stage"], level=0, phase=self.phase, episode_mode="exact", updated_at=time.time(),
                       episodes=list(self.episodes), updates=list(self.updates), episode_progress=progress,
                       validation=state["validation"], validation_progress=self.validation_progress,
                       task_version=FIRE_VERSION, layout_mode=self.config["task_mode"],
                       reward_version=self.config.get("reward_version") or
                       ("fire_retarget_v1" if self.config.get("retarget") else f"fire_v{FIRE_VERSION}"))
        atomic_json(self.run / "run_status.json", {key: value for key, value in history.items()
                                                 if key not in ("episodes", "updates")})
        self.site_history.send(history)


def mean(rows, field):
    return sum(row[field] for row in rows) / len(rows) if rows else None


def validate_transition_stage(model, env, scenario, stage):
    env.scenario = scenario
    count = 12
    successes = 0
    for episode in range(1, count + 1):
        obs, _ = env.reset(seed=1_750_000_000 + 1000 * stage + episode,
                           options=env.validation_options(episode))
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                successes += int(info["is_success"])
                break
    return dict(episodes=count, successes=successes, success_rate=successes / count)


def validate(model, monitor, env, scenario):
    rows = []
    recordings = {}
    record = bool(monitor.site_history.credentials)
    warehouse = bool(monitor.config.get("warehouse"))
    route = bool(monitor.config.get("warehouse_route"))
    frame_stride = 6 if warehouse else 2
    count = 30
    state = monitor.state
    state["round"] += 1
    monitor.phase = "evaluating"
    transition = monitor.config.get("transition_reward")
    env.scenario = transition["full_scenario"] if transition else scenario
    for episode in range(1, count + 1):
        fire_count = 1 if scenario != "mixed" else (episode - 1) % 3 + 1
        monitor.validation_progress = dict(active=True, round=state["round"], episode=episode, total_episodes=count)
        options = {"fire_count": fire_count}
        if warehouse:
            options = env.validation_options(episode)
        elif scenario != "near":
            group = (episode - 1) // 3 if scenario == "mixed" else episode - 1
            options["layout"] = (group // 2 + fire_count - 1) % 4 if group % 2 else None
            options["hidden_fire"] = group % 7 != 1
        obs, info = env.reset(seed=1_500_000_000 + episode, options=options)
        frames = [env.view_scene()] if record else None
        total_reward = 0.
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            if frames is not None and (info["step_count"] % frame_stride == 0 or terminated or truncated):
                frames.append(env.view_scene())
            if monitor.live.ready():
                monitor.live.send(env.get_state(), monitor.frame_metrics(info, total_reward))
            if time.monotonic() >= monitor.next_history:
                monitor.history()
            if terminated or truncated:
                break
        if frames is not None:
            recordings[episode] = frames
        rows.append(dict(episode=episode, fire_count=info["fire_count"], reward=total_reward,
                         success=int(info["is_success"]), remaining=info["fires_remaining"],
                         obstructed=int(info["obstructed"]), hidden_fire=int(info["hidden_fire"]),
                         water_used=env.capacity - info["water_remaining"], termination=info["termination_reason"]))
        if warehouse:
            rows[-1]["missed_water"] = info["missed_water"]
        if route:
            rows[-1].update({key: info[key] for key in ROUTE_COLUMNS})
        if monitor.config.get("spray_preview"):
            rows[-1]["ceiling_water"] = info["ceiling_water"]
        if monitor.config.get("spray_gate_min") is not None:
            rows[-1]["blocked_spray_water"] = info["blocked_spray_water"]
        if "obstacle_water" in info:
            rows[-1]["obstacle_water"] = info["obstacle_water"]
        if "reaim_recoveries" in info:
            rows[-1]["reaim_recoveries"] = info["reaim_recoveries"]
        if "rail_breaks" in info:
            rows[-1].update(rail_breaks=info["rail_breaks"], rail_break_attempts=info["rail_break_attempts"])
        if "rail_recoveries" in info:
            rows[-1]["rail_recoveries"] = info["rail_recoveries"]
        if "next_fire_hits" in info:
            rows[-1]["next_fire_hits"] = info["next_fire_hits"]
        rows[-1].update({key: info[key] for key in ESCAPE_COLUMNS if key in info})
    result = dict(steps=model.num_timesteps, stage=state["stage"], level=0, episodes=count,
                  success_rate=mean(rows, "success"), mean_return=mean(rows, "reward"),
                  by_fire_count=[dict(fire_count=n, successes=sum(row["success"] for row in group),
                                      episodes=len(group)) for n in range(1, 6 if warehouse else 4)
                                 if (group := [row for row in rows if row["fire_count"] == n])],
                  by_obstacle=[dict(layout=label, successes=sum(row["success"] for row in group), episodes=len(group))
                               for label, key in (("open", (0, 0)), ("wall", (1, 0)), ("hidden", (1, 1)))
                               if (group := [row for row in rows if (row["obstructed"], row["hidden_fire"]) == key])])
    if route:
        first_hits = [row for row in rows if row["first_fire_seconds"] is not None]
        result.update(first_fire_rate=len(first_hits) / count, first_fire_seconds=mean(first_hits, "first_fire_seconds"),
                      water_hit_rate=mean([row for row in rows if row["water_hit_rate"] is not None], "water_hit_rate"))
    if warehouse:
        result["rail_grid"] = len(env.rail_lines[0])
    if monitor.config.get("spray_reaim") or monitor.config.get("rail_recovery"):
        result.update(reaim_episodes=sum(row["reaim_recoveries"] > 0 for row in rows),
                      timeouts=sum(row["termination"] == "timeout" for row in rows),
                      dry_timeouts=sum(row["termination"] == "timeout" and row["water_used"] == 0. for row in rows))
    if monitor.config.get("rail_damage"):
        result["mean_rail_break_attempts"] = mean(rows, "rail_break_attempts")
    if monitor.config.get("rail_recovery"):
        result.update(rail_recovery_episodes=sum(row["rail_recoveries"] > 0 for row in rows),
                      after_first_fire_timeouts=sum(row["termination"] == "timeout"
                                                    and row["first_fire_seconds"] is not None for row in rows))
    if transition:
        result.update(next_fire_hit_episodes=sum(row["next_fire_hits"] > 0 for row in rows),
                      after_first_fire_timeouts=sum(row["termination"] == "timeout"
                                                    and row["first_fire_seconds"] is not None for row in rows))
        if scenario != env.scenario:
            result["promotion"] = validate_transition_stage(model, env, scenario, state["stage"])
    if monitor.config.get("rail_escape"):
        result.update(rail_escape_episodes=sum(row["rail_escape_entries"] > 0 for row in rows),
                      rail_escape_turn_episodes=sum(row["rail_escape_turns"] > 0 for row in rows))
    atomic_json(monitor.run / f"validation_{model.num_timesteps}.json", dict(result, results=rows))
    if record:
        monitor.site_history.send_rankings(rankings(result, rows, recordings, state["round"]))
    monitor.validation_progress = dict(active=False, completed=state["round"])
    monitor.phase = "training"
    return result


def connect(options, config, run, state, stop):
    if not options.web:
        return None, {}, LiveTrainingFeed(None, None, run)
    credentials = read_credentials(options.connection_dir)
    entry = dict(name="ppo", run_name=config["web_run_name"], stage=3 if config.get("retarget") else 1,
                 total_steps=None)
    if config.get("spray_preview"):
        entry.update(stage=state["stage"], starting_steps=state.get("spray_fork_step", 0), level=0)
    with (options.connection_dir / ".fire_registration.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = request_json(credentials, "/api/studies", dict(
            id=config["study_id"], task_mode=config["task_mode"], label=LABELS[options.mode],
            fire_version=FIRE_VERSION, fire_retarget=bool(config.get("retarget")),
            factory_racks=bool(config.get("retarget") or config.get("warehouse")),
            warehouse=bool(config.get("warehouse")),
            warehouse_route=bool(config.get("warehouse_route")),
            spray_preview=bool(config.get("spray_preview")),
            spray_gate_min=config.get("spray_gate_min"),
            water_penalties=config.get("water_penalties"),
            **({"spray_reaim": config["spray_reaim"]} if "spray_reaim" in config else {}),
            **({"rail_damage": config["rail_damage"]} if "rail_damage" in config else {}),
            **({"rail_recovery": config["rail_recovery"]} if "rail_recovery" in config else {}),
            **({"transition_reward": config["transition_reward"]} if "transition_reward" in config else {}),
            **({"rail_escape": config["rail_escape"]} if "rail_escape" in config else {}),
            rail_grid=config["env_config"].get("rail_grid"),
            algorithms=[entry]))
        if result.get("id") != config["study_id"]:
            raise RuntimeError("Site study registration failed")
    connections = {}
    port = free_port()
    if config.get("rail_damage"):
        scene = "fire-warehouse-damaged-rails"
    elif config.get("warehouse_route"):
        scene = "fire-warehouse-route"
    else:
        scene = "fire-warehouse" if config.get("warehouse") else "fire-factory" if config.get("retarget") else "fire"
    feed = LiveTrainingFeed(credentials["origin"], credentials["site_token"], run, port,
                            credentials["stream_token"], scene=scene)

    def connect_video():
        while not stop.is_set():
            try:
                connection = connect_algorithm_stream(config["study_id"], "ppo", options.connection_dir,
                                                      credentials, port=port, timeout=24)
            except (OSError, ValueError, RuntimeError) as error:
                print(f"Live video tunnel retry pending ({type(error).__name__}).", flush=True)
                stop.wait(20)
            else:
                connections["ppo"] = connection
                if stop.is_set():
                    close_connections({"ppo": connection})
                return

    threading.Thread(target=connect_video, daemon=True, name="fire-video-tunnel").start()
    return credentials, connections, feed


def train(options, run):
    study_id = study_name(options.mode)
    retarget = options.mode == "followup"
    warehouse = options.mode.startswith("warehouse_")
    route = options.mode.startswith("warehouse_route_")
    preview = options.mode.startswith("warehouse_route_preview_")
    higher_miss_penalty = options.mode in MISS_PENALTY_MODES
    obstacle_penalty = options.mode in OBSTACLE_PENALTY_MODES
    rail_recovery = options.mode == WIDE_RAIL_RECOVERY_MODE
    scratch = options.mode in ESCAPE_SCRATCH_MODES
    rail_escape = options.mode in ESCAPE_MODES or scratch
    transition = options.mode in TRANSITION_MODES or rail_escape
    wide_damage = options.mode == WIDE_DAMAGED_RAIL_MODE or rail_recovery or transition
    damaged_rails = options.mode == DAMAGED_RAIL_MODE or wide_damage
    reaim = options.mode in REAIM_MODES or damaged_rails
    spray_gate = options.mode in SPRAY_GATE_MODES or obstacle_penalty or reaim
    same_shape_fork = options.mode != DAMAGED_RAIL_MODE and (
        options.mode == WATER_CONSERVATION_MODE or higher_miss_penalty or spray_gate)
    curriculum = options.mode.endswith("curriculum")
    config = dict(algorithm="ppo", study_id=study_id, web_run_name=study_id + "_ppo", seed=options.seed,
                  task_mode="fire_curriculum" if curriculum else "fire_unified",
                  rollout_steps=options.rollout_steps, eval_every=options.eval_every,
                  env_config={"env_id": ENV_ID, "mode": options.mode, "version": FIRE_VERSION})
    if scratch:
        config["initialization"] = "random"
    if retarget:
        from simulation.fire_factory import ENV_ID as FACTORY_ENV_ID, FactoryFireRetargetEnv
        config.update(retarget=True)
        config["env_config"].update(env_id=FACTORY_ENV_ID, retarget=True)
    stage_names, whole_scenario = STAGES, "mixed"
    if route:
        from simulation.fire_warehouse_route import ENV_ID as ROUTE_ENV_ID, ROUTE_STAGES, WarehouseRouteFireEnv
        config.update(warehouse=True, warehouse_route=True, reward_version="warehouse_route_v1")
        config["env_config"].update(env_id=ROUTE_ENV_ID, version=1)
        stage_names = dict(enumerate(ROUTE_STAGES, start=1))
        whole_scenario = "route_mix"
        build_environment = WarehouseRouteFireEnv
        if preview:
            from simulation.fire_warehouse_spray_preview import ENV_ID as PREVIEW_ENV_ID, WarehouseSprayPreviewEnv
            config.update(spray_preview=True, reward_version="warehouse_route_preview_ceiling_v1")
            config["env_config"]["env_id"] = PREVIEW_ENV_ID
            build_environment = WarehouseSprayPreviewEnv
            if same_shape_fork or damaged_rails:
                from simulation.fire_warehouse_spray_preview import (
                    CONSERVATION_ENV_ID, MISS_PENALTY_ENV_ID, OBSTACLE_PENALTY_ENV_ID, REAIM_ENV_ID, SPRAY_GATE_ENV_ID,
                    WarehouseMissPenaltyEnv, WarehouseObstaclePenaltyEnv, WarehouseSprayGateEnv,
                    WarehouseSprayReaimEnv, WarehouseWaterConservationEnv,
                )
                if reaim:
                    build_environment = WarehouseSprayReaimEnv
                    config["env_config"]["env_id"] = REAIM_ENV_ID
                    config["spray_reaim"] = dict(reward=WarehouseSprayReaimEnv.reaim_reward,
                                                blocked_steps=WarehouseSprayReaimEnv.reaim_blocked_steps,
                                                min_travel_m=WarehouseSprayReaimEnv.reaim_min_travel)
                    reward_version = "warehouse_route_spray_reaim_v1"
                elif obstacle_penalty:
                    build_environment = WarehouseObstaclePenaltyEnv
                    config["env_config"]["env_id"] = OBSTACLE_PENALTY_ENV_ID
                    reward_version = "warehouse_route_obstacle_penalty_v1"
                elif spray_gate:
                    build_environment = WarehouseSprayGateEnv
                    config["env_config"]["env_id"] = SPRAY_GATE_ENV_ID
                    reward_version = "warehouse_route_spray_gate_v1"
                elif higher_miss_penalty:
                    build_environment = WarehouseMissPenaltyEnv
                    config["env_config"]["env_id"] = MISS_PENALTY_ENV_ID
                    reward_version = "warehouse_route_miss35_v1"
                else:
                    build_environment = WarehouseWaterConservationEnv
                    config["env_config"]["env_id"] = CONSERVATION_ENV_ID
                    reward_version = "warehouse_route_water_conservation_v1"
                config.update(reward_version=reward_version,
                              water_penalties=dict(missed=build_environment.missed_water_cost,
                                                   ceiling=build_environment.ceiling_water_cost))
                if spray_gate:
                    config["spray_gate_min"] = build_environment.spray_gate_min
                if obstacle_penalty:
                    config["water_penalties"]["obstacle"] = build_environment.obstacle_water_cost
                if damaged_rails:
                    from simulation.fire_warehouse_damaged_rails import (
                        ENV_ID as DAMAGED_RAIL_ENV_ID, WIDE_ENV_ID, WarehouseDamagedRailsEnv, WarehouseWideDamagedRailsEnv,
                    )
                    build_environment = WarehouseDamagedRailsEnv
                    config["env_config"]["env_id"] = DAMAGED_RAIL_ENV_ID
                    config.update(reward_version="warehouse_damaged_rails_v1",
                                  rail_damage=dict(cost=build_environment.damage_cost,
                                                   max_breaks=build_environment.max_damage,
                                                   observations=build_environment.damage_observations))
                    if wide_damage:
                        build_environment = WarehouseWideDamagedRailsEnv
                        config["env_config"]["env_id"] = WIDE_ENV_ID
                        config["reward_version"] = "warehouse_damaged_wide_rails_v1"
                        config["rail_damage"].update(max_breaks=build_environment.max_damage,
                                                     gap_width_m=build_environment.gap_width_m)
                    if rail_recovery:
                        from simulation.fire_warehouse_damaged_rails import RECOVERY_ENV_ID, WarehouseWideRailRecoveryEnv
                        build_environment = WarehouseWideRailRecoveryEnv
                        config["env_config"]["env_id"] = RECOVERY_ENV_ID
                        config["reward_version"] = "warehouse_wide_rail_recovery_v1"
                        del config["spray_reaim"]
                        config["rail_recovery"] = dict(window=build_environment.recovery_window,
                                                       blocked_steps=build_environment.recovery_blocked_steps,
                                                       min_distance_m=build_environment.recovery_min_distance,
                                                       route_reward=build_environment.rail_recovery_reward,
                                                       hit_reward=build_environment.hit_recovery_reward)
                    if transition:
                        from simulation.fire_warehouse_transition import (
                            ENV_ID as TRANSITION_ENV_ID, FULL_SCENARIO, STAGES as TRANSITION_STAGES,
                            WarehouseWideFireTransitionEnv,
                        )
                        build_environment = WarehouseWideFireTransitionEnv
                        stage_names = dict(enumerate(TRANSITION_STAGES, start=1))
                        whole_scenario = FULL_SCENARIO
                        config["env_config"]["env_id"] = TRANSITION_ENV_ID
                        config["reward_version"] = "warehouse_wide_fire_transition_v1"
                        config["transition_reward"] = dict(distance_weight=build_environment.distance_weight,
                                                           aim_weight=build_environment.aim_weight,
                                                           hit_litres=build_environment.hit_litres,
                                                           hit_reward=build_environment.hit_reward,
                                                           full_scenario=FULL_SCENARIO)
                        if rail_escape:
                            from simulation.fire_warehouse_rail_escape import (
                                ENV_ID as ESCAPE_ENV_ID, WarehouseWideFireRailEscapeEnv,
                            )
                            build_environment = WarehouseWideFireRailEscapeEnv
                            config["env_config"]["env_id"] = ESCAPE_ENV_ID
                            config["reward_version"] = "warehouse_rail_escape_reward_v1"
                            config["rail_escape"] = dict(blocked_steps=build_environment.blocked_steps_to_arm,
                                                         retreat_weight=build_environment.retreat_weight,
                                                         retreat_limit=build_environment.retreat_limit,
                                                         junction_reward=build_environment.junction_reward)
    elif warehouse:
        from simulation.fire_warehouse import ENV_ID as WAREHOUSE_ENV_ID, WAREHOUSE_STAGES, WarehouseFireEnv
        config.update(warehouse=True, reward_version="warehouse_fire_v1")
        config["env_config"].update(env_id=WAREHOUSE_ENV_ID, version=1)
        stage_names = dict(enumerate(WAREHOUSE_STAGES, start=1))
        whole_scenario = WAREHOUSE_STAGES[-1]
        build_environment = WarehouseFireEnv
    elif retarget:
        build_environment = lambda scenario: FactoryFireRetargetEnv(warm_probability=.65)
    else:
        build_environment = CeilingFireNozzle
    if warehouse:
        config["env_config"]["rail_grid"] = len(build_environment.rail_lines[0])
    state = {"steps": 0, "episodes": 0, "stage_episodes": 0, "stage": 1, "stage_start": 0,
             "round": 0, "streak": 0, "return": 0., "wrong_rail_cost": 0., "validation": None,
             "best": {}, "promotions": []}
    grid_changed = False
    if options.resume:
        checkpoint = recover_unified_bundle(run)
        if checkpoint["config"] != config:
            previous_config = dict(config, env_config={key: value for key, value in config["env_config"].items()
                                                       if key != "rail_grid"})
            grid_changed = warehouse and checkpoint["config"] == previous_config
            if not grid_changed:
                raise ValueError("Resume configuration differs from the saved run")
        reconcile_unified_history(run, checkpoint["steps"])
        state = checkpoint["jobs"]
    elif preview and not scratch:
        source, checkpoint = snapshot_preview_source(options, run, config["env_config"]["rail_grid"])
        if rail_recovery or transition:
            state.update(steps=checkpoint["steps"], spray_fork_step=checkpoint["steps"],
                         stage_start=checkpoint["steps"])
        else:
            state = dict(checkpoint["jobs"], validation=None, best={}, round=0, spray_fork_step=checkpoint["steps"])
        if same_shape_fork or damaged_rails:
            state["streak"] = 0
            if not curriculum:
                state.update(stage=1, stage_start=checkpoint["steps"], stage_episodes=0, promotions=[])
    scenario = stage_names[state["stage"]] if curriculum else whole_scenario
    raw = EpisodeSeeds(build_environment(scenario), options.seed)
    vec = DummyVecEnv([lambda: raw])
    if options.resume:
        latest = run / "latest"
        raw.next_seed = checkpoint["next_reset_seed"]
        vec = VecNormalize.load(latest / "normalization.pkl", vec)
        model = PPO.load(latest / "model.zip", env=vec, device="cpu")
        if grid_changed:
            # Keep the PPO optimizer and counters. The old carriage pose might be between the new tracks.
            vec.venv._reset_seeds()
            model._last_obs = vec.reset()
            model._last_original_obs = vec.get_original_obs()
            model._last_episode_starts = np.ones(1, dtype=bool)
            state.update(streak=0, validation=None, best={}, rail_grid_change_step=checkpoint["steps"])
            state.update({"return": 0., "wrong_rail_cost": 0.})
            print(f'Continuing on a {config["env_config"]["rail_grid"]}×{config["env_config"]["rail_grid"]} rail grid '
                  f'from checkpoint {checkpoint["steps"]:,}.', flush=True)
        else:
            restore_rollout_state(latest / RESUME_STATE, model, vec, raw)
    elif preview and not scratch:
        if same_shape_fork:
            vec = VecNormalize.load(source / "normalization.pkl", vec)
            model = PPO.load(source / "model.zip", env=vec, device="cpu", n_steps=options.rollout_steps)
        else:
            vec = VecNormalize(vec, norm_obs=False, norm_reward=False)
            model = PPO.load(source / "model.zip", device="cpu", n_steps=options.rollout_steps)
        if model.num_timesteps != checkpoint["steps"]:
            raise ValueError("The source PPO step count does not match its checkpoint")
        extra = raw.observation_space.shape[0] - model.observation_space.shape[0]
        if not same_shape_fork:
            expand_ppo_inputs(model, vec)
        raw.next_seed = checkpoint["next_reset_seed"]
        if not wide_damage:
            restore_rollout_state(source / RESUME_STATE, model, vec, raw)
        if damaged_rails:
            # Keep the inherited PPO and RNG, then start a fresh episode on a damaged grid.
            vec.venv._reset_seeds()
            model._last_obs = vec.reset()
            model._last_original_obs = vec.get_original_obs()
            model._last_episode_starts = np.ones(1, dtype=bool)
            state.update({"return": 0., "wrong_rail_cost": 0.})
        elif same_shape_fork:
            # Account for the water used earlier in the inherited episode at the new rates.
            env = raw.unwrapped
            env.scenario = scenario
            source_costs = checkpoint["config"].get("water_penalties") or {
                "missed": WarehouseSprayPreviewEnv.missed_water_cost,
                "ceiling": WarehouseSprayPreviewEnv.ceiling_water_cost,
            }
            state["return"] -= ((env.missed_water_cost - source_costs["missed"]) * env.missed_water
                                + (env.ceiling_water_cost - source_costs["ceiling"]) * env.ceiling_water)
        else:
            observation = raw.unwrapped._observation()[None, :]
            model._last_obs = observation
            model._last_original_obs = observation.copy()
            vec.old_obs = observation.copy()
        atomic_json(run / "source.json", dict(study=checkpoint["config"]["study_id"], steps=model.num_timesteps,
                                             model_sha256=checkpoint["files"]["model.zip"],
                                             extra_observations=extra, optimizer="preserved"))
        save_bundle(run, model, vec, config, raw.next_seed, "latest",
                    state=capture_rollout_state(model, vec, raw), jobs=state)
    else:
        # Coordinates, joint angles, velocities, tank and time are scaled by fixed physical ranges.
        vec = VecNormalize(vec, norm_obs=False, norm_reward=False)
        model = PPO(BoundedActorCriticPolicy, vec, seed=options.seed, device="cpu", gamma=raw.unwrapped.gamma,
                    learning_rate=2e-4, n_steps=options.rollout_steps, batch_size=256 if warehouse else 128,
                    n_epochs=6, target_kl=.025, ent_coef=.003, gae_lambda=.97 if warehouse else .95,
                    policy_kwargs=dict(net_arch=[128, 128], activation_fn=torch.nn.Tanh, log_std_init=-.3))
        if scratch:
            save_bundle(run, model, vec, config, raw.next_seed, "initial")
        elif retarget or route:
            default_source = WAREHOUSE_ROUTE_SOURCE if route else FOLLOWUP_SOURCE
            if route:
                size = config["env_config"]["rail_grid"]
                current_grid_source = default_source.with_name(f"best_stage_1_{size}x{size}")
                if current_grid_source.is_dir():
                    default_source = current_grid_source
            source = (options.source or default_source).resolve()
            inherited = checked_bundle(source)
            expected = ({"env_id": "WarehouseFireNozzle-v0", "mode": "warehouse_curriculum", "version": 1}
                        if route else {"env_id": ENV_ID, "mode": "curriculum", "version": FIRE_VERSION})
            source_env = {key: value for key, value in inherited["env_config"].items() if key != "rail_grid"}
            if source_env != expected:
                raise ValueError("Choose a compatible curriculum fire PPO checkpoint")
            source_model = PPO.load(source / "model.zip", device="cpu")
            if source_model.num_timesteps != inherited["steps"]:
                raise ValueError("The source checkpoint changed during loading")
            weights = source_model.policy.state_dict()
            extra = raw.observation_space.shape[0] - source_model.observation_space.shape[0]
            for name in ("mlp_extractor.policy_net.0.weight", "mlp_extractor.value_net.0.weight"):
                weights[name] = torch.nn.functional.pad(weights[name], (0, extra))
            model.policy.load_state_dict(weights)
            if retarget:
                model.num_timesteps = source_model.num_timesteps
                state.update(stage=3, steps=model.num_timesteps, stage_start=model.num_timesteps)
            atomic_json(run / "source.json", dict(path=str(source), steps=source_model.num_timesteps,
                                                 model_sha256=inherited["files"]["model.zip"],
                                                 extra_observations=extra, optimizer="fresh"))
    atomic_json(run / "config.json", config)
    stop = threading.Event()

    def request_stop(*_):
        stop.set()

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    credentials, connections, live = connect(options, config, run, state, stop)
    website = SiteHistory(credentials, config["web_run_name"])
    monitor = FireMonitor(run, config, raw, live, website, state)
    eval_env = FactoryFireRetargetEnv() if retarget else build_environment(scenario)
    budget = None if options.steps is None else model.num_timesteps + options.steps
    next_validation = (model.num_timesteps // options.eval_every + 1) * options.eval_every
    try:
        while not stop.is_set() and (budget is None or model.num_timesteps < budget):
            model.learn(options.rollout_steps, reset_num_timesteps=False, callback=monitor)
            state["steps"] = model.num_timesteps
            result = None
            if model.num_timesteps >= next_validation and not stop.is_set():
                next_validation += options.eval_every
                result = validate(model, monitor, eval_env, scenario)
                state["validation"] = result
                stage = str(state["stage"])
                score = [result["success_rate"], result["mean_return"]]
                if score > state["best"].get(stage, [-1., 0.]):
                    state["best"][stage] = score
                    best_name = f"best_stage_{stage}"
                    if warehouse:
                        grid_size = config["env_config"]["rail_grid"]
                        best_name += f"_{grid_size}x{grid_size}"
                    save_bundle(run, model, vec, config, raw.next_seed, best_name)
                if transition and "promotion" in result:
                    passed = result["promotion"]["success_rate"] >= .8
                elif warehouse:
                    groups = [[row for row in result["by_obstacle"] if row["layout"] == "open"],
                              [row for row in result["by_obstacle"] if row["layout"] != "open"]]
                    passed = all(sum(row["successes"] for row in group) >= .8 * sum(row["episodes"] for row in group)
                                 for group in groups if group)
                else:
                    passed = result["success_rate"] >= .8 and all(
                        item["successes"] / item["episodes"] >= .8 for item in result["by_obstacle"]
                        if item["layout"] in ("open", "hidden")
                    )
                state["streak"] = state["streak"] + 1 if passed else 0
            monitor.update_row(result)
            if result:
                if curriculum and state["stage"] < len(stage_names) and state["streak"] >= 2:
                    state["promotions"].append(dict(stage=state["stage"], level=0, steps=model.num_timesteps,
                                                     episodes=state["stage_episodes"], total_episodes=state["episodes"]))
                    state.update(stage=state["stage"] + 1, stage_start=model.num_timesteps, stage_episodes=0,
                                 streak=0, validation=None)
                    state.update({"return": 0., "wrong_rail_cost": 0.})
                    scenario = raw.unwrapped.scenario = stage_names[state["stage"]]
                    model._last_obs = vec.reset()
                    model._last_episode_starts = np.ones(1, dtype=bool)
            save_bundle(run, model, vec, config, raw.next_seed, "latest",
                        state=capture_rollout_state(model, vec, raw), jobs=state)
            monitor.history()
        monitor.phase = "stopped" if stop.is_set() else "finished"
        if model.num_timesteps:
            monitor.history()
            live.status(monitor.frame_metrics(raw.unwrapped._info(), state["return"]))
    finally:
        stop.set()
        live.close()
        website.close()
        close_connections(connections.copy())
        eval_env.close()
        vec.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=LABELS, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--web", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--connection-dir", type=Path, default=ROOT / "runtime/web_connection")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--source", type=Path, help="Curriculum checkpoint for a transfer experiment")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--steps", type=int, help="Additional steps, for a bounded test")
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--eval-every", type=int)
    options = parser.parse_args()
    warehouse = options.mode.startswith("warehouse_")
    if options.rollout_steps is None:
        options.rollout_steps = 2048 if warehouse else 1024
    if options.eval_every is None:
        options.eval_every = 32768 if warehouse else 16384
    if options.source is not None and (options.resume or options.mode in ESCAPE_SCRATCH_MODES or
                                       (options.mode != "followup" and not options.mode.startswith("warehouse_route_"))):
        parser.error("--source is only valid for a new transfer experiment")
    if options.run_dir is not None and options.web:
        parser.error("--run-dir requires --no-web")
    if options.rollout_steps < 128 or options.rollout_steps % 128:
        parser.error("--rollout-steps must be a multiple of 128")
    if options.eval_every < options.rollout_steps or options.eval_every % options.rollout_steps:
        parser.error("--eval-every must be a positive multiple of --rollout-steps")
    if options.steps is not None and (options.steps < 1 or options.steps % options.rollout_steps):
        parser.error("--steps must be a positive multiple of --rollout-steps")
    torch.set_num_threads(1)
    run = options.run_dir or ROOT / "runs" / "experiments" / study_name(options.mode) / "ppo"
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".trainer.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("This experiment is already running")
        if not options.resume and any((run / name).exists() for name in ("latest", "latest.previous", "metrics.csv")):
            parser.error("This experiment has a checkpoint. Use --resume.")
        train(options, run)


if __name__ == "__main__":
    main()
