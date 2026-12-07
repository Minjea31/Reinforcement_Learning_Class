"""Export PNG, SVG and CSV for warehouse firefighting ablations."""
import csv
import json
from multiprocessing import current_process
import os
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd

from simulation.fire_warehouse_ablation import DOMAIN_LABELS
from training.history import atomic_json


DOMAINS = {"overall": "All four domains", **DOMAIN_LABELS}
COLORS = ("#172554", "#15803d", "#9333ea", "#d97706", "#be123c")
METRICS = {
    "suppression": {
        "success": "All fires extinguished", "first_fire": "First fire extinguished",
        "fires_extinguished": "Fires extinguished", "fires_remaining": "Fires remaining",
        "fire_count": "Initial fire count", "fire_intensity": "Final fire intensity",
        "episode_seconds": "Episode duration (s)", "first_fire_seconds": "Time to first fire out (s)",
        "timeout": "Time limit reached", "after_first_timeout": "Time limit after first fire",
        "out_of_water": "Water exhausted", "reward": "Episode return",
    },
    "water_efficiency": {
        "water_hit_rate": "Water hit rate among episodes that sprayed",
        "spray_rate": "Episodes that sprayed", "water_used": "Water used (L)", "water_hit": "Water on fire (L)",
        "missed_water": "Missed water (L)", "ceiling_water": "Water on ceiling (L)",
        "obstacle_water": "Water on walls or obstacles (L)", "blocked_spray_water": "Blocked spray requests (L)",
    },
    "rail_recovery": {
        "rail_breaks": "Rail gaps", "rack_count": "Obstacles", "rail_break_attempts": "Attempts to enter a gap",
        "blocked_steps": "Blocked steps", "longest_blocked_run": "Longest consecutive blockage (steps)",
        "rail_recoveries": "Shorter detour bonuses", "reaim_recoveries": "Water hit recovery bonuses",
        "next_fire_hits": "Follow-up fires receiving at least 0.10 L of effective spray",
    },
}
RATES = {"success", "first_fire", "timeout", "after_first_timeout", "out_of_water", "water_hit_rate", "spray_rate",
         "promotion_success", "clip_fraction"}
COL_PREFERENCE = ("ppo", "a2c", "sac")
FIGURE_REFRESH_SECONDS = 30 * 60


def save_figure(fig, dest, name):
    dest.mkdir(parents=True, exist_ok=True)
    # Solve the layout once and use the same axes positions for both exports.
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    for ext in ("png", "svg"):
        temporary = dest / f".{name}.tmp.{ext}"
        fig.savefig(temporary, dpi=200, facecolor="white")
        os.replace(temporary, dest / f"{name}.{ext}")
    plt.close(fig)


def save_csv(path, rows):
    if not rows:
        return
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def style_axis(axis, key, title):
    axis.set_title(title, fontsize=10)
    axis.set_xlabel("Environment steps (millions)", fontsize=8)
    axis.grid(True, alpha=.22)
    if key in RATES:
        axis.set_ylim(-.03, 1.03)
        axis.yaxis.set_major_formatter(PercentFormatter(1.))


def plot_groups(table, title, name, metrics, dest):
    keys = [key for key in metrics if key in table.columns]
    if not keys:
        return
    columns = min(3, len(keys))
    fig, axes = plt.subplots((len(keys)+columns-1)//columns, columns, squeeze=False,
                             figsize=(5*columns, 3.0*((len(keys)+columns-1)//columns)), layout="constrained")
    by_domain = {domain: group for domain, group in table.groupby("domain", sort=False)}
    for axis, key in zip(axes.flat, keys):
        for (domain, color) in zip(DOMAINS, COLORS, strict=True):
            if domain not in by_domain:
                continue
            series = by_domain[domain][["steps", key]].dropna()
            if not series.empty:
                axis.plot(series.steps/1e6, series[key], label=DOMAINS[domain], color=color,
                          linewidth=1.7 if domain == "overall" else 1., marker="o" if len(series)==1 else None)
        style_axis(axis, key, metrics[key])
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=6.5)
        else:
            axis.text(.5, .5, "No measurements yet", transform=axis.transAxes, ha="center", fontsize=8)
    for axis in list(axes.flat)[len(keys):]:
        axis.set_visible(False)
    fig.suptitle(title)
    save_figure(fig, dest, name)


def validation_series(folder, maximum):
    records = []
    for path in sorted(folder.glob("validation_*.json"), key=lambda f: int(f.stem.split("_")[-1])):
        value = json.loads(path.read_bytes())
        if value["steps"] > maximum:
            continue
        batch = value["results"]
        values = {"overall": value["overall"], **value["by_domain"]}
        for domain, metrics in values.items():
            rows = batch if domain == "overall" else [r for r in batch if r["domain"] == domain]
            records.append(dict(metrics, steps=value["steps"], stage=value["stage"], domain=domain,
                                round=value["round"], episodes=len(rows),
                                spray_rate=sum(row["water_used"] > 1e-8 for row in rows) / len(rows),
                                promotion_success=value.get("promotion", {}).get("success") if domain == "overall" else None))
    return records


def training_series(run, maximum):
    path = run / "metrics.csv"
    if not path.is_file():
        return None
    table = pd.read_csv(path)
    table = table[table.steps <= maximum].copy()
    table["domain"] = "overall"
    path = run / "episodes.csv"
    if path.is_file():
        fields = ["steps", "reward", "success", "water_hit_rate", "water_used", "rail_break_attempts"]
        episode = pd.read_csv(path, usecols=fields)
        episode = episode[episode.steps <= maximum].copy()
        episode["domain"] = "overall"
        for key in fields[1:]:
            episode[key] = episode[key].rolling(50, min_periods=1).mean()
        return table, episode.iloc[::max(1, len(episode)//2000)]
    return table, None


def comparison(root, jobs, rows, *, draw_figures=True):
    folder = root / "reports"
    rows.sort(key=lambda row: (row["algorithm"], row["architecture"], row["regime"], row["steps"], row["domain"]))
    save_csv(folder / "comparison_history.csv", rows)
    lookup = {(r["algorithm"], r["architecture"], r["regime"], r["steps"], r["domain"]): r for r in rows}
    steps_by_job = [{r["steps"] for r in rows if (r["algorithm"], r["architecture"], r["regime"]) == tuple(job)}
                    for job in jobs]
    common = set.intersection(*steps_by_job)
    if common:
        latest = max(common)
        selected = [lookup[(*job, latest, domain)] for job in jobs for domain in DOMAINS]
        save_csv(folder / "same_step_comparison.csv", selected)

    if not draw_figures:
        return
    table = pd.DataFrame(rows)
    graph_keys = {"success": "Full suppression", "water_hit_rate": "Water hit rate", "water_used": "Water used (L)",
                  "missed_water": "Missed water (L)", "rail_break_attempts": "Gap entry attempts",
                  "after_first_timeout": "Timeout after first fire"}
    widths = list(dict.fromkeys(job[1] for job in jobs))
    palette = {value: COLORS[i] for i, value in enumerate(widths)}
    algorithms = [name for name in COL_PREFERENCE if name in table.algorithm.values]
    for domain, title in DOMAINS.items():
        part = table[table.domain == domain]
        fig, axes = plt.subplots(len(algorithms)*2, 3, squeeze=False, figsize=(14, 5.6*len(algorithms)),
                                 layout="constrained")
        for i, algorithm in enumerate(algorithms):
            here = part[part.algorithm == algorithm]
            for axis, (key, metric_title) in zip(axes[i*2:i*2+2].flat, graph_keys.items()):
                for (arch, regime), records in here.groupby(["architecture", "regime"], sort=False):
                    axis.plot(records.steps/1e6, records[key], color=palette[arch],
                              linestyle="-" if regime == "curriculum" else "--",
                              linewidth=1.1, marker="o" if len(records)==1 else None, label=f"{arch} {regime}")
                style_axis(axis, key, f"{algorithm.upper()}   {metric_title}")
                if i == 0 and key == "success":
                    axis.legend(fontsize=6, ncol=2)
        fig.suptitle(f"Firefighting ablation · {title} · dashed lines are unified training")
        save_figure(fig, folder, "comparison_" + domain)


def generate_reports(root):
    if current_process().name == "fire-ablation-reports" and os.getpriority(os.PRIO_PROCESS, 0) < 19:
        os.setpriority(os.PRIO_PROCESS, 0, 19)
    root = Path(root)
    manifest = json.loads((root / "study.json").read_bytes())
    excluded = set(manifest.get("excluded_algorithms", ()))
    comparison_jobs = [job for job in manifest["jobs"] if job[0] not in excluded]
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    all_rows = []
    active = False
    for job in manifest["jobs"]:
        run = root.joinpath(*job)
        path = run / "run_status.json"
        if not path.is_file():
            continue
        snapshot = json.loads(path.read_bytes())
        idle = snapshot.get("phase") in ("finished", "stopped", "error")
        active |= not idle
        maximum = snapshot["steps"]
        algorithm, architecture, regime = job
        title = f"{algorithm.upper()} · {architecture} · {regime} · seed {manifest['seed']}"
        folder = run / "reports"
        folder.mkdir(exist_ok=True)
        records = validation_series(run, maximum)
        if algorithm not in excluded:
            all_rows.extend(dict(row, algorithm=algorithm, architecture=architecture, regime=regime) for row in records)
        index = folder / "index.json"
        previous = json.loads(index.read_bytes()) if index.is_file() else {}
        validation_rounds = snapshot.get("validation_round", 0)
        figure_rounds = previous.get("figure_validation_rounds", previous.get("validation_rounds", 0))
        figure_steps = previous.get("figure_steps", previous.get("steps", 0))
        figures_at = previous.get("figures_at", index.stat().st_mtime if index.is_file() else 0.)
        redraw = idle or time.time() - figures_at >= FIGURE_REFRESH_SECONDS
        changed_figures = False
        if records and (previous.get("validation_rounds") != validation_rounds or not (folder / "validation.csv").is_file()):
            save_csv(folder / "validation.csv", records)
        if redraw and records and figure_rounds != validation_rounds:
            table = pd.DataFrame(records)
            for name, metrics in METRICS.items():
                plot_groups(table, title, name, metrics, folder)
            reward_metrics = {key: key.removeprefix("reward_").replace("_", " ").title()
                              for key in table.columns if key.startswith("reward_")}
            plot_groups(table, title, "reward_components", reward_metrics, folder)
            plot_groups(table, title, "promotion", {"promotion_success": "Curriculum promotion success"}, folder)
            figure_rounds = validation_rounds
            changed_figures = True
        if redraw and figure_steps != maximum:
            training = training_series(run, maximum)
            if training is not None:
                updates, episodes = training
                keys = [key for key in updates.columns if key not in ("steps", "domain")]
                plot_groups(updates, title, "training_diagnostics",
                            {key: key.replace("_", " ").title() for key in keys}, folder)
                if episodes is not None:
                    plot_groups(episodes, title, "training_episodes",
                                {"reward": "Training return (50-episode mean)", "success": "Training success (50-episode mean)",
                                 "water_hit_rate": "Training hit rate (50-episode mean)", "water_used": "Training water (L)",
                                 "rail_break_attempts": "Training gap entry attempts"}, folder)
                figure_steps = maximum
                changed_figures = True
        if changed_figures:
            figures_at = time.time()
        atomic_json(index, dict(steps=maximum, validation_rounds=validation_rounds,
                                promotions=snapshot.get("promotions", []), figure_steps=figure_steps,
                                figure_validation_rounds=figure_rounds, figures_at=figures_at))
    if all_rows:
        last_figure = reports / "comparison_overall.png"
        draw = not active or not last_figure.is_file() or time.time() - last_figure.stat().st_mtime >= FIGURE_REFRESH_SECONDS
        comparison(root, comparison_jobs, all_rows, draw_figures=draw)
