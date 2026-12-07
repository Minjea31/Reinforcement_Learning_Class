"""Publish read-only ablation progress and saved figures to the private Sites dashboard."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import signal
import threading
import time
from urllib import request

from web.reconnect import site_json_response
from web.study_connection import read_credentials, request_json


ROOT = Path(__file__).resolve().parents[2]
FIGURES = ("training_episodes", "training_diagnostics", "suppression", "water_efficiency",
           "rail_recovery", "reward_components", "promotion")
DOMAINS = ("overall", "open_intact", "open_damaged", "obstacles_intact", "obstacles_damaged")
METRICS = ("success", "first_fire", "after_first_timeout", "timeout", "water_hit_rate", "water_used",
           "water_hit", "missed_water", "ceiling_water", "obstacle_water", "blocked_spray_water",
           "rail_break_attempts", "longest_blocked_run", "rail_recoveries", "reaim_recoveries", "reward")
CONTENT_TYPES = {"png": "image/png", "svg": "image/svg+xml", "csv": "text/csv"}


def latest_csv(path):
    try:
        with path.open("rb") as stream:
            header = stream.readline()
            end = stream.seek(0, 2)
            if end <= len(header):
                return {}
            offset = max(len(header), end - 8192)
            stream.seek(offset)
            if offset > len(header):
                stream.readline()
            data = stream.read()
    except FileNotFoundError:
        return {}
    rows = data.splitlines()
    if data and not data.endswith(b"\n"):
        rows = rows[:-1]
    if not rows:
        return {}
    return next(csv.DictReader([header.decode(), rows[-1].decode()]))


def files_for(root, jobs):
    learners = [("-".join(job), root.joinpath(*job, "reports")) for job in jobs]
    for ext in ("png", "svg"):
        for figure in FIGURES:
            name = f"{figure}.{ext}"
            for model, folder in learners:
                yield f"{model}/{name}", folder / name
    for model, folder in learners:
        yield f"{model}/validation.csv", folder / "validation.csv"
    folder = root / "reports"
    for domain in DOMAINS:
        for ext in ("png", "svg"):
            name = f"comparison_{domain}.{ext}"
            yield f"comparison/{name}", folder / name
    for name in ("comparison_history.csv", "same_step_comparison.csv"):
        yield f"comparison/{name}", folder / name


def model_record(root, job, assets, eval_every):
    model_id = "-".join(job)
    path = root.joinpath(*job)
    status_file = path / "run_status.json"
    state = json.loads(status_file.read_bytes()) if status_file.is_file() else {}
    latest = latest_csv(path / "metrics.csv")
    episode = latest_csv(path / "episodes.csv")
    steps = state.get("steps", 0)
    record = dict(id=model_id, steps=steps, episodes=state.get("episodes", 0),
                  stage=state.get("stage", 1 if job[-1] == "curriculum" else 5),
                  phase=state.get("phase", "waiting"), updated_at=state.get("updated_at"),
                  validation_round=state.get("validation_round", 0), promotions=state.get("promotions", []),
                  fps=float(latest["fps"]) if latest.get("fps") else None,
                  updates=int(latest["updates"]) if latest.get("updates") else 0,
                  files={key.split("/", 1)[1]: stamp for key, stamp in assets.items() if key.startswith(model_id + "/")})
    if episode:
        record["last_episode"] = dict(number=int(episode["episode"]), domain=episode["domain"],
                                      reward=float(episode["reward"]), success=int(episode["success"]))
    latest_file = path / f"validation_{state.get('validation_round', 0) * eval_every}.json"
    if state.get("validation_round") and not latest_file.is_file():
        completed = [file for file in path.glob("validation_*.json") if int(file.stem.rsplit("_", 1)[1]) <= steps]
        latest_file = max(completed, key=lambda p: int(p.stem.rsplit("_", 1)[1])) if completed else latest_file
    if state.get("validation_round") and latest_file.is_file():
        validation = json.loads(latest_file.read_bytes())
        groups = {"overall": dict(validation["overall"], episodes=len(validation["results"])), **validation["by_domain"]}
        record["validation"] = dict(steps=validation["steps"], round=validation["round"],
                                    groups={key: {name: row[name] for name in ("episodes", *METRICS)}
                                            for key, row in groups.items()})
    return record


def upload_asset(auth, name, path):
    ext = path.suffix.removeprefix(".")
    req = request.Request(auth["origin"] + "/api/fire-ablation/files/" + name, data=path.read_bytes(), method="PUT",
                          headers={"OAI-Sites-Authorization": "Bearer " + auth["site_token"],
                                   "Content-Type": CONTENT_TYPES[ext]})
    response = site_json_response(req, timeout=30)
    if response.get("ok") is not True:
        raise ValueError("Site rejected the report asset")


def run_publisher(root, connection_dir):
    manifest = json.loads((root / "study.json").read_bytes())
    jobs = [job for job in manifest["jobs"] if job[0] not in manifest.get("excluded_algorithms", ())]
    eval_every = manifest["settings"]["eval_every"]
    sources = list(files_for(root, jobs))
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    uploaded, pending = {}, {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        while not stop.is_set():
            started = time.monotonic()
            try:
                auth = read_credentials(connection_dir)
                for name, (future, stamp) in list(pending.items()):
                    if future.done():
                        del pending[name]
                        if future.exception() is None:
                            uploaded[name] = stamp
                        else:
                            print(f"Report transfer will retry ({name}, {type(future.exception()).__name__})", flush=True)
                models = [model_record(root, job, uploaded, eval_every) for job in jobs]
                payload = dict(seed=manifest["seed"], eval_every=eval_every,
                               eval_per_domain=manifest["settings"]["eval_per_domain"], updated_at=time.time(),
                               reward=manifest["settings"].get("reward", "recovery"),
                               models=models, files={name.split("/", 1)[1]: stamp for name, stamp in uploaded.items()
                                                     if name.startswith("comparison/")})
                if request_json(auth, "/api/fire-ablation", payload, "PUT").get("ok") is not True:
                    raise ValueError("Site rejected the study snapshot")
                for name, path in sources:
                    if len(pending) >= 24:
                        break
                    try:
                        current = path.stat()
                    except FileNotFoundError:
                        continue
                    if current.st_size > 6_000_000:
                        uploaded.pop(name, None)
                        continue
                    stamp = str(current.st_mtime_ns)
                    if uploaded.get(name) != stamp and name not in pending:
                        pending[name] = (pool.submit(upload_asset, auth, name, path), stamp)
            except (OSError, ValueError, KeyError) as error:
                print(f"Fire ablation web connection will retry ({type(error).__name__}, "
                      f"{getattr(error, 'code', '-')})", flush=True)
            stop.wait(max(0., 15. - (time.monotonic() - started)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/experiments/fire_ablation_seed41")
    parser.add_argument("--connection-dir", type=Path, default=ROOT / "runtime/web_connection")
    options = parser.parse_args()
    run_publisher(options.run_dir, options.connection_dir)


if __name__ == "__main__":
    main()
