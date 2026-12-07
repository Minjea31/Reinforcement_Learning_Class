"""Let a visitor place fires and watch a trained policy in the warehouse."""
import argparse
import hashlib
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import pickle
import threading
import time
from urllib.parse import urlsplit

import numpy as np
from stable_baselines3 import A2C, PPO
import torch

from simulation.fire_warehouse import FIRE_GROUPS, RAIL_END, ROOM, SECTORS, SECTOR_VOLUME, THRESHOLDS
from simulation.fire_warehouse_transition import WarehouseWideFireTransitionEnv
from web.study_connection import close_connections, connect_algorithm_stream, read_credentials


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_ROOT = ROOT / "runs/experiments"
CHECKPOINT_PREFIX = "fire_warehouse_route_preview_gate10_reaim_damaged_wide_transition_"
REWARD_VERSION = "warehouse_wide_fire_transition_v1"
SELECTED_MODEL = "a2c-128x3-unified"
SELECTED_CHECKPOINT = CHECKPOINT_ROOT / "fire_ablation_next_fire_seed41/a2c/128x3/unified/best"
MODELS = (SELECTED_MODEL, "unified", "curriculum")
SITE_FILES = {"/": "fire-playground.html", **{f"/{name}": name for name in (
    "fire-playground.html", "fire-playground.js", "fire-playground.css", "fire-view.js", "style.css", "live.css")}}


class PlacementWarehouse(WarehouseWideFireTransitionEnv):
    def reset(self, *, seed=None, options=None):
        self._fire_storage_size = max(FIRE_GROUPS, (options or {}).get("fire_count", 0))
        return super().reset(seed=seed, options=options)

    def _initial_fires(self, first, radius, options):
        positions = options.get("fire_positions")
        if positions is None:
            return super()._initial_fires(first, radius, options)
        self.damage_ids = options["damage_ids"]
        self.fire_xy[:self.fire_count] = positions
        self.hidden_fire = bool((~self._visible(first[None, :], positions)).any())

    def _fire_observations(self, rail):
        if self.fire_count <= FIRE_GROUPS:
            return super()._fire_observations(rail)
        burning = self.intensity.any(axis=1)
        other = np.flatnonzero(burning & (np.arange(self.fire_count) != self.target))
        distance = np.linalg.norm(self.fire_xy[other] - rail, axis=1)
        visible = other[np.argsort(distance, kind="stable")[:FIRE_GROUPS - int(burning[self.target])]]
        if burning[self.target]:
            visible = np.sort(np.r_[visible, self.target])
        fire = np.zeros((FIRE_GROUPS, 12))
        fire[:len(visible), :2] = (self.fire_xy[visible] - rail) / (ROOM + RAIL_END)
        fire[:len(visible), 2:7] = self.intensity[visible] @ SECTORS / SECTOR_VOLUME
        fire[:len(visible), 7:12] = (self.heat[visible] / THRESHOLDS) @ SECTORS / SECTOR_VOLUME
        objective = np.zeros(FIRE_GROUPS)
        objective[:len(visible)] = visible == self.target
        return fire, objective


def best_ppo_checkpoint(regime):
    run = CHECKPOINT_ROOT / f"{CHECKPOINT_PREFIX}{regime}" / "ppo"
    candidates = []
    for folder in run.glob("best_stage_*_3x3"):
        metadata = json.loads((folder / "metadata.json").read_bytes())
        if metadata["config"]["reward_version"] != REWARD_VERSION:
            raise RuntimeError("Unexpected PPO checkpoint reward version")
        steps = metadata["steps"]
        validation = json.loads((run / f"validation_{steps}.json").read_bytes())
        score = (validation["success_rate"], validation["mean_return"])
        candidates.append((score, steps, folder, metadata))
    if candidates:
        _, _, folder, metadata = max(candidates, key=lambda candidate: candidate[:2])
        return folder, metadata


def policy_snapshot(model_id):
    filenames = ("model.zip", "normalization.pkl")
    for _ in range(8):
        try:
            if model_id == SELECTED_MODEL:
                folder = SELECTED_CHECKPOINT
                metadata = json.loads((folder / "metadata.json").read_bytes())
                config = metadata["config"]
                if (config["algorithm"], config["regime"], config["hidden_sizes"],
                    config["env_config"]["reward_version"]) != ("a2c", "unified", [128, 128, 128], REWARD_VERSION):
                    raise RuntimeError("Unexpected selected A2C checkpoint configuration")
                checkpoint = folder, metadata
                algorithm = A2C
            else:
                checkpoint = best_ppo_checkpoint(model_id)
                algorithm = PPO
            if checkpoint is not None:
                folder, metadata = checkpoint
                files = [(folder / name).read_bytes() for name in filenames]
                if all(hashlib.sha256(data).hexdigest() == metadata["files"][name]
                       for name, data in zip(filenames, files)):
                    model = algorithm.load(BytesIO(files[0]), device="cpu")
                    normalizer = pickle.loads(files[1])
                    return model, normalizer, metadata["steps"]
        except FileNotFoundError:
            pass
        time.sleep(.1)
    raise RuntimeError(f"Could not read a verified best checkpoint for {model_id}")


class Playground:
    def __init__(self):
        self.lock = threading.Lock()
        self.env = PlacementWarehouse()
        self.random = np.random.default_rng()
        self.model_id = SELECTED_MODEL
        self.policy = None
        self.message = ""
        self.new_layout()

    def new_layout(self):
        obstacle_count = int(self.random.integers(4, 11))
        for _ in range(40):
            seed = int(self.random.integers(2**32))
            try:
                self.env.reset(seed=seed, options=dict(fire_count=1, obstacle_count=obstacle_count))
                break
            except ValueError as exc:
                if not str(exc).startswith(("Could not place", "Rail damage leaves")):
                    raise
        else:
            raise ValueError("새 창고를 배치하지 못했어요. 다시 시도해 주세요.")
        self.seed, self.obstacle_count, self.damage_ids = seed, obstacle_count, self.env.damage_ids
        self.positions = []
        self.phase = "placing"
        self.message = ""

    def add_fire(self, point):
        if self.phase != "placing":
            raise ValueError("새 배치를 만든 다음 불을 놓아 주세요.")
        if not isinstance(point, list) or len(point) != 2 or any(type(v) not in (int, float) for v in point):
            raise ValueError("바닥 위치를 눌러 주세요.")
        point = np.asarray(point, dtype=float)
        if not np.isfinite(point).all() or (abs(point) > ROOM - .35).any():
            raise ValueError("창고 안쪽 바닥에 불을 놓아 주세요.")
        if not self.env._clear_positions(point[None], self.env.footprints, .35)[0]:
            raise ValueError("장애물에서 조금 떨어진 바닥을 눌러 주세요.")
        stations = self.env._workable_stations(point)
        if not len(stations) or not np.isfinite(self.env._routes(self.env.data.mocap_pos[0, :2], stations)[0]).any():
            raise ValueError("현재 레일에서 분사할 수 있는 위치를 눌러 주세요.")
        self.positions.append(point)

    def command(self, data):
        action = data.get("action")
        if action == "layout":
            self.new_layout()
        elif action == "ignite":
            self.add_fire(data.get("point"))
        elif action == "undo" and self.phase == "placing":
            if self.positions:
                self.positions.pop()
        elif action == "pause" and self.phase == "running":
            self.phase = "paused"
        elif action == "start" and self.phase in ("placing", "paused"):
            if self.phase == "placing":
                model_id = data.get("model", SELECTED_MODEL)
                if model_id not in MODELS or not self.positions:
                    raise ValueError("정책을 고르고 바닥에 불을 한 곳 이상 놓아 주세요.")
                self.policy, self.normalizer, self.model_steps = policy_snapshot(model_id)
                self.observation, _ = self.env.reset(seed=self.seed, options=dict(
                    fire_count=len(self.positions), obstacle_count=self.obstacle_count,
                    damage_ids=self.damage_ids, fire_positions=np.asarray(self.positions)))
                self.model_id = model_id
            self.phase = "running"
        else:
            raise ValueError("현재 사용할 수 없는 조작이에요.")

    def run(self):
        while True:
            started = time.monotonic()
            with self.lock:
                if self.phase == "running":
                    observation = self.normalizer.normalize_obs(self.observation)
                    action, _ = self.policy.predict(observation, deterministic=True)
                    self.observation, _, done, truncated, info = self.env.step(action)
                    if done or truncated:
                        self.phase = "finished"
                        self.message = {"all_extinguished": "모든 불을 진압했어요.", "timeout": "시간이 초과됐어요.",
                                        "out_of_water": "물이 다 떨어졌어요."}.get(info["termination_reason"], "진압이 끝났어요.")
            time.sleep(max(.005, self.env.dt - (time.monotonic() - started)))

    def snapshot(self):
        scene = self.env.view_scene()
        info = self.env._info()
        if self.phase == "placing":
            scene["fires"] = [[*point.tolist(), .75] for point in self.positions]
        return dict(scene=scene, phase=self.phase, model=self.model_id, message=self.message,
                    model_steps=getattr(self, "model_steps", None), step=self.env.step_count,
                    fires=len(self.positions) if self.phase == "placing" else info["fires_remaining"],
                    obstacles=self.obstacle_count, water=self.env.water)


def listener(playground, port, token=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_bytes(self, code, data, content_type):
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def send_json(self, code, data):
            self.send_bytes(code, json.dumps(data, ensure_ascii=False, allow_nan=False).encode(), "application/json; charset=utf-8")

        def authorized(self):
            if token:
                return compare_digest(self.headers.get("Authorization", "").encode(), ("Bearer " + token).encode())
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            return host in (f"127.0.0.1:{port}", f"localhost:{port}") and origin in (None, f"http://{host}")

        def do_GET(self):
            if not self.authorized():
                return self.send_json(403, {"error": "접근할 수 없어요."})
            path = urlsplit(self.path).path
            if path == "/api/fire-playground":
                with playground.lock:
                    state = playground.snapshot()
                return self.send_json(200, state)
            if not token and (path in SITE_FILES or path == "/three.module.min.js"):
                site = ROOT / "replay_site"
                asset = (site / "node_modules/three/build/three.module.min.js" if path == "/three.module.min.js"
                         else site / "public" / SITE_FILES[path])
                mime = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
                return self.send_bytes(200, asset.read_bytes(), mime[asset.suffix] + "; charset=utf-8")
            self.send_json(404, {"error": "페이지가 없어요."})

        def do_POST(self):
            if not self.authorized():
                return self.send_json(403, {"error": "접근할 수 없어요."})
            if self.path != "/api/fire-playground":
                return self.send_json(404, {"error": "페이지가 없어요."})
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 1 <= size <= 1024 or self.headers.get_content_type() != "application/json":
                    raise ValueError("올바른 조작 요청을 보내 주세요.")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("올바른 조작 요청을 보내 주세요.")
                with playground.lock:
                    playground.command(data)
                    state = playground.snapshot()
            except (ValueError, UnicodeError) as exc:
                return self.send_json(400, {"error": str(exc)})
            except (RuntimeError, OSError):
                return self.send_json(503, {"error": "체크포인트를 불러오지 못했어요. 잠시 뒤 다시 시도해 주세요."})
            self.send_json(200, state)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8779)
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--connection-dir", type=Path, default=ROOT / "runtime/web_connection")
    options = parser.parse_args()
    torch.set_num_threads(1)
    playground = Playground()
    threading.Thread(target=playground.run, daemon=True).start()
    connections = {}
    relay = None
    if options.web:
        credentials = read_credentials(options.connection_dir)
        relay = listener(playground, 0, credentials["stream_token"])
        threading.Thread(target=relay.serve_forever, daemon=True).start()

        def connect():
            while not connections:
                try:
                    connection = connect_algorithm_stream("fire_playground", "live", options.connection_dir,
                                                          credentials, port=relay.server_port, timeout=30)
                except (OSError, RuntimeError, ValueError) as error:
                    print(f"Playground web connection will retry ({type(error).__name__}).", flush=True)
                    time.sleep(15)
                else:
                    connections["live"] = connection
                    print("Playground web relay connected.", flush=True)

        threading.Thread(target=connect, daemon=True).start()
    try:
        with listener(playground, options.port) as server:
            print(f"Playground listening on http://127.0.0.1:{options.port}", flush=True)
            server.serve_forever()
    finally:
        if relay:
            relay.shutdown()
            relay.server_close()
        close_connections(connections)


if __name__ == "__main__":
    main()
