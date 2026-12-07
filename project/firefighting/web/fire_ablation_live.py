"""Serve the selected ablation worker's real MuJoCo state through one private relay."""
import argparse
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import threading
import time
from urllib.parse import parse_qs, urlsplit

from web.study_connection import close_connections, connect_algorithm_stream, read_credentials


ROOT = Path(__file__).resolve().parents[2]
STUDY = "fire_ablation_seed41"


class SceneCapture:
    def __init__(self, run):
        self.request = run / ".scene_requested"
        self.frame = run / "live_scene.json"
        self.temporary = run / ".live_scene.tmp"
        self.next_check = self.next_frame = self.active_until = 0.

    def capture(self, env, *, phase, steps, stage, episode):
        now = time.monotonic()
        if now >= self.next_check:
            self.next_check = now + .75
            try:
                age = time.time() - self.request.stat().st_mtime
            except OSError:
                age = float("inf")
            self.active_until = now + max(0., 3. - age)
        if now >= self.active_until or now < self.next_frame:
            return
        self.next_frame = now + .10
        try:
            data = dict(env.view_scene(), phase=phase, steps=steps, stage=stage, episode=episode,
                        episode_step=env.step_count, captured_at=time.time())
            self.temporary.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
            self.temporary.replace(self.frame)
        except (OSError, ValueError):
            # A viewing failure must not stop its learner.
            self.next_frame = now + 1.


def relay(root, token):
    catalog = json.loads((root / "study.json").read_bytes())["jobs"]
    folders = {"-".join(job): root.joinpath(*job) for job in catalog}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send(self, status, body):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            auth = self.headers.get("Authorization", "")
            if not compare_digest(auth.encode(), ("Bearer " + token).encode()):
                self.send(403, b'{"error":"Forbidden"}')
                return
            parsed = urlsplit(self.path)
            model = parse_qs(parsed.query).get("model", [""])[0]
            folder = folders.get(model)
            if parsed.path != "/scene" or folder is None:
                self.send(404, b'{"error":"Unknown model"}')
                return
            try:
                marker = folder / ".scene_requested"
                try:
                    age = time.time() - marker.stat().st_mtime
                except FileNotFoundError:
                    age = float("inf")
                if age >= .8:
                    marker.touch()
                frame = (folder / "live_scene.json").read_bytes()
                if time.time() - json.loads(frame)["captured_at"] <= 3.:
                    self.send(200, frame)
                    return
            except (OSError, ValueError, KeyError):
                pass
            self.send(202, b'{"waiting":true}')

    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/experiments" / STUDY)
    parser.add_argument("--connection-dir", type=Path, default=ROOT / "runtime/web_connection")
    options = parser.parse_args()
    credentials = read_credentials(options.connection_dir)
    service = relay(options.run_dir, credentials["stream_token"])
    thread = threading.Thread(target=service.serve_forever, daemon=True)
    thread.start()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    connection = {}
    try:
        connection["scene"] = connect_algorithm_stream(STUDY, "scene", options.connection_dir, credentials,
                                                       port=service.server_port, timeout=25)
        print("Ablation 3D relay connected.", flush=True)
        stop.wait()
    finally:
        close_connections(connection)
        service.shutdown()
        service.server_close()
        thread.join()


if __name__ == "__main__":
    main()
