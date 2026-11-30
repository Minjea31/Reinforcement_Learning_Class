"""Send optional training poses to the demonstration dashboard without waiting."""

import json
import os
from pathlib import Path
import socket
import time

import numpy as np


MAX_PACKET = 64 * 1024


def socket_path(run):
    return Path(os.path.relpath(run / '.live-pose.sock'))


class PoseSender:
    def __init__(self, run):
        self.path = socket_path(run)
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.socket.setblocking(False)
        self.next_frame = 0.

    def ready(self):
        now = time.monotonic()
        if now < self.next_frame:
            return False
        self.next_frame = now + .05
        try:
            return self.path.is_socket()
        except OSError:
            return False

    def send(self, state, metrics):
        try:
            packet = json.dumps((time.time(), state, metrics), default=lambda value: value.tolist(),
                                separators=(',', ':'), allow_nan=False).encode()
            if len(packet) <= MAX_PACKET:
                self.socket.sendto(packet, os.fspath(self.path))
        except (OSError, AttributeError, TypeError, ValueError):
            # Display failures must leave rollout collection running.
            pass

    def close(self):
        self.socket.close()


def receive_pose(receiver):
    packet = receiver.recv(MAX_PACKET + 1)
    if len(packet) > MAX_PACKET:
        raise ValueError('Oversized demonstration pose')
    captured_at, state, metrics = json.loads(packet)
    state['physics'] = np.asarray(state['physics'], dtype=float)
    for field, value in state.get('model', {}).items():
        state['model'][field] = np.asarray(value)
    for field, value in state['task'].items():
        if isinstance(value, list):
            state['task'][field] = np.asarray(value)
    return captured_at, state, metrics
