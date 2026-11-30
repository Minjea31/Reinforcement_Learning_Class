"""Call Mink without replacing the MuJoCo runtime used for dynamics."""

import json
from pathlib import Path
import select
import subprocess

import numpy as np


class MinkIK:
    def __init__(self, python, model_path, nq, dofs):
        worker = Path(__file__).with_name('shelf_mink_ik.py')
        self.process = subprocess.Popen([str(python), '-IBu', str(worker), str(model_path)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            if self._read(timeout=30.) != dict(nq=nq, dofs=dofs.tolist()):
                raise RuntimeError('Mink and simulation joint layouts differ')
        except BaseException:
            self.close()
            raise

    def _read(self, timeout=5.):
        if not select.select([self.process.stdout], [], [], timeout)[0]:
            raise RuntimeError('Mink IK did not respond')
        response = self.process.stdout.readline()
        if not response:
            raise RuntimeError('Mink IK stopped unexpectedly')
        return json.loads(response)

    def solve(self, qpos, action):
        try:
            self.process.stdin.write(json.dumps([qpos.tolist(), action.tolist()], allow_nan=False) + '\n')
            self.process.stdin.flush()
        except BrokenPipeError as error:
            raise RuntimeError('Mink IK stopped unexpectedly') from error
        result = np.asarray(self._read(), dtype=float)
        if result.shape != (6,) or not np.all(np.isfinite(result)):
            raise RuntimeError('Invalid Mink IK result')
        return result

    def close(self):
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=2.)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        finally:
            self.process.stdout.close()
