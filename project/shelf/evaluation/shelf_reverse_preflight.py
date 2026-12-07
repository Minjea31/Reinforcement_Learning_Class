"""Save held training starts only after proving that their remaining path is collision-free."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from evaluation.shelf_preflight import Reference, UnverifiedLayout
from simulation.dual_reacher import MAX_ROT, rotvec_quat
from simulation.shelf_clear_insertion import ShelfStage2ClearInsertionEnv
from simulation.shelf_sorting import FRONT
from training.history import atomic_json


class ReverseReference(Reference):
    def __init__(self, env, case, seed):
        super().__init__(env, case, seed)
        self.candidates = {}

    def step(self, target, remember=True):
        super().step(target, remember)
        env, info = self.env, self.info
        if self.finished or not env.carried or not info['grasped'][0] or env.arm_contact_active:
            return
        _, y, z = info['payload_position']
        _, ey, ez = info['payload_extent']
        height = z - ez - env.floors[env.color // 3]
        if y - ey >= FRONT + .005 and -.003 < height < .070:
            phase, error, band = 'inside', abs(height - .023), int(height / .01)
        elif abs(y + ey - FRONT) < .032 and height > .025:
            phase, error, band = 'entry', abs(y + ey - FRONT), int((y + ey - FRONT) / .01)
        else:
            return
        key = (phase, band)
        current = self.candidates.get(key)
        if current is None or error < current[0]:
            raw = env.get_state()
            state = dict(physics=raw['physics'].tolist(), target_action=env.target_action.tolist())
            self.candidates[key] = (error, len(self.actions), state)


def verified_starts(env, case, seed):
    layout = {key: case[key] for key in ('id', 'color', 'start', 'home', 'grip_starts')}
    y, height, side, angled = case['controller']
    reference = ReverseReference(env, layout, seed)
    try:
        reference.run(transit_y=y, extra=height, side=side, transit_angle=angled)
    except UnverifiedLayout:
        return []
    results = []
    tried = set()
    open_action = np.r_[np.zeros(6), 1.]
    for (phase, _), (_, offset, state) in sorted(reference.candidates.items(), key=lambda item: item[1][0]):
        if phase in tried:
            continue
        attempts = ([open_action] * 120, reference.actions[offset:]) if phase == 'inside' else (
            reference.actions[offset:],)
        for actions in attempts:
            _, info = env.reset(seed=seed, options={'layout': dict(layout, held=[state] * 5)})
            if not info['grasped'][0] or env._arm_touching_shelf():
                break
            for action in actions:
                _, _, done, truncated, info = env.step(action)
                if done or truncated or env.arm_contact_steps:
                    break
            if info.get('is_success'):
                results.append(dict(layout=layout, phase=phase, state=state, proof_steps=env.steps))
                tried.add(phase)
                break
    return results


def verified_release_states(env, case, seed):
    """Reposition a catalog grasp rigidly, then verify the hold and release in physics."""
    layout = {key: case[key] for key in ('id', 'color', 'start', 'home', 'grip_starts')}
    reference = Reference(env, case, seed)
    data, model = env.data, env.model
    site, payload = env.sites[0], env.payload_id
    rotation = data.site_xmat[site].reshape(3, 3).copy()
    offset = rotation.T @ (data.xpos[payload] - data.site_xpos[site])
    orientation = rotation.T @ data.xmat[payload].reshape(3, 3)
    starts = []
    hold, release = np.zeros(7), np.r_[np.zeros(6), 1.]
    floor = env.floors[env.color // 3]
    for depth, height in ((.213, .055), (.202, .063), (.229, .054), (.203, .085),
                          (.236, .077), (.184, .069), (.22, .10)):
        env.reset(seed=seed, options={'layout': case})
        try:
            angles, _ = reference.pose([env.goal[0], depth, floor + height], .027)
        except UnverifiedLayout:
            continue
        env.target_action[:6] = angles
        for index, (qpos, _) in enumerate(env.joints):
            data.qpos[qpos:qpos + 4] = rotvec_quat(angles[3 * index:3 * index + 3] * MAX_ROT)
        data.qvel.fill(0.)
        data.qacc_warmstart.fill(0.)
        mujoco.mj_forward(model, data)
        new_rotation = data.site_xmat[site].reshape(3, 3)
        start = env.payload_qpos
        data.qpos[start:start + 3] = data.site_xpos[site] + new_rotation @ offset
        mujoco.mju_mat2Quat(data.qpos[start + 3:start + 7], (new_rotation @ orientation).ravel())
        mujoco.mj_forward(model, data)
        if env._arm_touching_shelf():
            continue
        for _ in range(8):
            _, _, done, _, info = env.step(hold)
            if done or env.arm_contact_steps:
                break
        rear = info['payload_position'][1] - info['payload_extent'][1]
        if done or env.arm_contact_steps or not (env.carried and info['grasped'][0] and rear > FRONT + .005):
            continue
        raw = env.get_state()
        state = dict(physics=raw['physics'].tolist(), target_action=env.target_action.tolist())
        _, info = env.reset(seed=seed, options={'layout': dict(layout, held=[state] * 5)})
        if not info['grasped'][0] or env._arm_touching_shelf():
            continue
        for _ in range(120):
            _, _, done, _, info = env.step(release)
            if done or env.arm_contact_steps:
                break
        if info.get('is_success'):
            starts.append(dict(layout=layout, phase='inside', state=state, proof_steps=env.steps))
            if len(starts) == 2:
                return starts
    return starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    raw = args.catalog.read_bytes()
    layouts = json.loads(raw)['splits']['train']
    env = ShelfStage2ClearInsertionEnv(mode='shelf_curriculum', stage=2, level=0,
                                      shelf_catalog=args.catalog)
    states = []
    try:
        for color in range(9):
            cell = []
            cases = [case for case in layouts if case['color'] == color]
            for offset, case in enumerate(cases):
                seed = 39_000 + 10 * color + offset
                cell.extend(verified_release_states(env, case, seed))
                if len(cell) >= 2:
                    break
            if not cell:
                for offset, case in enumerate(cases):
                    cell.extend(verified_starts(env, case, 39_000 + 10 * color + offset))
                    if any(row['phase'] == 'inside' for row in cell):
                        break
            print(f'cell {color}: {len(cell)} verified starts', flush=True)
            if not any(row['phase'] == 'inside' for row in cell):
                raise RuntimeError(f'No collision-free held release trajectory for cell {color}')
            states.extend(cell)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, dict(source_sha256=hashlib.sha256(raw).hexdigest(), states=states))
        print(f'{len(states)} verified states across all 9 cells')
    finally:
        env.close()


if __name__ == '__main__':
    main()
