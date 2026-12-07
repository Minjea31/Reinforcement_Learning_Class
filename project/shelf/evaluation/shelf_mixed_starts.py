"""Build assisted training starts by verifying placement in MuJoCo."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np

from evaluation.shelf_preflight import Reference, UnverifiedLayout
from evaluation.shelf_reverse_preflight import verified_release_states
from simulation.dual_reacher import MAX_ROT, rotvec_quat
from simulation.shelf_clear_insertion import ShelfStage2ClearInsertionEnv
from training.history import atomic_json


def outside_start(env, case, seed):
    for y, z in ((-.025, .115), (-.05, .115), (-.02, .101), (-.038, .128), (.005, .115)):
        ref = Reference(env, case, seed)
        data, model = env.data, env.model
        site, payload = env.sites[0], env.payload_id
        wrist = data.site_xmat[site].reshape(3, 3).copy()
        offset = wrist.T @ (data.xpos[payload] - data.site_xpos[site])
        orientation = wrist.T @ data.xmat[payload].reshape(3, 3)
        try:
            angles, ref.yaw = ref.pose([env.goal[0], y, ref.floor + z], .027)
        except UnverifiedLayout:
            continue
        env.target_action[:6] = angles
        for index, (qpos, _) in enumerate(env.joints):
            data.qpos[qpos:qpos + 4] = rotvec_quat(angles[3*index:3*index + 3] * MAX_ROT)
        data.qvel.fill(0.)
        data.qacc_warmstart.fill(0.)
        mujoco.mj_forward(model, data)
        wrist = data.site_xmat[site].reshape(3, 3)
        qpos = env.payload_qpos
        data.qpos[qpos:qpos + 3] = data.site_xpos[site] + wrist @ offset
        mujoco.mju_mat2Quat(data.qpos[qpos + 3:qpos + 7], (wrist @ orientation).ravel())
        mujoco.mj_forward(model, data)
        if env._arm_touching_shelf():
            continue
        ref.wait(-1., 8)
        info = ref.info
        gap, *margins = env._opening(info['payload_position'], info['payload_extent'])
        if ref.finished or env.arm_contact_steps or not (env.carried and .015 <= gap <= .12 and min(margins) >= .005):
            continue
        state = env.get_state()
        try:
            ref.place_from_entrance()
        except UnverifiedLayout:
            continue
        if ref.info['is_success']:
            return dict(physics=state['physics'].tolist(), target_action=state['task']['target_action'].tolist(),
                        proof_steps=env.steps - 8)
    return None


def compile_starts(source, target):
    content = source.read_bytes()
    catalog = json.loads(content)
    cases = catalog['splits']['train']
    env = ShelfStage2ClearInsertionEnv(stage=2, level=0, shelf_catalog=source,
                                      shelf_extra_height=catalog.get('shelf_extra_height', 0.),
                                      placement_hold_seconds=0., placement_allow_overhang=True)
    inside, outside = {}, {}
    try:
        for color in range(9):
            matching = [case for case in cases if case['color'] == color]
            for index, case in enumerate(matching):
                seed = 39_000 + 10*color + index
                if color not in inside:
                    states = verified_release_states(env, case, seed)
                    if states:
                        inside[color] = [dict(row['state'], proof_steps=row['proof_steps']) for row in states]
                if color not in outside:
                    state = outside_start(env, case, seed)
                    if state is not None:
                        outside[color] = [state]
                if color in inside and color in outside:
                    break
            print(f'color {color}: inside={len(inside.get(color, []))} outside={len(outside.get(color, []))}', flush=True)
    finally:
        env.close()
    if set(inside) != set(range(9)) or not {3, 4, 5} <= set(outside):
        raise RuntimeError('Missing verified releases or outside starts for the middle row')
    catalog.update(mixed_start_source=sha256(content).hexdigest(), mixed_inside=inside, mixed_outside=outside)
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(target, catalog)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    compile_starts(args.source, args.target)


if __name__ == '__main__':
    main()
