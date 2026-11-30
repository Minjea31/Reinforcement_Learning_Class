"""Score opposing payload contacts on the gripper pads."""

import mujoco
import numpy as np


CENTERED_GRIP_WEIGHT = 3.
CENTERED_PICKUP_SUFFIX = '_centered_pickup'


def payload_contacts(data, payload):
    for index, contact in enumerate(data.contact[:data.ncon]):
        if contact.geom1 == payload:
            yield index, contact.geom2, contact
        elif contact.geom2 == payload:
            yield index, contact.geom1, contact


def face_centering(model, data, geom, point, normal):
    rotation = data.geom_xmat[geom].reshape(3, 3)
    offset = rotation.T @ (point - data.geom_xpos[geom])
    offset[np.argmax(np.abs(rotation.T @ normal))] = 0.
    return float(np.clip(1. - np.max(np.abs(offset) / model.geom_size[geom]), 0., 1.))


def pad_depth(model, data, pad, point):
    # Both gripper models have the stem and palm on the positive local z side.
    axis = data.geom_xmat[pad].reshape(3, 3)[:, 2]
    half_depth = model.geom_size[pad, 2]
    depth = float(np.dot(point - data.geom_xpos[pad], axis) / half_depth)
    return float(np.clip((1. + depth) / 1.25, 0., 1.))


def grasp_quality(model, data, payload, pads, *, depth):
    forces = np.zeros(2)
    centers = np.zeros((2, 3))
    normals = np.zeros((2, 3))
    wrench = np.empty(6)
    for index, geom, contact in payload_contacts(data, payload):
        if geom not in pads:
            continue
        mujoco.mj_contactForce(model, data, index, wrench)
        normal_force = wrench[0]
        if normal_force <= .5:
            continue
        pad = pads.index(geom)
        direction = 1. if contact.geom1 == geom else -1.
        forces[pad] += normal_force
        centers[pad] += normal_force * contact.pos
        normals[pad] += direction * normal_force * contact.frame[:3]
    magnitude = np.linalg.norm(normals, axis=1)
    if np.any(forces <= 0.) or np.any(magnitude <= 1e-9):
        return 0.
    axes = normals / magnitude[:, None]
    opposing = float(np.clip(-np.dot(axes[0], axes[1]), 0., 1.))
    score = 1.
    for index, pad in enumerate(pads):
        center = centers[index] / forces[index]
        pad_score = (pad_depth(model, data, pad, center) if depth else
                     face_centering(model, data, pad, center, axes[index]))
        score = min(score, pad_score, face_centering(model, data, payload, center, axes[index]))
    return score * opposing
