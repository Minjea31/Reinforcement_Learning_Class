"""Run upstream Mink IK in its own MuJoCo and Python environment."""

import json
import sys

import mink
import mujoco
import numpy as np


class ShelfIK:
    def __init__(self, xml):
        model = mujoco.MjModel.from_xml_path(xml)
        self.configuration = mink.Configuration(model)
        self.site = model.site('left_grasp').id
        arm = ('left_shoulder', 'left_elbow')
        self.dofs = [model.joint(name).dofadr.item() + i for name in arm for i in range(3)]
        frozen = sorted(set(range(model.nv)) - set(self.dofs))
        self.freeze = mink.DofFreezingTask(model=model, dof_indices=frozen)
        # The other joints are measured from physics and frozen during this solve.
        for name in ('left_finger_a_joint', 'left_finger_b_joint'):
            model.jnt_limited[model.joint(name).id] = 0
        links = ['left_upper_link', 'left_lower_link', 'left_elbow_shell', 'left_palm_geom']
        shelf = [f'shelf_{part}_{i}' for part in ('board', 'wall') for i in range(4)] + ['shelf_back']
        self.limits = [
            mink.ConfigurationLimit(model),
            mink.VelocityLimit(model, {name: [2.25] * 3 for name in arm}),
            mink.CollisionAvoidanceLimit(model, [(links, shelf)], gain=.3,
                                         minimum_distance_from_collisions=.004, collision_detection_distance=.025),
        ]
        self.position = mink.FrameTask('left_grasp', 'site', position_cost=1., orientation_cost=0.)
        self.direction = mink.AxisAlignTask('left_grasp', 'site', axis=(0., 1., 0.), cost=.15)

    def solve(self, qpos, action):
        self.configuration.update(np.asarray(qpos, dtype=float))
        translation, rotation = np.asarray(action, dtype=float).reshape(2, 3)
        frame = self.configuration.get_transform_frame_to_world(self.site, 'site')
        goal = frame.translation() + .006 * translation / max(1., np.linalg.norm(translation))
        self.position.set_target(mink.SE3.from_rotation_and_translation(frame.rotation(), goal))
        closing = self.configuration.data.site_xmat[self.site].reshape(3, 3)[:, 1].copy()
        angle = np.linalg.norm(rotation)
        if angle > 0.:
            quat = np.empty(4)
            mujoco.mju_axisAngle2Quat(quat, rotation / angle, .035 * min(1., angle))
            rotated = np.empty(3)
            mujoco.mju_rotVecQuat(rotated, closing, quat)
            closing = rotated
        self.direction.set_target(closing)
        dt = .02
        try:
            velocity = mink.solve_ik(self.configuration, [self.position, self.direction], dt, 'daqp',
                                     damping=.035**2, limits=self.limits, constraints=[self.freeze])
        except mink.NoSolutionFound:
            # Leave the previous joint target in place if the constraints conflict.
            return [0.] * len(self.dofs)
        return (velocity[self.dofs] * dt).tolist()


def main():
    solver = ShelfIK(sys.argv[1])
    print(json.dumps(dict(nq=solver.configuration.model.nq, dofs=solver.dofs)), flush=True)
    for line in sys.stdin:
        qpos, action = json.loads(line)
        print(json.dumps(solver.solve(qpos, action), allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
