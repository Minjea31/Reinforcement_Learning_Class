"""Factory racks with arm contacts and ballistic collisions against occupied shelves."""
import xml.etree.ElementTree as ET

import gymnasium as gym
import mujoco
import numpy as np

from simulation.fire_layout import RAIL_LINES, RAIL_LIMIT, ROOM_HEIGHT, ROOM_LIMIT
from simulation.fire_retarget import FireRetargetEnv, JUNCTIONS
from simulation.fire_suppression import FIRE_GRID, PATCH_OFFSETS, XML

ENV_ID = "FactoryFireNozzle-v0"
RACKS = ((1.70, .48, 2.10), (2.30, .64, 2.66), (1.25, .42, 1.72))
RACK_LOCATIONS = np.array([[-3.55, -1.68], [-3.55, 1.68], [3.55, -1.68], [3.55, 1.68],
                           [-2.35, -2.94], [-2.35, 2.94], [2.35, -2.94], [2.35, 2.94],
                           [0., -2.65], [0., 2.65]])
PALETTE = {0: "0.20 0.34 0.45 1", 1: "0.40 0.49 0.56 1", 2: "0.65 0.40 0.20 1",
           3: "0.43 0.48 0.33 1", 4: "0.70 0.55 0.30 1"}


def rack_parts(spec):
    width, depth, height = spec
    for x in (-depth / 2, depth / 2):
        for y in (-width / 2, width / 2):
            yield (x, y, height / 2, .033, .033, height / 2, 0)
    for level, fraction in enumerate((.10, .40, .70, .97)):
        z = fraction * height
        yield (0., 0., z, depth / 2, width / 2, .032, 1)
        if level < 3:
            bin_half_height = height * (.105 if level != 1 else .09)
            bin_width = width * (.33 if level != 1 else .25)
            offset = 0. if level == 0 else (-1) ** level * .09 * width
            yield (0., offset, z + .032 + bin_half_height,
                   depth / 2 - .045, bin_width, bin_half_height, 2 + level)


PARTS = tuple(tuple(rack_parts(spec)) for spec in RACKS)


def factory_model():
    source = ET.parse(XML).getroot()
    world = source.find("worldbody")
    for kind, components in enumerate(PARTS):
        rack = ET.SubElement(world, "body", name=f"storage_rack_{kind}", mocap="true",
                             pos=f"{-20 - 6 * kind} -20 0")
        for x, y, z, hx, hy, hz, color in components:
            ET.SubElement(rack, "geom", {"class": "boundary", "type": "box",
                                        "pos": f"{x} {y} {z}", "size": f"{hx} {hy} {hz}",
                                        "rgba": PALETTE[color]})
    return mujoco.MjModel.from_xml_string(ET.tostring(source, encoding="unicode"))


def first_rack_contact(origin, velocity, gravity, boxes):
    """First time each ray enters an occupied box along its ballistic trajectory."""
    if not len(boxes):
        return np.full(len(velocity), np.inf)
    center, half = boxes[:, :3], boxes[:, 3:6]
    direction = velocity[:, None, :2]
    moving = direction != 0
    shift = center[None, :, :2] - origin[:2]
    shape = (len(velocity), len(boxes), 2)
    low, high = np.full(shape, -np.inf), np.full(shape, np.inf)
    np.divide(shift - half[:, :2], direction, out=low, where=moving)
    np.divide(shift + half[:, :2], direction, out=high, where=moving)
    entry = np.maximum(0., np.minimum(low, high).max(axis=2))
    exit_time = np.maximum(low, high).min(axis=2)
    usable = (~((~moving) & (abs(shift) > half[:, :2])).any(axis=2)) & (entry <= exit_time)
    entry = np.where(usable, entry, 0.)
    vz = velocity[:, None, 2]
    at_entry = origin[2] + vz * entry - .5 * gravity * entry ** 2
    bottom, top = center[:, 2] - half[:, 2], center[:, 2] + half[:, 2]
    up_disc = vz ** 2 + 2 * gravity * (origin[2] - bottom)
    down_disc = vz ** 2 + 2 * gravity * (origin[2] - top)
    ascend = (vz - np.sqrt(np.maximum(0., up_disc))) / gravity
    descend = (vz + np.sqrt(np.maximum(0., down_disc))) / gravity
    hits_side = usable & (bottom <= at_entry) & (at_entry <= top)
    hits_bottom = usable & (up_disc >= 0.) & (ascend >= entry) & (ascend <= exit_time)
    hits_top = usable & (down_disc >= 0.) & (descend >= entry) & (descend <= exit_time)
    return np.minimum(np.where(hits_side, entry, np.inf),
                      np.minimum(np.where(hits_bottom, ascend, np.inf),
                                 np.where(hits_top, descend, np.inf))).min(axis=1)


class FactoryFireRetargetEnv(FireRetargetEnv):
    def __init__(self, warm_probability=0.):
        super().__init__(warm_probability=warm_probability, model=factory_model())
        self.rack_ids = [int(self.model.body(f"storage_rack_{kind}").mocapid[0])
                         for kind in range(len(RACKS))]
        self.observation_space = gym.spaces.Box(-1., 1., (103,), np.float32)
        self.racks, self.rack_boxes = [], np.empty((0, 7))
        self.factory_hidden = False

    @staticmethod
    def _rack_footprint(rack):
        kind, axis, x, y = rack
        w, d, h = RACKS[kind]
        return np.array([x, y]), np.array([d / 2 + .035, w / 2 + .035][::1 if axis == 0 else -1]), h

    def _position_racks(self):
        world_boxes = []
        for kind, axis, x, y in self.racks:
            pieces = np.array(PARTS[kind])
            if axis:
                pieces[:, :2] = pieces[:, [1, 0]] * [-1., 1.]
                pieces[:, 3:5] = pieces[:, [4, 3]]
            pieces[:, :2] += [x, y]
            world_boxes.extend(pieces)
        self.rack_boxes = np.asarray(world_boxes).reshape(-1, 7)

    def _reset_layout(self, seed, options):
        options = dict(options or {})
        explicit = "layout" in options
        layout = options.get("layout")
        self.racks, self.rack_boxes = [], np.empty((0, 7))
        self.factory_hidden = False
        super()._reset_layout(seed, dict(options, layout=None))
        if not explicit and self.np_random.random() < .55:
            layout = int(self.np_random.integers(4))
        if layout is None:
            return
        axis, direction = layout // 2, 2 * (layout % 2) - 1
        kinds = self.np_random.permutation(len(RACKS))[:int(self.np_random.integers(1, 4))]
        point = self.np_random.uniform(-.1, .1, 2)
        point[axis] = direction * self.np_random.uniform(1.44, 1.68)
        self.racks.append((int(kinds[0]), axis, *map(float, point)))
        for kind in kinds[1:]:
            for position in self.np_random.permutation(RACK_LOCATIONS):
                new = (int(kind), int(self.np_random.integers(2)), *map(float, position))
                center, half, _ = self._rack_footprint(new)
                if (np.any(abs(center) + half > ROOM_LIMIT - .15)
                    or any(not (abs(center - other) > half + extent + .32).any()
                           for other, extent, _ in map(self._rack_footprint, self.racks))):
                    continue
                self.racks.append(new)
                break
        self._position_racks()
        for kind, axis_, x, y in self.racks:
            index = self.rack_ids[kind]
            self.data.mocap_pos[index] = [x, y, 0.]
            if axis_:
                self.data.mocap_quat[index] = [2 ** -.5, 0., 0., 2 ** -.5]
        candidates = FIRE_GRID
        for center, half, _ in map(self._rack_footprint, self.racks):
            candidates = candidates[(abs(candidates - center) > half + .65).any(axis=1)]
        self.factory_hidden = bool(options.get("hidden_fire", self.np_random.random() < .75))
        start = int(self.factory_hidden)
        if start:
            center = np.array(point)
            center[axis] = direction * self.np_random.uniform(2.70, 3.05)
            center[1-axis] += self.np_random.uniform(-.19, .19)
            if any(not (abs(center - existing) > radius + .55).any()
                   for existing, radius, _ in map(self._rack_footprint, self.racks)):
                self.factory_hidden = False
                start = 0
            else:
                self.fire_xy[0] = center
                candidates = candidates[np.linalg.norm(candidates - center, axis=1) > 1.45]
        if self.fire_count > start:
            picks = self.np_random.choice(candidates, replace=False, size=self.fire_count - start)
            self.fire_xy[start:self.fire_count] = picks + self.np_random.uniform(-.06, .06, picks.shape)
        self.patch_xy = self.fire_xy[:, None] + PATCH_OFFSETS[None, :]
        mujoco.mj_forward(self.model, self.data)
        self.potential = self._aim_potential()

    def _stations(self):
        stations = []
        footprints = list(map(self._rack_footprint, self.racks))
        for target in self.fire_xy[:self.fire_count]:
            x, y = np.clip(target, -RAIL_LIMIT, RAIL_LIMIT)
            points = np.vstack([JUNCTIONS, [[x, line] for line in RAIL_LINES[1]],
                                [[line, y] for line in RAIL_LINES[0]]])
            visible = [point for point in points if all(
                (abs(np.linspace(point, target, 12) - center) > half).any(axis=1).all()
                for center, half, _ in footprints)]
            stations.append(np.asarray(visible or points.tolist()))
        return stations

    def _jet(self, pressure):
        start, velocity, duration, floor = super()._jet(pressure)
        hits = first_rack_contact(start, velocity, -self.model.opt.gravity[2], self.rack_boxes)
        return start, velocity, np.minimum(duration, hits), floor & (hits > duration)

    def _observation(self):
        observation = super()._observation()
        rail = self.data.mocap_pos[0, :2]
        racks = np.zeros((3, 6), dtype=np.float32)
        for row, (center, half, height) in enumerate(map(self._rack_footprint, self.racks)):
            racks[row] = [*((center - rail) / (ROOM_LIMIT + RAIL_LIMIT)), *(half / ROOM_LIMIT), height / ROOM_HEIGHT, 1.]
        observation[4:10] = racks[0]
        return np.concatenate((observation, racks[1:].ravel()))

    def _info(self, *args, **kwargs):
        return dict(super()._info(*args, **kwargs), obstructed=bool(self.racks),
                    hidden_fire=self.factory_hidden, rack_count=len(self.racks))

    def get_state(self):
        return dict(super().get_state(), racks=self.racks.copy(), factory_hidden=self.factory_hidden)

    def set_state(self, state):
        self.racks = state["racks"].copy()
        self.factory_hidden = state["factory_hidden"]
        self._position_racks()
        super().set_state(state)

    def view_scene(self):
        return dict(super().view_scene(), racks=self.rack_boxes.round(4).tolist())
