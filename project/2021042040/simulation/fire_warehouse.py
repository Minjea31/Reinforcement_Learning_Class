"""Warehouse firefighting with a dense rail grid and spreading fire fronts."""
import xml.etree.ElementTree as ET

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from simulation.fire_factory import first_rack_contact, rack_parts
from simulation.fire_layout import RAIL_LINES, ROOM_HEIGHT, rail_axes, rail_routes
from simulation.fire_suppression import CeilingFireNozzle, FIRE_REWARD, JET_WEIGHT, XML

ENV_ID = "WarehouseFireNozzle-v0"
WAREHOUSE_STAGES = ("dock", "aisles", "warehouse")
ROOM = np.array([10., 8.])
RAIL_END = ROOM - .45
LINES = 2 * RAIL_LINES
JUNCTIONS = np.array([(x, y) for x in LINES[0] for y in LINES[1]])
RAIL_POINTS = np.unique(np.vstack((JUNCTIONS,
    [(x, y) for x in np.linspace(-RAIL_END[0], RAIL_END[0], 49) for y in LINES[1]],
    [(x, y) for x in LINES[0] for y in np.linspace(-RAIL_END[1], RAIL_END[1], 39)])), axis=0)
RAY_FRACTIONS = np.linspace(0., 1., 25)[None, :, None]
STATION_RANGE = 3.5
SITES = np.array([(x, y) for x in np.linspace(-8., 8., 17) for y in np.linspace(-6.4, 6.4, 13)])
SLOTS = np.array([(x, y) for x in np.linspace(-7.8, 7.8, 5) for y in np.linspace(-5.9, 5.9, 5)])
FIRE_GROUPS = 5
OFFSETS = .60 * np.array(sorted([(x, y) for x in range(-3, 4) for y in range(-3, 4)
                                 if x*x + y*y <= 9], key=lambda p: (p[0]**2 + p[1]**2, p)))
RADII = np.linalg.norm(OFFSETS, axis=1)
NEIGHBORS = np.isclose(np.linalg.norm(OFFSETS[:, None] - OFFSETS, axis=2), .60)
THRESHOLDS = .52 + .08 * RADII / .60
IGNITION = .17
SECTORS = np.column_stack([RADII == 0,
    (OFFSETS[:, 0] > 0) & (OFFSETS[:, 0] >= abs(OFFSETS[:, 1])),
    (OFFSETS[:, 0] < 0) & (-OFFSETS[:, 0] >= abs(OFFSETS[:, 1])),
    OFFSETS[:, 1] > abs(OFFSETS[:, 0]), -OFFSETS[:, 1] > abs(OFFSETS[:, 0])]).astype(float)
SECTOR_VOLUME = SECTORS.sum(axis=0)
PALETTE = ("0.20 0.34 0.45 1", "0.40 0.49 0.56 1", "0.65 0.40 0.20 1",
           "0.43 0.48 0.33 1", "0.70 0.55 0.30 1", "0.33 0.52 0.55 1",
           "0.57 0.30 0.29 1", "0.63 0.57 0.36 1")

# Opposite orientations reuse the same dimensioned local parts.
BINS = [
    tuple(rack_parts(spec)) for spec in ((1.70, .46, 2.18), (2.22, .61, 2.64),
                                         (1.25, .42, 1.72), (1.92, .46, 2.34))
]
BINS += [
    ((0., 0., .07, .58, .65, .07, 4), (0., 0., .64, .49, .55, .50, 2),
     (.15, -.08, 1.41, .31, .42, .27, 7)),
    ((0., 0., .08, .78, .64, .08, 4), (0., 0., .68, .71, .56, .53, 6)),
    ((0., 0., .24, .82, .79, .24, 1), (0., 0., .97, .74, .72, .52, 5),
     (.22, 0., 1.66, .32, .49, .18, 1)),
    ((0., 0., .26, .63, .98, .26, 1), (-.10, .16, 1.17, .49, .57, .68, 5),
     (.21, -.57, .68, .23, .32, .18, 6)),
    ((0., 0., .38, .44, .95, .38, 6), (0., 0., 1.03, .39, .93, .27, 7)),
    ((0., 0., .115, .33, 1.13, .115, 1), (0., 0., 1.31, .087, 1.12, 1.16, 5)),
]
PARTS = tuple(map(np.array, BINS))


def warehouse_model():
    tree = ET.parse(XML).getroot()
    world = tree.find("worldbody")
    for geom in list(world.findall("geom")):
        world.remove(geom)

    def box(position, half, color, collider=False):
        element = ET.SubElement(world, "geom", type="box", pos=" ".join(map(str, position)),
                                size=" ".join(map(str, half)), rgba=color)
        if collider:
            element.set("class", "boundary")
        return element

    x, y = ROOM
    rx, ry = RAIL_END
    ET.SubElement(world, "geom", type="plane", size=f"{x} {y} .1", material="floor")
    for side in (-1, 1):
        box((0, side*y, .18), (x, .035, .18), ".39 .46 .51 1")
        box((side*x, 0, .18), (.035, y, .18), ".39 .46 .51 1")
        box((0, side*(y+.06), 1.6), (x+.1, .06, 1.7), "0 0 0 0", True)
        box((side*(x+.06), 0, 1.6), (.06, y+.1, 1.7), "0 0 0 0", True)
    box((0, 0, 3.3), (x+.08, y+.08, .08), "0 0 0 0", True)
    for i, line in enumerate(LINES[1]):
        box((0, line, 3.2), (rx+.08, .052, .052), ".67 .73 .79 1").set("name", f"warehouse_rail_x_{i}")
    for i, line in enumerate(LINES[0]):
        box((line, 0, 3.2), (.052, ry+.08, .052), ".67 .73 .79 1").set("name", f"warehouse_rail_y_{i}")
    for index, parts in enumerate(PARTS):
        body = ET.SubElement(world, "body", name=f"warehouse_obstacle_{index}", mocap="true",
                             pos=f"-24 {-28-index*4} 0")
        for px, py, pz, hx, hy, hz, color in parts:
            ET.SubElement(body, "geom", {"class": "boundary", "type": "box", "pos": f"{px} {py} {pz}",
                                        "size": f"{hx} {hy} {hz}", "rgba": PALETTE[int(color)]})
    return mujoco.MjModel.from_xml_string(ET.tostring(tree, encoding="unicode"))


class WarehouseFireEnv(CeilingFireNozzle):
    _fire_storage_size = FIRE_GROUPS
    room_limit = ROOM
    rail_limit = RAIL_END
    rail_lines = LINES
    capacity = 42.
    rate = 2.4
    horizon = 1200
    gamma = .997
    rail_speed = 3.2
    compact_flames = True
    missed_water_cost = .25

    def __init__(self, scenario="warehouse", render_mode=None):
        if scenario not in WAREHOUSE_STAGES:
            raise ValueError("Unknown warehouse scenario")
        super().__init__(scenario="mixed", render_mode=render_mode, model=warehouse_model())
        self.scenario = scenario
        self.obstacle_ids = [int(self.model.body(f"warehouse_obstacle_{i}").mocapid[0])
                             for i in range(len(PARTS))]
        self.camera.lookat[:] = [0, 0, 1.25]
        self.camera.distance = 25.6
        self.observation_space = spaces.Box(-1., 1., (38 + 5*len(PARTS) + 13*FIRE_GROUPS,), np.float32)

    @staticmethod
    def _world_pieces(kind, turn, center):
        pieces = PARTS[kind].copy()
        if turn:
            pieces[:, :2] = pieces[:, [1, 0]] * [-1., 1.]
            pieces[:, 3:5] = pieces[:, [4, 3]]
        pieces[:, :2] += center
        return pieces

    def _rebuild_boxes(self):
        self.boxes = (np.concatenate([self._world_pieces(kind, turn, [x, y]) for kind, turn, x, y in self.obstacles])
                      if self.obstacles else np.empty((0, 7)))
        self.footprints = []
        for kind, turn, x, y in self.obstacles:
            parts = self._world_pieces(kind, turn, [x, y])
            half = (abs(parts[:, :2] - [x, y]) + parts[:, 3:5]).max(axis=0)
            self.footprints.append((np.array([x, y]), half, float((parts[:, 2]+parts[:, 5]).max())))

    @staticmethod
    def _clear_positions(points, footprints, margin):
        valid = np.ones(len(points), dtype=bool)
        for center, half, _ in footprints:
            valid &= (abs(points - center) > half + margin).any(axis=1)
        return valid

    def _obstacle_candidates(self, count):
        return self.np_random.permutation(SLOTS), self.np_random.choice(len(PARTS), count, replace=False)

    def _make_obstacles(self, count, origin):
        locations, kinds = self._obstacle_candidates(count)
        used = []
        values = []
        for kind in kinds:
            for point in locations:
                if np.linalg.norm(point - origin) < (3.8 if self.scenario == "dock" else 1.75):
                    continue
                if any(np.linalg.norm(old - point) < 2.7 for old in used):
                    continue
                position = point + self.np_random.uniform(-.18, .18, 2)
                values.append((int(kind), int(self.np_random.integers(2)), *map(float, position)))
                used.append(point)
                break
        if len(values)!=count:
            raise ValueError("Could not place warehouse obstacles")
        return values

    def validation_options(self, episode):
        block = (episode - 1) // 3
        if self.scenario == "dock":
            return {"fire_count": 1, "obstacle_count": (episode % 2)}
        if self.scenario == "aisles":
            return {"fire_count": 1 + (episode - 1) % 3,
                    "obstacle_count": 0 if block % 2 == 0 else 2 + (block // 2) % 4}
        return {"fire_count": (1, 2, 3, 4, 5)[(episode - 1) % 5],
                "obstacle_count": 0 if (episode - 1) // 5 % 2 == 0 else (4, 7, 10)[(episode - 1) // 10]}

    def _initial_layout(self, options):
        if self.scenario == "dock":
            first = np.zeros(2)
            count, rack_count, radius = 1, int(self.np_random.random() < .35), .60
        elif self.scenario == "aisles":
            first = RAIL_POINTS[self.np_random.choice(np.flatnonzero((abs(RAIL_POINTS) < 2.9).all(axis=1)))]
            count = int(self.np_random.integers(1, 4))
            rack_count = int(self.np_random.integers(2, 6)) if self.np_random.random() < .6 else 0
            radius = 1.20
        else:
            first = JUNCTIONS[int(self.np_random.integers(len(JUNCTIONS)))]
            count = int(self.np_random.integers(1, 6))
            rack_count = int(self.np_random.integers(4, 11)) if self.np_random.random() < .65 else 0
            radius = 1.80
        return first, count, rack_count, radius

    def _initial_fires(self, first, radius, options):
        if self.scenario == "dock" and self.fire_count == 1:
            self.fire_xy[0] = first + self.np_random.uniform(-.45, .45, 2)
        else:
            candidates = SITES[self._clear_positions(SITES, self.footprints, .80)]
            if self.scenario == "aisles":
                candidates = candidates[np.linalg.norm(candidates - first, axis=1) <= 5.0]
            order = self.np_random.permutation(candidates)
            chosen = []
            for point in order:
                source = point + self.np_random.uniform(-.13, .13, 2)
                if (all(np.linalg.norm(source - prev) >= 2.25 * radius for prev in chosen)
                        and len(self._workable_stations(source))):
                    chosen.append(source)
                    if len(chosen)==self.fire_count:
                        break
            if len(chosen)!=self.fire_count:
                raise ValueError("Could not place the requested fires")
            self.fire_xy[:self.fire_count] = chosen

    def reset(self, *, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        options = options or {}
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self.water = self.capacity
        self.pressure = self.water_applied = self.missed_water = 0.
        self.layout = None
        self.hidden_fire = False
        first, count, rack_count, radius = self._initial_layout(options)
        self.fire_count = int(options.get("fire_count", count))
        rack_count = int(options.get("obstacle_count", rack_count))
        if not 1 <= self.fire_count <= self._fire_storage_size or not 0 <= rack_count <= len(PARTS):
            raise ValueError("Invalid warehouse placement counts")
        self.obstacles = self._make_obstacles(rack_count, first)
        self._rebuild_boxes()
        for kind, turn, x, y in self.obstacles:
            index = self.obstacle_ids[kind]
            self.data.mocap_pos[index] = [x, y, 0.]
            if turn:
                self.data.mocap_quat[index] = [2 ** -.5, 0., 0., 2 ** -.5]
        self.data.mocap_pos[0, :2] = first
        mujoco.mj_forward(self.model, self.data)
        self.fire_xy = np.zeros((self._fire_storage_size, 2))
        self._initial_fires(first, radius, options)
        self._prepare_fire_geometry()
        shape = (self._fire_storage_size, len(OFFSETS))
        self.intensity, self.heat = np.zeros(shape), np.zeros(shape)
        self.fuel = np.zeros(shape, dtype=bool)
        within = (abs(self.patch_xy) <= ROOM - .20).all(axis=2)
        outside = self._clear_positions(self.patch_xy.reshape(-1, 2), self.footprints, .16).reshape(shape)
        self.fuel[:self.fire_count] = (RADII <= radius + 1e-8) & within[:self.fire_count] & outside[:self.fire_count]
        self.fuel[:, 0] = False
        self.intensity[:self.fire_count, 0] = self.np_random.uniform(.58, .85, self.fire_count)
        self.target = self._next_target()
        self.potential = self._aim_potential()
        self.best_target_score = self.potential
        return self._observation(), self._info()

    def _visible(self, origins, destinations):
        paths = origins[:, None, :] + (destinations - origins)[:, None, :] * RAY_FRACTIONS
        mask = np.ones(len(paths), dtype=bool)
        for center, half, _ in self.footprints:
            mask &= (abs(paths - center) > half + .12).any(axis=2).all(axis=1)
        return mask

    def _workable_stations(self, source):
        x, y = np.clip(source, -RAIL_END, RAIL_END)
        projections = np.vstack((np.column_stack((np.full_like(LINES[1], x), LINES[1])),
                                 np.column_stack((LINES[0], np.full_like(LINES[0], y)))))
        points = np.vstack((projections, RAIL_POINTS))
        distance = np.linalg.norm(points - source, axis=1)
        order = np.argsort(distance)
        nearby = points[order[distance[order] <= STATION_RANGE]]
        return nearby[self._visible(nearby, source)][:5]

    def _prepare_fire_geometry(self):
        self.patch_xy = self.fire_xy[:, None] + OFFSETS
        self.stations = [self._workable_stations(source) for source in self.fire_xy[:self.fire_count]]

    def _next_target(self):
        rail = self.data.mocap_pos[0, :2]
        active = np.flatnonzero(self.intensity.any(axis=1))
        if not len(active):
            return 0
        return min(map(int, active), key=lambda index: rail_routes(rail, self.stations[index], self.rail_lines)[0].min())

    def _jet_speed(self, pressure):
        return 3.4 + 4.6 * pressure

    def _jet(self, pressure):
        origin, velocities, times, floor = super()._jet(pressure)
        hits = first_rack_contact(origin, velocities, -self.model.opt.gravity[2], self.boxes)
        return origin, velocities, np.minimum(times, hits), floor & (hits > times)

    def _aim_potential(self):
        active = self.intensity[self.target] > 0
        if not active.any():
            return 0.
        origin, velocities, times, _ = self._jet(.76)
        landing = origin[:2] + velocities[0, :2] * times[0]
        distance = np.linalg.norm(self.patch_xy[self.target, active] - landing, axis=1).min()
        rail = self.data.mocap_pos[0, :2]
        travel = rail_routes(rail, self.stations[self.target], self.rail_lines)[0].min()
        return float(-.58 * min(distance, 5.) - .55 * min(travel, 14.))

    @staticmethod
    def _spray_proximity(trajectory, patches):
        origin, velocities, times, floor = trajectory
        landing = origin[:2] + velocities[:, :2] * times[:, None]
        distance = np.linalg.norm(landing[:, None] - patches, axis=2)
        return np.maximum(0., 1 - distance / .96) * floor[:, None]

    def _wet_patches(self, water):
        self._apply_spray(water, self._jet(self.pressure))

    def _apply_spray(self, water, trajectory):
        proximity = self._spray_proximity(trajectory, self.patch_xy.reshape(-1, 2))
        proximity = proximity.reshape(len(JET_WEIGHT), *self.intensity.shape)
        active = proximity * (self.intensity > 0)
        active /= np.maximum(1., active.sum(axis=(1, 2), keepdims=True))
        hit = np.einsum("j,jab->ab", JET_WEIGHT, active)
        self.water_applied = float(np.clip(hit.sum(), 0., 1.) * water)
        self.intensity[:] = np.maximum(0., self.intensity - 1.65 * water * hit)
        damped = np.einsum("j,jab->ab", JET_WEIGHT, proximity)
        self.heat[:] = np.maximum(0., self.heat - water * .9 * damped * self.fuel)

    def _spread(self):
        self.heat += self.dt * (self.intensity @ NEIGHBORS) * self.fuel
        ignited = self.fuel & (self.heat >= THRESHOLDS)
        self.intensity[ignited] = IGNITION
        self.fuel[ignited] = False
        self.heat[ignited] = 0.
        self.newly_ignited = int(np.count_nonzero(ignited))
        return 0  # The warehouse uses its smaller patch intensity in the growth charge.

    def _observation(self):
        rail = self.data.mocap_pos[0, :2]
        rotation = self.data.site_xmat[self.tip].reshape(3, 3)
        edges = []
        for i, lines in enumerate(self.rail_lines):
            remain = lines - rail[i]
            ahead, behind = remain[remain > 1e-7], remain[remain < -1e-7]
            spacing = lines[1] - lines[0]
            edges.extend([float(min(ahead, default=spacing)) / spacing, float(-max(behind, default=-spacing)) / spacing])
        obstacles = np.zeros((len(PARTS),5))
        for i, (center, half, height) in enumerate(self.footprints):
            obstacles[i] = [*((center - rail) / (ROOM + RAIL_END)), *(half / ROOM), height / ROOM_HEIGHT]
        fire, objective = self._fire_observations(rail)
        return np.clip(np.concatenate([rail / RAIL_END, rail_axes(rail, LINES), edges,
            self.data.qpos / self.angle_limit, self.data.qvel / 20, self.data.ctrl / self.angle_limit,
            self.data.site_xpos[self.tip] / [*ROOM, ROOM_HEIGHT], -rotation[:, 2], rotation[:, 0],
            [self.water / self.capacity, 1 - self.step_count / self.horizon, self.pressure],
            obstacles.ravel(), fire.ravel(), objective]), -1., 1.).astype(np.float32)

    def _fire_observations(self, rail):
        fire = np.zeros((FIRE_GROUPS, 12))
        fire[:self.fire_count, :2] = (self.fire_xy[:self.fire_count] - rail) / (ROOM + RAIL_END)
        fire[:, 2:7] = self.intensity @ SECTORS / SECTOR_VOLUME
        fire[:, 7:12] = (self.heat / THRESHOLDS) @ SECTORS / SECTOR_VOLUME
        objective = np.zeros(FIRE_GROUPS)
        if self.intensity[self.target].any():
            objective[self.target] = 1.
        return fire, objective

    def _info(self, terms=None, reason=None):
        return dict(super()._info(terms, reason), obstructed=bool(self.obstacles),
                    rack_count=len(self.obstacles), missed_water=self.missed_water,
                    water_capacity=self.capacity, horizon_seconds=self.dt * self.horizon,
                    target_fire=self.target + 1)

    def step(self, action):
        before = int(self.intensity.any(axis=1).sum())
        self.water_applied = 0.
        prior_water = self.water
        obs, _, terminated, truncated, info = super().step(action)
        remaining = info["fires_remaining"]
        terms = info["reward_terms"]
        terms["aiming"] = 0.
        if remaining and not self.intensity[self.target].any():
            self.target = self._next_target()
            self.potential = self._aim_potential()
            self.best_target_score = self.potential
            obs = self._observation()
        elif not terminated:
            terms["aiming"] = max(0., self.potential - self.best_target_score)
            self.best_target_score = max(self.potential, self.best_target_score)
        used = prior_water - self.water
        missed = max(0., used - self.water_applied)
        self.missed_water += missed
        terms.update(water=-.025 * used, missed_water=-self.missed_water_cost * missed, time=-.004,
                     spread=-FIRE_REWARD * IGNITION * self.newly_ignited,
                     fire_out=6. * (before - remaining),
                     completion=32. if info["is_success"] else -8. if terminated else 0.)
        return obs, sum(terms.values()), terminated, truncated, self._info(terms, info["termination_reason"])

    def get_state(self):
        return dict(super().get_state(), obstacles=self.obstacles.copy(), target=self.target,
                    best_target_score=self.best_target_score,
                    missed_water=self.missed_water)

    def set_state(self, state):
        self.obstacles = state["obstacles"].copy()
        self.target = state["target"]
        self.best_target_score = state["best_target_score"]
        self.missed_water = state["missed_water"]
        self.water_applied = 0.
        self._rebuild_boxes()
        super().set_state(state)
        self._prepare_fire_geometry()

    def view_scene(self):
        return dict(super().view_scene(), racks=self.boxes.round(4).tolist(), compact_fire=True,
                    water_capacity=self.capacity, horizon_seconds=self.horizon * self.dt)


gym.register(ENV_ID, entry_point=WarehouseFireEnv)
