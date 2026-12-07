"""Gymnasium environment for a ceiling-mounted water nozzle."""
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from simulation.fire_layout import (
    RAIL_LIMIT, RAIL_LINES, ROOM_HEIGHT, ROOM_LIMIT, WALL_HEIGHT, partition,
    partition_hit, rail_axes, rail_move, reposition_distance,
)

ENV_ID = "CeilingFireNozzle-v2"
FIRE_VERSION = 3
SCENARIOS = ("near", "single", "mixed")
RATE = 1.2
CAPACITY = 12.
SUBSTEPS = 10
HORIZON = 400
GAMMA = .99
FAN = np.tan(np.deg2rad([[0, 0], [7, 0], [-7, 0], [0, 2.5], [0, -2.5]]))
JET_WEIGHT = np.array([.4, .15, .15, .15, .15])
PATCH_OFFSETS = .54 * np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]])
PATCH_COUNT = len(PATCH_OFFSETS)
PATCH_DISTANCE = np.linalg.norm(PATCH_OFFSETS[:, None] - PATCH_OFFSETS, axis=2)
HEAT_LINKS = np.where((PATCH_DISTANCE > 0) & (PATCH_DISTANCE < .8),
                      np.where(PATCH_DISTANCE < .6, 1., .42), 0.)
IGNITION_HEAT = np.array([1., 1.35, 1.8, 2.1, 2.45])
IGNITION_STRENGTH = .34
FIRE_REWARD = 8.
XML = Path(__file__).resolve().parents[1] / "models" / "ceiling_fire_nozzle.xml"
FIRE_GRID = np.array([(x, y) for x in np.linspace(-4.25, 4.25, 7)
                      for y in np.linspace(-3.25, 3.25, 5)])


class CeilingFireNozzle(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}
    room_limit = ROOM_LIMIT
    rail_limit = RAIL_LIMIT
    rail_lines = RAIL_LINES
    capacity = CAPACITY
    rate = RATE
    horizon = HORIZON
    rail_speed = 1.7
    gamma = GAMMA
    compact_flames = False

    def __init__(self, scenario="mixed", render_mode=None, model=None):
        if scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {SCENARIOS}")
        self.scenario = scenario
        self.render_mode = render_mode
        self.model = model if model is not None else mujoco.MjModel.from_xml_path(str(XML))
        self.data = mujoco.MjData(self.model)
        self.dt = self.model.opt.timestep * SUBSTEPS
        self.tip = self.model.site("nozzle_tip").id
        self.partition_mocap = self.model.body("partition").mocapid[0]
        self.view_bodies = [self.model.body(name).id for name in
                            ("carriage", "shoulder_x_frame", "elbow_x_frame")]
        self.angle_limit = self.model.actuator_ctrlrange[:, 1].copy()
        self.action_space = spaces.Box(-1., 1., (3 + self.model.nu,), np.float32)
        obs_size = 22 + 3 * self.model.nu + 3 * (2 + 3 * PATCH_COUNT)
        self.observation_space = spaces.Box(-1., 1., (obs_size,), np.float32)
        self.renderer = None
        self.camera = mujoco.MjvCamera()
        self.camera.lookat[:] = [0, 0, 1.]
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 14.2, 135, -36

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self.water = self.capacity
        self.pressure = 0.
        self.fire_xy = np.zeros((3, 2))
        self.intensity = np.zeros((3, PATCH_COUNT))
        self.heat = np.zeros_like(self.intensity)
        self.fuel = np.zeros_like(self.intensity, dtype=bool)
        options = options or {}
        explicit_layout = "layout" in options
        self.layout = options.get("layout")
        if not explicit_layout and self.scenario != "near" and self.np_random.random() < .5:
            self.layout = int(self.np_random.integers(4))
        if self.layout not in (None, 0, 1, 2, 3):
            raise ValueError("layout must select one of the four partition orientations")
        self.hidden_fire = False
        if self.layout is not None:
            axis, side, center, _ = partition(self.layout)
            self.data.mocap_pos[self.partition_mocap] = [*center, WALL_HEIGHT / 2]
            if axis:
                self.data.mocap_quat[self.partition_mocap] = [2 ** -.5, 0., 0., 2 ** -.5]
            self.hidden_fire = bool(options["hidden_fire"]) if "hidden_fire" in options else (
                explicit_layout or self.np_random.random() < .75
            )
        mujoco.mj_forward(self.model, self.data)
        count = options.get("fire_count")
        if count is None:
            count = 1
            if self.scenario == "mixed" and self.np_random.random() < .65:
                count = int(self.np_random.integers(2, 4))
        if count not in (1, 2, 3) or (self.scenario != "mixed" and count != 1):
            raise ValueError("Invalid fire count for this scenario")
        if self.scenario == "near" and self.layout is None:
            self.fire_xy[0] = self.np_random.uniform(-.52, .52, 2)
        else:
            candidates = FIRE_GRID
            start = int(self.hidden_fire)
            if self.layout is not None:
                _, _, center, half = partition(self.layout)
                candidates = FIRE_GRID[(abs(FIRE_GRID - center) > half + .75).any(axis=1)]
                if self.hidden_fire:
                    self.fire_xy[0, axis] = side * self.np_random.uniform(2.94, 3.10)
                    self.fire_xy[0, 1-axis] = self.np_random.uniform(-.10, .10)
                    candidates = candidates[np.linalg.norm(candidates - self.fire_xy[0], axis=1) > 1.5]
                else:
                    candidates = candidates[(side * candidates[:, axis] < .8) |
                                            (abs(candidates[:, 1-axis]) > half[1-axis] + .75)]
            if start < count:
                points = self.np_random.choice(candidates, size=count - start, replace=False)
                self.fire_xy[start:count] = points + self.np_random.uniform(-.09, .09, (count - start, 2))
        self.patch_xy = self.fire_xy[:, None] + PATCH_OFFSETS[None, :]
        self.intensity[:count, 0] = self.np_random.uniform(.6, 1., count)
        self.fuel[:count, 1:] = True
        self.fire_count = count
        self.potential = self._aim_potential()
        return self._observation(), self._info()

    def _jet(self, pressure):
        position = self.data.site_xpos[self.tip].copy()
        position[:2] = np.clip(position[:2], -self.room_limit + 1e-6, self.room_limit - 1e-6)
        rotation = self.data.site_xmat[self.tip].reshape(3, 3)
        directions = FAN @ rotation[:, :2].T - rotation[:, 2]
        speed = self._jet_speed(pressure)
        velocity = speed * directions / np.linalg.norm(directions, axis=1, keepdims=True)
        gravity = -self.model.opt.gravity[2]
        floor = (velocity[:, 2] + np.sqrt(velocity[:, 2] ** 2 + 2 * gravity * position[2])) / gravity
        ceiling_gap = max(0., ROOM_HEIGHT - position[2])
        ceiling_discriminant = velocity[:, 2] ** 2 - 2 * gravity * ceiling_gap
        ceiling = np.where((velocity[:, 2] > 0) & (ceiling_discriminant >= 0),
                           (velocity[:, 2] - np.sqrt(np.maximum(0., ceiling_discriminant))) / gravity, np.inf)
        with np.errstate(divide="ignore", invalid="ignore"):
            wall_xy = (np.copysign(self.room_limit, velocity[:, :2]) - position[:2]) / velocity[:, :2]
        duration = np.minimum(np.minimum(floor, np.min(wall_xy, axis=1)), ceiling)
        if self.layout is not None:
            duration = np.minimum(duration, partition_hit(position, velocity, gravity, self.layout))
        return position, velocity, duration, duration == floor

    def _jet_speed(self, pressure):
        return 3. + 4. * pressure

    def _aim_potential(self):
        active = self.intensity > 0
        if not active.any():
            return 0.
        position, velocity, duration, _ = self._jet(.8)
        landing = position[:2] + velocity[0, :2] * duration[0]
        nearest = np.linalg.norm(self.patch_xy[active] - landing, axis=1).min()
        route = 0.
        if self.hidden_fire and active[0].any():
            position = self.data.mocap_pos[0, :2]
            route = reposition_distance(position, self.layout, rail_axes(position))
        return float(-.85 * min(nearest, 4.) - .43 * min(route, 12.))

    def _observation(self):
        rail = self.data.mocap_pos[0, :2]
        rotation = self.data.site_xmat[self.tip].reshape(3, 3)
        fire_offsets = np.zeros_like(self.fire_xy)
        fire_offsets[:self.fire_count] = (self.fire_xy[:self.fire_count] - rail) / (ROOM_LIMIT + RAIL_LIMIT)
        fire_cells = np.stack((self.intensity, self.heat / IGNITION_HEAT, self.fuel), axis=2)
        fires = np.concatenate((fire_offsets, fire_cells.reshape(3, -1)), axis=1)
        obstacle = np.zeros(6)
        if self.layout is not None:
            _, _, center, half = partition(self.layout)
            obstacle[:] = [*((center - rail) / (ROOM_LIMIT + RAIL_LIMIT)), *(half / ROOM_LIMIT), WALL_HEIGHT / ROOM_HEIGHT, 1.]
        return np.clip(np.concatenate([
            rail / RAIL_LIMIT, rail_axes(rail), obstacle, self.data.qpos / self.angle_limit, self.data.qvel / 20,
            self.data.ctrl / self.angle_limit, self.data.site_xpos[self.tip] / [*ROOM_LIMIT, 3.2],
            -rotation[:, 2], rotation[:, 0],
            [self.water / CAPACITY, 1 - self.step_count / HORIZON, self.pressure],
            fires.ravel(),
        ]), -1., 1.).astype(np.float32)

    def _info(self, terms=None, reason=None):
        return dict(is_success=reason == "all_extinguished", termination_reason=reason,
                    step_count=self.step_count, fire_count=self.fire_count,
                    fires_remaining=int(np.count_nonzero(self.intensity.any(axis=1))),
                    burning_patches=int(np.count_nonzero(self.intensity)),
                    obstructed=self.layout is not None, hidden_fire=self.hidden_fire,
                    fire_intensity=float(self.intensity.sum()), water_remaining=float(self.water),
                    pressure=self.pressure, reward_terms=terms or {})

    def step(self, action):
        action = np.clip(np.asarray(action), -1., 1.)
        start = self.data.mocap_pos[0, :2].copy()
        arrival, wrong_rail = self._move_rail(start, action[:2])
        self.data.ctrl[:] = action[2:-1] * self.angle_limit
        for substep in range(1, SUBSTEPS + 1):
            self.data.mocap_pos[0, :2] = start + (arrival - start) * (substep / SUBSTEPS)
            mujoco.mj_step(self.model, self.data)
        self.data.mocap_pos[0, :2] = arrival
        mujoco.mj_forward(self.model, self.data)
        self.step_count += 1
        water = min(self.water, max(0., float(action[-1])) * self.rate * self.dt)
        before = self.intensity.sum()
        water = self._spray(water, before > 0.)
        reduction = before - self.intensity.sum()
        new_patches = self._spread()
        success = not self.intensity.any()
        empty = self.water <= 0
        terminated = bool(success or empty)
        truncated = not terminated and self.step_count >= self.horizon
        reason = "all_extinguished" if success else "out_of_water" if empty else "timeout" if truncated else None
        potential = 0. if terminated else self._aim_potential()
        terms = dict(extinguishing=float(FIRE_REWARD * reduction),
                     spread=-FIRE_REWARD * IGNITION_STRENGTH * new_patches,
                     aiming=self.gamma * potential - self.potential,
                     wrong_rail=-.045 * wrong_rail,
                     water=-.09 * water, time=-.009,
                     completion=18. if success else -5. if empty else 0.)
        self.potential = potential
        return self._observation(), sum(terms.values()), terminated, truncated, self._info(terms, reason)

    def _move_rail(self, start, command):
        return rail_move(start, command, self.dt * self.rail_speed, self.rail_lines, self.rail_limit)

    def _spray(self, water, fire_active):
        self.water -= water
        self.pressure = water / (self.rate * self.dt)
        if water and fire_active:
            self._wet_patches(water)
        return water

    def _wet_patches(self, water):
        position, velocity, duration, floor_hit = self._jet(self.pressure)
        landing = position[:2] + velocity[:, :2] * duration[:, None]
        distance = np.linalg.norm(landing[:, None, None] - self.patch_xy, axis=3)
        coverage = np.maximum(0., 1 - distance / .67)
        coverage *= (self.intensity > 0) & floor_hit[:, None, None]
        coverage /= np.maximum(1., coverage.sum(axis=(1, 2), keepdims=True))
        absorbed = 1.62 * water * np.einsum("j,jab->ab", JET_WEIGHT, coverage)
        self.intensity[:] = np.maximum(0., self.intensity - absorbed)

    def _spread(self):
        self.heat += self.dt * (self.intensity @ HEAT_LINKS) * self.fuel
        ignited = self.fuel & (self.heat >= IGNITION_HEAT)
        self.intensity[ignited] = IGNITION_STRENGTH
        self.fuel[ignited] = False
        self.heat[ignited] = 0.
        return int(np.count_nonzero(ignited))

    def get_state(self):
        physics = np.empty(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.model, self.data, physics, mujoco.mjtState.mjSTATE_INTEGRATION)
        return dict(physics=physics, fire_xy=self.fire_xy.copy(), intensity=self.intensity.copy(),
                    heat=self.heat.copy(), fuel=self.fuel.copy(), layout=self.layout, hidden_fire=self.hidden_fire,
                    fire_count=self.fire_count, water=self.water, step_count=self.step_count,
                    pressure=self.pressure, potential=self.potential, scenario=self.scenario,
                    rng=self.np_random.bit_generator.state)

    def set_state(self, state):
        mujoco.mj_setState(self.model, self.data, state["physics"], mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)
        for name in ("fire_count", "water", "step_count", "pressure", "potential", "scenario", "layout", "hidden_fire"):
            setattr(self, name, state[name])
        self.fire_xy = state["fire_xy"].copy()
        self.patch_xy = self.fire_xy[:, None] + PATCH_OFFSETS[None, :]
        self.intensity = state["intensity"].copy()
        self.heat = state["heat"].copy()
        self.fuel = state["fuel"].copy()
        self.np_random.bit_generator.state = state["rng"]

    def _water_paths(self):
        if not self.pressure:
            return []
        position, velocity, duration, _ = self._jet(self.pressure)
        paths = []
        for index in (0, 1, 2):
            times = np.linspace(0., duration[index], 10)
            path = position + times[:, None] * velocity[index]
            path[:, 2] += .5 * self.model.opt.gravity[2] * times ** 2
            paths.append(path)
        return paths

    def view_scene(self):
        """World-space positions for the independently controlled web camera."""
        burning = self.intensity > 0
        joints = np.vstack([self.data.xpos[self.view_bodies], self.data.site_xpos[self.tip]])
        obstacles = []
        if self.layout is not None:
            _, _, center, half = partition(self.layout)
            obstacles = [[*center, *half, WALL_HEIGHT]]
        return dict(room=self.room_limit.tolist(), rail=self.rail_limit.tolist(), rail_lines=self.rail_lines.tolist(),
                    obstacles=obstacles, time=round(self.data.time, 3),
                    arm=joints.round(4).tolist(),
                    fan_axis=self.data.site_xmat[self.tip].reshape(3, 3)[:, 0].round(4).tolist(),
                    fires=np.column_stack((self.patch_xy[burning], self.intensity[burning])).round(4).tolist(),
                    water=[path.round(4).tolist() for path in self._water_paths()])

    def draw(self, scene):
        for group, cell in zip(*np.nonzero(self.intensity)):
            x, y = self.patch_xy[group, cell]
            scale = np.sqrt(self.intensity[group, cell])
            phase = self.data.time * 14 + group * 1.9 + cell * 2.3
            for index, color in enumerate(([.98, .18, .018, .92], [1., .4, .023, .96], [1., .75, .09, .98])):
                if self.compact_flames and index == 1:
                    continue
                angle = phase * .22 + index * 2.4
                dx, dy = np.cos(angle), np.sin(angle)
                flicker = 1 + .18 * np.sin(phase + 2 * index)
                height = (.38 - .068 * index) * scale * flicker
                pos = [x + .095 * scale * dx, y + .095 * scale * dy, height + .008]
                self._plume(scene, pos, [.113 * scale, .087 * scale, height], color,
                            [.28 * dx, .28 * dy, 1.], emission=.65)
                if index < 2 and not self.compact_flames:
                    tip = [pos[0] + .057 * dx, pos[1] + .057 * dy, 1.82 * height]
                    self._plume(scene, tip, [.057 * scale, .047 * scale, height * .52], color,
                                [.42 * dx, .42 * dy, 1.], emission=.55)
            for index in range(0 if self.compact_flames and scale < .65 else 2):
                drift = (self.data.time * .8 + index * .49 + cell * .18) % 1
                self._plume(scene, [x + .23 * drift, y + .1 * drift, scale * (.75 + .75 * drift)],
                            [scale * (.12 + .17 * drift)] * 3, [.19, .15, .13, .24 * (1 - drift)],
                            [.25, .1, 1.])
                self._plume(scene, [x + .27 * drift, y + .1 * np.cos(phase + index), scale * (.55 + .52 * drift)],
                            [.013, .013, .031], [1., .52, .035, 1. - drift * .7], [.28, 0., 1.], emission=.85)
        for index, path in enumerate(self._water_paths()):
            for start, end in zip(path[:-1], path[1:]):
                geom = self._geom(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, [0., 0., 0.],
                                  [0., 0., 0.], [.31, .71, 1., .86 if index == 0 else .52])
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                     .01 + .013 * self.pressure, start, end)

    def _plume(self, scene, position, size, color, axis, emission=0.):
        geom = self._geom(scene, mujoco.mjtGeom.mjGEOM_ELLIPSOID, size, position, color)
        forward = np.asarray(axis)
        forward = forward / np.linalg.norm(forward)
        side = np.array([1., 0., -axis[0]])
        side /= np.linalg.norm(side)
        geom.mat[:] = np.column_stack((side, np.cross(forward, side), forward))
        geom.emission = emission

    @staticmethod
    def _geom(scene, kind, size, position, color):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, np.asarray(size), np.asarray(position), np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
        scene.ngeom += 1
        return geom

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=500, width=800)
        self.renderer.update_scene(self.data, camera=self.camera)
        self.draw(self.renderer.scene)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


gym.register(ENV_ID, entry_point=CeilingFireNozzle)
