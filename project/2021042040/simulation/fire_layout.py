"""Geometry of the ceiling rail grid and the tall firefighting partition."""
from functools import lru_cache

import numpy as np


ROOM_LIMIT = np.array([5., 4.])
ROOM_HEIGHT = 3.2
RAIL_LIMIT = np.array([4.5, 3.5])
RAIL_LINES = np.array([[-3.2, 0., 3.2], [-2.65, 0., 2.65]])
WALL_OFFSET = 1.49
WALL_THICKNESS = .115
WALL_SPAN = 1.57
WALL_HEIGHT = 3.035


@lru_cache(maxsize=4)
def partition(layout):
    """Return the wall's normal axis, side, center, and horizontal half sizes."""
    axis, side = layout // 2, 2 * (layout % 2) - 1
    center = np.zeros(2)
    half = np.full(2, WALL_SPAN)
    center[axis] = side * WALL_OFFSET
    half[axis] = WALL_THICKNESS
    return axis, side, center, half


def rail_axes(position, lines=RAIL_LINES):
    """Each coordinate on a grid line permits travel along the other coordinate."""
    return (np.min(abs(lines - position[:, None]), axis=1) < 1e-7)[::-1]


def rail_move(position, command, distance, lines=RAIL_LINES, limits=RAIL_LIMIT):
    """Follow the occupied rail and stop at a junction before changing axes."""
    axes = rail_axes(position, lines)
    axis = int(abs(command[1]) > abs(command[0])) if axes.all() else int(axes[1])
    rejected = float(abs(command[1 - axis])) if not axes.all() else 0.
    arrival = position.copy()
    start = position[axis]
    target = np.clip(start + distance * command[axis], -limits[axis], limits[axis])
    crossings = lines[axis]
    crossed = crossings[(crossings - start) * (crossings - target) <= 0]
    junctions = crossed[abs(crossed - start) > 1e-7]
    arrival[axis] = junctions[np.argmin(abs(junctions - start))] if len(junctions) else target
    return arrival, rejected


def rail_routes(position, destinations, lines):
    """Shortest distances and first straight segments to points on the rail grid."""
    destinations = np.atleast_2d(destinations)
    delta = destinations - position
    distance = abs(delta).sum(axis=1)
    waypoints = np.broadcast_to(position, destinations.shape).copy()
    axes = rail_axes(position, lines)
    on_crossings = (abs(destinations[:, :, None] - lines) < 1e-7).any(axis=2)
    rows = np.arange(len(destinations))
    if axes.all():
        axis = np.where(on_crossings.all(axis=1), abs(delta).argmax(axis=1), (~on_crossings[:, 0]).astype(int))
        axis = np.where(abs(delta[rows, axis]) < 1e-7, 1 - axis, axis)
        waypoints[rows, axis] = destinations[rows, axis]
    else:
        axis = int(axes[1])
        waypoints[:, axis] = destinations[:, axis]
        parallel = (abs(delta[:, 1 - axis]) >= 1e-7) & ~on_crossings[:, axis]
        crossings = lines[axis]
        costs = abs(crossings - position[axis]) + abs(crossings - destinations[parallel, axis, None])
        best = costs.argmin(axis=1)
        distance[parallel] += costs[np.arange(len(best)), best] - abs(delta[parallel, axis])
        waypoints[parallel, axis] = crossings[best]
    return distance, waypoints


def reposition_distance(position, layout, axes):
    """Rail distance to the junction on the far side of the partition."""
    axis, side, _, _ = partition(layout)
    remaining = max(0., RAIL_LINES[axis, -1] - side * position[axis])
    if remaining and not axes[axis]:
        remaining += np.min(abs(RAIL_LINES[1-axis] - position[1-axis]))
    return float(remaining)


def partition_interval(position, velocity, layout):
    """Time interval within the horizontal footprint of the partition."""
    _, _, center, half = partition(layout)
    xy = np.asarray(velocity)[:, :2]
    moving = xy != 0
    offsets = center - position[:2]
    low = np.full_like(xy, -np.inf)
    high = np.full_like(xy, np.inf)
    np.divide(offsets - half, xy, out=low, where=moving)
    np.divide(offsets + half, xy, out=high, where=moving)
    entry = np.maximum(0., np.minimum(low, high).max(axis=1))
    exit_time = np.maximum(low, high).min(axis=1)
    misses = ((~moving) & (abs(offsets) > half)).any(axis=1)
    entry = np.where(~misses & (exit_time >= entry), entry, np.inf)
    return entry, exit_time


def partition_hit(position, velocity, gravity, layout):
    """Time a ballistic stream reaches the solid wall face or hits its top."""
    entry, exit_time = partition_interval(position, velocity, layout)
    vz = velocity[:, 2]
    finite_entry = np.where(np.isfinite(entry), entry, 0.)
    height = position[2] + vz * finite_entry - .5 * gravity * finite_entry ** 2
    discriminant = vz ** 2 + 2 * gravity * (position[2] - WALL_HEIGHT)
    descending = (vz + np.sqrt(np.maximum(0., discriminant))) / gravity
    hits_top = (discriminant >= 0.) & (entry <= descending) & (descending <= exit_time)
    return np.where(height <= WALL_HEIGHT, entry, np.where(hits_top, descending, np.inf))
