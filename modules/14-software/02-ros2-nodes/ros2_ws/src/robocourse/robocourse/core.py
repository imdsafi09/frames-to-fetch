"""The algorithms behind the robocourse nodes, with no ROS in sight.

Everything here takes and returns plain numbers, tuples and NumPy arrays, so it can be tested with pytest, reused
outside ROS, and read without knowing rclpy. The nodes (sim_node.py, odometry_node.py, ...) only translate between
ROS messages and these functions.

Conventions (REP 103): metres, radians, seconds; x forward, y left, angles counter-clockwise.
"""

from __future__ import annotations

import heapq
import math

import numpy as np


# ==========================================================================
# Message-shaped conversions
def yaw_to_quaternion(yaw):
    """The quaternion (x, y, z, w) of a rotation by yaw about the z axis."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


def quaternion_to_yaw(x, y, z, w):
    """The rotation about z of a quaternion (x, y, z, w), in (-pi, pi]. Works for any rotation: it is the yaw of the
    ZYX Euler angles."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def stamp_to_sec(sec, nanosec):
    """A builtin_interfaces/Time (sec, nanosec) as seconds."""
    return sec + nanosec * 1e-9


def sec_to_stamp(t):
    """Seconds as (sec, nanosec), with 0 <= nanosec < 1e9 (also for negative times)."""
    ns = int(round(t * 1e9))
    return ns // 1_000_000_000, ns % 1_000_000_000


# ==========================================================================
# Occupancy grids (nav_msgs/OccupancyGrid: row-major, cell (0, 0) at the origin, -1 unknown, 0-100 occupied %)
def grid_from_msg(width, height, data):
    """The grid as an int array of shape (height, width): row j, column i holds data[i + j * width]."""
    return np.asarray(data, dtype=int).reshape(height, width)


def world_to_grid(x, y, origin_x, origin_y, resolution):
    """The (column, row) of the cell containing the point (x, y), for a grid whose cell (0, 0) has its corner at
    the origin."""
    return int(math.floor((x - origin_x) / resolution)), int(math.floor((y - origin_y) / resolution))


def grid_to_world(i, j, origin_x, origin_y, resolution):
    """The centre of cell (column i, row j)."""
    return origin_x + (i + 0.5) * resolution, origin_y + (j + 0.5) * resolution


def inflate(grid, radius_cells, threshold=50):
    """Boolean (height, width): blocked where the robot's centre may not go, i.e. within radius_cells (Euclidean,
    in cells) of a cell with occupancy >= threshold. Unknown cells (-1) count as blocked."""
    occ = (grid >= threshold) | (grid < 0)
    out = occ.copy()
    r = int(math.ceil(radius_cells))
    H, W = grid.shape
    for dj in range(-r, r + 1):
        for di in range(-r, r + 1):
            if di * di + dj * dj > radius_cells * radius_cells or (di == 0 and dj == 0):
                continue
            src = occ[max(0, -dj):H - max(0, dj), max(0, -di):W - max(0, di)]
            out[max(0, dj):H - max(0, -dj), max(0, di):W - max(0, -di)] |= src
    return out


def astar(blocked, start, goal):
    """The shortest 8-connected path of cells from start to goal (each (column, row)) through cells that are not
    blocked; diagonal steps cost sqrt(2) and may not cut a blocked corner. Returns the list of cells, or [] if
    there is none."""
    H, W = blocked.shape
    if not (0 <= start[0] < W and 0 <= start[1] < H and 0 <= goal[0] < W and 0 <= goal[1] < H):
        return []
    if blocked[start[1], start[0]] or blocked[goal[1], goal[0]]:
        return []

    def h(c):
        dx, dy = abs(c[0] - goal[0]), abs(c[1] - goal[1])
        return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)

    g = {start: 0.0}
    came = {}
    openq = [(h(start), 0, start)]
    n = 0
    while openq:
        _, _, c = heapq.heappop(openq)
        if c == goal:
            path = [c]
            while c in came:
                c = came[c]
                path.append(c)
            return path[::-1]
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                nb = (c[0] + di, c[1] + dj)
                if not (0 <= nb[0] < W and 0 <= nb[1] < H) or blocked[nb[1], nb[0]]:
                    continue
                if di and dj and (blocked[c[1], c[0] + di] or blocked[c[1] + dj, c[0]]):
                    continue
                ng = g[c] + (math.sqrt(2) if di and dj else 1.0)
                if ng < g.get(nb, math.inf):
                    g[nb], came[nb] = ng, c
                    n += 1
                    heapq.heappush(openq, (ng + h(nb), n, nb))
    return []


# ==========================================================================
# Sensors and motion
def scan_to_points(angle_min, angle_increment, ranges, range_min, range_max):
    """The valid returns of a sensor_msgs/LaserScan as (N, 2) points in the sensor's frame. A range is valid if it
    is finite and within [range_min, range_max]; the k-th range is at angle angle_min + k * angle_increment."""
    r = np.asarray(ranges, float)
    a = angle_min + angle_increment * np.arange(len(r))
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    return np.column_stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])])


def diff_drive_odometry(pose, v_left, v_right, wheel_base, dt):
    """The pose (x, y, theta) after dt seconds with the wheels' rim speeds v_left, v_right (m/s), integrated exactly
    along the arc (Lesson 8.3): v = (vr + vl) / 2, omega = (vr - vl) / wheel_base."""
    x, y, th = pose
    v = 0.5 * (v_right + v_left)
    om = (v_right - v_left) / wheel_base
    if abs(om) < 1e-9:
        return x + v * dt * math.cos(th), y + v * dt * math.sin(th), th
    R = v / om
    th2 = th + om * dt
    return x + R * (math.sin(th2) - math.sin(th)), y - R * (math.cos(th2) - math.cos(th)), th2


def pure_pursuit_cmd(pose, path, lookahead, v_max, goal_tolerance=0.1, w_max=1.5):
    """Pure pursuit (Lesson 8.4) along a path of (x, y) points: aim at the first point at least lookahead ahead of
    the closest one (the last point if none), and turn on the arc through it. Slows down within lookahead of the
    end. Returns (v, omega, done); done once within goal_tolerance of the last point."""
    path = np.asarray(path, float)
    x, y, th = pose
    d_end = math.hypot(path[-1, 0] - x, path[-1, 1] - y)
    if d_end < goal_tolerance:
        return 0.0, 0.0, True
    d = np.hypot(path[:, 0] - x, path[:, 1] - y)
    i = int(np.argmin(d))
    j = i
    while j < len(path) - 1 and d[j] < lookahead:
        j += 1
    gx, gy = path[j]
    ly = -math.sin(th) * (gx - x) + math.cos(th) * (gy - y)
    L2 = max((gx - x) ** 2 + (gy - y) ** 2, 1e-9)
    v = v_max * min(1.0, d_end / lookahead)
    v = max(v, 0.1 * v_max)
    om = float(np.clip(2.0 * v * ly / L2, -w_max, w_max))
    return v, om, False


def raycast_grid(occ, origin_x, origin_y, resolution, x, y, angles, range_max, step=None):
    """Simulated lidar: for each angle (world frame), the distance from (x, y) to the first cell with occupancy
    >= 50 (inf if none within range_max), marched in steps of half a cell."""
    step = step or resolution / 2
    H, W = occ.shape
    out = np.full(len(angles), np.inf)
    ts = np.arange(step, range_max + step, step)
    for k, a in enumerate(angles):
        px = x + ts * math.cos(a)
        py = y + ts * math.sin(a)
        i = np.floor((px - origin_x) / resolution).astype(int)
        j = np.floor((py - origin_y) / resolution).astype(int)
        inside = (i >= 0) & (i < W) & (j >= 0) & (j < H)
        hit = np.zeros(len(ts), bool)
        hit[inside] = occ[j[inside], i[inside]] >= 50
        hit |= ~inside
        idx = np.argmax(hit) if hit.any() else -1
        if idx >= 0 and hit[idx]:
            out[k] = ts[idx]
    return out


def load_ascii_map(text):
    """A map drawn in text, top row first: '#' occupied (100), '.' free (0), '?' unknown (-1). Returns the
    (height, width) grid with row 0 at the bottom, as an OccupancyGrid stores it."""
    rows = [r for r in text.strip("\n").splitlines() if r.strip()]
    lut = {"#": 100, ".": 0, "?": -1}
    g = np.array([[lut[c] for c in r] for r in rows], dtype=int)
    return g[::-1]
