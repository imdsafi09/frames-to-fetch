"""Lesson 14.2 reference solutions: the code between ROS messages and the course's algorithms.

Try exercises.py yourself first. These are here so you can check your work.

These are the pieces of the robocourse package's core (ros2_ws/src/robocourse/robocourse/core.py) that every node
needs: turning message fields (quaternions, stamps, occupancy grids, laser scans, wheel speeds) into the numbers the
algorithms work with, and back. None of them imports ROS.

Conventions (REP 103): metres, radians, seconds; x forward, y left, angles counter-clockwise.
"""

from __future__ import annotations

import math

import numpy as np


# ==========================================================================
# Given helper
def stamp_to_sec(sec, nanosec):
    """A builtin_interfaces/Time (sec, nanosec) as seconds."""
    return sec + nanosec * 1e-9

# ==========================================================================
# 1. A rotation as a message wants it
def yaw_to_quaternion(yaw):
    """The quaternion (x, y, z, w) of a rotation by yaw about the z axis."""
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


# --------------------------------------------------------------------------
# 2. And back
def quaternion_to_yaw(x, y, z, w):
    """The rotation about z of a quaternion (x, y, z, w), in (-pi, pi]. Works for any rotation: it is the yaw of the
    ZYX Euler angles."""
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


# --------------------------------------------------------------------------
# 3. Time stamps
def sec_to_stamp(t):
    """Seconds as (sec, nanosec), with 0 <= nanosec < 1e9 (also for negative times)."""
    ns = int(round(t * 1e9))
    return ns // 1_000_000_000, ns % 1_000_000_000


# --------------------------------------------------------------------------
# 4. An occupancy grid from its message
def grid_from_msg(width, height, data):
    """The grid as an int array of shape (height, width): row j, column i holds data[i + j * width]."""
    return np.asarray(data, dtype=int).reshape(height, width)


# --------------------------------------------------------------------------
# 5. World to cell
def world_to_grid(x, y, origin_x, origin_y, resolution):
    """The (column, row) of the cell containing the point (x, y), for a grid whose cell (0, 0) has its corner at
    the origin."""
    return int(math.floor((x - origin_x) / resolution)), int(math.floor((y - origin_y) / resolution))


# --------------------------------------------------------------------------
# 6. Cell to world
def grid_to_world(i, j, origin_x, origin_y, resolution):
    """The centre of cell (column i, row j)."""
    return origin_x + (i + 0.5) * resolution, origin_y + (j + 0.5) * resolution


# --------------------------------------------------------------------------
# 7. Room for the robot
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


# --------------------------------------------------------------------------
# 8. A laser scan as points
def scan_to_points(angle_min, angle_increment, ranges, range_min, range_max):
    """The valid returns of a sensor_msgs/LaserScan as (N, 2) points in the sensor's frame. A range is valid if it
    is finite and within [range_min, range_max]; the k-th range is at angle angle_min + k * angle_increment."""
    r = np.asarray(ranges, float)
    a = angle_min + angle_increment * np.arange(len(r))
    ok = np.isfinite(r) & (r >= range_min) & (r <= range_max)
    return np.column_stack([r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])])


# --------------------------------------------------------------------------
# 9. Odometry from the wheels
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
