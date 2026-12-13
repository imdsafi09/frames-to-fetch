"""Lesson 14.2 exercises: the code between ROS messages and the course's algorithms.

Fill in every function marked TODO, then run the tests:

    pytest modules/14-software/02-ros2-nodes

The helper above exercise 1 (stamp_to_sec) is given; you don't need to change it.
The tests also use solutions.py to check results. When these pass, compare them with ros2_ws/src/robocourse/robocourse/core.py,
where the same functions serve the package's nodes.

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
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. And back
def quaternion_to_yaw(x, y, z, w):
    """The rotation about z of a quaternion (x, y, z, w), in (-pi, pi]. Works for any rotation: it is the yaw of the
    ZYX Euler angles."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Time stamps
def sec_to_stamp(t):
    """Seconds as (sec, nanosec), with 0 <= nanosec < 1e9 (also for negative times)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. An occupancy grid from its message
def grid_from_msg(width, height, data):
    """The grid as an int array of shape (height, width): row j, column i holds data[i + j * width]."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. World to cell
def world_to_grid(x, y, origin_x, origin_y, resolution):
    """The (column, row) of the cell containing the point (x, y), for a grid whose cell (0, 0) has its corner at
    the origin."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Cell to world
def grid_to_world(i, j, origin_x, origin_y, resolution):
    """The centre of cell (column i, row j)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Room for the robot
def inflate(grid, radius_cells, threshold=50):
    """Boolean (height, width): blocked where the robot's centre may not go, i.e. within radius_cells (Euclidean,
    in cells) of a cell with occupancy >= threshold. Unknown cells (-1) count as blocked."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. A laser scan as points
def scan_to_points(angle_min, angle_increment, ranges, range_min, range_max):
    """The valid returns of a sensor_msgs/LaserScan as (N, 2) points in the sensor's frame. A range is valid if it
    is finite and within [range_min, range_max]; the k-th range is at angle angle_min + k * angle_increment."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Odometry from the wheels
def diff_drive_odometry(pose, v_left, v_right, wheel_base, dt):
    """The pose (x, y, theta) after dt seconds with the wheels' rim speeds v_left, v_right (m/s), integrated exactly
    along the arc (Lesson 8.3): v = (vr + vl) / 2, omega = (vr - vl) / wheel_base."""
    # TODO
    raise NotImplementedError
