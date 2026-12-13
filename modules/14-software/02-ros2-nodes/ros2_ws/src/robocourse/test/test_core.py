"""Tests for the ROS-free core: run with plain pytest, or with colcon test in a ROS 2 workspace."""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robocourse import core  # noqa: E402


def test_quaternion_round_trip():
    for yaw in np.linspace(-3.1, 3.1, 13):
        assert math.isclose(core.quaternion_to_yaw(*core.yaw_to_quaternion(yaw)), yaw, abs_tol=1e-12)


def test_astar_goes_round_a_wall():
    blocked = np.zeros((10, 10), bool)
    blocked[0:8, 5] = True
    path = core.astar(blocked, (1, 1), (8, 1))
    assert path[0] == (1, 1) and path[-1] == (8, 1)
    assert all(not blocked[j, i] for i, j in path) and max(j for _, j in path) >= 8


def test_odometry_drives_a_circle():
    pose = (0.0, 0.0, 0.0)
    for _ in range(100):
        pose = core.diff_drive_odometry(pose, 0.4 * (1 - 0.15 / 1.0), 0.4 * (1 + 0.15 / 1.0), 0.3, 2 * math.pi * 1.0 / 0.4 / 100)
    assert np.allclose(pose[:2], (0.0, 0.0), atol=1e-9)


def test_the_map_loads():
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "maps", "room.txt")
    with open(path) as f:
        g = core.load_ascii_map(f.read())
    assert g.shape == (40, 60) and g[0].min() == 100 and g[1, 1] == 0