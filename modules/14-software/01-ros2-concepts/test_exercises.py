"""Tests for Lesson 14.1. Run:  pytest modules/14-software/01-ros2-concepts

By default these check YOUR exercises.py. Set ROBOCOURSE_CHECK_SOLUTIONS=1 to
check solutions.py instead (that's what CI does).
"""

import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
TARGET = "solutions" if os.environ.get("ROBOCOURSE_CHECK_SOLUTIONS") else "exercises"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"lesson_14_1_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)
sol = _load("solutions")


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


# map -> odom -> base_link -> laser, and base_link -> camera; a separate tree: world2
PARENTS = {"odom": "map", "base_link": "odom", "laser": "base_link", "camera": "base_link", "lost": "world2"}
TF = {"odom": sol.se2(1.0, 0.5, 0.1), "base_link": sol.se2(3.0, -1.0, 0.8), "laser": sol.se2(0.2, 0.0, 0.0),
      "camera": sol.se2(0.1, 0.05, math.pi / 2), "lost": sol.se2(0, 0, 0)}


def test_frame_path():
    up, down = call(ex.frame_path, PARENTS, "laser", "camera")
    assert up == ["laser", "base_link"] and down == ["base_link", "camera"]
    up, down = call(ex.frame_path, PARENTS, "laser", "map")
    assert up == ["laser", "base_link", "odom", "map"] and down == ["map"]
    up, down = call(ex.frame_path, PARENTS, "map", "camera")
    assert up == ["map"] and down == ["map", "odom", "base_link", "camera"]
    with pytest.raises(LookupError):
        call(ex.frame_path, PARENTS, "laser", "lost")


def test_lookup_transform():
    T_map_laser = TF["odom"] @ TF["base_link"] @ TF["laser"]
    assert np.allclose(call(ex.lookup_transform, PARENTS, TF, "map", "laser"), T_map_laser)
    assert np.allclose(call(ex.lookup_transform, PARENTS, TF, "laser", "map"), sol.se2_inverse(T_map_laser))
    T_cam_laser = sol.se2_inverse(TF["camera"]) @ TF["laser"]
    assert np.allclose(call(ex.lookup_transform, PARENTS, TF, "camera", "laser"), T_cam_laser)
    assert np.allclose(call(ex.lookup_transform, PARENTS, TF, "laser", "laser"), np.eye(3))


def test_interpolate_se2():
    p = call(ex.interpolate_se2, (0.0, 0.0, 0.0), (2.0, 4.0, 1.0), 0.25)
    assert np.allclose(p, (0.5, 1.0, 0.25))
    p = call(ex.interpolate_se2, (0.0, 0.0, 3.0), (0.0, 0.0, -3.0), 0.5)      # the short way, across pi
    assert np.isclose(abs(p[2]), math.pi, atol=1e-9)
    p = call(ex.interpolate_se2, (0.0, 0.0, 3.0), (0.0, 0.0, -3.0), 0.25)
    assert np.isclose(p[2], 3.0 + 0.25 * (2 * math.pi - 6.0))


def test_buffer_lookup():
    stamps = [0.0, 0.1, 0.2]
    poses = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.2), (1.0, 1.0, 0.4)]
    assert np.allclose(call(ex.buffer_lookup, stamps, poses, 0.05), (0.5, 0.0, 0.1))
    assert np.allclose(call(ex.buffer_lookup, stamps, poses, 0.2), (1.0, 1.0, 0.4))
    assert np.allclose(call(ex.buffer_lookup, stamps, poses, 0.15), (1.0, 0.5, 0.3))
    with pytest.raises(LookupError):
        call(ex.buffer_lookup, stamps, poses, 0.25)
    with pytest.raises(LookupError):
        call(ex.buffer_lookup, stamps, poses, -0.01)


def test_transform_points():
    T = sol.se2(1.0, 2.0, math.pi / 2)
    assert np.allclose(call(ex.transform_points, T, np.array([[1.0, 0.0], [0.0, 1.0]])), [[1.0, 3.0], [0.0, 2.0]])


def test_keep_last_push():
    q = []
    dropped = [call(ex.keep_last_push, q, m, 3) for m in range(5)]
    assert q == [2, 3, 4] and dropped == [None, None, None, 0, 1]


def test_executor_timeline():
    tl = call(ex.executor_timeline, [("control", 0.1, 0.01), ("planner", 0.5, 0.25)], 1.0)
    names = [r[0] for r in tl]
    assert names.count("control") == 10 and names.count("planner") == 2
    # control at 0 runs first; the planner starts at 0.01 and holds the thread until 0.26
    assert tl[0] == ("control", 0.0, 0.0, 0.01) and tl[1][0] == "planner" and np.isclose(tl[1][3], 0.26)
    assert np.isclose(tl[2][2], 0.26) and np.isclose(tl[2][1], 0.1)        # control@0.1 waited 0.16 s
    # nothing ever overlaps
    ends = 0.0
    for _, ready, start, finish in tl:
        assert start >= ready - 1e-12 and start >= ends - 1e-12
        ends = finish


def test_lateness():
    tl = sol.executor_timeline([("control", 0.1, 0.01), ("planner", 0.5, 0.25)], 1.0)
    late = call(ex.lateness, tl, "control")
    assert len(late) == 10 and np.isclose(late[0], 0) and np.isclose(late[1], 0.16) and np.isclose(late[2], 0.07)   # waits for control@0.1, which ends at 0.27
    assert np.all(late >= -1e-12)
