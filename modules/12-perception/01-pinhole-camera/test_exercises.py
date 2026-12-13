"""Tests for Lesson 12.1. Run:  pytest modules/12-perception/01-pinhole-camera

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
    spec = importlib.util.spec_from_file_location(f"lesson_12_1_{name}", HERE / f"{name}.py")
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


K = np.array([[500.0, 0.0, 319.5], [0.0, 500.0, 239.5], [0.0, 0.0, 1.0]])
# a camera 1 m above the ground at the origin, looking along world +x and pitched 20 degrees down
EYE = np.array([0.0, 0.0, 1.0])
TARGET_PT = np.array([math.cos(math.radians(20)), 0.0, 1.0 - math.sin(math.radians(20))])


def test_homogeneous_round_trip():
    x = np.array([[1.0, 2.0], [-3.0, 0.5]])
    xh = call(ex.to_homogeneous, x)
    assert xh.shape == (2, 3) and np.allclose(xh[:, 2], 1)
    assert np.allclose(call(ex.from_homogeneous, xh), x)
    assert np.allclose(call(ex.from_homogeneous, np.array([[4.0, 6.0, 2.0], [3.0, -3.0, -1.0]])), [[2, 3], [-3, 3]])


def test_intrinsics_from_sensor():
    Ks = call(ex.intrinsics_from_sensor, 4.0, 2.0, 1280, 720)
    assert np.allclose(Ks, [[2000, 0, 639.5], [0, 2000, 359.5], [0, 0, 1]])


def test_look_at_axes():
    R, t = call(ex.look_at, [0, 0, 0], [5, 0, 0])
    assert np.allclose(R @ R.T, np.eye(3)) and np.isclose(np.linalg.det(R), 1)
    assert np.allclose(R @ [5, 0, 0] + t, [0, 0, 5]), "a point straight ahead is on the optical axis"
    assert np.allclose(R @ [5, -1, 0] + t, [1, 0, 5]), "facing +x, world -y is to the right of the image"
    assert np.allclose(R @ [5, 0, 1] + t, [0, -1, 5]), "world up is up the image: negative camera y"
    R2, t2 = call(ex.look_at, [1, 2, 3], [4, 6, 3])
    assert np.allclose(-R2.T @ t2, [1, 2, 3]), "the camera centre is -R^T t"


def test_project():
    R, t = sol.look_at([0, 0, 0], [1, 0, 0])
    X = np.array([[4, 0, 0], [4, -1, 0.5], [-2, 0, 0]])     # ahead; right and up; behind
    uv, z = call(ex.project, K, R, t, X)
    assert np.allclose(z, [4, 4, -2])
    assert np.allclose(uv[0], [319.5, 239.5])
    assert np.allclose(uv[1], [319.5 + 125, 239.5 - 62.5])
    assert np.all(np.isnan(uv[2])), "points behind the camera have no pixel"


def test_projection_matrix_matches_project():
    R, t = sol.look_at(EYE, TARGET_PT)
    P = call(ex.projection_matrix, K, R, t)
    assert P.shape == (3, 4)
    X = np.random.default_rng(0).uniform([2, -3, 0], [10, 3, 2], (20, 3))
    uvw = sol.to_homogeneous(X) @ P.T
    assert np.allclose(uvw[:, :2] / uvw[:, 2:], sol.project(K, R, t, X)[0])
    assert np.allclose(uvw[:, 2], sol.project(K, R, t, X)[1]), "with K's last row (0, 0, 1), lambda is the depth"


def test_camera_center():
    R, t = sol.look_at([2.0, -1.0, 1.5], [6, 2, 0.5])
    P = sol.projection_matrix(K, R, t) * 3.7          # P is only defined up to scale
    assert np.allclose(call(ex.camera_center, P), [2.0, -1.0, 1.5])


def test_back_project():
    R, t = sol.look_at(EYE, TARGET_PT)
    uv = np.array([[319.5, 239.5], [10.0, 400.0], [600.0, 30.0]])
    C, d = call(ex.back_project, K, R, t, uv)
    assert np.allclose(C, EYE) and np.allclose(np.linalg.norm(d, axis=1), 1)
    assert np.allclose(d[0], TARGET_PT - EYE), "the principal point's ray is the optical axis"
    for s in (0.5, 3.0, 40.0):
        assert np.allclose(sol.project(K, R, t, C + s * d)[0], uv), "every point on the ray projects to its pixel"


def test_ground_intersection():
    R, t = sol.look_at(EYE, TARGET_PT)
    G = np.array([[3.0, 1.0, 0.0], [8.0, -2.0, 0.0], [1.5, 0.0, 0.0]])
    uv, _ = sol.project(K, R, t, G)
    assert np.allclose(call(ex.ground_intersection, K, R, t, uv), G)
    sky = call(ex.ground_intersection, K, R, t, np.array([[319.5, 0.0]]))   # top row: 20 deg down, but fov 51 deg
    assert np.all(np.isnan(sky)), "a ray above the horizon never meets the ground"
    tbl = call(ex.ground_intersection, K, R, t, uv[:1], z0=0.5)
    assert np.isclose(tbl[0, 2], 0.5) and np.allclose(sol.project(K, R, t, tbl)[0], uv[:1])


def test_vanishing_point():
    R, t = sol.look_at(EYE, TARGET_PT)
    d = np.array([1.0, 0.3, 0.0])
    vp = call(ex.vanishing_point, K, R, d)
    far = sol.project(K, R, t, np.array([[0, 2, 0]]) + 1e7 * d)[0][0]
    assert np.allclose(vp, far, atol=1e-3), "far along any line with direction d, its image reaches the vanishing point"
    # two parallel lines on the ground: their images meet at vp
    a = sol.project(K, R, t, np.array([[2, -1, 0], [6, 0.2, 0]]))[0]
    b = sol.project(K, R, t, np.array([[2, 1, 0], [6, 2.2, 0]]))[0]
    la, lb = np.cross(*sol.to_homogeneous(a)), np.cross(*sol.to_homogeneous(b))
    x = np.cross(la, lb)
    assert np.allclose(x[:2] / x[2], vp)
    assert np.all(np.isinf(call(ex.vanishing_point, K, np.eye(3), [1.0, 0.0, 0.0]))), "parallel to the image: no vanishing point"
    # a level camera's horizon: every horizontal direction vanishes on the row through the principal point
    Rl, _ = sol.look_at([0, 0, 1], [1, 0, 1])
    assert np.isclose(call(ex.vanishing_point, K, Rl, [1.0, -0.4, 0.0])[1], 239.5)


def test_field_of_view():
    Kq = np.array([[320.0, 0, 319.5], [0, 320.0, 239.5], [0, 0, 1]])
    h, v = call(ex.field_of_view, Kq, 640, 480)
    assert np.isclose(h, math.pi / 2), "half-width 320 px at focal length 320 px: 45 degrees each side"
    assert np.isclose(v, 2 * math.atan(240 / 320))
    Ko = np.array([[320.0, 0, 100.0], [0, 320.0, 239.5], [0, 0, 1]])
    assert np.isclose(call(ex.field_of_view, Ko, 640, 480)[0], math.atan(100.5 / 320) + math.atan(539.5 / 320))


def test_distort():
    x = np.array([[0.3, -0.4], [0.0, 0.0], [0.5, 0.1]])
    assert np.allclose(call(ex.distort, x, 0.0), x)
    assert np.allclose(call(ex.distort, x[:1], -0.2)[0], x[0] * (1 - 0.2 * 0.25)), "r^2 = 0.25"
    assert np.allclose(call(ex.distort, x[:1], 0.1, 0.05)[0], x[0] * (1 + 0.1 * 0.25 + 0.05 * 0.0625))
    xd = call(ex.distort, np.array([[0.2, 0.1]]), 0.0, 0.0, 0.01, -0.02)[0]
    assert np.allclose(xd, [0.2 + 2 * 0.01 * 0.02 - 0.02 * (0.05 + 0.08), 0.1 + 0.01 * (0.05 + 0.02) - 2 * 0.02 * 0.02])


def test_undistort_inverts_distort():
    g = np.linspace(-0.6, 0.6, 9)
    x = np.array([[a, b] for a in g for b in g])
    for coeffs in ((-0.25, 0.05, 0.0, 0.0), (0.1, 0.0, 0.002, -0.001)):
        xd = sol.distort(x, *coeffs)
        assert np.allclose(call(ex.undistort, xd, *coeffs), x, atol=1e-8)
