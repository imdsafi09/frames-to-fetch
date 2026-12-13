"""Tests for Lesson 12.2. Run:  pytest modules/12-perception/02-camera-calibration

By default these check YOUR exercises.py. Set ROBOCOURSE_CHECK_SOLUTIONS=1 to
check solutions.py instead (that's what CI does).
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
TARGET = "solutions" if os.environ.get("ROBOCOURSE_CHECK_SOLUTIONS") else "exercises"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"lesson_12_2_{name}", HERE / f"{name}.py")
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


K_TRUE = np.array([[520.0, 0.0, 325.0], [0.0, 515.0, 242.0], [0.0, 0.0, 1.0]])
DIST = (-0.25, 0.08)
BOARD = sol.make_board()


def views(n=8, seed=0):
    """n board poses, tilted up to about 40 degrees, 0.35-0.6 m away, spread over the image."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        R = sol.rodrigues(np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(-0.3, 0.3)]))
        z = rng.uniform(0.35, 0.6)
        t = np.array([rng.uniform(-0.08, 0.08), rng.uniform(-0.06, 0.06), z])
        out.append((R, t))
    return out


def test_normalize_points():
    x = np.random.default_rng(1).uniform([100, 50], [600, 400], (30, 2))
    xn, T = call(ex.normalize_points, x)
    assert np.allclose(xn.mean(0), 0)
    assert np.isclose(np.linalg.norm(xn, axis=1).mean(), np.sqrt(2))
    xh = np.hstack([x, np.ones((30, 1))]) @ T.T
    assert np.allclose(xh[:, :2] / xh[:, 2:], xn) and T.shape == (3, 3)
    X = np.random.default_rng(2).uniform(-1, 3, (20, 3))
    Xn, T3 = call(ex.normalize_points, X)
    assert T3.shape == (4, 4) and np.isclose(np.linalg.norm(Xn, axis=1).mean(), np.sqrt(3))


def rig():
    """Points on three faces of a cube corner, 0.8-1.2 m in front of a camera."""
    g = np.linspace(0, 0.2, 5)
    pts = [[a, b, 0] for a in g for b in g] + [[a, 0, c] for a in g for c in g[1:]] + [[0, b, c] for b in g[1:] for c in g[1:]]
    R = sol.rodrigues([2.2, 0.4, -0.5])
    t = np.array([-0.05, 0.05, 1.0])
    return np.array(pts, float), R, t


def test_rq():
    M = np.random.default_rng(3).normal(size=(3, 3))
    K, R = call(ex.rq, M)
    assert np.allclose(K @ R, M)
    assert np.allclose(np.tril(K, -1), 0) and np.all(np.diag(K) > 0)
    assert np.allclose(R @ R.T, np.eye(3))


def test_dlt_projection_and_decomposition():
    X, R, t = rig()
    P_true = K_TRUE @ np.hstack([R, t[:, None]])
    uvh = np.hstack([X, np.ones((len(X), 1))]) @ P_true.T
    uv = uvh[:, :2] / uvh[:, 2:]
    for norm in (True, False):
        P = call(ex.dlt_projection, X, uv, normalize=norm)
        assert P.shape == (3, 4) and np.isclose(np.linalg.norm(P[2, :3]), 1)
        assert np.allclose(np.abs(P), np.abs(P_true / np.linalg.norm(P_true[2, :3])), atol=1e-6)
    K, R2, t2 = call(ex.decompose_projection, -2.5 * P_true)
    assert np.allclose(K, K_TRUE) and np.allclose(R2, R) and np.allclose(t2, t)
    assert np.isclose(np.linalg.det(R2), 1)


def test_homography_dlt():
    R, t = views(1)[0]
    H_true = K_TRUE @ np.column_stack([R[:, 0], R[:, 1], t])
    uv = sol.project_board(K_TRUE, (), R, t, BOARD)
    H = call(ex.homography_dlt, BOARD, uv)
    assert np.allclose(H, H_true / H_true[2, 2], rtol=1e-6, atol=1e-6) and np.isclose(H[2, 2], 1)
    H4 = call(ex.homography_dlt, BOARD[[0, 8, 45, 53]], uv[[0, 8, 45, 53]])
    assert np.allclose(H4, H, atol=1e-6), "four points determine a homography"


def test_zhang_v():
    rng = np.random.default_rng(4)
    H = rng.normal(size=(3, 3))
    B = rng.normal(size=(3, 3)); B = B + B.T
    b = np.array([B[0, 0], B[0, 1], B[1, 1], B[0, 2], B[1, 2], B[2, 2]])
    for i, j in ((0, 1), (0, 0), (1, 1), (2, 0)):
        assert np.isclose(call(ex.zhang_v, H, i, j) @ b, H[:, i] @ B @ H[:, j])


def test_intrinsics_from_homographies():
    Hs = [sol.homography_dlt(BOARD, sol.project_board(K_TRUE, (), R, t, BOARD)) for R, t in views(4)]
    assert np.allclose(call(ex.intrinsics_from_homographies, Hs), K_TRUE, atol=1e-4)
    assert np.allclose(call(ex.intrinsics_from_homographies, Hs[:3], zero_skew=False), K_TRUE, atol=1e-4), "3 views suffice"
    assert np.allclose(call(ex.intrinsics_from_homographies, Hs[:2]), K_TRUE, atol=1e-4), "2, if the skew is known to be 0"


def test_extrinsics_from_homography():
    for R, t in views(3, seed=5):
        H = sol.homography_dlt(BOARD, sol.project_board(K_TRUE, (), R, t, BOARD))
        R2, t2 = call(ex.extrinsics_from_homography, K_TRUE, H)
        assert np.allclose(R2, R, atol=1e-6) and np.allclose(t2, t, atol=1e-8)
        assert np.isclose(np.linalg.det(R2), 1)
    R2, t2 = call(ex.extrinsics_from_homography, K_TRUE, -3 * H)
    assert np.allclose(t2, t, atol=1e-8), "H's sign is arbitrary: the board must end up in front"


def test_project_board():
    R, t = views(1, seed=6)[0]
    pin = call(ex.project_board, K_TRUE, (), R, t, BOARD)
    Xc = np.column_stack([BOARD, np.zeros(len(BOARD))]) @ R.T + t
    assert np.allclose(pin, (Xc @ K_TRUE.T)[:, :2] / Xc[:, 2:])
    x = Xc[:, :2] / Xc[:, 2:]
    r2 = (x ** 2).sum(1, keepdims=True)
    xd = x * (1 + DIST[0] * r2 + DIST[1] * r2 ** 2)
    assert np.allclose(call(ex.project_board, K_TRUE, DIST, R, t, BOARD), xd @ K_TRUE[:2, :2].T + K_TRUE[:2, 2])


def test_reprojection_rms():
    V = views(3)
    obs = [sol.project_board(K_TRUE, DIST, R, t, BOARD) for R, t in V]
    assert np.isclose(call(ex.reprojection_rms, K_TRUE, DIST, V, BOARD, obs), 0, atol=1e-9)
    assert np.isclose(call(ex.reprojection_rms, K_TRUE, DIST, V, BOARD, [o + [3.0, 4.0] for o in obs]), 5.0)


def test_refine_recovers_the_camera():
    rng = np.random.default_rng(7)
    V = views(8, seed=8)
    obs = [sol.project_board(K_TRUE, DIST, R, t, BOARD) + rng.normal(0, 0.2, (len(BOARD), 2)) for R, t in V]
    Hs = [sol.homography_dlt(BOARD, o) for o in obs]
    K0 = sol.intrinsics_from_homographies(Hs)
    P0 = [sol.extrinsics_from_homography(K0, H) for H in Hs]
    K, dist, poses, hist = call(ex.refine, K0, (0.0, 0.0), P0, BOARD, obs)
    assert hist[0] > 1.0, "the closed form, with no distortion, is pixels off"
    assert all(b <= a + 1e-12 for a, b in zip(hist, hist[1:])), "Levenberg-Marquardt never accepts a step that raises the error"
    assert 0.22 < hist[-1] < 0.30, "at the optimum, the RMS distance is about sqrt(2) x the noise per axis (0.2 px)"
    assert np.allclose(np.diag(K)[:2], [520, 515], atol=2.0) and np.allclose(K[:2, 2], [325, 242], atol=2.0)
    assert abs(dist[0] - DIST[0]) < 0.02 and len(poses) == 8
