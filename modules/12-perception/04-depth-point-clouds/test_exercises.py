"""Tests for Lesson 12.4. Run:  pytest modules/12-perception/04-depth-point-clouds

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
    spec = importlib.util.spec_from_file_location(f"lesson_12_4_{name}", HERE / f"{name}.py")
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


K = np.array([[400.0, 0, 159.5], [0, 400.0, 119.5], [0, 0, 1]])


def stereo_pair(d_true=6, seed=0):
    """A random texture, and the same texture shifted left by d_true px: a fronto-parallel wall."""
    rng = np.random.default_rng(seed)
    base = rng.random((40, 90))
    left = np.kron(base, np.ones((1, 1)))
    right = np.empty_like(left)
    right[:, :-d_true] = left[:, d_true:]
    right[:, -d_true:] = rng.random((40, d_true))
    return left, right


def box_cloud(seed=0):
    """A floor (z = 0, 1.2 m square) and a 0.3 m cube standing on it, sampled every ~2 cm, with 2 mm noise."""
    rng = np.random.default_rng(seed)
    g = np.arange(-0.6, 0.6, 0.02)
    X, Y = np.meshgrid(g, g)
    floor = np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])
    floor = floor[~((np.abs(floor[:, 0] - 0.2) < 0.15) & (np.abs(floor[:, 1]) < 0.15))]
    s = np.arange(0.05, 0.351, 0.02)
    A, Bm = np.meshgrid(s - 0.15, s)
    a, b = A.ravel(), Bm.ravel()
    faces = [np.column_stack([0.2 + a, np.full_like(a, -0.15), b]), np.column_stack([0.2 + a, np.full_like(a, 0.15), b]),
             np.column_stack([np.full_like(a, 0.05), a, b]), np.column_stack([np.full_like(a, 0.35), a, b]),
             np.column_stack([0.2 + a, Bm.T.ravel() - 0.2, np.full_like(a, 0.3)])]
    cube = np.vstack(faces)
    P = np.vstack([floor, cube]) + rng.normal(0, 0.002, (len(floor) + len(cube), 3))
    return P, len(floor)


def test_disparity_to_depth():
    Z = call(ex.disparity_to_depth, np.array([10.0, 20.0, 0.0, -1.0]), 400.0, 0.12)
    assert np.allclose(Z[:2], [4.8, 2.4]) and np.isnan(Z[2]) and np.isnan(Z[3])


def test_depth_std():
    s = call(ex.depth_std, np.array([1.0, 2.0, 4.0]), 400.0, 0.12, 0.25)
    assert np.allclose(s, [0.25 / 48, 1.0 / 48, 4.0 / 48])


def test_block_match_finds_the_shift():
    left, right = stereo_pair(6)
    disp, cost = call(ex.block_match, left, right, 12, 5)
    assert cost.shape == (40, 90, 13)
    assert np.mean(disp[5:-5, 20:-10] == 6) > 0.98
    # the cost at the true disparity is zero away from the borders
    assert np.allclose(cost[10:-10, 20:-10, 6], 0.0, atol=1e-12)


def test_subpixel_disparity():
    cost = np.zeros((1, 3, 5))
    cost[0, 0] = [4, 1, 0, 1, 4]                         # symmetric: stays at 2
    cost[0, 1] = [4, 2, 0, 0.5, 3]                       # tilted towards 3
    cost[0, 2] = [0, 1, 2, 3, 4]                         # minimum at the edge: unchanged
    out = call(ex.subpixel_disparity, cost, np.array([[2, 2, 0]]))
    assert np.isclose(out[0, 0], 2.0)
    assert np.isclose(out[0, 1], 2 + (2 - 0.5) / (2 * (2 + 0.5)))
    assert out[0, 2] == 0


def test_left_right_check():
    dl = np.full((2, 10), 3.0)
    dr = np.full((2, 10), 3.0)
    dr[0, 4] = 7.0                                       # the right image disagrees about left column 7
    ok = call(ex.left_right_check, dl, dr, 1.0)
    assert not ok[0, :3].any()                           # u - d outside the image
    assert ok[1, 3:].all() and not ok[0, 7] and ok[0, 6]


def test_tof_distance():
    d = call(ex.tof_distance, np.array([0.0, np.pi, 2 * np.pi * 0.999]), 20e6)
    r = sol.C_LIGHT / (2 * 20e6)
    assert np.allclose(d, [0.0, r / 2, 0.999 * r])


def test_tof_unwrap():
    f1, f2 = 20e6, 16e6
    r1, r2 = sol.C_LIGHT / (2 * f1), sol.C_LIGHT / (2 * f2)
    true = np.array([1.0, 8.0, 12.3, 30.0])
    d1, d2 = true % r1, true % r2
    got = call(ex.tof_unwrap, d1, d2, f1, f2, 37.0)
    assert np.allclose(got, true, atol=1e-6)


def test_depth_to_points():
    depth = np.full((240, 320), np.nan)
    depth[119, 159] = 2.0                                # (u, v) = (159, 119): just left of and above the centre
    depth[0, 319] = 4.0
    P = call(ex.depth_to_points, depth, K)
    assert P.shape == (2, 3)
    assert np.allclose(P[0], [4.0 * (319 - 159.5) / 400, 4.0 * (0 - 119.5) / 400, 4.0])
    assert np.allclose(P[1], [2.0 * -0.5 / 400, 2.0 * -0.5 / 400, 2.0])


def test_voxel_downsample():
    P = np.array([[0.01, 0.01, 0.01], [0.03, 0.03, 0.03], [0.11, 0.0, 0.0], [-0.01, 0.0, 0.0]])
    Q = call(ex.voxel_downsample, P, 0.1)
    assert len(Q) == 3
    rows = {tuple(np.round(q, 6)) for q in Q}
    assert (0.02, 0.02, 0.02) in rows and (0.11, 0.0, 0.0) in rows and (-0.01, 0.0, 0.0) in rows


def test_estimate_normals_floor_faces_sensor():
    P, nf = box_cloud()
    n = call(ex.estimate_normals, P[:nf], 10, (0.0, 0.0, 2.0))
    assert np.median(n[:, 2]) > 0.99 and (n[:, 2] > 0).all()
    n2 = call(ex.estimate_normals, P[:nf], 10, (0.0, 0.0, -2.0))
    assert (n2[:, 2] < 0).all()


def test_ransac_plane_finds_the_floor():
    P, nf = box_cloud()
    n, d, inl = call(ex.ransac_plane, P, 0.008, 200, np.random.default_rng(0))
    assert abs(abs(n[2]) - 1) < 1e-3 and abs(d) < 2e-3 and np.isclose(np.linalg.norm(n), 1)
    assert inl[:nf].mean() > 0.97 and inl[nf:].mean() < 0.15


def test_euclidean_clusters():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 0.02, (60, 3))
    b = rng.normal(0, 0.02, (40, 3)) + [1, 0, 0]
    c = rng.normal(0, 0.02, (5, 3)) + [0, 1, 0]
    P = np.vstack([a, b, c])
    cl = call(ex.euclidean_clusters, P, 0.08, 10)
    assert [len(x) for x in cl] == [60, 40]
    assert set(cl[0]) == set(range(60)) and set(cl[1]) == set(range(60, 100))


def test_kabsch():
    rng = np.random.default_rng(2)
    A = rng.normal(size=(30, 3))
    R = sol.rodrigues([0.3, -0.5, 0.8])
    t = np.array([0.5, -1.0, 2.0])
    Rh, th = call(ex.kabsch, A, A @ R.T + t)
    assert np.allclose(Rh, R) and np.allclose(th, t)
    # a mirror image: the best rotation, not a reflection
    Rm, _ = call(ex.kabsch, A, A * [1, 1, -1])
    assert np.isclose(np.linalg.det(Rm), 1.0)


def test_icp_point_to_plane():
    P, _ = box_cloud()
    dst = P
    nrm = sol.estimate_normals(dst, 10, (0.5, -1.0, 1.5))
    R = sol.rodrigues([0.03, -0.02, 0.12])
    t = np.array([0.04, -0.03, 0.02])
    src = (P - t) @ R                                     # so that R src + t = P
    Rh, th, hist = call(ex.icp_point_to_plane, src, dst, nrm, 30, 0.1)
    assert np.degrees(np.arccos(np.clip((np.trace(Rh.T @ R) - 1) / 2, -1, 1))) < 0.2
    assert np.linalg.norm(th - t) < 3e-3
    assert hist[-1] < 0.1 * hist[0]
