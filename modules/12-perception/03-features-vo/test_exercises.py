"""Tests for Lesson 12.3. Run:  pytest modules/12-perception/03-features-vo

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
    spec = importlib.util.spec_from_file_location(f"lesson_12_3_{name}", HERE / f"{name}.py")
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


def square_image():
    """A 60 x 80 image: 0 everywhere, 1 inside the square with corners (20, 15) and (49, 44) (x, y)."""
    img = np.zeros((60, 80))
    img[15:45, 20:50] = 1.0
    return img


def two_views(n=60, seed=0, noise=0.0, outliers=0):
    """Points 4-10 m in front of camera 1; camera 2 moved 1 m right and 0.3 m forward, turned 5 degrees."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-3, 3, n), rng.uniform(-1.5, 1.5, n), rng.uniform(4, 10, n)])
    R = sol.rodrigues([0.02, -0.09, 0.01])
    C2 = np.array([1.0, 0.0, 0.3])
    t = -R @ C2
    X2 = X @ R.T + t
    x1 = X[:, :2] / X[:, 2:] + rng.normal(0, noise, (n, 2))
    x2 = X2[:, :2] / X2[:, 2:] + rng.normal(0, noise, (n, 2))
    if outliers:
        x2[:outliers] = rng.uniform(-0.6, 0.6, (outliers, 2))
    return X, R, t / np.linalg.norm(t), x1, x2


def test_image_gradients():
    img = np.tile(np.arange(10.0) * 2, (8, 1))        # intensity rises 2 per pixel to the right
    Ix, Iy = call(ex.image_gradients, img)
    assert Ix.shape == img.shape
    assert np.allclose(Ix[2:-2, 2:-2], 2.0) and np.allclose(Iy, 0.0)
    Ix2, Iy2 = call(ex.image_gradients, img.T)
    assert np.allclose(Iy2[2:-2, 2:-2], 2.0) and np.allclose(Ix2, 0.0)


def test_structure_tensor():
    img = square_image()
    Ix, Iy = sol.image_gradients(img)
    Sxx, Sxy, Syy = call(ex.structure_tensor, Ix, Iy, 1.5)
    ref = sol.structure_tensor(Ix, Iy, 1.5)
    for a, b in zip((Sxx, Sxy, Syy), ref):
        assert np.allclose(a, b, atol=1e-12)
    # on the left edge, the gradient is horizontal: Sxx > 0, Syy ~ 0
    assert Sxx[30, 20] > 0.05 and abs(Syy[30, 20]) < 1e-6


def test_harris_response_classifies():
    R = call(ex.harris_response, square_image(), 1.5, 0.05)
    assert R[15, 20] > 0.001                          # a corner
    assert R[30, 20] < 0 and R[15, 35] < 0            # edges
    assert abs(R[5, 5]) < 1e-12 and abs(R[30, 35]) < 1e-12   # flat


def test_detect_corners_finds_the_four():
    R = sol.harris_response(square_image())
    pts = call(ex.detect_corners, R, 10, 3, 0.1)
    assert len(pts) == 4
    want = np.array([[20, 15], [49, 15], [20, 44], [49, 44]])
    for w in want:
        assert np.min(np.abs(pts - w).sum(1)) <= 2
    assert np.all(R[pts[:-1, 1], pts[:-1, 0]] >= R[pts[1:, 1], pts[1:, 0]])   # strongest first


def test_match_descriptors_ratio_and_mutual():
    rng = np.random.default_rng(1)
    D1 = rng.normal(size=(30, 16))
    perm = rng.permutation(30)
    D2 = D1[perm] + rng.normal(0, 0.05, (30, 16))
    m = call(ex.match_descriptors, D1, D2, 0.8, True)
    assert len(m) == 30 and np.all(perm[m[:, 1]] == m[:, 0])
    # an ambiguous descriptor (two near-identical candidates) fails the ratio test, passes without it
    D2b = np.vstack([D2, D2[0] + 0.01])
    i0 = perm[0]
    m_ratio = call(ex.match_descriptors, D1, D2b, 0.8, False)
    assert i0 not in m_ratio[:, 0]
    m_plain = call(ex.match_descriptors, D1, D2b, 1.0, False)
    assert i0 in m_plain[:, 0]


def test_eight_point_recovers_E():
    _, R, t, x1, x2 = two_views()
    E = call(ex.eight_point, x1, x2)
    s = np.linalg.svd(E)[1]
    assert abs(s[2]) < 1e-12 and np.isclose(np.linalg.norm(E), np.sqrt(2))
    assert np.allclose(s, [1, 1, 0], atol=1e-8)            # exact data: a true essential matrix
    _, _, _, n1, n2 = two_views(noise=0.0005, seed=3)
    En = call(ex.eight_point, n1, n2)
    assert abs(np.linalg.svd(En)[1][2]) < 1e-12              # noisy data: still rank 2
    Et = sol.skew(t) @ R
    Et = Et / np.linalg.norm(Et) * np.sqrt(2)
    assert min(np.abs(E - Et).max(), np.abs(E + Et).max()) < 1e-8


def test_sampson_distance():
    _, R, t, x1, x2 = two_views()
    E = sol.skew(t) @ R
    d = call(ex.sampson_distance, E, x1, x2)
    assert d.shape == (len(x1),) and np.all(d < 1e-12)
    x2b = x2.copy()
    x2b[:, 1] += 0.01                                  # move every point down by 0.01
    db = call(ex.sampson_distance, E, x1, x2b)
    assert np.all(db > 0) and np.all(db <= 0.0101)


def test_ransac_iterations():
    assert call(ex.ransac_iterations, 0.5, 8, 0.99) == 1177
    assert call(ex.ransac_iterations, 0.5, 5, 0.99) == 146
    assert call(ex.ransac_iterations, 0.9, 8, 0.99) == 9
    assert call(ex.ransac_iterations, 1.0, 8, 0.99) == 1


def test_ransac_essential_rejects_outliers():
    _, R, t, x1, x2 = two_views(n=100, noise=0.0005, outliers=30, seed=2)
    E, inl = call(ex.ransac_essential, x1, x2, 0.002, 300, np.random.default_rng(0))
    assert not inl[:30].any() and inl[30:].mean() > 0.95
    Rr, tr, _ = sol.recover_pose(E, x1[inl], x2[inl])
    assert np.degrees(np.arccos(np.clip((np.trace(Rr.T @ R) - 1) / 2, -1, 1))) < 0.5
    assert np.degrees(np.arccos(np.clip(tr @ t, -1, 1))) < 3


def test_decompose_essential_four():
    _, R, t, _, _ = two_views()
    cands = call(ex.decompose_essential, sol.skew(t) @ R)
    assert len(cands) == 4
    for Rc, tc in cands:
        assert np.isclose(np.linalg.det(Rc), 1) and np.isclose(np.linalg.norm(tc), 1)
    assert any(np.allclose(Rc, R, atol=1e-9) and np.allclose(tc, t, atol=1e-9) for Rc, tc in cands)


def test_triangulate():
    X, R, t, x1, x2 = two_views()
    s = np.linalg.norm(-R.T @ (t * 1))                  # the unit baseline: points come out scaled
    tt = R @ -np.array([1.0, 0.0, 0.3])
    Xh = call(ex.triangulate, R, tt, x1, x2)
    assert np.allclose(Xh, X, atol=1e-8)
    Xu = call(ex.triangulate, R, t, x1, x2)            # unit translation: the same scene, scaled down
    assert np.allclose(Xu * np.linalg.norm(tt), X, atol=1e-8) and s > 0


def test_recover_pose_picks_the_right_one():
    X, R, t, x1, x2 = two_views(noise=0.0003)
    E = sol.eight_point(x1, x2)
    Rr, tr, n = call(ex.recover_pose, E, x1, x2)
    assert n == len(x1)
    assert np.allclose(Rr, R, atol=2e-3) and tr @ t > 0.999


def test_chain_poses():
    # drive forward 1 m (camera z), turn left 90 deg about the camera's -y (up) axis, drive 2 m
    Ry = sol.rodrigues([0, -np.pi / 2, 0])
    steps = [(np.eye(3), np.array([0, 0, -1.0])), (Ry.T, np.zeros(3)), (np.eye(3), np.array([0, 0, -1.0]))]
    poses = call(ex.chain_poses, steps, [1.0, 1.0, 2.0])
    assert len(poses) == 4
    assert np.allclose(poses[1][1], [0, 0, 1])
    assert np.allclose(poses[3][1], [-2, 0, 1], atol=1e-12)
    assert np.allclose(poses[3][0], Ry, atol=1e-12)
