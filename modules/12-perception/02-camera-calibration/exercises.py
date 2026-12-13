"""Lesson 12.2 exercises: camera calibration.

Fill in every function marked TODO, then run the tests:

    pytest modules/12-perception/02-camera-calibration

The helpers above exercise 1 (rotation vectors, a checkerboard) are given; you don't need to change them.
2 and 5 use 1; 4 uses 3; 7 uses 6; 10 uses 9; 11 uses 9 and the rotation-vector helpers.

Conventions
-----------
* As in Lesson 12.1: X_c = R X + t; the camera frame has x right, y down, z forward; pixel (0, 0) is the centre of
  the top-left pixel; K = [[fx, s, cx], [0, fy, cy], [0, 0, 1]].
* Distortion is radial only: dist = (k1, k2, ...) multiplies the normalized coordinates by 1 + k1 r^2 + k2 r^4 + ...
  An empty dist means a pinhole.
* A calibration board is flat: its points are (N, 2) coordinates (x, y) on its own plane z = 0, in metres.
* A pose is (R, t), the board's frame seen from the camera: board point (x, y, 0) is at R (x, y, 0) + t.
* observations is a list with one (N, 2) array of detected pixels per view, in the same order as the board's points.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# Given helpers (Lesson 1.3): rotation vectors
def rodrigues(w):
    """Rotation vector (3,) -> rotation matrix: a rotation by |w| about w / |w|."""
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def rodrigues_log(R):
    """Rotation matrix -> rotation vector (3,), for rotations by less than pi."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(c)
    if th < 1e-12:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th * v / (2 * np.sin(th))


def make_board(cols=9, rows=6, square=0.03):
    """The inner corners of a checkerboard, (cols * rows, 2), row by row, centred on the board's origin."""
    x, y = np.meshgrid((np.arange(cols) - (cols - 1) / 2) * square, (np.arange(rows) - (rows - 1) / 2) * square)
    return np.column_stack([x.ravel(), y.ravel()])


# ==========================================================================
# 1. Conditioning
def normalize_points(x):
    """Hartley normalization of (N, d) points: translate the centroid to the origin and scale so the mean distance
    from it is sqrt(d). Returns (x_normalized (N, d), T), with T the (d+1, d+1) matrix doing it to homogeneous points."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. The Direct Linear Transform for P
def dlt_projection(X, uv, normalize=True):
    """Estimate the 3 x 4 projection matrix from N >= 6 points X (N, 3), not all on one plane, and their pixels.

    Each point gives two rows of A p = 0 (p = P's 12 entries); p is A's right singular vector with the smallest
    singular value. With normalize, condition both point sets first (exercise 1) and undo it afterwards.
    Returns P scaled so that its third row's first three entries have norm 1.
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. RQ decomposition
def rq(M):
    """M (3 x 3) = K R with K upper triangular with a positive diagonal and R orthogonal. Returns (K, R).

    Use the QR decomposition of the flipped, transposed matrix: with E the exchange matrix (ones on the
    anti-diagonal), (E M)^T = Q' R', so M = E R'^T Q'^T, and E R'^T E is upper triangular."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Splitting P into K, R and t
def decompose_projection(P):
    """P = lambda K [R | t]  ->  (K with K[2, 2] = 1, R with det +1, t).

    P is only known up to scale, sign included: flip it if det(P[:, :3]) < 0, then RQ the left 3 x 3 block."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. The homography of a plane
def homography_dlt(xy, uv, normalize=True):
    """The 3 x 3 H with lambda (u, v, 1) = H (x, y, 1), from N >= 4 points on a plane and their pixels, by the DLT.
    Returns H scaled so that H[2, 2] = 1."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Zhang's constraint vectors
def zhang_v(H, i, j):
    """The 6-vector v_ij with h_i^T B h_j = v_ij . b, where h_i is H's column i and b = (B11, B12, B22, B13, B23, B33)
    holds the symmetric matrix B = K^-T K^-1."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Intrinsics in closed form
def intrinsics_from_homographies(Hs, zero_skew=True):
    """K from the homographies of n views of a plane (Zhang, 2000).

    H = lambda K [r1 r2 t], and r1, r2 are orthonormal, so h1^T B h2 = 0 and h1^T B h1 = h2^T B h2: two linear
    equations in b per view (exercise 6). Stack them, add the row (0, 1, 0, 0, 0, 0) if zero_skew, take the right
    singular vector with the smallest singular value, and read K off B with Zhang's formulas."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. Each view's pose
def extrinsics_from_homography(K, H):
    """The board's pose (R, t) from K and its homography: K^-1 H = lambda [r1 r2 t].

    Scale so that r1 has unit length, choose the sign that puts the board in front of the camera (t_z > 0),
    complete r3 = r1 x r2, and replace R by the nearest rotation (from its SVD: U V^T)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. The full camera model
def project_board(K, dist, R, t, board):
    """Pixels (N, 2) of the board's points (N, 2) seen in pose (R, t) through K with radial distortion dist."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 10. Reprojection error
def reprojection_rms(K, dist, poses, board, observations):
    """The root-mean-square distance (px) between every observed pixel and the pixel the model predicts for it,
    over all views: sqrt(mean of |uv_obs - uv_pred|^2)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 11. Refining everything together
def refine(K, dist, poses, board, observations, iters=30):
    """Levenberg-Marquardt over fx, fy, cx, cy (skew stays 0), the distortion coefficients and every view's pose
    (a rotation vector and t), minimizing the reprojection error.

    Use a numerical Jacobian (forward differences, step 1e-7 times max(1, |parameter|)). Start with damping 1e-3;
    after a step that lowers the sum of squares, accept it and divide the damping by 10; otherwise multiply it by 10.
    Returns (K, dist, poses, history), history being the RMS reprojection error before each iteration and at the end.
    """
    # TODO
    raise NotImplementedError
