"""Lesson 12.2 reference solutions: camera calibration.

Try exercises.py yourself first. These are here so you can check your work.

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
    x = np.asarray(x, float)
    d = x.shape[1]
    c = x.mean(0)
    s = np.sqrt(d) / np.linalg.norm(x - c, axis=1).mean()
    T = np.eye(d + 1)
    T[:d, :d] *= s
    T[:d, d] = -s * c
    return (x - c) * s, T


# --------------------------------------------------------------------------
# 2. The Direct Linear Transform for P
def dlt_projection(X, uv, normalize=True):
    """Estimate the 3 x 4 projection matrix from N >= 6 points X (N, 3), not all on one plane, and their pixels.

    Each point gives two rows of A p = 0 (p = P's 12 entries); p is A's right singular vector with the smallest
    singular value. With normalize, condition both point sets first (exercise 1) and undo it afterwards.
    Returns P scaled so that its third row's first three entries have norm 1.
    """
    X, uv = np.asarray(X, float), np.asarray(uv, float)
    T3 = np.eye(4); T2 = np.eye(3)
    if normalize:
        X, T3 = normalize_points(X)
        uv, T2 = normalize_points(uv)
    Xh = np.hstack([X, np.ones((len(X), 1))])
    A = np.zeros((2 * len(X), 12))
    A[0::2, 0:4] = Xh
    A[0::2, 8:12] = -uv[:, :1] * Xh
    A[1::2, 4:8] = Xh
    A[1::2, 8:12] = -uv[:, 1:] * Xh
    P = np.linalg.svd(A)[2][-1].reshape(3, 4)
    P = np.linalg.inv(T2) @ P @ T3
    return P / np.linalg.norm(P[2, :3])


# --------------------------------------------------------------------------
# 3. RQ decomposition
def rq(M):
    """M (3 x 3) = K R with K upper triangular with a positive diagonal and R orthogonal. Returns (K, R).

    Use the QR decomposition of the flipped, transposed matrix: with E the exchange matrix (ones on the
    anti-diagonal), (E M)^T = Q' R', so M = E R'^T Q'^T, and E R'^T E is upper triangular."""
    E = np.eye(3)[::-1]
    Q, R = np.linalg.qr((E @ M).T)
    K = E @ R.T @ E
    Rot = E @ Q.T
    D = np.diag(np.sign(np.diag(K)))
    return K @ D, D @ Rot


# --------------------------------------------------------------------------
# 4. Splitting P into K, R and t
def decompose_projection(P):
    """P = lambda K [R | t]  ->  (K with K[2, 2] = 1, R with det +1, t).

    P is only known up to scale, sign included: flip it if det(P[:, :3]) < 0, then RQ the left 3 x 3 block."""
    P = np.asarray(P, float)
    if np.linalg.det(P[:, :3]) < 0:
        P = -P
    K, R = rq(P[:, :3])
    t = np.linalg.solve(K, P[:, 3])
    return K / K[2, 2], R, t


# --------------------------------------------------------------------------
# 5. The homography of a plane
def homography_dlt(xy, uv, normalize=True):
    """The 3 x 3 H with lambda (u, v, 1) = H (x, y, 1), from N >= 4 points on a plane and their pixels, by the DLT.
    Returns H scaled so that H[2, 2] = 1."""
    xy, uv = np.asarray(xy, float), np.asarray(uv, float)
    T1 = np.eye(3); T2 = np.eye(3)
    if normalize:
        xy, T1 = normalize_points(xy)
        uv, T2 = normalize_points(uv)
    xh = np.hstack([xy, np.ones((len(xy), 1))])
    A = np.zeros((2 * len(xy), 9))
    A[0::2, 0:3] = xh
    A[0::2, 6:9] = -uv[:, :1] * xh
    A[1::2, 3:6] = xh
    A[1::2, 6:9] = -uv[:, 1:] * xh
    H = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.inv(T2) @ H @ T1
    return H / H[2, 2]


# --------------------------------------------------------------------------
# 6. Zhang's constraint vectors
def zhang_v(H, i, j):
    """The 6-vector v_ij with h_i^T B h_j = v_ij . b, where h_i is H's column i and b = (B11, B12, B22, B13, B23, B33)
    holds the symmetric matrix B = K^-T K^-1."""
    hi, hj = np.asarray(H)[:, i], np.asarray(H)[:, j]
    return np.array([hi[0] * hj[0], hi[0] * hj[1] + hi[1] * hj[0], hi[1] * hj[1],
                     hi[2] * hj[0] + hi[0] * hj[2], hi[2] * hj[1] + hi[1] * hj[2], hi[2] * hj[2]])


# --------------------------------------------------------------------------
# 7. Intrinsics in closed form
def intrinsics_from_homographies(Hs, zero_skew=True):
    """K from the homographies of n views of a plane (Zhang, 2000).

    H = lambda K [r1 r2 t], and r1, r2 are orthonormal, so h1^T B h2 = 0 and h1^T B h1 = h2^T B h2: two linear
    equations in b per view (exercise 6). Stack them, add the row (0, 1, 0, 0, 0, 0) if zero_skew, take the right
    singular vector with the smallest singular value, and read K off B with Zhang's formulas."""
    V = []
    for H in Hs:
        V.append(zhang_v(H, 0, 1))
        V.append(zhang_v(H, 0, 0) - zhang_v(H, 1, 1))
    if zero_skew:
        V.append(np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]) * 10.0)
    b = np.linalg.svd(np.array(V))[2][-1]
    if b[0] < 0:
        b = -b
    B11, B12, B22, B13, B23, B33 = b
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12 ** 2)
    lam = B33 - (B13 ** 2 + v0 * (B12 * B13 - B11 * B23)) / B11
    alpha = np.sqrt(lam / B11)
    beta = np.sqrt(lam * B11 / (B11 * B22 - B12 ** 2))
    gamma = -B12 * alpha ** 2 * beta / lam
    u0 = gamma * v0 / beta - B13 * alpha ** 2 / lam
    return np.array([[alpha, gamma, u0], [0.0, beta, v0], [0.0, 0.0, 1.0]])


# --------------------------------------------------------------------------
# 8. Each view's pose
def extrinsics_from_homography(K, H):
    """The board's pose (R, t) from K and its homography: K^-1 H = lambda [r1 r2 t].

    Scale so that r1 has unit length, choose the sign that puts the board in front of the camera (t_z > 0),
    complete r3 = r1 x r2, and replace R by the nearest rotation (from its SVD: U V^T)."""
    A = np.linalg.solve(K, H)
    lam = 1.0 / np.linalg.norm(A[:, 0])
    if A[2, 2] * lam < 0:
        lam = -lam
    r1, r2, t = lam * A[:, 0], lam * A[:, 1], lam * A[:, 2]
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return R, t


# --------------------------------------------------------------------------
# 9. The full camera model
def project_board(K, dist, R, t, board):
    """Pixels (N, 2) of the board's points (N, 2) seen in pose (R, t) through K with radial distortion dist."""
    Xc = np.column_stack([board, np.zeros(len(board))]) @ np.asarray(R).T + np.asarray(t)
    x = Xc[:, :2] / Xc[:, 2:]
    r2 = (x ** 2).sum(1, keepdims=True)
    f = np.ones_like(r2)
    for i, k in enumerate(dist):
        f = f + k * r2 ** (i + 1)
    x = x * f
    return x @ np.asarray(K)[:2, :2].T + np.asarray(K)[:2, 2]


# --------------------------------------------------------------------------
# 10. Reprojection error
def reprojection_rms(K, dist, poses, board, observations):
    """The root-mean-square distance (px) between every observed pixel and the pixel the model predicts for it,
    over all views: sqrt(mean of |uv_obs - uv_pred|^2)."""
    e = [project_board(K, dist, R, t, board) - obs for (R, t), obs in zip(poses, observations)]
    e = np.vstack(e)
    return float(np.sqrt((e ** 2).sum(1).mean()))


# --------------------------------------------------------------------------
# 11. Refining everything together
def refine(K, dist, poses, board, observations, iters=30):
    """Levenberg-Marquardt over fx, fy, cx, cy (skew stays 0), the distortion coefficients and every view's pose
    (a rotation vector and t), minimizing the reprojection error.

    Use a numerical Jacobian (forward differences, step 1e-7 times max(1, |parameter|)). Start with damping 1e-3;
    after a step that lowers the sum of squares, accept it and divide the damping by 10; otherwise multiply it by 10.
    Returns (K, dist, poses, history), history being the RMS reprojection error before each iteration and at the end.
    """
    nd = len(dist)

    def pack(K, dist, poses):
        p = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], *dist]
        for R, t in poses:
            p += [*rodrigues_log(R), *t]
        return np.array(p, float)

    def unpack(p):
        Kp = np.array([[p[0], 0.0, p[2]], [0.0, p[1], p[3]], [0.0, 0.0, 1.0]])
        d = tuple(p[4:4 + nd])
        ps = [(rodrigues(p[4 + nd + 6 * i: 7 + nd + 6 * i]), p[7 + nd + 6 * i: 10 + nd + 6 * i]) for i in range(len(poses))]
        return Kp, d, ps

    def resid(p):
        Kp, d, ps = unpack(p)
        return np.concatenate([(project_board(Kp, d, R, t, board) - o).ravel() for (R, t), o in zip(ps, observations)])

    p = pack(K, dist, poses)
    r = resid(p)
    cost = r @ r
    lam = 1e-3
    hist = [np.sqrt(cost / (len(r) / 2))]
    for _ in range(iters):
        J = np.empty((len(r), len(p)))
        for j in range(len(p)):
            h = 1e-7 * max(1.0, abs(p[j]))
            q = p.copy(); q[j] += h
            J[:, j] = (resid(q) - r) / h
        A, g = J.T @ J, J.T @ r
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A)), -g)
            r2 = resid(p + step)
            if r2 @ r2 < cost:
                p, r, cost = p + step, r2, r2 @ r2
                lam = max(lam / 10, 1e-12)
                break
            lam *= 10
            if lam > 1e12:
                break
        hist.append(np.sqrt(cost / (len(r) / 2)))
        if lam > 1e12 or (len(hist) > 2 and hist[-2] - hist[-1] < 1e-10):
            break
    Kp, d, ps = unpack(p)
    return Kp, d, ps, hist
