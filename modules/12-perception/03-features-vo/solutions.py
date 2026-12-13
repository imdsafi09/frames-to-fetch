"""Lesson 12.3 reference solutions: features, matching and visual odometry.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* Images are 2D float arrays indexed img[row, col]; a pixel position is (x, y) = (col, row).
* As in Lessons 12.1-12.2: the camera frame has x right, y down, z forward. Two-view geometry works in
  NORMALIZED image coordinates, x = K^-1 (u, v, 1) with the distortion removed: (N, 2) arrays.
* A relative pose (R, t) maps camera 1's frame to camera 2's: X2 = R X1 + t. Then x2^T E x1 = 0 with E = [t]x R.
* Translations recovered from images are unit vectors: one camera cannot measure the scale of the world.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# Given helpers
def rodrigues(w):
    """Rotation vector (3,) -> rotation matrix: a rotation by |w| about w / |w|."""
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


def skew(v):
    """The cross-product matrix: skew(a) @ b == np.cross(a, b)."""
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], float)


def correlate_separable(img, kx, ky):
    """Correlate img with the column kernel ky then the row kernel kx (odd lengths, centred), edges extended:
    out[r, c] = sum_i sum_j ky[i] kx[j] img[r + i - ry, c + j - rx]."""
    img = np.asarray(img, float)
    rx, ry = len(kx) // 2, len(ky) // 2
    p = np.pad(img, ((ry, ry), (0, 0)), mode="edge")
    out = sum(ky[i] * p[i:i + img.shape[0], :] for i in range(len(ky)))
    p = np.pad(out, ((0, 0), (rx, rx)), mode="edge")
    return sum(kx[j] * p[:, j:j + img.shape[1]] for j in range(len(kx)))


def gaussian_kernel(sigma):
    """A normalized 1D Gaussian, out to 3 sigma."""
    r = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-r, r + 1)
    g = np.exp(-0.5 * (x / sigma) ** 2)
    return g / g.sum()


# ==========================================================================
# 1. Image gradients
def image_gradients(img):
    """Sobel gradients (Ix, Iy), each the shape of img, in intensity per pixel.

    Ix: difference [-1, 0, 1] / 2 along rows, smoothed [1, 2, 1] / 4 down columns; Iy the other way round."""
    d = np.array([-1.0, 0.0, 1.0]) / 2
    s = np.array([1.0, 2.0, 1.0]) / 4
    return correlate_separable(img, d, s), correlate_separable(img, s, d)


# --------------------------------------------------------------------------
# 2. The structure tensor
def structure_tensor(Ix, Iy, sigma=1.5):
    """The Gaussian-weighted sums (Sxx, Sxy, Syy) of Ix^2, Ix Iy and Iy^2 around every pixel."""
    g = gaussian_kernel(sigma)
    return (correlate_separable(Ix * Ix, g, g), correlate_separable(Ix * Iy, g, g), correlate_separable(Iy * Iy, g, g))


# --------------------------------------------------------------------------
# 3. Harris
def harris_response(img, sigma=1.5, k=0.05):
    """R = det(S) - k trace(S)^2 for the structure tensor S at every pixel: large and positive at corners, negative
    along edges, near zero in flat regions."""
    Sxx, Sxy, Syy = structure_tensor(*image_gradients(img), sigma)
    return Sxx * Syy - Sxy ** 2 - k * (Sxx + Syy) ** 2


# --------------------------------------------------------------------------
# 4. Non-maximum suppression
def detect_corners(R, n_max=200, radius=3, rel_threshold=0.01):
    """The (x, y) pixel positions of the strongest local maxima of R, (M, 2) integers, strongest first.

    A pixel counts if it is the largest value in its (2 radius + 1)^2 window and above rel_threshold * max(R).
    At most n_max are returned. Pixels within radius of the border are ignored."""
    R = np.asarray(R, float)
    h, w = R.shape
    thr = rel_threshold * R.max()
    p = np.pad(R, radius, mode="constant", constant_values=-np.inf)
    mx = np.full_like(R, -np.inf)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            mx = np.maximum(mx, p[dy:dy + h, dx:dx + w])
    ok = (R >= mx) & (R > thr)
    ok[:radius, :] = ok[-radius:, :] = False
    ok[:, :radius] = ok[:, -radius:] = False
    ys, xs = np.nonzero(ok)
    order = np.argsort(-R[ys, xs])[:n_max]
    return np.column_stack([xs[order], ys[order]])


# --------------------------------------------------------------------------
# 5. Matching
def match_descriptors(D1, D2, ratio=0.8, mutual=True):
    """Match rows of D1 (N1, d) to rows of D2 (N2, d) by Euclidean distance. Returns (M, 2) index pairs (i, j).

    Keep a pair if j is i's nearest neighbour and the distance is below ratio times the second-nearest (Lowe's
    ratio test; ratio >= 1 disables it), and, if mutual, i is also j's nearest neighbour in D1."""
    D1, D2 = np.asarray(D1, float), np.asarray(D2, float)
    d = np.sqrt(np.maximum(((D1 ** 2).sum(1)[:, None] + (D2 ** 2).sum(1)[None, :] - 2 * D1 @ D2.T), 0))
    nn = np.argmin(d, 1)
    out = []
    for i, j in enumerate(nn):
        if ratio < 1 and d.shape[1] > 1:
            second = np.partition(d[i], 1)[1]
            if d[i, j] >= ratio * second:
                continue
        if mutual and np.argmin(d[:, j]) != i:
            continue
        out.append((i, j))
    return np.array(out, int).reshape(-1, 2)


# --------------------------------------------------------------------------
# 6. The eight-point algorithm
def eight_point(x1, x2):
    """The essential matrix from N >= 8 correspondences in normalized coordinates, (N, 2) each, with x2^T E x1 = 0.

    Hartley-normalize both sets, solve A e = 0 by the SVD (one row kron(x2h, x1h) per pair), undo the normalization,
    then force rank 2 by zeroing the smallest singular value. Scaled so the Frobenius norm is sqrt(2).

    (A true essential matrix also has its two non-zero singular values equal. Forcing that too fits noisy data
    noticeably worse when the field of view is narrow; decompose_essential only uses the singular vectors, so the
    rank-2 estimate is kept. The five-point algorithm imposes all the constraints exactly.)"""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)

    def norm(x):
        c = x.mean(0)
        s = np.sqrt(2) / np.linalg.norm(x - c, axis=1).mean()
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    T1, T2 = norm(x1), norm(x2)
    h1 = np.column_stack([x1, np.ones(len(x1))]) @ T1.T
    h2 = np.column_stack([x2, np.ones(len(x2))]) @ T2.T
    A = np.einsum("ni,nj->nij", h2, h1).reshape(len(x1), 9)
    F = np.linalg.svd(A)[2][-1].reshape(3, 3)
    E = T2.T @ F @ T1
    U, S, Vt = np.linalg.svd(E)
    E = U @ np.diag([S[0], S[1], 0.0]) @ Vt
    return E * np.sqrt(2) / np.linalg.norm(E)


# --------------------------------------------------------------------------
# 7. A geometric error
def sampson_distance(E, x1, x2):
    """The Sampson distance (N,) of each pair from satisfying x2^T E x1 = 0, in normalized-coordinate units.

    (x2^T E x1)^2 / ((E x1)_1^2 + (E x1)_2^2 + (E^T x2)_1^2 + (E^T x2)_2^2), square-rooted: to first order, how far
    the points must move to fit. Multiply by the focal length for pixels."""
    h1 = np.column_stack([x1, np.ones(len(x1))])
    h2 = np.column_stack([x2, np.ones(len(x2))])
    Ex1 = h1 @ E.T
    Etx2 = h2 @ E
    num = (h2 * Ex1).sum(1)
    den = Ex1[:, 0] ** 2 + Ex1[:, 1] ** 2 + Etx2[:, 0] ** 2 + Etx2[:, 1] ** 2
    return np.abs(num) / np.sqrt(den)


# --------------------------------------------------------------------------
# 8. How many RANSAC samples
def ransac_iterations(inlier_ratio, sample_size, confidence=0.99):
    """The number of random samples needed so that, with probability `confidence`, at least one is all inliers:
    ceil(log(1 - confidence) / log(1 - w^s)). At least 1."""
    p = inlier_ratio ** sample_size
    if p >= 1:
        return 1
    if p <= 0:
        return np.iinfo(np.int64).max
    return max(1, int(np.ceil(np.log(1 - confidence) / np.log(1 - p))))


# --------------------------------------------------------------------------
# 9. RANSAC
def ransac_essential(x1, x2, threshold, iters=500, rng=None):
    """Robustly estimate E from correspondences that include outliers. Returns (E, inliers (N,) bool).

    Repeat iters times: fit eight_point to 8 random pairs, count the pairs with Sampson distance < threshold, keep
    the best count. Finally refit eight_point to all the best inliers and recount."""
    rng = np.random.default_rng() if rng is None else rng
    n = len(x1)
    best = np.zeros(n, bool)
    for _ in range(iters):
        idx = rng.choice(n, 8, replace=False)
        E = eight_point(x1[idx], x2[idx])
        inl = sampson_distance(E, x1, x2) < threshold
        if inl.sum() > best.sum():
            best = inl
    E = eight_point(x1[best], x2[best])
    return E, sampson_distance(E, x1, x2) < threshold


# --------------------------------------------------------------------------
# 10. The four poses in E
def decompose_essential(E):
    """The four (R, t) with E proportional to [t]x R: R in {U W V^T, U W^T V^T}, t = +-u3, |t| = 1, det R = +1."""
    U, _, Vt = np.linalg.svd(E)
    if np.linalg.det(U) < 0:
        U = -U
    if np.linalg.det(Vt) < 0:
        Vt = -Vt
    W = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    t = U[:, 2]
    return [(U @ W @ Vt, t), (U @ W @ Vt, -t), (U @ W.T @ Vt, t), (U @ W.T @ Vt, -t)]


# --------------------------------------------------------------------------
# 11. Triangulation
def triangulate(R, t, x1, x2):
    """Points (N, 3) in camera 1's frame from normalized coordinates in two cameras, P1 = [I | 0], P2 = [R | t].

    Linear (DLT): for each pair, the 4 x 4 system [x p3 - p1; y p3 - p2] for both cameras, solved by the SVD."""
    P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = np.hstack([R, np.reshape(t, (3, 1))])
    out = np.empty((len(x1), 3))
    for i, (a, b) in enumerate(zip(x1, x2)):
        A = np.array([a[0] * P1[2] - P1[0], a[1] * P1[2] - P1[1], b[0] * P2[2] - P2[0], b[1] * P2[2] - P2[1]])
        X = np.linalg.svd(A)[2][-1]
        out[i] = X[:3] / X[3]
    return out


# --------------------------------------------------------------------------
# 12. Which of the four
def recover_pose(E, x1, x2):
    """The (R, t) among decompose_essential(E)'s four that puts the most triangulated points in front of both
    cameras (positive depth in each). Returns (R, t, n_in_front)."""
    best = None
    for R, t in decompose_essential(E):
        X1 = triangulate(R, t, x1, x2)
        X2 = X1 @ R.T + t
        n = int(((X1[:, 2] > 0) & (X2[:, 2] > 0)).sum())
        if best is None or n > best[2]:
            best = (R, t, n)
    return best


# --------------------------------------------------------------------------
# 13. Visual odometry: chaining
def chain_poses(rel, scales=None):
    """Camera poses in the world from frame-to-frame relative poses.

    rel[k] = (R, t) maps frame k to frame k+1 (X_{k+1} = R X_k + t), with t a unit vector; scales[k] is the length
    the step's translation really had (default 1). Frame 0 is the world. Returns a list of (R_wc, c) for frames
    0..len(rel): the camera's orientation in the world (columns are its axes) and its centre."""
    scales = np.ones(len(rel)) if scales is None else scales
    Rw, c = np.eye(3), np.zeros(3)
    out = [(Rw, c)]
    for (R, t), s in zip(rel, scales):
        # frame k+1's centre in frame k is -R^T t s; its axes in frame k are R^T's columns
        c = c + Rw @ (-R.T @ (np.asarray(t) * s))
        Rw = Rw @ R.T
        out.append((Rw, c))
    return out
