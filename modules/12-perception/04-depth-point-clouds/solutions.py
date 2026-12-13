"""Lesson 12.4 reference solutions: depth sensing and point clouds.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* Images are 2D arrays indexed img[row, col]. A stereo pair is rectified: both cameras have the same K, the right
  camera sits B metres along the left camera's x axis, and a point at disparity d appears at column u - d in the
  right image. Disparities are in pixels; 0 or nan means "no estimate".
* The camera frame has x right, y down, z forward (Lessons 12.1-12.3). A depth image holds z (not the distance along
  the ray), in metres; 0 or nan means no reading.
* A point cloud is an (N, 3) array. A plane is (n, d) with |n| = 1 and n . p + d = 0 for points p on it.
* A rigid transform is (R, t): p -> R p + t.
"""

from __future__ import annotations

import numpy as np

C_LIGHT = 299_792_458.0


# ==========================================================================
# Given helpers
def box_filter(img, w):
    """The mean over a w x w window (w odd) around every pixel, edges extended. Works on (H, W) or (H, W, D) arrays."""
    r = w // 2
    p = np.pad(img, ((r, r), (r, r)) + ((0, 0),) * (img.ndim - 2), mode="edge")
    c = np.cumsum(np.cumsum(p, 0), 1)
    c = np.pad(c, ((1, 0), (1, 0)) + ((0, 0),) * (img.ndim - 2))
    H, W = img.shape[:2]
    return (c[w:w + H, w:w + W] - c[:H, w:w + W] - c[w:w + H, :W] + c[:H, :W]) / (w * w)


def pairwise_sq_dist(A, B):
    """Squared distances (len(A), len(B)) between the rows of A and B."""
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def rodrigues(w):
    """Rotation vector (3,) -> rotation matrix."""
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx


# ==========================================================================
# 1. Stereo: depth from disparity
def disparity_to_depth(d, f, B):
    """Z = f B / d, elementwise; nan where d <= 0 (or nan). f in pixels, B in metres."""
    d = np.asarray(d, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, f * B / np.where(d > 0, d, 1.0), np.nan)


# --------------------------------------------------------------------------
# 2. How depth error grows
def depth_std(Z, f, B, sigma_d):
    """The standard deviation of the depth for a disparity error sigma_d (px), to first order: Z^2 sigma_d / (f B)."""
    return np.asarray(Z, float) ** 2 * sigma_d / (f * B)


# --------------------------------------------------------------------------
# 3. Block matching
def block_match(left, right, max_disp, window=7):
    """Winner-take-all block matching. Returns (disparity (H, W) int, cost (H, W, max_disp + 1)).

    cost[v, u, d] is the mean absolute difference between the window around left[v, u] and the window around
    right[v, u - d] (columns before the image are the first column repeated). disparity[v, u] is the d with the
    smallest cost."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    H, W = left.shape
    cost = np.empty((H, W, max_disp + 1))
    for d in range(max_disp + 1):
        shifted = np.empty_like(right)
        shifted[:, d:] = right[:, :W - d]
        shifted[:, :d] = right[:, :1]
        cost[:, :, d] = box_filter(np.abs(left - shifted), window)
    return np.argmin(cost, axis=2), cost


# --------------------------------------------------------------------------
# 4. Sub-pixel disparity
def subpixel_disparity(cost, disp):
    """Refine integer disparities by fitting a parabola through the costs at d - 1, d, d + 1:
    offset = (c- - c+) / (2 (c- - 2 c0 + c+)), clipped to [-0.5, 0.5]. Disparities at 0 or max_disp are left alone."""
    H, W, D = cost.shape
    d = np.asarray(disp, int)
    out = d.astype(float)
    ok = (d > 0) & (d < D - 1)
    v, u = np.nonzero(ok)
    cm, c0, cp = cost[v, u, d[ok] - 1], cost[v, u, d[ok]], cost[v, u, d[ok] + 1]
    den = cm - 2 * c0 + cp
    off = np.where(den > 1e-12, (cm - cp) / (2 * np.where(den > 1e-12, den, 1.0)), 0.0)
    out[v, u] += np.clip(off, -0.5, 0.5)
    return out


# --------------------------------------------------------------------------
# 5. Left-right consistency
def left_right_check(disp_left, disp_right, tol=1.0):
    """A mask of the left disparities that the right image agrees with.

    disp_right[v, x] is the disparity found by matching the right image against the left (its point is at column
    x + d in the left image). Left pixel (v, u) with disparity d passes if column u - d is inside the image and
    |d - disp_right[v, round(u - d)]| <= tol. Occluded pixels and bad matches usually fail."""
    dl = np.asarray(disp_left, float)
    H, W = dl.shape
    u = np.arange(W)[None, :].repeat(H, 0)
    v = np.arange(H)[:, None].repeat(W, 1)
    x = np.round(u - dl).astype(int)
    inside = (x >= 0) & (x < W) & np.isfinite(dl)
    ok = np.zeros((H, W), bool)
    ok[inside] = np.abs(dl[inside] - np.asarray(disp_right, float)[v[inside], x[inside]]) <= tol
    return ok


# --------------------------------------------------------------------------
# 6. Time of flight
def tof_distance(phase, f_mod):
    """Distance (m) from the phase shift (rad, in [0, 2 pi)) of light modulated at f_mod (Hz): the light goes there
    and back, so d = c phase / (4 pi f_mod). Distances repeat every c / (2 f_mod), the unambiguous range."""
    return C_LIGHT * np.asarray(phase, float) / (4 * np.pi * f_mod)


# --------------------------------------------------------------------------
# 7. Two frequencies
def tof_unwrap(d1, d2, f1, f2, max_range):
    """The distance up to max_range consistent with two wrapped readings d1 (at f1) and d2 (at f2).

    Each reading is the true distance modulo its unambiguous range r_i = c / (2 f_i). Try every number of wraps
    k1 with d1 + k1 r1 <= max_range, find the k2 that brings d2 + k2 r2 closest, and keep the pair that agrees best.
    Returns the average of the two unwrapped distances. Works elementwise on arrays."""
    d1, d2 = np.asarray(d1, float), np.asarray(d2, float)
    r1, r2 = C_LIGHT / (2 * f1), C_LIGHT / (2 * f2)
    best = np.full(np.broadcast(d1, d2).shape, np.nan)
    gap = np.full(best.shape, np.inf)
    for k1 in range(int(np.ceil(max_range / r1)) + 1):
        a = d1 + k1 * r1
        k2 = np.round((a - d2) / r2)
        b = d2 + k2 * r2
        g = np.abs(a - b)
        better = (g < gap) & (a <= max_range + 1e-9)
        best = np.where(better, (a + b) / 2, best)
        gap = np.where(better, g, gap)
    return best


# --------------------------------------------------------------------------
# 8. From a depth image to a point cloud
def depth_to_points(depth, K):
    """The (N, 3) points, in the camera frame, of the pixels with a valid depth (finite and > 0), row by row.

    Pixel (u, v) = (column, row) with depth Z is at Z K^-1 (u, v, 1)."""
    depth = np.asarray(depth, float)
    H, W = depth.shape
    v, u = np.nonzero(np.isfinite(depth) & (depth > 0))
    Z = depth[v, u]
    x = (u - K[0, 2] - K[0, 1] * (v - K[1, 2]) / K[1, 1]) / K[0, 0]
    y = (v - K[1, 2]) / K[1, 1]
    return np.column_stack([x * Z, y * Z, Z])


# --------------------------------------------------------------------------
# 9. Voxel downsampling
def voxel_downsample(P, size):
    """Replace the points in each cube of side `size` (aligned to the origin) by their centroid. Returns (M, 3)."""
    P = np.asarray(P, float)
    keys = np.floor(P / size).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    out = np.zeros((len(counts), 3))
    np.add.at(out, inv, P)
    return out / counts[:, None]


# --------------------------------------------------------------------------
# 10. Normals
def estimate_normals(P, k=10, viewpoint=(0.0, 0.0, 0.0)):
    """Unit normals (N, 3): for each point, the eigenvector with the smallest eigenvalue of the covariance of its k
    nearest neighbours (itself included), flipped to face the viewpoint (the sensor): n . (viewpoint - p) >= 0."""
    P = np.asarray(P, float)
    idx = np.argsort(pairwise_sq_dist(P, P), axis=1)[:, :k]
    Q = P[idx]                                            # (N, k, 3)
    Q = Q - Q.mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", Q, Q)
    _, V = np.linalg.eigh(C)
    n = V[:, :, 0]
    flip = (n * (np.asarray(viewpoint) - P)).sum(1) < 0
    n[flip] *= -1
    return n


# --------------------------------------------------------------------------
# 11. Planes
def ransac_plane(P, threshold, iters=200, rng=None):
    """The plane most points lie near. Returns (n, d, inliers (N,) bool).

    Repeat iters times: take 3 random points, the plane through them (skip if they are nearly collinear), count the
    points within `threshold` of it. Keep the best, then refit to its inliers by least squares (the normal is the
    smallest singular vector of the centred inliers) and recount."""
    rng = np.random.default_rng() if rng is None else rng
    P = np.asarray(P, float)
    best = np.zeros(len(P), bool)
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n = n / np.linalg.norm(n)
        inl = np.abs(P @ n - n @ a) < threshold
        if inl.sum() > best.sum():
            best = inl
    c = P[best].mean(0)
    n = np.linalg.svd(P[best] - c)[2][-1]
    d = -n @ c
    return n, d, np.abs(P @ n + d) < threshold


# --------------------------------------------------------------------------
# 12. Objects
def euclidean_clusters(P, radius, min_size=10):
    """Group points into clusters: two points are in the same cluster if a chain of points, each within `radius`
    of the next, joins them. Returns a list of index arrays (sorted), largest cluster first, dropping clusters
    smaller than min_size."""
    P = np.asarray(P, float)
    near = pairwise_sq_dist(P, P) <= radius ** 2
    label = np.full(len(P), -1)
    clusters = []
    for s in range(len(P)):
        if label[s] >= 0:
            continue
        label[s] = len(clusters)
        stack, members = [s], [s]
        while stack:
            i = stack.pop()
            for j in np.nonzero(near[i] & (label < 0))[0]:
                label[j] = label[s]
                stack.append(j)
                members.append(j)
        clusters.append(np.sort(np.array(members)))
    clusters = [c for c in clusters if len(c) >= min_size]
    return sorted(clusters, key=len, reverse=True)


# --------------------------------------------------------------------------
# 13. Rigid alignment with known pairs (Lesson 10.2, in 3D)
def kabsch(A, B):
    """The (R, t) minimizing sum |R A_i + t - B_i|^2 for paired (N, 3) points: centre both, SVD of the cross-
    covariance H = A_c^T B_c = U S V^T, R = V diag(1, 1, det(V U^T)) U^T (never a reflection), t = mean(B) - R mean(A)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


# --------------------------------------------------------------------------
# 14. Point-to-plane ICP in 3D
def icp_point_to_plane(src, dst, dst_normals, iters=30, max_dist=np.inf, R0=None, t0=None, tol=1e-7):
    """Align src (N, 3) to dst (M, 3). Returns (R, t, rms history).

    Each iteration: move src by the current (R, t); pair each moved point p with its nearest dst point q (drop pairs
    farther than max_dist); solve the linearized point-to-plane problem for a small rotation w and translation dt,
        minimize sum (n_q . (p + w x p + dt - q))^2,
    i.e. rows [p x n_q, n_q] (6 unknowns), right-hand side -n_q . (p - q); then update R <- rodrigues(w) R,
    t <- rodrigues(w) t + dt. history[k] is the point-to-plane RMS of the pairs before step k. Stop when the step is
    below tol."""
    src, dst, nq = np.asarray(src, float), np.asarray(dst, float), np.asarray(dst_normals, float)
    R = np.eye(3) if R0 is None else np.asarray(R0, float)
    t = np.zeros(3) if t0 is None else np.asarray(t0, float)
    hist = []
    for _ in range(iters):
        p = src @ R.T + t
        d2 = pairwise_sq_dist(p, dst)
        j = np.argmin(d2, 1)
        keep = d2[np.arange(len(p)), j] <= max_dist ** 2
        p, q, n = p[keep], dst[j[keep]], nq[j[keep]]
        r = ((p - q) * n).sum(1)
        hist.append(float(np.sqrt((r ** 2).mean())))
        A = np.column_stack([np.cross(p, n), n])
        x = np.linalg.lstsq(A, -r, rcond=None)[0]
        dR = rodrigues(x[:3])
        R, t = dR @ R, dR @ t + x[3:]
        if np.linalg.norm(x) < tol:
            break
    return R, t, hist
