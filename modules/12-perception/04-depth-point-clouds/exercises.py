"""Lesson 12.4 exercises: depth sensing and point clouds.

Fill in every function marked TODO, then run the tests:

    pytest modules/12-perception/04-depth-point-clouds

The helpers above exercise 1 (a box filter, pairwise distances, rotation vectors) are given; you don't need to change them.
7 uses the unambiguous ranges of 6; 14 uses the nearest neighbours idea of 12 and the helpers. The tests also use solutions.py to build clouds.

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
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. How depth error grows
def depth_std(Z, f, B, sigma_d):
    """The standard deviation of the depth for a disparity error sigma_d (px), to first order: Z^2 sigma_d / (f B)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Block matching
def block_match(left, right, max_disp, window=7):
    """Winner-take-all block matching. Returns (disparity (H, W) int, cost (H, W, max_disp + 1)).

    cost[v, u, d] is the mean absolute difference between the window around left[v, u] and the window around
    right[v, u - d] (columns before the image are the first column repeated). disparity[v, u] is the d with the
    smallest cost."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Sub-pixel disparity
def subpixel_disparity(cost, disp):
    """Refine integer disparities by fitting a parabola through the costs at d - 1, d, d + 1:
    offset = (c- - c+) / (2 (c- - 2 c0 + c+)), clipped to [-0.5, 0.5]. Disparities at 0 or max_disp are left alone."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Left-right consistency
def left_right_check(disp_left, disp_right, tol=1.0):
    """A mask of the left disparities that the right image agrees with.

    disp_right[v, x] is the disparity found by matching the right image against the left (its point is at column
    x + d in the left image). Left pixel (v, u) with disparity d passes if column u - d is inside the image and
    |d - disp_right[v, round(u - d)]| <= tol. Occluded pixels and bad matches usually fail."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Time of flight
def tof_distance(phase, f_mod):
    """Distance (m) from the phase shift (rad, in [0, 2 pi)) of light modulated at f_mod (Hz): the light goes there
    and back, so d = c phase / (4 pi f_mod). Distances repeat every c / (2 f_mod), the unambiguous range."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Two frequencies
def tof_unwrap(d1, d2, f1, f2, max_range):
    """The distance up to max_range consistent with two wrapped readings d1 (at f1) and d2 (at f2).

    Each reading is the true distance modulo its unambiguous range r_i = c / (2 f_i). Try every number of wraps
    k1 with d1 + k1 r1 <= max_range, find the k2 that brings d2 + k2 r2 closest, and keep the pair that agrees best.
    Returns the average of the two unwrapped distances. Works elementwise on arrays."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. From a depth image to a point cloud
def depth_to_points(depth, K):
    """The (N, 3) points, in the camera frame, of the pixels with a valid depth (finite and > 0), row by row.

    Pixel (u, v) = (column, row) with depth Z is at Z K^-1 (u, v, 1)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Voxel downsampling
def voxel_downsample(P, size):
    """Replace the points in each cube of side `size` (aligned to the origin) by their centroid. Returns (M, 3)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 10. Normals
def estimate_normals(P, k=10, viewpoint=(0.0, 0.0, 0.0)):
    """Unit normals (N, 3): for each point, the eigenvector with the smallest eigenvalue of the covariance of its k
    nearest neighbours (itself included), flipped to face the viewpoint (the sensor): n . (viewpoint - p) >= 0."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 11. Planes
def ransac_plane(P, threshold, iters=200, rng=None):
    """The plane most points lie near. Returns (n, d, inliers (N,) bool).

    Repeat iters times: take 3 random points, the plane through them (skip if they are nearly collinear), count the
    points within `threshold` of it. Keep the best, then refit to its inliers by least squares (the normal is the
    smallest singular vector of the centred inliers) and recount."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 12. Objects
def euclidean_clusters(P, radius, min_size=10):
    """Group points into clusters: two points are in the same cluster if a chain of points, each within `radius`
    of the next, joins them. Returns a list of index arrays (sorted), largest cluster first, dropping clusters
    smaller than min_size."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 13. Rigid alignment with known pairs (Lesson 10.2, in 3D)
def kabsch(A, B):
    """The (R, t) minimizing sum |R A_i + t - B_i|^2 for paired (N, 3) points: centre both, SVD of the cross-
    covariance H = A_c^T B_c = U S V^T, R = V diag(1, 1, det(V U^T)) U^T (never a reflection), t = mean(B) - R mean(A)."""
    # TODO
    raise NotImplementedError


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
    # TODO
    raise NotImplementedError
