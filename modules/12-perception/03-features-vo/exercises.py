"""Lesson 12.3 exercises: features, matching and visual odometry.

Fill in every function marked TODO, then run the tests:

    pytest modules/12-perception/03-features-vo

The helpers above exercise 1 (rotations, separable filtering, a Gaussian) are given; you don't need to change them.
3 uses 1 and 2; 9 uses 6 and 7; 12 uses 10 and 11. The tests also use solutions.py to build scenes.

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
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. The structure tensor
def structure_tensor(Ix, Iy, sigma=1.5):
    """The Gaussian-weighted sums (Sxx, Sxy, Syy) of Ix^2, Ix Iy and Iy^2 around every pixel."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Harris
def harris_response(img, sigma=1.5, k=0.05):
    """R = det(S) - k trace(S)^2 for the structure tensor S at every pixel: large and positive at corners, negative
    along edges, near zero in flat regions."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Non-maximum suppression
def detect_corners(R, n_max=200, radius=3, rel_threshold=0.01):
    """The (x, y) pixel positions of the strongest local maxima of R, (M, 2) integers, strongest first.

    A pixel counts if it is the largest value in its (2 radius + 1)^2 window and above rel_threshold * max(R).
    At most n_max are returned. Pixels within radius of the border are ignored."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Matching
def match_descriptors(D1, D2, ratio=0.8, mutual=True):
    """Match rows of D1 (N1, d) to rows of D2 (N2, d) by Euclidean distance. Returns (M, 2) index pairs (i, j).

    Keep a pair if j is i's nearest neighbour and the distance is below ratio times the second-nearest (Lowe's
    ratio test; ratio >= 1 disables it), and, if mutual, i is also j's nearest neighbour in D1."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. The eight-point algorithm
def eight_point(x1, x2):
    """The essential matrix from N >= 8 correspondences in normalized coordinates, (N, 2) each, with x2^T E x1 = 0.

    Hartley-normalize both sets, solve A e = 0 by the SVD (one row kron(x2h, x1h) per pair), undo the normalization,
    then force rank 2 by zeroing the smallest singular value. Scaled so the Frobenius norm is sqrt(2).

    (A true essential matrix also has its two non-zero singular values equal. Forcing that too fits noisy data
    noticeably worse when the field of view is narrow; decompose_essential only uses the singular vectors, so the
    rank-2 estimate is kept. The five-point algorithm imposes all the constraints exactly.)"""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. A geometric error
def sampson_distance(E, x1, x2):
    """The Sampson distance (N,) of each pair from satisfying x2^T E x1 = 0, in normalized-coordinate units.

    (x2^T E x1)^2 / ((E x1)_1^2 + (E x1)_2^2 + (E^T x2)_1^2 + (E^T x2)_2^2), square-rooted: to first order, how far
    the points must move to fit. Multiply by the focal length for pixels."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. How many RANSAC samples
def ransac_iterations(inlier_ratio, sample_size, confidence=0.99):
    """The number of random samples needed so that, with probability `confidence`, at least one is all inliers:
    ceil(log(1 - confidence) / log(1 - w^s)). At least 1."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. RANSAC
def ransac_essential(x1, x2, threshold, iters=500, rng=None):
    """Robustly estimate E from correspondences that include outliers. Returns (E, inliers (N,) bool).

    Repeat iters times: fit eight_point to 8 random pairs, count the pairs with Sampson distance < threshold, keep
    the best count. Finally refit eight_point to all the best inliers and recount."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 10. The four poses in E
def decompose_essential(E):
    """The four (R, t) with E proportional to [t]x R: R in {U W V^T, U W^T V^T}, t = +-u3, |t| = 1, det R = +1."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 11. Triangulation
def triangulate(R, t, x1, x2):
    """Points (N, 3) in camera 1's frame from normalized coordinates in two cameras, P1 = [I | 0], P2 = [R | t].

    Linear (DLT): for each pair, the 4 x 4 system [x p3 - p1; y p3 - p2] for both cameras, solved by the SVD."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 12. Which of the four
def recover_pose(E, x1, x2):
    """The (R, t) among decompose_essential(E)'s four that puts the most triangulated points in front of both
    cameras (positive depth in each). Returns (R, t, n_in_front)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 13. Visual odometry: chaining
def chain_poses(rel, scales=None):
    """Camera poses in the world from frame-to-frame relative poses.

    rel[k] = (R, t) maps frame k to frame k+1 (X_{k+1} = R X_k + t), with t a unit vector; scales[k] is the length
    the step's translation really had (default 1). Frame 0 is the world. Returns a list of (R_wc, c) for frames
    0..len(rel): the camera's orientation in the world (columns are its axes) and its centre."""
    # TODO
    raise NotImplementedError
