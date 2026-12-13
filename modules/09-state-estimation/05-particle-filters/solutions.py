"""Lesson 9.5 reference solutions: particle filters and Monte Carlo localisation.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* Particles are an (N, 3) array of poses (x, y, θ), with weights an (N,) array that sums to 1.
* The map is an occupancy grid: grid[i, j] is True if the cell is occupied, with row i covering
  y ∈ [i·res, (i+1)·res) and column j covering x ∈ [j·res, (j+1)·res). The map's corner is at (0, 0).
* The lidar has beams at angles `angles` relative to the robot's heading; a range equal to z_max means
  "nothing seen" (Lesson 9.1).
"""

from __future__ import annotations

import math

import numpy as np


def wrap(a):
    """Wrap an angle (or array of angles) to (−π, π]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ==========================================================================
# 1. Weights from log-likelihoods
def normalize_log_weights(logw):
    """Turn log-weights into weights that sum to 1 without underflow: subtract the maximum first
    (the log-sum-exp trick). log-weights of −1000 and −1001 must give (0.731, 0.269), not NaN."""
    logw = np.asarray(logw, float)
    w = np.exp(logw - logw.max())
    return w / w.sum()


# --------------------------------------------------------------------------
# 2. Effective sample size
def effective_sample_size(w):
    """N_eff = 1 / Σ w_i² for normalised weights: N when all are equal, 1 when one particle has them all."""
    w = np.asarray(w, float)
    w = w / w.sum()
    return float(1.0 / np.sum(w * w))


# --------------------------------------------------------------------------
# 3. Systematic (low-variance) resampling
def systematic_resample(w, u0):
    """Draw N indices with ONE random number u0 ∈ [0, 1): the pointers are (u0 + k)/N for k = 0..N−1,
    and pointer k picks the first index i whose cumulative weight exceeds it. Return an int array of length N."""
    w = np.asarray(w, float)
    N = len(w)
    c = np.cumsum(w / w.sum())
    c[-1] = 1.0
    return np.minimum(np.searchsorted(c, (u0 + np.arange(N)) / N, side="right"), N - 1)


# --------------------------------------------------------------------------
# 4. Sampling the motion model
def propagate(P, u, dt, sig, eps):
    """Move every particle with its own noisy copy of the control: v_i = v + sig[0]·eps[i, 0] and
    ω_i = ω + sig[1]·eps[i, 1], then the unicycle step x += v_i dt cos θ, y += v_i dt sin θ, θ += ω_i dt
    (θ wrapped). eps is (N, 2) of standard normals, so the result is reproducible. Return the new (N, 3) array."""
    P = np.asarray(P, float)
    eps = np.asarray(eps, float)
    v = u[0] + sig[0] * eps[:, 0]
    w = u[1] + sig[1] * eps[:, 1]
    out = P.copy()
    out[:, 0] += v * dt * np.cos(P[:, 2])
    out[:, 1] += v * dt * np.sin(P[:, 2])
    out[:, 2] = wrap(P[:, 2] + w * dt)
    return out


# --------------------------------------------------------------------------
# 5. Ray casting in a grid
def raycast(grid, res, x, y, theta, max_range):
    """March from (x, y) along heading theta in steps of res/4 and return the distance to the first point
    inside an occupied cell, or outside the map. Return max_range if nothing is hit before it."""
    rows, cols = grid.shape
    c, s = math.cos(theta), math.sin(theta)
    r = 0.0
    step = res / 4
    while r < max_range:
        j, i = int(math.floor((x + r * c) / res)), int(math.floor((y + r * s) / res))
        if i < 0 or j < 0 or i >= rows or j >= cols or grid[i, j]:
            return r
        r += step
    return max_range


# --------------------------------------------------------------------------
# 6. The distance field
def distance_field(grid, res):
    """For every cell, the distance from its centre to the nearest occupied cell's centre (0 for occupied
    cells). Brute force is fine for small maps. Return an array the shape of grid."""
    rows, cols = grid.shape
    occ = np.argwhere(grid).astype(float) * res
    ii, jj = np.mgrid[0:rows, 0:cols]
    pts = np.c_[ii.ravel(), jj.ravel()].astype(float) * res
    out = np.empty(len(pts))
    for a in range(0, len(pts), 4096):
        d = pts[a:a + 4096, None, :] - occ[None, :, :]
        out[a:a + 4096] = np.sqrt((d * d).sum(axis=2).min(axis=1))
    return out.reshape(rows, cols)


# --------------------------------------------------------------------------
# 7. The likelihood-field measurement model
def scan_log_likelihood(dfield, res, poses, ranges, angles, sigma, z_max, p_rand):
    """The log-likelihood of a scan for each pose in poses (N, 3), with the likelihood-field model:
    for every beam with range < z_max, find its endpoint, look up the distance d to the nearest obstacle
    there (endpoints outside the map: use dfield.max()), and add
        log( (1 − p_rand) · N(d; 0, σ²) + p_rand / z_max ).
    Beams at z_max are skipped. Return an (N,) array."""
    poses = np.atleast_2d(np.asarray(poses, float))
    ranges, angles = np.asarray(ranges, float), np.asarray(angles, float)
    keep = ranges < z_max
    r, a = ranges[keep], angles[keep]
    ex = poses[:, 0:1] + r * np.cos(poses[:, 2:3] + a)
    ey = poses[:, 1:2] + r * np.sin(poses[:, 2:3] + a)
    j, i = np.floor(ex / res).astype(int), np.floor(ey / res).astype(int)
    rows, cols = dfield.shape
    inside = (i >= 0) & (j >= 0) & (i < rows) & (j < cols)
    d = np.full(ex.shape, dfield.max())
    d[inside] = dfield[i[inside], j[inside]]
    p = (1 - p_rand) * np.exp(-0.5 * (d / sigma) ** 2) / (math.sqrt(2 * math.pi) * sigma) + p_rand / z_max
    return np.log(p).sum(axis=1)


# --------------------------------------------------------------------------
# 8. The estimate
def pf_estimate(P, w):
    """The weighted mean pose, with θ as a circular mean atan2(Σ w sin θ, Σ w cos θ), and the weighted
    2×2 covariance of the positions. Return (mean of length 3, cov 2×2)."""
    P = np.asarray(P, float)
    w = np.asarray(w, float)
    w = w / w.sum()
    m = np.array([w @ P[:, 0], w @ P[:, 1], math.atan2(w @ np.sin(P[:, 2]), w @ np.cos(P[:, 2]))])
    d = P[:, :2] - m[:2]
    return m, (w[:, None] * d).T @ d


# --------------------------------------------------------------------------
# 9. KLD-sampling
def kld_sample_count(k, eps=0.05, z=2.326):
    """How many particles are enough when they occupy k bins (Fox, 2003): with probability given by the
    normal quantile z, the KL divergence between the sample and the true posterior stays below eps:
        n = (k − 1)/(2 eps) · (1 − 2/(9(k − 1)) + √(2/(9(k − 1))) · z)³,   rounded up; 1 if k ≤ 1."""
    if k <= 1:
        return 1
    a = 2 / (9 * (k - 1))
    return int(math.ceil((k - 1) / (2 * eps) * (1 - a + math.sqrt(a) * z) ** 3))
