"""Lesson 0.3 reference solutions: numerical Python for robotics.

Try exercises.py yourself first. These are here so you can check your work.

Every function here works on whole arrays at once: no Python loops over points, beams or time steps. (The tests check
the answers, not the style, but the simulation shows why the style matters: often a hundred times faster.)

Conventions
-----------
* A set of N 2D points is an (N, 2) array, one point per row.
* A pose is (x, y, theta).
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# 1. A rotation as an array
def rotation_matrix(theta):
    """The 2 x 2 rotation matrix for angle theta."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


# --------------------------------------------------------------------------
# 2. Moving many points at once
def transform_points(pose, pts):
    """Points (N, 2) given in the robot's frame, expressed in the world frame for a robot at pose: rotate by theta, then
    add (x, y). One matrix product for all the points (Lesson 1.1 explains the maths)."""
    x, y, th = pose
    return np.asarray(pts, float) @ rotation_matrix(th).T + np.array([x, y])


# --------------------------------------------------------------------------
# 3. A lidar scan as points
def ranges_to_points(ranges, angle_min, angle_increment):
    """Beam k points at angle_min + k * angle_increment and measured ranges[k]: return the (N, 2) end points in the
    sensor's frame."""
    r = np.asarray(ranges, float)
    a = angle_min + angle_increment * np.arange(r.size)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


# --------------------------------------------------------------------------
# 4. Keeping the good readings
def valid_mask(ranges, r_min, r_max):
    """A boolean array: True where the range is a finite number with r_min <= range <= r_max. (Sensors report "no
    return" as inf or nan.)"""
    r = np.asarray(ranges, float)
    with np.errstate(invalid="ignore"):
        return np.isfinite(r) & (r >= r_min) & (r <= r_max)


# --------------------------------------------------------------------------
# 5. Every distance at once
def pairwise_distances(A, B):
    """The (N, M) matrix of distances between the rows of A (N, d) and of B (M, d), by broadcasting: no loops."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    D = A[:, None, :] - B[None, :, :]
    return np.sqrt((D ** 2).sum(axis=-1))


# --------------------------------------------------------------------------
# 6. The closest point
def nearest_neighbors(A, B):
    """For each row of A, the index of the closest row of B and the distance to it, as two arrays of length N."""
    D = pairwise_distances(A, B)
    idx = np.argmin(D, axis=1)
    return idx, D[np.arange(len(idx)), idx]


# --------------------------------------------------------------------------
# 7. A whole trajectory without a loop
def integrate_unicycle(pose0, v, omega, dt):
    """The poses (N + 1, 3) of a robot starting at pose0 and driven by the commands v[k], omega[k] (arrays of length N)
    for dt each, with the same Euler step as Lesson 0.1 (move along the current heading, then turn):
        x[k+1] = x[k] + v[k] dt cos(theta[k]),  y likewise with sin,  theta[k+1] = theta[k] + omega[k] dt.
    Use cumulative sums instead of a loop."""
    v, w = np.asarray(v, float), np.asarray(omega, float)
    th = pose0[2] + np.concatenate([[0.0], np.cumsum(w * dt)])
    x = pose0[0] + np.concatenate([[0.0], np.cumsum(v * dt * np.cos(th[:-1]))])
    y = pose0[1] + np.concatenate([[0.0], np.cumsum(v * dt * np.sin(th[:-1]))])
    return np.column_stack([x, y, th])


# --------------------------------------------------------------------------
# 8. Smoothing a signal
def moving_average(x, k):
    """The mean of every k consecutive samples of x: an array of length len(x) - k + 1 (only full windows)."""
    return np.convolve(np.asarray(x, float), np.ones(k) / k, mode="valid")


# --------------------------------------------------------------------------
# 9. Which map cell
def grid_cells(pts, origin, res, shape):
    """The cells of a grid (rows, cols) = shape with lower-left corner origin and cell size res that the points (N, 2)
    fall in: integer arrays i (column, from x) and j (row, from y), and a boolean array saying which points are inside
    the grid. Use floor, so that points just left of or below the origin get -1, not 0."""
    P = np.asarray(pts, float)
    i = np.floor((P[:, 0] - origin[0]) / res).astype(int)
    j = np.floor((P[:, 1] - origin[1]) / res).astype(int)
    inside = (i >= 0) & (i < shape[1]) & (j >= 0) & (j < shape[0])
    return i, j, inside
