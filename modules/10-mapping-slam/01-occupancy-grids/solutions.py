"""Lesson 10.1 reference solutions: occupancy grid mapping.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* The map is an (rows, cols) array of LOG-ODDS L, all 0 (p = 0.5, unknown) to start.
  Row i covers y ∈ [oy + i·res, oy + (i+1)·res) and column j covers x ∈ [ox + j·res, ox + (j+1)·res),
  where (ox, oy) is the map's origin (its lower-left corner).
* Cells are (i, j) = (row, column) tuples.
* A pose is (x, y, θ); a scan is `ranges` at beam angles `angles` relative to θ. A range equal to
  z_max means "nothing seen up to z_max".
"""

from __future__ import annotations

import math

import numpy as np


# ==========================================================================
# 1. Probability to log-odds
def logodds(p):
    """l = ln(p / (1 − p)). Works on scalars and arrays."""
    p = np.asarray(p, float)
    return np.log(p / (1 - p))


# --------------------------------------------------------------------------
# 2. Log-odds to probability
def logodds_to_prob(l):
    """p = 1 − 1/(1 + e^l), written so that very large |l| neither overflows nor gives NaN."""
    l = np.asarray(l, float)
    return 0.5 * (1 + np.tanh(l / 2))


# --------------------------------------------------------------------------
# 3. World to cell
def world_to_cell(x, y, origin, res):
    """The (row, column) of the cell containing (x, y): (floor((y − oy)/res), floor((x − ox)/res)), as ints.
    Works on scalars (return a tuple of ints) and arrays (return a tuple of int arrays)."""
    i = np.floor((np.asarray(y, float) - origin[1]) / res).astype(int)
    j = np.floor((np.asarray(x, float) - origin[0]) / res).astype(int)
    if i.ndim == 0:
        return int(i), int(j)
    return i, j


# --------------------------------------------------------------------------
# 4. Bresenham's line
def bresenham(i0, j0, i1, j1):
    """The cells of the digital line from (i0, j0) to (i1, j1), both included, in order, with exactly one
    cell per step along the longer axis (Bresenham's algorithm, integers only). Return a list of (i, j)."""
    cells = []
    di, dj = abs(i1 - i0), abs(j1 - j0)
    si, sj = (1 if i1 > i0 else -1), (1 if j1 > j0 else -1)
    err = dj - di
    i, j = i0, j0
    while True:
        cells.append((i, j))
        if i == i1 and j == j1:
            return cells
        e2 = 2 * err
        if e2 > -di:
            err -= di
            j += sj
        if e2 < dj:
            err += dj
            i += si


# --------------------------------------------------------------------------
# 5. Scan endpoints
def scan_endpoints(pose, ranges, angles, z_max):
    """The world coordinates of the beams' endpoints, skipping beams at z_max (they hit nothing).
    Return an (M, 2) array."""
    x, y, th = pose
    r, a = np.asarray(ranges, float), np.asarray(angles, float)
    k = r < z_max
    return np.c_[x + r[k] * np.cos(th + a[k]), y + r[k] * np.sin(th + a[k])]


# --------------------------------------------------------------------------
# 6. The inverse sensor model for one beam
def ray_cells(pose, r, angle, origin, res, z_max):
    """The cells one beam tells us about: Bresenham from the robot's cell to the cell of the point at
    range min(r, z_max). Every cell but the last is FREE. The last is OCCUPIED if r < z_max, and free too
    if r ≥ z_max (the beam passed through it). Return (free_cells, hit_cell or None)."""
    x, y, th = pose
    rr = min(r, z_max)
    c0 = world_to_cell(x, y, origin, res)
    c1 = world_to_cell(x + rr * math.cos(th + angle), y + rr * math.sin(th + angle), origin, res)
    line = bresenham(c0[0], c0[1], c1[0], c1[1])
    if r < z_max:
        return line[:-1], line[-1]
    return line, None


# --------------------------------------------------------------------------
# 7. Integrating a scan
def integrate_scan(L, pose, ranges, angles, origin, res, z_max, l_occ, l_free, l_min, l_max):
    """Update the log-odds map L in place with one scan, each cell AT MOST ONCE per scan:
    collect the free and hit cells of every beam (6); a cell that is a hit for any beam counts as a hit
    only; add l_occ to hit cells and l_free (negative) to free cells; ignore cells outside the map;
    then clamp L to [l_min, l_max]. Return L."""
    free, hit = set(), set()
    for r, a in zip(ranges, angles):
        f, h = ray_cells(pose, r, a, origin, res, z_max)
        free.update(f)
        if h is not None:
            hit.add(h)
    free -= hit
    rows, cols = L.shape
    for cells, dl in ((free, l_free), (hit, l_occ)):
        for i, j in cells:
            if 0 <= i < rows and 0 <= j < cols:
                L[i, j] += dl
    np.clip(L, l_min, l_max, out=L)
    return L


# --------------------------------------------------------------------------
# 8. How much is still unknown
def map_entropy(L):
    """The map's total entropy in bits, Σ H(p_ij) with H(p) = −p log₂ p − (1 − p) log₂(1 − p) and H(0) = H(1) = 0.
    An all-unknown map of n cells has n bits."""
    p = logodds_to_prob(L)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return float(np.nansum(h))


# --------------------------------------------------------------------------
# 9. Scoring a map
def map_scores(L, truth, p_occ=0.65, p_free=0.35):
    """Compare a map with the true occupancy (a boolean array of the same shape). A cell is KNOWN-occupied
    if p > p_occ, KNOWN-free if p < p_free, otherwise unknown. Return (coverage, accuracy): the fraction of
    all cells that are known, and the fraction of known cells whose class matches the truth (nan if none)."""
    p = logodds_to_prob(L)
    occ, free = p > p_occ, p < p_free
    known = occ | free
    n = known.sum()
    correct = (occ & truth).sum() + (free & ~truth).sum()
    return float(n / L.size), float(correct / n) if n else float("nan")
