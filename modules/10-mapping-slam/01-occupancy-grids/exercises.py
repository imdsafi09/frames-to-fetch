"""Lesson 10.1 exercises: occupancy grid mapping.

Fill in every function marked TODO, then run the tests:

    pytest modules/10-mapping-slam/01-occupancy-grids

Exercise 6 uses 3 and 4; 7 uses 6; 8 and 9 use 2.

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
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Log-odds to probability
def logodds_to_prob(l):
    """p = 1 − 1/(1 + e^l), written so that very large |l| neither overflows nor gives NaN."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. World to cell
def world_to_cell(x, y, origin, res):
    """The (row, column) of the cell containing (x, y): (floor((y − oy)/res), floor((x − ox)/res)), as ints.
    Works on scalars (return a tuple of ints) and arrays (return a tuple of int arrays)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Bresenham's line
def bresenham(i0, j0, i1, j1):
    """The cells of the digital line from (i0, j0) to (i1, j1), both included, in order, with exactly one
    cell per step along the longer axis (Bresenham's algorithm, integers only). Return a list of (i, j)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Scan endpoints
def scan_endpoints(pose, ranges, angles, z_max):
    """The world coordinates of the beams' endpoints, skipping beams at z_max (they hit nothing).
    Return an (M, 2) array."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. The inverse sensor model for one beam
def ray_cells(pose, r, angle, origin, res, z_max):
    """The cells one beam tells us about: Bresenham from the robot's cell to the cell of the point at
    range min(r, z_max). Every cell but the last is FREE. The last is OCCUPIED if r < z_max, and free too
    if r ≥ z_max (the beam passed through it). Return (free_cells, hit_cell or None)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Integrating a scan
def integrate_scan(L, pose, ranges, angles, origin, res, z_max, l_occ, l_free, l_min, l_max):
    """Update the log-odds map L in place with one scan, each cell AT MOST ONCE per scan:
    collect the free and hit cells of every beam (6); a cell that is a hit for any beam counts as a hit
    only; add l_occ to hit cells and l_free (negative) to free cells; ignore cells outside the map;
    then clamp L to [l_min, l_max]. Return L."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. How much is still unknown
def map_entropy(L):
    """The map's total entropy in bits, Σ H(p_ij) with H(p) = −p log₂ p − (1 − p) log₂(1 − p) and H(0) = H(1) = 0.
    An all-unknown map of n cells has n bits."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Scoring a map
def map_scores(L, truth, p_occ=0.65, p_free=0.35):
    """Compare a map with the true occupancy (a boolean array of the same shape). A cell is KNOWN-occupied
    if p > p_occ, KNOWN-free if p < p_free, otherwise unknown. Return (coverage, accuracy): the fraction of
    all cells that are known, and the fraction of known cells whose class matches the truth (nan if none)."""
    # TODO
    raise NotImplementedError
