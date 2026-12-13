"""Lesson 11.1 reference solutions: configuration space.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* A 2-link arm has its base at the origin, link lengths (l1, l2), joint angles q = (θ1, θ2) in radians;
  θ2 is measured relative to the first link. Each link is a segment of half-width w (a capsule).
* Circular obstacles are (cx, cy, r). Rectangles are (x0, y0, x1, y1) with x0 < x1 and y0 < y1.
* A C-space grid has n × n cells: row i is θ1 = −π + (i + ½)·2π/n, column j is θ2 likewise.
  True means "in collision".
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np


# ==========================================================================
# 1. Angles live on a circle
def angle_diff(a, b):
    """The shortest signed angle from b to a, in (−π, π]. Works on arrays."""
    d = (np.asarray(a, float) - np.asarray(b, float) + np.pi) % (2 * np.pi) - np.pi
    return np.where(d == -np.pi, np.pi, d) if np.ndim(d) else (math.pi if d == -math.pi else float(d))


# --------------------------------------------------------------------------
# 2. Distance on the torus
def torus_distance(q1, q2):
    """Euclidean length of the per-joint shortest angle differences: the distance on the torus T²."""
    d = np.array([angle_diff(a, b) for a, b in zip(q1, q2)], float)
    return float(np.linalg.norm(d))


# --------------------------------------------------------------------------
# 3. Forward kinematics
def fk_2link(q, l1, l2):
    """The elbow and the tip of the arm: ((ex, ey), (tx, ty)) as two length-2 arrays."""
    t1, t2 = q
    e = np.array([l1 * math.cos(t1), l1 * math.sin(t1)])
    return e, e + np.array([l2 * math.cos(t1 + t2), l2 * math.sin(t1 + t2)])


# --------------------------------------------------------------------------
# 4. A segment against a circle
def segment_point_distance(p0, p1, c):
    """The shortest distance from point c to the segment p0–p1 (clamp the projection to the segment)."""
    p0, p1, c = (np.asarray(v, float) for v in (p0, p1, c))
    d = p1 - p0
    L2 = float(d @ d)
    t = 0.0 if L2 == 0 else min(1.0, max(0.0, float((c - p0) @ d) / L2))
    return float(np.linalg.norm(p0 + t * d - c))


# --------------------------------------------------------------------------
# 5. Is the arm in collision?
def arm_in_collision(q, l1, l2, w, circles):
    """True if either link (a capsule of half-width w) touches any circle (cx, cy, r): the distance from the
    circle's centre to the link's segment is below r + w."""
    e, t = fk_2link(q, l1, l2)
    o = np.zeros(2)
    for cx, cy, r in circles:
        if segment_point_distance(o, e, (cx, cy)) < r + w or segment_point_distance(e, t, (cx, cy)) < r + w:
            return True
    return False


# --------------------------------------------------------------------------
# 6. The C-space, cell by cell
def cspace_grid(n, l1, l2, w, circles):
    """An n × n boolean array: cell (i, j) is the configuration at the centre of the cell (see the module
    docstring), True if it is in collision."""
    ang = -np.pi + (np.arange(n) + 0.5) * 2 * np.pi / n
    G = np.zeros((n, n), bool)
    for i, t1 in enumerate(ang):
        for j, t2 in enumerate(ang):
            G[i, j] = arm_in_collision((t1, t2), l1, l2, w, circles)
    return G


# --------------------------------------------------------------------------
# 7. A disk robot: inflate the obstacles
def point_rect_distance(p, rect):
    """Distance from point p to the rectangle (0 inside). A disk robot of radius r at p collides with the
    rectangle exactly when this is below r: its C-obstacle is the rectangle grown by r (a Minkowski sum)."""
    x0, y0, x1, y1 = rect
    dx = max(x0 - p[0], 0.0, p[0] - x1)
    dy = max(y0 - p[1], 0.0, p[1] - y1)
    return math.hypot(dx, dy)


# --------------------------------------------------------------------------
# 8. Convex hull
def convex_hull(points):
    """The convex hull of 2D points, counter-clockwise, no repeated or collinear points (Andrew's monotone
    chain). Return an (m, 2) array."""
    P = sorted(set(map(tuple, np.asarray(points, float))))
    if len(P) <= 2:
        return np.array(P)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in P:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(P):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


# --------------------------------------------------------------------------
# 9. The C-obstacle of a translating polygon
def c_obstacle(obstacle, robot):
    """For a convex robot (vertices relative to its reference point) that only translates, the configurations
    where it hits a convex obstacle form the Minkowski sum obstacle ⊕ (−robot). Return its convex hull
    (the hull of every obstacle vertex minus every robot vertex)."""
    O, R = np.asarray(obstacle, float), np.asarray(robot, float)
    return convex_hull((O[:, None, :] - R[None, :, :]).reshape(-1, 2))


# --------------------------------------------------------------------------
# 10. Which free regions connect?
def free_components(grid, wrap=True):
    """Label the free (False) cells of a 2D grid by 4-connected component. With wrap, the grid is a torus:
    the last row neighbours the first, and the last column the first. Return (labels, count): labels is an
    int array, −1 on obstacles and 0 … count − 1 on free cells, numbered in the order a row-major scan first
    meets them."""
    grid = np.asarray(grid, bool)
    n, m = grid.shape
    lab = np.full((n, m), -1, int)
    count = 0
    for i0 in range(n):
        for j0 in range(m):
            if grid[i0, j0] or lab[i0, j0] >= 0:
                continue
            lab[i0, j0] = count
            dq = deque([(i0, j0)])
            while dq:
                i, j = dq.popleft()
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    a, b = i + di, j + dj
                    if wrap:
                        a, b = a % n, b % m
                    elif not (0 <= a < n and 0 <= b < m):
                        continue
                    if not grid[a, b] and lab[a, b] < 0:
                        lab[a, b] = count
                        dq.append((a, b))
            count += 1
    return lab, count


# --------------------------------------------------------------------------
# 11. Checking a motion, not just its ends
def motion_collision_free(qa, qb, step, in_collision):
    """Check the straight motion from qa to qb on the torus (each joint along its shortest angle difference)
    at configurations no more than `step` apart (torus distance), both ends included. in_collision(q) → bool.
    Return True if every checked configuration is free."""
    qa = np.asarray(qa, float)
    d = np.array([angle_diff(b, a) for a, b in zip(qa, qb)], float)
    k = max(1, int(math.ceil(np.linalg.norm(d) / step)))
    for t in np.linspace(0, 1, k + 1):
        if in_collision(qa + t * d):
            return False
    return True
