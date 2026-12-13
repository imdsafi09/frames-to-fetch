"""Lesson 11.4 reference solutions: potential fields and local minima.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* Positions are NumPy arrays of length 2 (metres).
* An obstacle is a tuple: ("circle", cx, cy, r) or ("rect", x0, y0, x1, y1) with x0 < x1, y0 < y1.
* rho is the distance from a point to an obstacle's surface; it is 0 on or inside the obstacle.
* A force is minus the gradient of a potential: F = -grad U. The robot moves along F, downhill.
* Field parameters: zeta (attraction gain), d_star (where attraction switches from quadratic to conic),
  eta (repulsion gain), rho0 (repulsion range: obstacles further away than rho0 have no effect).
* Grids are 2-D boolean arrays indexed [row, col]; True = free. Cells are (row, col) tuples.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np


# ==========================================================================
# 1. Distance to an obstacle
def closest_point(q, obs):
    """Return (rho, p): the distance from q to the obstacle's surface, and the closest point on it.

    For a point on or inside the obstacle, return (0.0, q).
    """
    q = np.asarray(q, float)
    if obs[0] == "circle":
        _, cx, cy, r = obs
        c = np.array([cx, cy], float)
        d = float(np.linalg.norm(q - c))
        if d <= r:
            return 0.0, q.copy()
        return d - r, c + (q - c) * (r / d)
    _, x0, y0, x1, y1 = obs
    p = np.clip(q, [x0, y0], [x1, y1])
    return float(np.linalg.norm(q - p)), p


# --------------------------------------------------------------------------
# 2. Attractive potential
def attractive_potential(q, goal, zeta=1.0, d_star=2.0):
    """Quadratic within d_star of the goal, conic (growing linearly) beyond; continuous at d_star.

    U = zeta d^2 / 2                          for d <= d_star
    U = d_star zeta d - zeta d_star^2 / 2     for d >  d_star
    """
    d = float(np.linalg.norm(np.asarray(q, float) - goal))
    if d <= d_star:
        return 0.5 * zeta * d * d
    return d_star * zeta * d - 0.5 * zeta * d_star ** 2


# --------------------------------------------------------------------------
# 3. Attractive force
def attractive_force(q, goal, zeta=1.0, d_star=2.0):
    """F_att = -grad U_att: -zeta (q - goal) near the goal, magnitude capped at d_star zeta beyond."""
    e = np.asarray(q, float) - goal
    d = float(np.linalg.norm(e))
    if d <= d_star:
        return -zeta * e
    return -d_star * zeta * e / d


# --------------------------------------------------------------------------
# 4. Repulsive potential
def repulsive_potential(rho, eta=1.0, rho0=1.0):
    """U = eta (1/rho - 1/rho0)^2 / 2 for rho <= rho0, else 0. Infinite on the obstacle (rho = 0)."""
    if rho <= 0:
        return math.inf
    if rho > rho0:
        return 0.0
    return 0.5 * eta * (1.0 / rho - 1.0 / rho0) ** 2


# --------------------------------------------------------------------------
# 5. Repulsive force
def repulsive_force(q, p, eta=1.0, rho0=1.0):
    """The force pushing q away from the obstacle point p closest to it.

    F = eta (1/rho - 1/rho0) (1/rho^2) (q - p)/rho   for 0 < rho < rho0, else zero.
    """
    v = np.asarray(q, float) - p
    rho = float(np.linalg.norm(v))
    if rho <= 0 or rho >= rho0:
        return np.zeros(2)
    return eta * (1.0 / rho - 1.0 / rho0) / rho ** 2 * (v / rho)


# --------------------------------------------------------------------------
# 6. The total potential
def potential(q, goal, obstacles, zeta=1.0, d_star=2.0, eta=1.0, rho0=1.0):
    """Attractive potential plus one repulsive potential per obstacle."""
    U = attractive_potential(q, goal, zeta, d_star)
    for obs in obstacles:
        rho, _ = closest_point(q, obs)
        U += repulsive_potential(rho, eta, rho0)
    return U


# --------------------------------------------------------------------------
# 7. The total force
def total_force(q, goal, obstacles, zeta=1.0, d_star=2.0, eta=1.0, rho0=1.0):
    """Attractive force plus one repulsive force per obstacle (from its closest point)."""
    F = attractive_force(q, goal, zeta, d_star)
    for obs in obstacles:
        _, p = closest_point(q, obs)
        F = F + repulsive_force(q, p, eta, rho0)
    return F


# --------------------------------------------------------------------------
# 8. Gradient descent
def descend(q0, goal, obstacles, step=0.05, max_iter=2000, goal_tol=0.1, window=40, **field):
    """Follow the force in steps of fixed length `step`. Returns (path, status).

    path is an (m, 2) array starting with q0. status is
      "goal"     once |q - goal| < goal_tol,
      "stuck"    if the force vanishes, or the robot has moved less than 2 steps in total over the last
                 `window` steps (it is circling or jittering in a local minimum),
      "max_iter" otherwise.
    field holds zeta, d_star, eta, rho0 for total_force.
    """
    q = np.asarray(q0, float).copy()
    goal = np.asarray(goal, float)
    path = [q.copy()]
    for _ in range(max_iter):
        if np.linalg.norm(q - goal) < goal_tol:
            return np.array(path), "goal"
        F = total_force(q, goal, obstacles, **field)
        n = float(np.linalg.norm(F))
        if n < 1e-12:
            return np.array(path), "stuck"
        q = q + step * F / n
        path.append(q.copy())
        if len(path) > window and np.linalg.norm(path[-1] - path[-1 - window]) < 2 * step:
            return np.array(path), "stuck"
    status = "goal" if np.linalg.norm(q - goal) < goal_tol else "max_iter"
    return np.array(path), status


# --------------------------------------------------------------------------
# 9. A wavefront (numerical navigation function)
def wavefront(free, goal):
    """Breadth-first distances (in moves) from the goal cell over the free cells, 8-connected.

    A diagonal move is allowed only if both cells it cuts past are free (no corner cutting).
    Returns a float array: 0 at the goal, np.inf on obstacles and unreachable cells.
    """
    H, W = free.shape
    D = np.full((H, W), np.inf)
    if not free[goal]:
        return D
    D[goal] = 0
    queue = deque([goal])
    while queue:
        r, c = queue.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if not (0 <= rr < H and 0 <= cc < W) or not free[rr, cc] or D[rr, cc] < np.inf:
                    continue
                if dr and dc and not (free[r + dr, c] and free[r, c + dc]):
                    continue
                D[rr, cc] = D[r, c] + 1
                queue.append((rr, cc))
    return D


# --------------------------------------------------------------------------
# 10. Descending the wavefront
def descend_grid(D, start):
    """From start, repeatedly move to the neighbouring cell (8-connected, no corner cutting) with the
    smallest D, until D = 0. Returns the list of cells, or None if start is unreachable (D = inf).

    A wavefront has no local minima: every reachable cell except the goal has a neighbour one move closer.
    """
    if not np.isfinite(D[start]):
        return None
    H, W = D.shape
    cell = tuple(start)
    path = [cell]
    while D[cell] > 0:
        r, c = cell
        best, bv = None, D[cell]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                rr, cc = r + dr, c + dc
                if not (0 <= rr < H and 0 <= cc < W) or not np.isfinite(D[rr, cc]):
                    continue
                if dr and dc and not (np.isfinite(D[r + dr, c]) and np.isfinite(D[r, c + dc])):
                    continue
                if D[rr, cc] < bv:
                    best, bv = (rr, cc), D[rr, cc]
        cell = best
        path.append(cell)
    return path


# --------------------------------------------------------------------------
# 11. Escaping local minima with random walks
def randomized_descent(q0, goal, obstacles, rng, n_walks=40, walk_len=200, walk_step=0.2, **descend_kw):
    """Barraquand and Latombe's randomized potential field planner, simplified.

    Descend (exercise 8). Whenever the robot is stuck, take a random walk of walk_len steps of length
    walk_step in uniformly random directions (a step that would end inside an obstacle is skipped), then
    descend again. Give up after n_walks walks. Returns (path, status, walks_used) with the whole path.
    A walk must be long enough to leave the trap's basin of attraction, or descent just slides back in.
    """
    q = np.asarray(q0, float)
    pieces = []
    for w in range(n_walks + 1):
        p, status = descend(q, goal, obstacles, **descend_kw)
        pieces.append(p)
        if status == "goal":
            return np.vstack(pieces), "goal", w
        if w == n_walks:
            break
        q = p[-1].copy()
        walk = []
        for _ in range(walk_len):
            a = rng.uniform(0, 2 * math.pi)
            qn = q + walk_step * np.array([math.cos(a), math.sin(a)])
            if all(closest_point(qn, obs)[0] > 0 for obs in obstacles):
                q = qn
                walk.append(q.copy())
        if walk:
            pieces.append(np.array(walk))
    return np.vstack(pieces), "stuck", n_walks


# --------------------------------------------------------------------------
# 12. A planar arm's joint positions
def arm_joints(q, lengths, base=(0.0, 0.0)):
    """Forward kinematics of a planar serial arm: the (n+1, 2) positions of the base, each joint, and the tip.

    q[i] is joint i's angle relative to the previous link (Lesson 2.2).
    """
    P = [np.asarray(base, float)]
    a = 0.0
    for qi, L in zip(q, lengths):
        a += qi
        P.append(P[-1] + L * np.array([math.cos(a), math.sin(a)]))
    return np.array(P)


# --------------------------------------------------------------------------
# 13. From a workspace force to joint torques
def point_force_torques(joints, link, p, F):
    """The joint torques that a force F applied at point p on link `link` (0-based) produces: tau = J(p)^T F (Lesson 4.3).

    joints is the (n+1, 2) output of arm_joints; joint j sits at joints[j]. Only joints 0..link move p;
    for those, J's column j is z x (p - joints[j]) = (-(p_y - y_j), p_x - x_j). The others get 0.
    """
    n = len(joints) - 1
    tau = np.zeros(n)
    for j in range(link + 1):
        rx, ry = p[0] - joints[j][0], p[1] - joints[j][1]
        tau[j] = -ry * F[0] + rx * F[1]
    return tau
