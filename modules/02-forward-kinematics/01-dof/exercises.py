"""Lesson 2.1 exercises: joints, links and degrees of freedom.

Implement each function, then run:

    pytest modules/02-forward-kinematics/01-dof

Conventions:
  * m = 3 for planar mechanisms, m = 6 for spatial ones.
  * N counts ALL links, including the ground (the fixed frame).
  * Joint letters: R revolute, P prismatic, H helical, C cylindrical, U universal, S spherical.
  * The four-bar linkage: ground pivots O2 = (0, 0) and O4 = (ground, 0).
        crank  O2→A,  angle θ2      A = crank·(cos θ2, sin θ2)
        coupler A→B,  angle θ3      B = A + coupler·(cos θ3, sin θ3)
        rocker O4→B,  angle θ4      B = O4 + rocker·(cos θ4, sin θ4)
    All angles in radians, measured from the +x axis.

Use only NumPy.
"""

from __future__ import annotations

import numpy as np

# Freedoms f_i of each joint type (given)
JOINT_DOF = {"R": 1, "P": 1, "H": 1, "C": 2, "U": 2, "S": 3}


# --------------------------------------------------------------------------
# 1. Grübler's formula
def grubler(m: int, N: int, freedoms) -> int:
    """dof = m (N − 1 − J) + Σ f_i, where J = number of joints and f_i their freedoms."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. From joint letters
def grubler_from_joints(m: int, N: int, joints: str) -> int:
    """Same, with the joints given as letters, e.g. grubler_from_joints(3, 4, "RRRR") == 1.

    Raise ValueError for an unknown letter.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Counting freedom numerically
def numeric_mobility(J_c, tol: float = 1e-9) -> int:
    """Number of independent ways the variables can move (to first order) without
    violating the constraints:  n − rank(J_c),  where J_c is the (k × n) Jacobian
    of the k constraint equations with respect to the n variables.

    Compute the rank with singular values: count those above tol × (largest, or 1).
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. The four-bar's loop-closure equation
def fourbar_residual(theta2, theta3, theta4, ground, crank, coupler, rocker) -> np.ndarray:
    """(2,) vector: B computed via the crank and coupler, minus B computed via the rocker.
    Zero when the loop closes."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Solving it: Newton's method
def solve_fourbar(theta2, ground, crank, coupler, rocker, guess, tol=1e-12, max_iter=50):
    """Given the crank angle θ2 and a starting guess (θ3, θ4), return (θ3, θ4) that close the loop.

    Newton: J d = −r, then (θ3, θ4) += d, where J is the 2×2 Jacobian of the residual
    with respect to (θ3, θ4). Different guesses can give the other assembly (open vs crossed).
    Raise ValueError if it doesn't converge to |r| < 1e-9 (e.g. the links can't reach).
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Grashof's rule
def grashof(ground, crank, coupler, rocker) -> str:
    """Classify a four-bar by its link lengths. With s, l the shortest and longest and p, q the others:

        s + l == p + q  → "change-point"     (use np.isclose)
        s + l >  p + q  → "triple-rocker"    (non-Grashof: no link turns fully)
        s + l <  p + q  → depends on which link is shortest:
            ground → "double-crank", crank → "crank-rocker",
            rocker → "rocker-crank", coupler → "double-rocker"
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Distance on a torus
def torus_distance(q1, q2) -> float:
    """Distance between two configurations of an all-revolute arm: wrap each joint
    difference to [−π, π), then take the Euclidean norm. (θ = π and θ = −π are the same.)"""
    raise NotImplementedError
