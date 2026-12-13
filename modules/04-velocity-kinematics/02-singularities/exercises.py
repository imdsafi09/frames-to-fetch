"""Lesson 4.2 exercises: singularities and the manipulability ellipse.

Implement each numbered function, then run:

    pytest modules/04-velocity-kinematics/02-singularities

Conventions:
  * J is any m × n Jacobian (a planar arm's 2 × n, the six-axis arm's 6 × 6, ...).
  * Use np.linalg.svd: J = U Σ Vᵀ, singular values σ_1 ≥ σ_2 ≥ … ≥ 0. Its full_matrices
    argument matters in exercises 6 and 7.
  * Angles in radians, lengths in metres. NumPy only (np.linalg.pinv is fine here).
"""

from __future__ import annotations

import numpy as np

# the six-axis arm of Lessons 2.3 to 4.1 (standard DH, rows θ, d, a, α)
A2, A3, D4, D5 = -0.425, -0.39225, 0.10915, 0.09465


# ==========================================================================
# 1. Manipulability
def manipulability(J):
    """Yoshikawa's measure w = √det(J Jᵀ), the product of the singular values: proportional to
    the volume of the velocity ellipsoid. Zero exactly at a singularity. (J is m × n, m ≤ n.)"""
    raise NotImplementedError

# --------------------------------------------------------------------------
# 2. The velocity ellipsoid
def velocity_ellipse(J):
    """(axes, U): the tool velocities J q̇ for all |q̇| ≤ 1 fill an ellipsoid whose semi-axes
    have lengths σ_i (largest first) along the columns of U, from J = U Σ Vᵀ."""
    raise NotImplementedError

# --------------------------------------------------------------------------
# 3. The force ellipsoid
def force_ellipse(J):
    """(axes, U): the tool forces f whose joint torques Jᵀf have |Jᵀf| ≤ 1 fill an ellipsoid
    with the same axes U but lengths 1/σ_i (np.inf where σ_i = 0), largest first."""
    raise NotImplementedError

# --------------------------------------------------------------------------
# 4. How lopsided is it?
def condition_number(J):
    """κ = σ_max / σ_min ≥ 1 (np.inf at a singularity). κ = 1: isotropic, every direction alike."""
    raise NotImplementedError

# --------------------------------------------------------------------------
# 5. What a direction costs
def peak_joint_rate(J, direction, speed=1.0):
    """The largest |q̇_i| of the minimum-norm joint rates that move the tool at `speed` along
    the unit vector `direction` (normalise it first): speed · max |J⁺ d|."""
    raise NotImplementedError

# --------------------------------------------------------------------------
# 6. The directions a singular arm can't move in
def lost_directions(J, tol=1e-9):
    """Orthonormal basis (m × k) of the task directions J can't produce: the columns of U (full
    SVD) whose singular value is ≤ tol · σ_max, or missing (when m > n). k = 0: none lost."""
    raise NotImplementedError

# --------------------------------------------------------------------------
# 7. Joint motions that don't move the tool
def self_motions(J, tol=1e-9):
    """Orthonormal basis (n × k) of the null space: joint rates with J q̇ = 0."""
    raise NotImplementedError

# --------------------------------------------------------------------------
# 8. The six-axis arm's three singularities
def singularity_type(q, tol=1e-3):
    """For the six-axis arm, det J = −a2 a3 · sin θ3 · sin θ5 · (a2 cos θ2 + a3 cos(θ2+θ3) +
    d5 sin(θ2+θ3+θ4)). Return the set of the factors that are (nearly) zero:
      'elbow'    |sin θ3| < tol                       (upper and lower arm in line)
      'wrist'    |sin θ5| < tol                       (axes 4 and 6 in line)
      'shoulder' |a2 c2 + a3 c23 + d5 s234| < tol (m)  (wrist centre over the base axis)"""
    raise NotImplementedError

# --------------------------------------------------------------------------
# 9. The best-conditioned posture of a 2R arm
def best_condition_2r(l1, l2, n=20001):
    """(θ2, κ): the elbow angle in (0, π) where the 2R arm's 2 × 2 position Jacobian has the
    smallest condition number, and that number (search a grid of n angles; κ depends on θ2
    only). κ = 1 (isotropic) is possible only when l1 = √2 · l2, at θ2 = 135°.
    Hint: rotating J doesn't change its singular values, so you may use the Jacobian in a frame
    turning with link 1: [[−l2 sin θ2, −l2 sin θ2], [l1 + l2 cos θ2, l2 cos θ2]]."""
    raise NotImplementedError
