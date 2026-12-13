"""Lesson 4.2 reference solutions: singularities and the manipulability ellipse.

Try exercises.py yourself first. These are here so you can check your work.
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
    J = np.asarray(J, float)
    return float(np.sqrt(max(0.0, np.linalg.det(J @ J.T))))


# --------------------------------------------------------------------------
# 2. The velocity ellipsoid
def velocity_ellipse(J):
    """(axes, U): the tool velocities J q̇ for all |q̇| ≤ 1 fill an ellipsoid whose semi-axes
    have lengths σ_i (largest first) along the columns of U, from J = U Σ Vᵀ."""
    U, s, _ = np.linalg.svd(np.asarray(J, float), full_matrices=False)
    return s, U


# --------------------------------------------------------------------------
# 3. The force ellipsoid
def force_ellipse(J):
    """(axes, U): the tool forces f whose joint torques Jᵀf have |Jᵀf| ≤ 1 fill an ellipsoid
    with the same axes U but lengths 1/σ_i (np.inf where σ_i = 0), largest first."""
    s, U = velocity_ellipse(J)
    inv = np.divide(1.0, s, out=np.full_like(s, np.inf), where=s > 1e-12 * max(s.max(), 1e-300))
    order = np.argsort(-inv, kind="stable")
    return inv[order], U[:, order]


# --------------------------------------------------------------------------
# 4. How lopsided is it?
def condition_number(J):
    """κ = σ_max / σ_min ≥ 1 (np.inf at a singularity). κ = 1: isotropic, every direction alike."""
    s = np.linalg.svd(np.asarray(J, float), compute_uv=False)
    return float(np.inf) if s[-1] <= 1e-12 * s[0] else float(s[0] / s[-1])


# --------------------------------------------------------------------------
# 5. What a direction costs
def peak_joint_rate(J, direction, speed=1.0):
    """The largest |q̇_i| of the minimum-norm joint rates that move the tool at `speed` along
    the unit vector `direction` (normalise it first): speed · max |J⁺ d|."""
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    return float(speed * np.max(np.abs(np.linalg.pinv(np.asarray(J, float)) @ d)))


# --------------------------------------------------------------------------
# 6. The directions a singular arm can't move in
def lost_directions(J, tol=1e-9):
    """Orthonormal basis (m × k) of the task directions J can't produce: the columns of U (full
    SVD) whose singular value is ≤ tol · σ_max, or missing (when m > n). k = 0: none lost."""
    J = np.asarray(J, float)
    U, s, _ = np.linalg.svd(J)
    rank = int(np.sum(s > tol * max(s.max(), 1e-300)))
    return U[:, rank:]


# --------------------------------------------------------------------------
# 7. Joint motions that don't move the tool
def self_motions(J, tol=1e-9):
    """Orthonormal basis (n × k) of the null space: joint rates with J q̇ = 0."""
    J = np.asarray(J, float)
    _, s, Vt = np.linalg.svd(J)
    rank = int(np.sum(s > tol * max(s.max(), 1e-300)))
    return Vt[rank:].T


# --------------------------------------------------------------------------
# 8. The six-axis arm's three singularities
def singularity_type(q, tol=1e-3):
    """For the six-axis arm, det J = −a2 a3 · sin θ3 · sin θ5 · (a2 cos θ2 + a3 cos(θ2+θ3) +
    d5 sin(θ2+θ3+θ4)). Return the set of the factors that are (nearly) zero:
      'elbow'    |sin θ3| < tol                       (upper and lower arm in line)
      'wrist'    |sin θ5| < tol                       (axes 4 and 6 in line)
      'shoulder' |a2 c2 + a3 c23 + d5 s234| < tol (m)  (wrist centre over the base axis)"""
    q = np.asarray(q, float)
    out = set()
    if abs(np.sin(q[2])) < tol:
        out.add("elbow")
    if abs(np.sin(q[4])) < tol:
        out.add("wrist")
    if abs(A2 * np.cos(q[1]) + A3 * np.cos(q[1] + q[2]) + D5 * np.sin(q[1] + q[2] + q[3])) < tol:
        out.add("shoulder")
    return out


# --------------------------------------------------------------------------
# 9. The best-conditioned posture of a 2R arm
def best_condition_2r(l1, l2, n=20001):
    """(θ2, κ): the elbow angle in (0, π) where the 2R arm's 2 × 2 position Jacobian has the
    smallest condition number, and that number (search a grid of n angles; κ depends on θ2
    only). κ = 1 (isotropic) is possible only when l1 = √2 · l2, at θ2 = 135°."""
    th = np.linspace(0, np.pi, n)[1:-1]
    # J in a frame turning with link 1: [[−l2 s2, −l2 s2], [l1 + l2 c2, l2 c2]] (rotation keeps σ)
    a, b = -l2 * np.sin(th), l1 + l2 * np.cos(th)
    c, d = -l2 * np.sin(th), l2 * np.cos(th)
    tr = a * a + b * b + c * c + d * d
    det = np.abs(a * d - c * b)
    disc = np.sqrt(np.maximum(tr * tr / 4 - det * det, 0))
    smax, smin = np.sqrt(tr / 2 + disc), np.sqrt(np.maximum(tr / 2 - disc, 0))
    k = smax / smin
    i = int(np.argmin(k))
    return float(th[i]), float(k[i])
