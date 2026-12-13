"""Lesson 3.3 exercises: damped least squares, redundancy and joint limits.

Implement each numbered function, then run:

    pytest modules/03-inverse-kinematics/03-damped-least-squares

Conventions (as in Lesson 3.2):
  * Planar arms: relative joint angles q, link lengths `lengths`; fk_planar and
    jacobian_planar are given below.
  * Joint limits: an (n, 2) array whose rows are [lo, hi], in radians.
  * Use only NumPy. np.linalg.pinv and np.linalg.solve are allowed now (you wrote a
    pseudo-inverse in Lesson 3.2).
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# Given: the planar arm of Lesson 3.2
def fk_planar(q, lengths):
    """Tip (x, y) of a planar arm with relative joint angles q."""
    phi = np.cumsum(q)
    L = np.asarray(lengths, float)
    return np.array([np.sum(L * np.cos(phi)), np.sum(L * np.sin(phi))])


def jacobian_planar(q, lengths):
    """2 × n Jacobian of fk_planar: column i is the vector from joint i to the tip, turned by 90°."""
    phi = np.cumsum(q)
    L = np.asarray(lengths, float)
    tx, ty = L * np.cos(phi), L * np.sin(phi)
    rx, ry = np.cumsum(tx[::-1])[::-1], np.cumsum(ty[::-1])[::-1]
    return np.vstack([-ry, rx])


# ==========================================================================
# 1. The damped least-squares step
def dls_step(J, e, lam):
    """The step Δq minimising |J Δq − e|² + λ² |Δq|²:
        Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e      (I is m × m, m = number of rows of J).
    Use np.linalg.solve rather than forming the inverse."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. What damping does to each singular value
def damped_gains(sigmas, lam):
    """The gain σ / (σ² + λ²) for each singular value σ (an array): what DLS multiplies the error
    by along each singular direction, where the pseudo-inverse uses 1/σ. Return 0 where σ = 0
    (even when λ = 0)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Damping only where it is needed
def adaptive_damping(sigma_min, eps=0.05, lam_max=0.1):
    """The damping factor λ for the current smallest singular value:
        λ = 0                                   if σ_min ≥ ε
        λ = λ_max √(1 − (σ_min / ε)²)          otherwise.
    Return a float."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. IK by damped least squares
def ik_dls(target, q0, lengths, lam=0.05, tol=1e-10, max_iter=200):
    """Lesson 3.2's ik_newton with the DLS step: q ← q + dls_step(J(q), e, λ).
    Return (q, converged, errors) with errors[k] = |target − fk(q)| after k steps (errors[0] at q0);
    stop when |e| < tol, or after max_iter steps (converged = False)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. The null-space projector
def nullspace_projector(J):
    """N = I − J⁺ J (n × n). For any z, N z is a joint motion with J (N z) = 0: the task doesn't
    feel it."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. A cost that dislikes joint limits
def joint_limit_gradient(q, limits):
    """The gradient of H(q) = ½ Σ_i ((q_i − c_i) / (hi_i − lo_i))², where c_i = (lo_i + hi_i)/2 is
    the middle of joint i's range. Moving along −∇H pushes every joint towards its middle, most
    strongly for joints with a small range."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Primary task plus a secondary one
def redundant_step(J, e, z, lam=0.0):
    """Δq = J♯ e + N z, where J♯ e is the primary step (np.linalg.pinv(J) @ e if λ = 0, else
    dls_step(J, e, λ)), z is the joint motion a secondary task would like, and N is the
    null-space projector of exercise 5."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. IK that respects joint limits
def ik_with_limits(target, q0, lengths, limits, lam=0.01, k=0.5, tol=1e-8, max_iter=500, e_max=0.05):
    """Reach target without ever leaving the joint limits. Start from q0 clipped into the limits.
    Each iteration (stop when |e| < tol, measured BEFORE clamping; give up after max_iter steps):
      0. if |e| > e_max, scale e down to length e_max (aim a short way towards the target)
      1. z = −k · joint_limit_gradient(q, limits)
      2. fixed = no joints; Δq = 0
      3. for the FREE joints solve  Δq_free = redundant_step(J_free, e − J_fixed Δq_fixed, z_free, λ)
         (J_free / J_fixed: the columns of J for the free / fixed joints)
      4. every free joint with q + Δq outside its limits: set its Δq so it lands exactly ON the limit,
         and mark it fixed; if there were any, go back to 3 (at most n times)
      5. q ← clip(q + Δq)
    Return (q, converged, errors) like ik_dls."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Self-motion: moving the joints without moving the tip
def self_motion(q0, lengths, z, steps=50, step=0.02):
    """Explore the configurations that put the tip where fk(q0) puts it. From q0, repeat `steps`
    times:
      d = N(q) z;  stop if |d| < 1e-9;  q ← q + step · d / |d|
      q ← q + J(q)⁺ (p0 − fk(q))         (one Newton correction back onto p0 = fk(q0))
    Return an array of all configurations visited, q0 first: shape (k + 1, n)."""
    raise NotImplementedError
