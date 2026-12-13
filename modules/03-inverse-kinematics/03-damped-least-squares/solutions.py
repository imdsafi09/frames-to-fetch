"""Lesson 3.3 reference solutions: damped least squares, redundancy and joint limits.

Try exercises.py yourself first. These are here so you can check your work.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# Given: the planar arm of Lesson 3.2 (the same in exercises.py)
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
    """Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e: the step minimising |J Δq − e|² + λ² |Δq|²."""
    J = np.asarray(J, float)
    m = J.shape[0]
    return J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(m), np.asarray(e, float))


# --------------------------------------------------------------------------
# 2. What damping does to each singular value
def damped_gains(sigmas, lam):
    """σ / (σ² + λ²) for each singular value: the factor DLS applies along each singular
    direction, in place of the pseudo-inverse's 1/σ. A zero σ gives a zero gain."""
    s = np.asarray(sigmas, float)
    den = s ** 2 + lam ** 2
    return np.divide(s, den, out=np.zeros_like(s), where=den > 0)


# --------------------------------------------------------------------------
# 3. Damping only where it is needed
def adaptive_damping(sigma_min, eps=0.05, lam_max=0.1):
    """λ = 0 while σ_min ≥ ε; below it λ² = (1 − (σ_min/ε)²) λ_max², rising smoothly to λ_max
    at the singularity itself."""
    if sigma_min >= eps:
        return 0.0
    return float(lam_max * np.sqrt(1 - (sigma_min / eps) ** 2))


# --------------------------------------------------------------------------
# 4. IK by damped least squares
def ik_dls(target, q0, lengths, lam=0.05, tol=1e-10, max_iter=200):
    """(q, converged, errors) for q ← q + dls_step(J, e, λ), with the same bookkeeping as
    Lesson 3.2's ik_newton: errors[k] = |e| after k steps."""
    q = np.asarray(q0, float).copy()
    target = np.asarray(target, float)
    errors = []
    for k in range(max_iter + 1):
        e = target - fk_planar(q, lengths)
        errors.append(float(np.linalg.norm(e)))
        if errors[-1] < tol:
            return q, True, errors
        if k == max_iter:
            break
        q = q + dls_step(jacobian_planar(q, lengths), e, lam)
    return q, False, errors


# --------------------------------------------------------------------------
# 5. The null-space projector
def nullspace_projector(J):
    """N = I − J⁺ J: projects any joint motion onto the motions that leave the task unchanged."""
    J = np.asarray(J, float)
    return np.eye(J.shape[1]) - np.linalg.pinv(J) @ J


# --------------------------------------------------------------------------
# 6. A cost that dislikes joint limits
def joint_limit_gradient(q, limits):
    """Gradient of H(q) = ½ Σ ((q_i − c_i) / (hi_i − lo_i))², c_i the middle of joint i's range:
    (q − c) / (hi − lo)². limits is an (n, 2) array of [lo, hi]."""
    lim = np.asarray(limits, float)
    lo, hi = lim[:, 0], lim[:, 1]
    return (np.asarray(q, float) - (lo + hi) / 2) / (hi - lo) ** 2


# --------------------------------------------------------------------------
# 7. Primary task plus a secondary one
def redundant_step(J, e, z, lam=0.0):
    """Δq = J♯ e + N z: the primary step (pseudo-inverse if λ = 0, else damped least squares)
    plus the joint motion z projected onto the null space, N = I − J⁺J."""
    J = np.asarray(J, float)
    primary = np.linalg.pinv(J) @ e if lam == 0 else dls_step(J, e, lam)
    return primary + nullspace_projector(J) @ np.asarray(z, float)


# --------------------------------------------------------------------------
# 8. IK that respects joint limits
def ik_with_limits(target, q0, lengths, limits, lam=0.01, k=0.5, tol=1e-8, max_iter=500, e_max=0.05):
    """(q, converged, errors). Each iteration:
      0. clamp the error to length e_max (aim a short way towards the target, not all the way);
      1. z = −k ∇H(q) (move away from the limits, in the null space);
      2. solve Δq = redundant_step for the FREE joints, with the error left after the
         fixed joints' motion;
      3. any free joint the step would carry past a limit is fixed at that limit (its Δq ends
         exactly there); repeat 2–3 until no free joint overshoots;
      4. q ← q + Δq (every joint is then within its limits)."""
    lim = np.asarray(limits, float)
    lo, hi = lim[:, 0], lim[:, 1]
    q = np.clip(np.asarray(q0, float), lo, hi)
    target = np.asarray(target, float)
    n = len(q)
    errors = []
    for it in range(max_iter + 1):
        e = target - fk_planar(q, lengths)
        errors.append(float(np.linalg.norm(e)))
        if errors[-1] < tol:
            return q, True, errors
        if it == max_iter:
            break
        if errors[-1] > e_max:
            e = e * (e_max / errors[-1])
        J = jacobian_planar(q, lengths)
        z = -k * joint_limit_gradient(q, lim)
        fixed = np.zeros(n, bool)
        dq = np.zeros(n)
        for _ in range(n):
            free = ~fixed
            dq[free] = redundant_step(J[:, free], e - J[:, fixed] @ dq[fixed], z[free], lam)
            over = free & ((q + dq > hi + 1e-12) | (q + dq < lo - 1e-12))
            if not over.any():
                break
            dq[over] = np.clip(q + dq, lo, hi)[over] - q[over]
            fixed |= over
        q = np.clip(q + dq, lo, hi)
    return q, False, errors


# --------------------------------------------------------------------------
# 9. Self-motion: moving the joints without moving the tip
def self_motion(q0, lengths, z, steps=50, step=0.02):
    """(steps + 1, n) array of configurations: from q0, repeatedly move by `step` (radians) along
    the null-space direction N z / |N z|, then take one Newton step back onto the original tip
    position. Stops early (fewer rows) if N z vanishes."""
    q = np.asarray(q0, float).copy()
    p0 = fk_planar(q, lengths)
    z = np.asarray(z, float)
    out = [q.copy()]
    for _ in range(steps):
        J = jacobian_planar(q, lengths)
        d = nullspace_projector(J) @ z
        nd = np.linalg.norm(d)
        if nd < 1e-9:
            break
        q = q + step * d / nd
        q = q + np.linalg.pinv(jacobian_planar(q, lengths)) @ (p0 - fk_planar(q, lengths))
        out.append(q.copy())
    return np.array(out)
