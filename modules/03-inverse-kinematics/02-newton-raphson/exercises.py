"""Lesson 3.2 exercises: numerical inverse kinematics by Newton–Raphson.

Implement each numbered function, then run:

    pytest modules/03-inverse-kinematics/02-newton-raphson

Conventions:
  * Planar arms: relative joint angles q, link lengths `lengths`, tip at
        x = Σ l_i cos(q_1 + … + q_i),   y = Σ l_i sin(q_1 + … + q_i).
  * Spatial arms: Lesson 2.4's product of exponentials, T(θ) = e^{[S1]θ1} ⋯ e^{[Sn]θn} M,
    screw axes S = (ω, v). The helpers below are given (you wrote them in Lesson 2.4).
  * Angles in radians. Use only NumPy (np.linalg.svd, np.linalg.inv and np.linalg.norm are fine;
    np.linalg.pinv is not, until you have written your own in exercise 4).
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# Given: the product-of-exponentials tools of Lesson 2.4
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def exp_twist(S, theta):
    """e^{[S] θ} for a screw axis S = (ω, v) with |ω| = 1 or ω = 0."""
    S = np.asarray(S, float)
    w, v = S[:3], S[3:]
    T = np.eye(4)
    if np.linalg.norm(w) < 1e-12:
        T[:3, 3] = v * theta
        return T
    K = skew(w)
    T[:3, :3] = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * K @ K
    T[:3, 3] = (np.eye(3) * theta + (1 - np.cos(theta)) * K + (theta - np.sin(theta)) * K @ K) @ v
    return T


def fk_space(M, Slist, thetas):
    """T(θ) = e^{[S1] θ1} ⋯ e^{[Sn] θn} M."""
    T = np.eye(4)
    for S, th in zip(np.asarray(Slist, float), thetas):
        T = T @ exp_twist(S, th)
    return T @ np.asarray(M, float)


def adjoint(T):
    """[Ad_T] = [[R, 0], [[p] R, R]]."""
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, 3:] = R
    A[3:, :3] = skew(p) @ R
    return A


def space_jacobian(Slist, thetas):
    """6 × n: column i is joint i's screw axis at configuration θ, in the space frame
    (Lesson 2.4, Section 7)."""
    T = np.eye(4)
    cols = []
    for S, th in zip(np.asarray(Slist, float), thetas):
        cols.append(adjoint(T) @ S)
        T = T @ exp_twist(S, th)
    return np.array(cols).T


# ==========================================================================
# 1. Planar forward kinematics
def fk_planar(q, lengths):
    """np.array([x, y]): the tip of a planar arm with relative joint angles q (any number of links)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Its Jacobian
def jacobian_planar(q, lengths):
    """The 2 × n matrix J with J[:, i] = ∂(x, y)/∂q_i, computed exactly (no finite differences).
    Hint: turning joint i swings everything beyond it about joint i, so column i is the vector
    from joint i to the tip, (r_x, r_y), turned by 90°: (−r_y, r_x)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. A numerical Jacobian
def numerical_jacobian(f, q, h=1e-6):
    """The m × n matrix of central differences: column i = (f(q + h e_i) − f(q − h e_i)) / (2h),
    for any function f returning an m-vector. (A check for exercise 2, and a fallback for any arm.)"""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. The pseudo-inverse
def pinv_svd(J, rcond=1e-10):
    """The Moore–Penrose pseudo-inverse J⁺ (n × m) of an m × n matrix, from its SVD:
    J = U Σ Vᵀ  →  J⁺ = V Σ⁺ Uᵀ, where Σ⁺ has 1/σ for every singular value σ > rcond · σ_max
    and 0 for the rest. Use np.linalg.svd(J, full_matrices=False)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Newton–Raphson for position
def ik_newton(target, q0, lengths, tol=1e-10, max_iter=50):
    """Solve fk_planar(q) = target by Newton–Raphson. Return (q, converged, errors):
      * repeat: e = target − fk(q); record |e|; stop (converged) if |e| < tol;
                otherwise q ← q + pinv_svd(J(q)) e
      * errors[0] is the error at q0, errors[k] after k steps (so at most max_iter + 1 entries)
      * converged is False if the error is still ≥ tol after max_iter steps."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. The Jacobian transpose: gradient descent
def ik_transpose(target, q0, lengths, alpha=1.0, tol=1e-6, max_iter=10000):
    """The same as ik_newton, but with the step q ← q + α J(q)ᵀ e (gradient descent on
    ½|e|²). Same return value and stopping rule."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. How fast does it converge?
def convergence_order(errors):
    """Estimate the order p of convergence (e_{k+1} ≈ C e_k^p) from a list of errors:
    return the array of p_k = log(e_{k+1}/e_k) / log(e_k/e_{k−1}) for k = 1 … len(errors) − 2.
    (p = 1: each step gains a fixed number of digits. p = 2: each step doubles them.)"""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. The pose error: the matrix logarithm of SE(3)
def se3_log(T):
    """The 6-vector (ω θ, v θ) such that exp_twist((ω, v), θ) = T, with |ω| = 1 and θ ∈ [0, π]
    (Lesson 1.5). Cases:
      * θ = 0 (R = I): return (0, 0, 0, p)
      * otherwise: θ = arccos((tr R − 1)/2); ω from the skew part of R (careful as θ → π);
        v = G⁻¹(θ) p with G⁻¹(θ) = I/θ − [ω]/2 + (1/θ − ½ cot(θ/2)) [ω]²."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Newton–Raphson for a full pose
def ik_pose(T_target, q0, Slist, M, tol=1e-10, max_iter=50):
    """Joint angles putting the tool at T_target (4 × 4). Return (q, converged, iterations):
      * T = fk_space(M, Slist, q);  V_b = se3_log(T⁻¹ T_target)  (the error, seen from the tool)
      * stop (converged, iterations = steps taken) if |V_b[:3]| < tol and |V_b[3:]| < tol
      * J_b = adjoint(T⁻¹) @ space_jacobian(Slist, q)   (the body Jacobian)
      * q ← q + pinv_svd(J_b) V_b
    After max_iter steps without converging return (q, False, max_iter)."""
    raise NotImplementedError
