"""Lesson 3.2 reference solutions: numerical inverse kinematics by Newton–Raphson.

Try exercises.py yourself first. These are here so you can check your work.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# Given: the product-of-exponentials tools of Lesson 2.4 (the same in exercises.py)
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
    """Tip (x, y) of a planar arm with relative joint angles q."""
    phi = np.cumsum(q)
    L = np.asarray(lengths, float)
    return np.array([np.sum(L * np.cos(phi)), np.sum(L * np.sin(phi))])


# --------------------------------------------------------------------------
# 2. Its Jacobian
def jacobian_planar(q, lengths):
    """2 × n matrix of ∂(x, y)/∂q_i. Turning joint i swings everything beyond it about joint i,
    so column i is the tip's position relative to joint i, turned by 90°."""
    phi = np.cumsum(q)
    L = np.asarray(lengths, float)
    tx, ty = L * np.cos(phi), L * np.sin(phi)
    # suffix sums: the tip relative to joint i
    rx, ry = np.cumsum(tx[::-1])[::-1], np.cumsum(ty[::-1])[::-1]
    return np.vstack([-ry, rx])


# --------------------------------------------------------------------------
# 3. A numerical Jacobian
def numerical_jacobian(f, q, h=1e-6):
    """m × n matrix of central differences (f(q + h e_i) − f(q − h e_i)) / 2h."""
    q = np.asarray(q, float)
    cols = []
    for i in range(len(q)):
        dq = np.zeros_like(q)
        dq[i] = h
        cols.append((np.asarray(f(q + dq), float) - np.asarray(f(q - dq), float)) / (2 * h))
    return np.array(cols).T


# --------------------------------------------------------------------------
# 4. The pseudo-inverse
def pinv_svd(J, rcond=1e-10):
    """Moore–Penrose pseudo-inverse from the SVD J = U Σ Vᵀ: J⁺ = V Σ⁺ Uᵀ, where Σ⁺ inverts the
    singular values larger than rcond · σ_max and sets the rest to zero."""
    U, s, Vt = np.linalg.svd(np.asarray(J, float), full_matrices=False)
    cutoff = rcond * (s.max() if s.size else 0.0)
    s_inv = np.array([1 / x if x > cutoff else 0.0 for x in s])
    return Vt.T @ np.diag(s_inv) @ U.T


# --------------------------------------------------------------------------
# 5. Newton–Raphson for position
def ik_newton(target, q0, lengths, tol=1e-10, max_iter=50):
    """(q, converged, errors): iterate q ← q + J⁺(q) (target − fk(q)). errors[k] is |target − fk|
    at the k-th iterate (errors[0] at q0). Stop when the error is below tol."""
    q = np.asarray(q0, float).copy()
    target = np.asarray(target, float)
    errors = []
    for _ in range(max_iter + 1):
        e = target - fk_planar(q, lengths)
        errors.append(float(np.linalg.norm(e)))
        if errors[-1] < tol:
            return q, True, errors
        if len(errors) > max_iter:
            break
        q = q + pinv_svd(jacobian_planar(q, lengths)) @ e
    return q, False, errors


# --------------------------------------------------------------------------
# 6. The Jacobian transpose: gradient descent
def ik_transpose(target, q0, lengths, alpha=1.0, tol=1e-6, max_iter=10000):
    """(q, converged, errors) for q ← q + α Jᵀ(q) (target − fk(q)), which is gradient descent
    on ½|target − fk(q)|². Same output and stopping rule as ik_newton."""
    q = np.asarray(q0, float).copy()
    target = np.asarray(target, float)
    errors = []
    for _ in range(max_iter + 1):
        e = target - fk_planar(q, lengths)
        errors.append(float(np.linalg.norm(e)))
        if errors[-1] < tol:
            return q, True, errors
        if len(errors) > max_iter:
            break
        q = q + alpha * jacobian_planar(q, lengths).T @ e
    return q, False, errors


# --------------------------------------------------------------------------
# 7. How fast does it converge?
def convergence_order(errors):
    """Estimates p_k = log(e_{k+1}/e_k) / log(e_k/e_{k−1}) for k = 1 … len−2 (e_{k+1} ≈ C e_k^p)."""
    e = np.asarray(errors, float)
    return np.log(e[2:] / e[1:-1]) / np.log(e[1:-1] / e[:-2])


# --------------------------------------------------------------------------
# 8. The pose error: the matrix logarithm of SE(3)
def se3_log(T):
    """6-vector (ω θ, v θ) with exp_twist((ω, v), θ) = T: the twist that carries the identity to T
    in unit time. θ ∈ [0, π]."""
    T = np.asarray(T, float)
    R, p = T[:3, :3], T[:3, 3]
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.concatenate([np.zeros(3), p])
    if np.pi - th < 1e-6:
        # θ ≈ π: R ≈ 2 ω ωᵀ − I, take ω from the largest diagonal entry
        k = int(np.argmax(np.diag(R)))
        w = (R[:, k] + np.eye(3)[k]) / np.sqrt(2 * (1 + R[k, k]))
    else:
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    K = skew(w)
    Ginv = np.eye(3) / th - K / 2 + (1 / th - 1 / (2 * np.tan(th / 2))) * K @ K
    return np.concatenate([w * th, (Ginv @ p) * th])


# --------------------------------------------------------------------------
# 9. Newton–Raphson for a full pose
def ik_pose(T_target, q0, Slist, M, tol=1e-10, max_iter=50):
    """(q, converged, iterations): iterate q ← q + J_b⁺ V_b, where V_b = se3_log(T(q)⁻¹ T_target)
    is the pose error seen from the tool and J_b = [Ad_{T(q)⁻¹}] J_s(q) is the body Jacobian.
    Converged when both |ω θ| and |v θ| of V_b are below tol."""
    q = np.asarray(q0, float).copy()
    for k in range(max_iter + 1):
        T = fk_space(M, Slist, q)
        Vb = se3_log(np.linalg.inv(T) @ T_target)
        if np.linalg.norm(Vb[:3]) < tol and np.linalg.norm(Vb[3:]) < tol:
            return q, True, k
        if k == max_iter:
            break
        Jb = adjoint(np.linalg.inv(T)) @ space_jacobian(Slist, q)
        q = q + pinv_svd(Jb) @ Vb
    return q, False, max_iter
