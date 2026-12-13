"""Lesson 4.1 reference solutions: the manipulator Jacobian.

Try exercises.py yourself first. These are here so you can check your work.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# Given: tools from Lessons 2.3, 2.4 and 3.2 (the same in exercises.py)
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def dh_transform(theta, d, a, alpha):
    """Rot_z(θ) · Trans_z(d) · Trans_x(a) · Rot_x(α) (Lesson 2.3)."""
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def dh_frames(q, dh, kinds=None):
    """(n + 1, 4, 4): frame 0 (the identity), then 0T1, …, 0Tn. kinds: 'R'/'P' per joint."""
    dh = np.asarray(dh, float)
    kinds = kinds or "R" * len(dh)
    out = [np.eye(4)]
    for (theta, d, a, alpha), kind, qi in zip(dh, kinds, q):
        if kind == "R":
            theta = theta + qi
        else:
            d = d + qi
        out.append(out[-1] @ dh_transform(theta, d, a, alpha))
    return np.array(out)


def exp_twist(S, theta):
    """e^{[S] θ} for a screw axis S = (ω, v) with |ω| = 1 or ω = 0 (Lesson 2.4)."""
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


def adjoint(T):
    """[Ad_T] = [[R, 0], [[p] R, R]] (Lesson 2.4)."""
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, 3:] = R
    A[3:, :3] = skew(p) @ R
    return A


def se3_log(T):
    """(ω θ, v θ) with exp_twist((ω, v), θ) = T (Lesson 3.2, exercise 8)."""
    R, p = T[:3, :3], T[:3, 3]
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-12:
        return np.concatenate([np.zeros(3), p])
    if np.pi - th < 1e-6:
        k = int(np.argmax(np.diag(R)))
        w = (R[:, k] + np.eye(3)[k]) / np.sqrt(2 * (1 + R[k, k]))
    else:
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    K = skew(w)
    Ginv = np.eye(3) / th - K / 2 + (1 / th - 1 / (2 * np.tan(th / 2))) * K @ K
    return np.concatenate([w * th, Ginv @ p * th])


# ==========================================================================
# 1. The velocity of a point on a rigid body
def point_velocity(omega, v_ref, r):
    """Velocity of a body point at offset r from a reference point that moves at v_ref, the
    body turning at ω: v = v_ref + ω × r."""
    return np.asarray(v_ref, float) + np.cross(omega, r)


# --------------------------------------------------------------------------
# 2. The geometric Jacobian from DH frames
def geometric_jacobian(q, dh, kinds=None):
    """6 × n, rows (ω; v): the angular velocity of frame n and the linear velocity of its
    origin, both in base coordinates. Joint i moves about/along z_{i−1} through o_{i−1}:
      revolute:  column = (z_{i−1};  z_{i−1} × (o_n − o_{i−1}))
      prismatic: column = (0;        z_{i−1})"""
    F = dh_frames(q, dh, kinds)
    kinds = kinds or "R" * len(q)
    on = F[-1][:3, 3]
    cols = []
    for i, kind in enumerate(kinds):
        z, o = F[i][:3, 2], F[i][:3, 3]
        cols.append(np.r_[z, np.cross(z, on - o)] if kind == "R" else np.r_[np.zeros(3), z])
    return np.array(cols).T


# --------------------------------------------------------------------------
# 3. Moving the reference point
def shift_reference(J, r):
    """The same Jacobian for a reference point displaced by r (base coordinates): angular rows
    unchanged, linear rows v + ω × r, i.e. J_v − [r] J_ω. From the space Jacobian (reference
    point: the base origin) with r = p this gives the geometric Jacobian at p."""
    J = np.asarray(J, float)
    return np.vstack([J[:3], J[3:] - skew(r) @ J[:3]])


# --------------------------------------------------------------------------
# 4. The body Jacobian
def body_from_space(Js, T):
    """J_b = [Ad_{T⁻¹}] J_s: the same joint twists, seen from the tool frame T."""
    return adjoint(np.linalg.inv(T)) @ np.asarray(Js, float)


# --------------------------------------------------------------------------
# 5. A numerical body Jacobian, for any FK
def numerical_body_jacobian(fk, q, h=1e-6):
    """6 × n: column i = (log(T⁻¹ T(q + h e_i)) − log(T⁻¹ T(q − h e_i))) / 2h, T = fk(q)."""
    q = np.asarray(q, float)
    Tinv = np.linalg.inv(fk(q))
    cols = []
    for i in range(len(q)):
        dq = np.zeros(len(q))
        dq[i] = h
        cols.append((se3_log(Tinv @ fk(q + dq)) - se3_log(Tinv @ fk(q - dq))) / (2 * h))
    return np.array(cols).T


# --------------------------------------------------------------------------
# 6. Slowing a move down to a speed limit
def speed_limit_scale(jacobians, qdots, v_max):
    """A move sampled as (J_k, q̇_k), J_k a 6 × n geometric Jacobian at the tool point.
    Return the factor s ≤ 1 to multiply every joint speed by (run the move 1/s times slower) so
    that the tool point's speed |J_v q̇| never exceeds v_max. 1 if it never does."""
    peak = max(np.linalg.norm(np.asarray(J)[3:] @ qd) for J, qd in zip(jacobians, qdots))
    return 1.0 if peak <= v_max else v_max / peak


# --------------------------------------------------------------------------
# 7. Jogging: joint rates for a commanded tool velocity
def jog_rates(J, R, v, w=(0.0, 0.0, 0.0), frame="base", lam=0.0):
    """Joint rates for a tool-point velocity v and angular velocity w (each a 3-vector).
    J: 6 × n geometric Jacobian at the tool point (rows ω; v); R: the tool's rotation matrix.
    frame='base': v and w are in base coordinates; frame='tool': in tool coordinates, so first
    rotate them into the base frame with R. Solve J q̇ = (w; v) by damped least squares,
    q̇ = Jᵀ(JJᵀ + λ²I)⁻¹(w; v) (λ = 0: the exact solution for a square, invertible J)."""
    v, w = np.asarray(v, float), np.asarray(w, float)
    if frame == "tool":
        v, w = R @ v, R @ w
    elif frame != "base":
        raise ValueError("frame must be 'base' or 'tool'")
    J = np.asarray(J, float)
    V = np.r_[w, v]
    return J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), V)


# --------------------------------------------------------------------------
# 8. Euler-angle rates and the angular velocity
def euler_zyx_rate_matrix(angles):
    """For R = Rz(ψ) Ry(θ) Rx(φ), angles = (ψ, θ, φ): the matrix E with ω = E (ψ̇, θ̇, φ̇),
    ω in base coordinates. Its columns are the three rotation axes as they currently sit:
    z, Rz(ψ) y, Rz(ψ) Ry(θ) x."""
    psi, th, _ = angles
    cps, sps, cth, sth = np.cos(psi), np.sin(psi), np.cos(th), np.sin(th)
    return np.array([[0, -sps, cps * cth], [0, cps, sps * cth], [1, 0, -sth]])


# --------------------------------------------------------------------------
# 9. The analytic Jacobian
def analytic_jacobian(J, angles):
    """6 × n: rows (ψ̇, θ̇, φ̇; ẋ, ẏ, ż) per unit joint rate: [[E⁻¹, 0], [0, I]] J, J the geometric
    Jacobian at the tool point. Singular where E is (cos θ = 0) even if J is not."""
    J = np.asarray(J, float)
    return np.vstack([np.linalg.solve(euler_zyx_rate_matrix(angles), J[:3]), J[3:]])
