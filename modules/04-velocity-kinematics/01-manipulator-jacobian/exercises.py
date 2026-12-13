"""Lesson 4.1 exercises: the manipulator Jacobian.

Implement each numbered function, then run:

    pytest modules/04-velocity-kinematics/01-manipulator-jacobian

Conventions:
  * Velocities stack angular first, like the twists of Lessons 1.5 and 2.4: (ω; v), a 6-vector.
  * The GEOMETRIC Jacobian J (rows ω; v) gives the angular velocity of the tool and the linear
    velocity of one chosen point on it, both in base coordinates: (ω; v) = J q̇.
  * The SPACE Jacobian J_s of Lesson 2.4 uses the same rows, but its v is the velocity of the
    body point at the BASE origin. The BODY Jacobian J_b expresses the twist in the tool frame.
  * DH tables use Lesson 2.3's standard convention, rows (θ, d, a, α); kinds is a string of
    'R' (revolute, q adds to θ) and 'P' (prismatic, q adds to d).
  * Angles in radians, lengths in metres. NumPy only.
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
    body turning at angular velocity ω: v = v_ref + ω × r. (All 3-vectors.)"""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. The geometric Jacobian from DH frames
def geometric_jacobian(q, dh, kinds=None):
    """6 × n, rows (ω; v): the angular velocity of frame n and the linear velocity of its
    origin o_n, in base coordinates, per unit rate of each joint. Joint i moves about/along
    z_{i−1}, through o_{i−1} (take both from dh_frames):
      revolute:  column = (z_{i−1};  z_{i−1} × (o_n − o_{i−1}))
      prismatic: column = (0;        z_{i−1})"""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Moving the reference point
def shift_reference(J, r):
    """The same Jacobian, but for a reference point displaced by r (base coordinates) on the
    same body: the angular rows are unchanged, the linear rows become v + ω × r, i.e.
    J_v − [r] J_ω. (Use it to put the reference point at the tool tip, or to turn the space
    Jacobian, whose reference point is the base origin, into the geometric one with r = p.)"""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. The body Jacobian
def body_from_space(Js, T):
    """J_b = [Ad_{T⁻¹}] J_s: the same joint twists, expressed in the tool frame T (4 × 4)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. A numerical body Jacobian, for any FK
def numerical_body_jacobian(fk, q, h=1e-6):
    """6 × n central differences on the pose, for any fk(q) returning a 4 × 4 matrix:
    column i = (se3_log(T⁻¹ T(q + h e_i)) − se3_log(T⁻¹ T(q − h e_i))) / 2h, with T = fk(q).
    (The small motion T⁻¹T(q ± h e_i) is seen from the tool, so this is the BODY Jacobian.)"""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Slowing a move down to a speed limit
def speed_limit_scale(jacobians, qdots, v_max):
    """A move sampled as pairs (J_k, q̇_k), J_k the 6 × n geometric Jacobian at the tool point.
    Return the factor s ≤ 1 by which to multiply every joint speed (that is, run the move 1/s
    times slower) so that the tool point's speed |J_v q̇| never exceeds v_max; 1.0 if it never
    does. J_v is rows 3–5 of J."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Jogging: joint rates for a commanded tool velocity
def jog_rates(J, R, v, w=(0.0, 0.0, 0.0), frame="base", lam=0.0):
    """Joint rates for a tool-point velocity v and angular velocity w (3-vectors).
    J: 6 × n geometric Jacobian at the tool point (rows ω; v); R: the tool's 3 × 3 rotation.
      * frame='base': v and w are given in base coordinates;
      * frame='tool': they are given in tool coordinates; rotate them into the base frame
        with R first (a jog "along the tool's own z axis");
      * anything else: raise ValueError.
    Then solve J q̇ = (w; v) by damped least squares, q̇ = Jᵀ(JJᵀ + λ²I)⁻¹(w; v)
    (with λ = 0 that is the exact solution when J is square and invertible)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. Euler-angle rates and the angular velocity
def euler_zyx_rate_matrix(angles):
    """For R = Rz(ψ) Ry(θ) Rx(φ), angles = (ψ, θ, φ): the 3 × 3 matrix E with
    ω = E (ψ̇, θ̇, φ̇), ω in base coordinates. Hint: each angle turns the body about one axis as
    that axis currently sits, so the columns of E are z, Rz(ψ) y and Rz(ψ) Ry(θ) x."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. The analytic Jacobian
def analytic_jacobian(J, angles):
    """6 × n, rows (ψ̇, θ̇, φ̇; ẋ, ẏ, ż) per unit joint rate: [[E⁻¹, 0], [0, I]] J, with J the
    geometric Jacobian at the tool point and E from exercise 8 (use np.linalg.solve, not inv).
    It is singular where E is (cos θ = 0), even when the arm itself is not."""
    raise NotImplementedError
