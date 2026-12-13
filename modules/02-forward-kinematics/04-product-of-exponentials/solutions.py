"""Lesson 2.4 reference solutions: the product of exponentials.

Try exercises.py yourself first. These are here so you can check your work.
"""

from __future__ import annotations

import numpy as np


def _skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


# --------------------------------------------------------------------------
# 1. A joint's screw axis
def screw_axis(kind, direction, point=None, pitch=0.0):
    """6-vector S = (ω, v). Revolute "R": ω is the unit direction, v = −ω × q + h ω for a point
    q on the axis and pitch h. Prismatic "P": ω = 0, v is the unit direction."""
    u = np.asarray(direction, float)
    u = u / np.linalg.norm(u)
    if kind == "R":
        if point is None:
            raise ValueError("a revolute joint needs a point on its axis")
        q = np.asarray(point, float)
        return np.concatenate([u, -np.cross(u, q) + pitch * u])
    if kind == "P":
        return np.concatenate([np.zeros(3), u])
    raise ValueError(f"joint kind must be 'R' or 'P', not {kind!r}")


# --------------------------------------------------------------------------
# 2. The 4×4 matrix of a twist
def twist_matrix(S):
    """[S] = [[ [ω], v ], [0, 0]], the 4×4 element of se(3)."""
    S = np.asarray(S, float)
    out = np.zeros((4, 4))
    out[:3, :3] = _skew(S[:3])
    out[:3, 3] = S[3:]
    return out


# --------------------------------------------------------------------------
# 3. The exponential
def exp_twist(S, theta):
    """e^{[S] θ} in closed form. Works for any S: if ω ≠ 0 it is rescaled to a unit
    axis (and θ by |ω|); if ω = 0 the result is a pure translation by v θ."""
    S = np.asarray(S, float)
    w, v = S[:3], S[3:]
    n = np.linalg.norm(w)
    T = np.eye(4)
    if n < 1e-12:
        T[:3, 3] = v * theta
        return T
    w, v, th = w / n, v / n, theta * n
    K = _skew(w)
    T[:3, :3] = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    T[:3, 3] = (np.eye(3) * th + (1 - np.cos(th)) * K + (th - np.sin(th)) * K @ K) @ v
    return T


# --------------------------------------------------------------------------
# 4. Forward kinematics, space form
def fk_space(M, Slist, thetas):
    """T(θ) = e^{[S1] θ1} ⋯ e^{[Sn] θn} M, with the screw axes in the space frame at home."""
    T = np.eye(4)
    for S, th in zip(np.asarray(Slist, float), thetas):
        T = T @ exp_twist(S, th)
    return T @ np.asarray(M, float)


# --------------------------------------------------------------------------
# 5. The adjoint
def adjoint(T):
    """6×6 [Ad_T] = [[R, 0], [[p] R, R]]: re-expresses a twist (ω, v) in another frame."""
    T = np.asarray(T, float)
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, 3:] = R
    A[3:, :3] = _skew(p) @ R
    return A


# --------------------------------------------------------------------------
# 6. Space axes → body axes
def space_to_body(M, Slist):
    """B_i = [Ad_{M⁻¹}] S_i: each screw axis expressed in the tool frame at home. (n, 6)."""
    A = adjoint(np.linalg.inv(np.asarray(M, float)))
    return np.array([A @ S for S in np.asarray(Slist, float)])


# --------------------------------------------------------------------------
# 7. Forward kinematics, body form
def fk_body(M, Blist, thetas):
    """T(θ) = M e^{[B1] θ1} ⋯ e^{[Bn] θn}."""
    T = np.asarray(M, float).copy()
    for B, th in zip(np.asarray(Blist, float), thetas):
        T = T @ exp_twist(B, th)
    return T


# --------------------------------------------------------------------------
# 8. From a DH table to PoE
def _dh(theta, d, a, alpha):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


def poe_from_dh(dh, kinds=None):
    """(M, Slist) for the arm a standard DH table describes (rows θ, d, a, α; joint variables
    added to θ for "R", to d for "P"). Home is q = 0; joint i's axis is z_{i−1} through o_{i−1}."""
    dh = np.asarray(dh, float)
    kinds = kinds or "R" * len(dh)
    T = np.eye(4)
    Slist = []
    for row, kind in zip(dh, kinds):
        Slist.append(screw_axis(kind, T[:3, 2], T[:3, 3]))
        T = T @ _dh(*row)
    return T, np.array(Slist)


# --------------------------------------------------------------------------
# 9. Where the axes are now
def space_axes(Slist, thetas):
    """(n, 6): the screw axes at configuration θ, in the space frame:
    S_i(θ) = [Ad_{e^{[S1]θ1} ⋯ e^{[S_{i−1}]θ_{i−1}}}] S_i. (These are the columns of the
    space Jacobian of Module 4.)"""
    T = np.eye(4)
    out = []
    for S, th in zip(np.asarray(Slist, float), thetas):
        out.append(adjoint(T) @ S)
        T = T @ exp_twist(S, th)
    return np.array(out)
