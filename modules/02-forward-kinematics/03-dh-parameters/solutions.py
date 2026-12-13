"""Lesson 2.3 reference solutions: Denavit–Hartenberg parameters.

Try exercises.py yourself first. These are here so you can check your work.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9


# --------------------------------------------------------------------------
# 1. One link, standard DH
def dh_transform(theta, d, a, alpha):
    """Rot_z(θ) · Trans_z(d) · Trans_x(a) · Rot_x(α), a 4×4 matrix."""
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ])


def _row_with_q(row, kind, q):
    theta, d, a, alpha = row
    if kind == "R":
        theta = theta + q
    elif kind == "P":
        d = d + q
    else:
        raise ValueError(f"joint kind must be 'R' or 'P', not {kind!r}")
    return theta, d, a, alpha


# --------------------------------------------------------------------------
# 2. The whole arm
def fk_dh(q, dh, kinds=None, T_base=None, T_tool=None):
    """Pose of frame n in the world: T_base · A_1(q_1) ⋯ A_n(q_n) · T_tool."""
    dh = np.asarray(dh, float)
    kinds = kinds or "R" * len(dh)
    T = np.eye(4) if T_base is None else np.asarray(T_base, float).copy()
    for row, kind, qi in zip(dh, kinds, q):
        T = T @ dh_transform(*_row_with_q(row, kind, qi))
    if T_tool is not None:
        T = T @ np.asarray(T_tool, float)
    return T


# --------------------------------------------------------------------------
# 3. Every frame
def dh_frames(q, dh, kinds=None):
    """(n + 1, 4, 4) array: frame 0 (the identity), then 0T1, 0T2, …, 0Tn."""
    dh = np.asarray(dh, float)
    kinds = kinds or "R" * len(dh)
    out = [np.eye(4)]
    for row, kind, qi in zip(dh, kinds, q):
        out.append(out[-1] @ dh_transform(*_row_with_q(row, kind, qi)))
    return np.array(out)


# --------------------------------------------------------------------------
# 4. Where the joint axes are
def joint_axes(q, dh, kinds=None):
    """(points, directions), each (n, 3): joint i moves along/about z_{i−1}, through o_{i−1}."""
    F = dh_frames(q, dh, kinds)[:-1]
    return F[:, :3, 3].copy(), F[:, :3, 2].copy()


# --------------------------------------------------------------------------
# 5. One link, modified (Craig) DH
def mdh_transform(alpha_prev, a_prev, theta, d):
    """Rot_x(α_{i−1}) · Trans_x(a_{i−1}) · Rot_z(θ_i) · Trans_z(d_i)."""
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha_prev), np.sin(alpha_prev)
    return np.array([
        [ct, -st, 0.0, a_prev],
        [st * ca, ct * ca, -sa, -sa * d],
        [st * sa, ct * sa, ca, ca * d],
        [0.0, 0.0, 0.0, 1.0],
    ])


# --------------------------------------------------------------------------
# 6. Standard table → modified table
def std_to_modified(dh):
    """Rows (θ, d, a, α) → rows (α_{i−1}, a_{i−1}, θ_i, d_i), plus the 4×4 tool transform
    Trans_x(a_n) Rot_x(α_n) left over at the end."""
    dh = np.asarray(dh, float)
    mdh = np.zeros_like(dh)
    mdh[:, 2] = dh[:, 0]
    mdh[:, 3] = dh[:, 1]
    mdh[1:, 0] = dh[:-1, 3]
    mdh[1:, 1] = dh[:-1, 2]
    T_tool = dh_transform(0.0, 0.0, dh[-1, 2], dh[-1, 3])
    return mdh, T_tool


# --------------------------------------------------------------------------
# 7. The common normal of two lines
def common_normal(p1, u1, p2, u2):
    """(distance, foot1, foot2): the shortest segment between line 1 (through p1, along u1)
    and line 2. Parallel lines: foot1 = p1 and foot2 is p1 projected onto line 2."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    u1 = np.asarray(u1, float) / np.linalg.norm(u1)
    u2 = np.asarray(u2, float) / np.linalg.norm(u2)
    w = p2 - p1
    if np.linalg.norm(np.cross(u1, u2)) < EPS:
        f1 = p1
        f2 = p2 - (w @ u2) * u2
    else:
        b, d1, d2 = u1 @ u2, u1 @ w, u2 @ w
        den = 1 - b * b
        f1 = p1 + (d1 - b * d2) / den * u1
        f2 = p2 + (b * d1 - d2) / den * u2
    return float(np.linalg.norm(f2 - f1)), f1, f2


# --------------------------------------------------------------------------
# 8. Placing the next frame
def dh_step(T_prev, p, u):
    """Given frame i−1 (4×4; its z axis is joint i) and the next z axis (the line through p
    along u), place frame i by the DH rules and return ((θ, d, a, α), T_i)."""
    T_prev = np.asarray(T_prev, float)
    x0, z0, o0 = T_prev[:3, 0], T_prev[:3, 2], T_prev[:3, 3]
    p = np.asarray(p, float)
    u = np.asarray(u, float) / np.linalg.norm(u)
    c = np.cross(z0, u)
    if np.linalg.norm(c) < EPS:  # parallel
        f2 = p + ((o0 - p) @ u) * u
        v = f2 - o0
        if np.linalg.norm(v) < EPS:  # the same line: keep x, put the origin at p
            origin, x = o0 + ((p - o0) @ z0) * z0, x0
        else:  # the common normal through o_{i−1}: d = 0
            origin, x = f2, v / np.linalg.norm(v)
    else:
        dist, f1, f2 = common_normal(o0, z0, p, u)
        if dist < EPS:  # intersecting
            origin, x = f1, c / np.linalg.norm(c)
        else:  # skew
            origin, x = f2, (f2 - f1) / dist
    y = np.cross(u, x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = x, y, u, origin
    theta = np.arctan2(np.cross(x0, x) @ z0, x0 @ x)
    d = (origin - o0) @ z0
    a = (origin - o0) @ x
    alpha = np.arctan2(np.cross(z0, u) @ x, z0 @ u)
    return (float(theta), float(d), float(a), float(alpha)), T


# --------------------------------------------------------------------------
# 9. A whole table from the joint axes
def dh_from_axes(T0, lines):
    """T0: frame 0 (its z axis is joint 1). lines: [(p, u), …] for z_1 … z_n. Returns
    (table (n, 4) of rows (θ, d, a, α) at the current pose, frames (n + 1, 4, 4))."""
    frames = [np.asarray(T0, float)]
    table = []
    for p, u in lines:
        params, T = dh_step(frames[-1], p, u)
        table.append(params)
        frames.append(T)
    return np.array(table), np.array(frames)
