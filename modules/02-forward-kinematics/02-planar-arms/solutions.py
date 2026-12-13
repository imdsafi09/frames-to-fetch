"""Lesson 2.2 reference solutions. Try the exercises yourself first!"""

from __future__ import annotations

import numpy as np


def _rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _trans(x, y=0.0):
    return np.array([[1.0, 0.0, x], [0.0, 1.0, y], [0.0, 0.0, 1.0]])


def fk_2r(theta1, theta2, l1, l2):
    phi = theta1 + theta2
    x = l1 * np.cos(theta1) + l2 * np.cos(phi)
    y = l1 * np.sin(theta1) + l2 * np.sin(phi)
    return float(x), float(y), float(phi)


def link_transform(kind, q, length, alpha=0.0):
    if kind == "R":
        J = _rot(q)
    elif kind == "P":
        J = _trans(q)
    else:
        raise ValueError(f"unknown joint kind {kind!r}")
    return _rot(alpha) @ J @ _trans(length)


def fk_chain(q, kinds, lengths, alphas=None, T_tool=None):
    alphas = np.zeros(len(q)) if alphas is None else alphas
    T = np.eye(3)
    for qi, k, l, a in zip(q, kinds, lengths, alphas):
        T = T @ link_transform(k, qi, l, a)
    return T if T_tool is None else T @ T_tool


def joint_origins(q, kinds, lengths, alphas=None):
    alphas = np.zeros(len(q)) if alphas is None else alphas
    T = np.eye(3)
    pts = [T[:2, 2].copy()]
    for qi, k, l, a in zip(q, kinds, lengths, alphas):
        T = T @ link_transform(k, qi, l, a)
        pts.append(T[:2, 2].copy())
    return np.array(pts)


def absolute_angles(thetas):
    return np.cumsum(thetas)


def workspace_radii(lengths):
    L = np.asarray(lengths, float)
    return float(max(0.0, L.max() - (L.sum() - L.max()))), float(L.sum())


def dexterous_radii(l1, l2, l3):
    inner, outer = abs(l1 - l2) + l3, l1 + l2 - l3
    return None if inner > outer else (float(inner), float(outer))


def tool_error_bound(thetas, lengths, dtheta):
    n = len(thetas)
    pts = joint_origins(thetas, "R" * n, lengths)
    d = np.broadcast_to(np.abs(np.asarray(dtheta, float)), (n,))
    return float(np.sum(np.linalg.norm(pts[-1] - pts[:-1], axis=1) * d))


def joint_path_deviation(q0, q1, lengths, n=200):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    kinds = "R" * len(q0)
    a = fk_chain(q0, kinds, lengths)[:2, 2]
    b = fk_chain(q1, kinds, lengths)[:2, 2]
    ab = b - a
    worst = 0.0
    for s in np.linspace(0, 1, n):
        p = fk_chain(q0 + s * (q1 - q0), kinds, lengths)[:2, 2]
        t = 0.0 if ab @ ab == 0 else np.clip((p - a) @ ab / (ab @ ab), 0, 1)
        worst = max(worst, float(np.linalg.norm(p - (a + t * ab))))
    return worst
