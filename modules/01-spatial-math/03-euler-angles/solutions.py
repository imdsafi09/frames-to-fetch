"""Lesson 1.3 reference solutions. Try the exercises yourself first!"""

from __future__ import annotations

import numpy as np


def _rot(axis: str, t: float) -> np.ndarray:
    c, s = np.cos(t), np.sin(t)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis.lower()]


_E = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


def ypr_to_R(yaw, pitch, roll):
    return _rot("z", yaw) @ _rot("y", pitch) @ _rot("x", roll)


def R_to_ypr(R, eps=1e-9):
    pitch = float(np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0])))
    if abs(np.cos(pitch)) < eps:
        # Only yaw ∓ roll is defined; with roll = 0: r12 = -sin(yaw), r22 = cos(yaw).
        return float(np.arctan2(-R[0, 1], R[1, 1])), pitch, 0.0
    return float(np.arctan2(R[1, 0], R[0, 0])), pitch, float(np.arctan2(R[2, 1], R[2, 2]))


def _check(seq):
    seq = seq.lower()
    if len(seq) != 3 or any(a not in "xyz" for a in seq) or seq[0] == seq[1] or seq[1] == seq[2]:
        raise ValueError(f"invalid Euler sequence {seq!r}")
    return seq


def euler_to_R(seq, angles, intrinsic=True):
    a1, a2, a3 = _check(seq)
    q1, q2, q3 = angles
    A, B, C = _rot(a1, q1), _rot(a2, q2), _rot(a3, q3)
    return A @ B @ C if intrinsic else C @ B @ A


def euler_rate_matrix(seq, angles):
    a1, a2, a3 = _check(seq)
    _, q2, q3 = angles
    R2t, R3t = _rot(a2, q2).T, _rot(a3, q3).T
    return np.column_stack([R3t @ R2t @ _E[a1], R3t @ _E[a2], _E[a3]])


def is_gimbal_locked(seq, angles, tol=1e-6):
    return bool(abs(np.linalg.det(euler_rate_matrix(seq, angles))) < tol)


def euler_rates(seq, angles, omega_body):
    if is_gimbal_locked(seq, angles):
        raise ValueError(f"{seq} is gimbal-locked at these angles")
    return np.linalg.solve(euler_rate_matrix(seq, angles), np.asarray(omega_body, float))


def _skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def exp_so3(phi):
    phi = np.asarray(phi, float)
    th = np.linalg.norm(phi)
    if th < 1e-12:
        return np.eye(3) + _skew(phi)
    K = _skew(phi / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def log_so3(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = float(np.arccos(c))
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:
        B = (R + np.eye(3)) / 2
        k = B[:, int(np.argmax(np.diag(B)))]
        return th * k / np.linalg.norm(k)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return th * w / np.linalg.norm(w)


def interpolate(R0, R1, s):
    return R0 @ exp_so3(s * log_so3(R0.T @ R1))
