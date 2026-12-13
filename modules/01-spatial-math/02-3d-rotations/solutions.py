"""Lesson 1.2 reference solutions. Try the exercises yourself first!"""

from __future__ import annotations

import numpy as np


def rotx(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def roty(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rotz(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def is_rotation(R: np.ndarray, tol: float = 1e-6) -> bool:
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        return False
    return bool(np.allclose(R.T @ R, np.eye(3), atol=tol) and abs(np.linalg.det(R) - 1.0) < tol)


def skew(w: np.ndarray) -> np.ndarray:
    x, y, z = w
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)


def unskew(S: np.ndarray) -> np.ndarray:
    return np.array([S[2, 1], S[0, 2], S[1, 0]], dtype=float)


def axis_angle_to_R(axis: np.ndarray, theta: float) -> np.ndarray:
    k = np.asarray(axis, dtype=float)
    k = k / np.linalg.norm(k)
    K = skew(k)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def R_to_axis_angle(R: np.ndarray) -> tuple[np.ndarray, float]:
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    theta = float(np.arccos(c))
    if theta < 1e-9:
        return np.array([1.0, 0.0, 0.0]), 0.0
    if np.pi - theta < 1e-6:
        B = (R + np.eye(3)) / 2  # = k kᵀ
        j = int(np.argmax(np.diag(B)))
        k = B[:, j]
        return k / np.linalg.norm(k), theta
    k = unskew(R - R.T) / (2 * np.sin(theta))
    return k / np.linalg.norm(k), theta


def angle_between(R1: np.ndarray, R2: np.ndarray) -> float:
    return R_to_axis_angle(R1.T @ R2)[1]


def orthonormalize(M: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M)
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    return U @ Vt


def exp_so3(w: np.ndarray) -> np.ndarray:
    """exp([w]x): rotation by |w| about w/|w|."""
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3) + skew(w)  # first-order; exact enough at this size
    return axis_angle_to_R(w / theta, theta)


def integrate_gyro(R0: np.ndarray, omegas_body: np.ndarray, dt: float) -> np.ndarray:
    out = np.empty((len(omegas_body) + 1, 3, 3))
    out[0] = R0
    for i, w in enumerate(np.asarray(omegas_body, dtype=float)):
        out[i + 1] = out[i] @ exp_so3(w * dt)  # body rate → post-multiply
    return out
