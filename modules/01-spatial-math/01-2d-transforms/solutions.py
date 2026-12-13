"""Lesson 1.1 reference solutions. Try the exercises yourself first!"""

from __future__ import annotations

import numpy as np


def rot2(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def se2(theta: float, x: float, y: float) -> np.ndarray:
    T = np.eye(3)
    T[:2, :2] = rot2(theta)
    T[:2, 2] = (x, y)
    return T


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    # Row-vector form of  p' = R p + t  for many points at once:  P' = P R^T + t
    return pts @ T[:2, :2].T + T[:2, 2]


def se2_inverse(T: np.ndarray) -> np.ndarray:
    R, t = T[:2, :2], T[:2, 2]
    T_inv = np.eye(3)
    T_inv[:2, :2] = R.T
    T_inv[:2, 2] = -R.T @ t
    return T_inv


def compose(*transforms: np.ndarray) -> np.ndarray:
    out = np.eye(3)
    for T in transforms:
        out = out @ T
    return out


def se2_to_pose(T: np.ndarray) -> tuple[float, float, float]:
    theta = float(np.arctan2(T[1, 0], T[0, 0]))
    if theta == -np.pi:  # arctan2 can return exactly -pi; the convention is (-pi, pi]
        theta = np.pi
    return theta, float(T[0, 2]), float(T[1, 2])


def relative_pose(T_W_A: np.ndarray, T_W_B: np.ndarray) -> np.ndarray:
    return se2_inverse(T_W_A) @ T_W_B  # T_A_W @ T_W_B = T_A_B


def scan_to_world(ranges, angles, T_W_R, T_R_S) -> np.ndarray:
    ranges = np.asarray(ranges, dtype=float)
    angles = np.asarray(angles, dtype=float)
    valid = np.isfinite(ranges)
    r, a = ranges[valid], angles[valid]
    p_S = np.column_stack([r * np.cos(a), r * np.sin(a)])  # polar -> Cartesian, sensor frame
    T_W_S = T_W_R @ T_R_S
    return transform_points(T_W_S, p_S)


def move_in_body_frame(T_W_R: np.ndarray, forward: float, left: float, dtheta: float) -> np.ndarray:
    # A motion in the moving (body) frame is POST-multiplied.
    return T_W_R @ se2(dtheta, forward, left)
