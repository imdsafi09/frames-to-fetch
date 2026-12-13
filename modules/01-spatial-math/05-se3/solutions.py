"""Lesson 1.5 reference solutions. Try the exercises yourself first!"""

from __future__ import annotations

import numpy as np


def make_T(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def T_inverse(T) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def transform_points(T, P) -> np.ndarray:
    P = np.asarray(P, float)
    return P @ T[:3, :3].T + T[:3, 3]


def transform_vectors(T, V) -> np.ndarray:
    return np.asarray(V, float) @ T[:3, :3].T


def relative_transform(T_W_A, T_W_B) -> np.ndarray:
    return T_inverse(T_W_A) @ T_W_B  # T_A_W @ T_W_B = T_A_B


def pose_error(T_a, T_b) -> tuple[float, float]:
    dt = float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))
    c = (np.trace(T_a[:3, :3].T @ T_b[:3, :3]) - 1) / 2
    return dt, float(np.arccos(np.clip(c, -1.0, 1.0)))


def _to_root(tree, frame):
    """(root, T_root_frame) by walking parent links."""
    T = np.eye(4)
    seen = set()
    while frame in tree:
        if frame in seen:
            raise ValueError(f"cycle in the transform tree at {frame!r}")
        seen.add(frame)
        parent, T_parent_frame = tree[frame]
        T = T_parent_frame @ T
        frame = parent
    return frame, T


def lookup(tree, target, source) -> np.ndarray:
    known = set(tree) | {parent for parent, _ in tree.values()}
    for f in (target, source):
        if f not in known:
            raise ValueError(f"unknown frame {f!r}")
    root_t, T_root_target = _to_root(tree, target)
    root_s, T_root_source = _to_root(tree, source)
    if root_t != root_s:
        raise ValueError(f"{target!r} and {source!r} are not connected")
    return T_inverse(T_root_target) @ T_root_source


def T_body_optical() -> np.ndarray:
    # optical axes written in the body frame: x right = -y_body, y down = -z_body, z forward = x_body
    R = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    return make_T(R, np.zeros(3))


def _log_R(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:
        B = (R + np.eye(3)) / 2
        k = B[:, int(np.argmax(np.diag(B)))]
        return th * k / np.linalg.norm(k)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return th * w


def _exp_R(phi):
    th = np.linalg.norm(phi)
    if th < 1e-12:
        return np.eye(3)
    k = phi / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def interpolate_pose(T0, T1, s) -> np.ndarray:
    R0, R1 = T0[:3, :3], T1[:3, :3]
    R = R0 @ _exp_R(s * _log_R(R0.T @ R1))
    t = (1 - s) * T0[:3, 3] + s * T1[:3, 3]
    return make_T(R, t)
