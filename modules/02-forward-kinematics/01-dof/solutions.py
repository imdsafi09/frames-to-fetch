"""Lesson 2.1 reference solutions. Try the exercises yourself first!"""

from __future__ import annotations

import numpy as np

JOINT_DOF = {"R": 1, "P": 1, "H": 1, "C": 2, "U": 2, "S": 3}


def grubler(m: int, N: int, freedoms) -> int:
    J = len(freedoms)
    return m * (N - 1 - J) + int(sum(freedoms))


def grubler_from_joints(m: int, N: int, joints: str) -> int:
    for j in joints:
        if j not in JOINT_DOF:
            raise ValueError(f"unknown joint type {j!r}")
    return grubler(m, N, [JOINT_DOF[j] for j in joints])


def numeric_mobility(J_c, tol: float = 1e-9) -> int:
    J_c = np.atleast_2d(np.asarray(J_c, float))
    n = J_c.shape[1]
    if J_c.size == 0:
        return n
    s = np.linalg.svd(J_c, compute_uv=False)
    rank = int(np.sum(s > tol * max(1.0, s[0])))
    return n - rank


def fourbar_residual(theta2, theta3, theta4, ground, crank, coupler, rocker) -> np.ndarray:
    A = crank * np.array([np.cos(theta2), np.sin(theta2)])
    B_from_A = A + coupler * np.array([np.cos(theta3), np.sin(theta3)])
    B_from_O4 = np.array([ground, 0.0]) + rocker * np.array([np.cos(theta4), np.sin(theta4)])
    return B_from_A - B_from_O4


def solve_fourbar(theta2, ground, crank, coupler, rocker, guess, tol=1e-12, max_iter=50):
    th3, th4 = map(float, guess)
    for _ in range(max_iter):
        r = fourbar_residual(theta2, th3, th4, ground, crank, coupler, rocker)
        if np.linalg.norm(r) < tol:
            return th3, th4
        Jm = np.array([[-coupler * np.sin(th3), rocker * np.sin(th4)],
                       [coupler * np.cos(th3), -rocker * np.cos(th4)]])
        try:
            d = np.linalg.solve(Jm, -r)
        except np.linalg.LinAlgError:
            break
        th3, th4 = th3 + d[0], th4 + d[1]
    if np.linalg.norm(fourbar_residual(theta2, th3, th4, ground, crank, coupler, rocker)) < 1e-9:
        return th3, th4
    raise ValueError("the linkage cannot be assembled at this crank angle (or the guess is too poor)")


def grashof(ground, crank, coupler, rocker) -> str:
    L = {"ground": ground, "crank": crank, "coupler": coupler, "rocker": rocker}
    vals = sorted(L.values())
    s, p, q, l = vals
    shortest = min(L, key=L.get)
    if np.isclose(s + l, p + q):
        return "change-point"
    if s + l > p + q:
        return "triple-rocker"
    return {"ground": "double-crank", "crank": "crank-rocker", "rocker": "rocker-crank", "coupler": "double-rocker"}[shortest]


def torus_distance(q1, q2) -> float:
    d = np.asarray(q2, float) - np.asarray(q1, float)
    d = (d + np.pi) % (2 * np.pi) - np.pi
    return float(np.linalg.norm(d))
