"""Lesson 1.4 reference solutions. Try the exercises yourself first!

Quaternions are NumPy arrays [w, x, y, z] (scalar first, Hamilton convention).
"""

from __future__ import annotations

import numpy as np


def q_mul(p, q):
    pw, pv = p[0], np.asarray(p[1:], float)
    qw, qv = q[0], np.asarray(q[1:], float)
    w = pw * qw - pv @ qv
    v = pw * qv + qw * pv + np.cross(pv, qv)
    return np.r_[w, v]


def q_conj(q):
    return np.r_[q[0], -np.asarray(q[1:], float)]


def q_from_axis_angle(axis, angle):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    return np.r_[np.cos(angle / 2), np.sin(angle / 2) * k]


def q_rotate(q, v):
    return q_mul(q_mul(q, np.r_[0.0, v]), q_conj(q))[1:]


def q_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def R_to_q(R):
    R = np.asarray(R, float)
    t = np.trace(R)
    # Shepperd: compute the largest of |w|, |x|, |y|, |z| from the diagonal, the rest from off-diagonals.
    cand = [1 + t, 1 + R[0, 0] - R[1, 1] - R[2, 2], 1 - R[0, 0] + R[1, 1] - R[2, 2], 1 - R[0, 0] - R[1, 1] + R[2, 2]]
    i = int(np.argmax(cand))
    s = 2 * np.sqrt(cand[i])  # = 4 × (the largest component)
    if i == 0:
        q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif i == 1:
        q = [(R[2, 1] - R[1, 2]) / s, s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif i == 2:
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s]
    else:
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4]
    q = np.array(q)
    return -q if q[0] < 0 else q


def q_angle_between(q1, q2):
    return float(2 * np.arccos(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0)))


def slerp(q0, q1, s):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    d = np.dot(q0, q1)
    if d < 0:  # -q1 is the same rotation and is closer: take the short way
        q1, d = -q1, -d
    if d > 0.9995:  # nearly equal: sin(Ω) ≈ 0, so fall back to a normalised lerp
        q = (1 - s) * q0 + s * q1
        return q / np.linalg.norm(q)
    om = np.arccos(d)
    return (np.sin((1 - s) * om) * q0 + np.sin(s * om) * q1) / np.sin(om)


def q_integrate(q, omega_body, dt):
    w = np.asarray(omega_body, float)
    th = np.linalg.norm(w) * dt
    if th < 1e-12:
        dq = np.r_[1.0, 0.5 * w * dt]
    else:
        dq = np.r_[np.cos(th / 2), np.sin(th / 2) * w / np.linalg.norm(w)]
    q = q_mul(q, dq)
    return q / np.linalg.norm(q)


def make_continuous(qs):
    qs = np.array(qs, float)
    for i in range(1, len(qs)):
        if np.dot(qs[i - 1], qs[i]) < 0:
            qs[i] = -qs[i]
    return qs
