"""Lesson 15.1 reference solutions: the capstone, an autonomous mobile manipulator.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* Grids: cell (i, j) is column i, row j; cell (i, j) covers x in [ox + i res, ox + (i+1) res) and the same in y, with
  (ox, oy) the grid's origin. Arrays are indexed grid[j, i] (row first). Log-odds 0 is unknown.
* Poses are (x, y, theta) in the map frame. 4 x 4 homogeneous transforms T_a_b take points in frame b to frame a.
* The camera's optical frame has z forward, x right, y down (REP 103's "_optical" convention).
* The arm: a yaw joint q1 about the arm base's z axis, then two pitch joints. q2 is the upper arm's angle above the
  horizontal, q3 the elbow's angle relative to the upper arm (negative bends the forearm down: "elbow up").
"""

from __future__ import annotations

import math

import numpy as np


# ==========================================================================
# 1. Which cells a beam crosses
def ray_cells(start, end, origin, res):
    """The cells a beam from start to end passes through, in order from start, without repeats and without the cell
    that contains end. Sample the segment every res / 2 (starting at start, stopping before end)."""
    s, e = np.asarray(start, float), np.asarray(end, float)
    L = float(np.linalg.norm(e - s))
    end_cell = (int(math.floor((e[0] - origin[0]) / res)), int(math.floor((e[1] - origin[1]) / res)))
    out = []
    n = int(math.ceil(L / (res / 2)))
    for k in range(n):
        p = s + (e - s) * (k * (res / 2) / L) if L > 0 else s
        c = (int(math.floor((p[0] - origin[0]) / res)), int(math.floor((p[1] - origin[1]) / res)))
        if c != end_cell and (not out or out[-1] != c) and c not in out:
            out.append(c)
    return out


# --------------------------------------------------------------------------
# 2. Adding a scan to the map
def update_log_odds(L, origin, res, sensor_xy, endpoints, hit, l_free=-0.4, l_occ=0.85, l_max=4.0):
    """Return a copy of the log-odds grid L after one scan. endpoints (n, 2) are the beams' ends in the map frame;
    hit[k] says whether beam k hit something (False: it reached its maximum range). Every cell is updated at most
    once per scan: cells containing a hit get + l_occ; the other cells the beams passed through get + l_free (a cell
    both hit and passed through counts as hit). Clamp to [-l_max, l_max]. Cells outside the grid are ignored."""
    L = np.array(L, float)
    H, W = L.shape
    occ, free = set(), set()
    for p, h in zip(np.asarray(endpoints, float), hit):
        free.update(ray_cells(sensor_xy, p, origin, res))
        if h:
            occ.add((int(math.floor((p[0] - origin[0]) / res)), int(math.floor((p[1] - origin[1]) / res))))
    for c in free - occ:
        if 0 <= c[0] < W and 0 <= c[1] < H:
            L[c[1], c[0]] += l_free
    for c in occ:
        if 0 <= c[0] < W and 0 <= c[1] < H:
            L[c[1], c[0]] += l_occ
    return np.clip(L, -l_max, l_max)


# --------------------------------------------------------------------------
# 3. How well a scan fits the map
def match_score(field, origin, res, pose, pts):
    """The sum of field over the cells where the scan points pts (n, 2, in the robot frame) land when the robot is at
    pose. Points outside the grid score 0."""
    x, y, th = pose
    P = np.asarray(pts, float)
    c, s = math.cos(th), math.sin(th)
    wx = x + c * P[:, 0] - s * P[:, 1]
    wy = y + s * P[:, 0] + c * P[:, 1]
    i = np.floor((wx - origin[0]) / res).astype(int)
    j = np.floor((wy - origin[1]) / res).astype(int)
    H, W = field.shape
    ok = (i >= 0) & (i < W) & (j >= 0) & (j < H)
    return float(field[j[ok], i[ok]].sum())


# --------------------------------------------------------------------------
# 4. Correcting odometry with the map
def correlative_match(field, origin, res, pose0, pts, dxy, dth, n_xy, n_th):
    """Search the poses pose0 + (a dxy, b dxy, c dth) for integers |a|, |b| <= n_xy and |c| <= n_th and return the one
    with the highest match_score (ties: the first in the order a, then b, then c, each from negative to positive)."""
    best, best_s = None, -math.inf
    for a in range(-n_xy, n_xy + 1):
        for b in range(-n_xy, n_xy + 1):
            for c in range(-n_th, n_th + 1):
                p = (pose0[0] + a * dxy, pose0[1] + b * dxy, pose0[2] + c * dth)
                sc = match_score(field, origin, res, p, pts)
                if sc > best_s:
                    best, best_s = p, sc
    return best


# --------------------------------------------------------------------------
# 5. Where to explore next
def frontier_mask(prob, free_below=0.35, occ_above=0.65):
    """A boolean mask of frontier cells: known-free cells (prob < free_below) with at least one 4-neighbour that is
    unknown (free_below <= prob <= occ_above). Cells on the edge of the grid have no neighbours outside it."""
    P = np.asarray(prob, float)
    free = P < free_below
    unk = (P >= free_below) & (P <= occ_above)
    nb = np.zeros_like(unk)
    nb[1:, :] |= unk[:-1, :]
    nb[:-1, :] |= unk[1:, :]
    nb[:, 1:] |= unk[:, :-1]
    nb[:, :-1] |= unk[:, 1:]
    return free & nb


# --------------------------------------------------------------------------
# 6. A pixel and its depth, back into 3D
def backproject(u, v, depth, K):
    """The point (in the camera's optical frame) that projects to pixel (u, v) at depth z = depth, for intrinsics K."""
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    return np.array([(u - cx) / fx * depth, (v - cy) / fy * depth, depth])


# --------------------------------------------------------------------------
# 7. A transform from a position and roll, pitch, yaw
def pose_matrix(x, y, z, roll, pitch, yaw):
    """The 4 x 4 transform with translation (x, y, z) and rotation R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    T[:3, 3] = [x, y, z]
    return T


# --------------------------------------------------------------------------
# 8. Where the base should stop
def standoff_candidates(obj_xy, radius, n):
    """n base poses on a circle of the given radius around the object, the k-th at angle 2 pi k / n from the object
    (measured from +x), each facing the object."""
    out = []
    for k in range(n):
        a = 2 * math.pi * k / n
        x, y = obj_xy[0] + radius * math.cos(a), obj_xy[1] + radius * math.sin(a)
        out.append((x, y, math.atan2(obj_xy[1] - y, obj_xy[0] - x)))
    return np.array(out)


# --------------------------------------------------------------------------
# 9. The arm's forward kinematics
def arm_fk(q, l1, l2):
    """The gripper's position in the arm base's frame for joints q = (q1, q2, q3)."""
    q1, q2, q3 = q
    r = l1 * math.cos(q2) + l2 * math.cos(q2 + q3)
    z = l1 * math.sin(q2) + l2 * math.sin(q2 + q3)
    return np.array([r * math.cos(q1), r * math.sin(q1), z])


# --------------------------------------------------------------------------
# 10. And its inverse
def arm_ik(p, l1, l2):
    """Joints (q1, q2, q3) that put the gripper at p (in the arm base's frame), elbow up (q3 <= 0), with q1 pointing
    the arm at p. None if p is out of reach."""
    x, y, z = p
    q1 = math.atan2(y, x)
    r = math.hypot(x, y)
    c3 = (r * r + z * z - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    if abs(c3) > 1 + 1e-12:
        return None
    q3 = -math.acos(max(-1.0, min(1.0, c3)))
    q2 = math.atan2(z, r) - math.atan2(l2 * math.sin(q3), l1 + l2 * math.cos(q3))
    return np.array([q1, q2, q3])


# --------------------------------------------------------------------------
# 11. A smooth joint move
def quintic(q0, q1, T, t):
    """The joint positions at time t of a quintic move from q0 to q1 in time T, at rest at both ends (zero velocity
    and acceleration). Before 0 it is q0, after T it is q1."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    s = min(max(t / T, 0.0), 1.0)
    return q0 + (q1 - q0) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)
