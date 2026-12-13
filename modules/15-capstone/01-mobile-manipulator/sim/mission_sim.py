"""Lesson 15.1 simulation: the capstone mission.

A mobile manipulator in a two-room flat: it explores and maps the flat with its lidar, spots an object on a table with
its camera on the way, returns to its dock, and then fetches the object: it plans to a spot beside the table, drives
there, looks again, and reaches for the object with its arm. At the end it reports its transform tree.

Everything comes from earlier lessons: occupancy grid mapping (10.1), scan matching against the map (10.2), frontier
exploration on a grid with breadth-first search (11.2), pure pursuit (8.4), wheel odometry (8.3), the pinhole camera
and depth (12.1, 12.4), transforms and the transform tree (1.5, 14.1), analytic inverse kinematics (3.1) and a
quintic joint move (7.1).

  1. The mission, phase by phase, and the transform tree at the moment of the grasp.
  2. Mapping with and without scan matching.
  3. The error budget: three ways to get the object's position into the arm's frame.
  4. Robustness: the mission when the camera mount is off, the object is moved, a door is closed, or scan matching
     is switched off.
  5. Where to stand: the standoff distance against reach, free space and the camera's view.

Run:
    python mission_sim.py               # tables, then the animation
    python mission_sim.py --headless    # tables and checks only
    python mission_sim.py --save mission.gif
    python mission_sim.py --seed 2
    python mission_sim.py --runs 4      # fewer runs per condition in acts 2-4 (faster)

This file is self-contained: it does not import solutions.py.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque

import numpy as np

# ==========================================================================
# The flat

W_M, H_M = 8.0, 6.0
BOXES = {                                     # name: (x0, y0, x1, y1)
    "shelf": (0.6, 4.8, 2.0, 5.5),
    "sofa": (0.4, 0.4, 1.6, 1.0),
    "crate": (2.6, 2.4, 3.1, 2.9),
    "table": (6.0, 2.6, 6.7, 3.4),
    "cabinet": (6.9, 0.3, 7.7, 0.9),
    "bench": (5.0, 5.2, 6.5, 5.7),
}
TABLE_H = 0.60
OBJECT = np.array([6.10, 3.05, 0.65])          # on the table, 10 cm in from its west edge
DOCK = (1.0, 3.0, 0.0)
DOORS = {"lower": (1.0, 2.0), "upper": (4.0, 5.0)}

# the robot
R_ROBOT = 0.20
WHEEL_R, WHEEL_B = 0.05, 0.30                  # what the software assumes
TRUE_R, TRUE_B = (0.0502, 0.0500), 0.303       # what the robot has
LASER = (0.10, 0.0)                            # in base_link, 0.2 m up
N_BEAMS, MAX_RANGE, RANGE_SIGMA = 120, 6.0, 0.01
CAM_XYZ, CAM_PITCH = (-0.05, 0.0, 1.00), math.radians(25)
K_CAM = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
IMG_W, IMG_H = 640, 480
ARM_XYZ = (0.15, 0.0, 0.40)
L1, L2 = 0.35, 0.35
Q_STOW = np.array([0.0, 1.3, -2.4])
STANDOFF = 0.55
GRASP_TOL = 0.02

# the map
RES, ORIGIN = 0.05, (0.0, 0.0)
GW, GH = int(W_M / RES), int(H_M / RES)
L_FREE, L_OCC, L_MAX = -0.4, 0.85, 4.0
PRES = 0.1                                     # planning grid
PW, PH = int(W_M / PRES), int(H_M / PRES)
INFLATE = 0.35
DT = 0.1


def box_segments(b):
    x0, y0, x1, y1 = b
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


def world_segments(extra_boxes=()):
    s = [(0, 0, W_M, 0), (W_M, 0, W_M, H_M), (W_M, H_M, 0, H_M), (0, H_M, 0, 0),
         (4, 0, 4, DOORS["lower"][0]), (4, DOORS["lower"][1], 4, DOORS["upper"][0]), (4, DOORS["upper"][1], 4, H_M)]
    for b in list(BOXES.values()) + list(extra_boxes):
        s += box_segments(b)
    return np.array(s, float)


class World:
    def __init__(self):
        self.extra = []
        self.rebuild()

    def rebuild(self):
        self.S = world_segments(self.extra)
        base = len(world_segments()) - 4 * len(BOXES)
        names = list(BOXES)
        ti = names.index("table")
        self.table_idx = set(range(base + 4 * ti, base + 4 * ti + 4))

    def raycast(self, o, angles):
        d = np.column_stack([np.cos(angles), np.sin(angles)])
        a, e = self.S[:, :2], self.S[:, 2:] - self.S[:, :2]
        denom = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]
        ao = a[None, :, :] - np.asarray(o)[None, None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (ao[..., 0] * e[None, :, 1] - ao[..., 1] * e[None, :, 0]) / denom
            u = (ao[..., 0] * d[:, None, 1] - ao[..., 1] * d[:, None, 0]) / denom
        ok = (np.abs(denom) > 1e-12) & (t > 1e-9) & (u >= 0) & (u <= 1)
        t = np.where(ok, t, np.inf)
        return t.min(axis=1)

    def seg_dist(self, p):
        a, b = self.S[:, :2], self.S[:, 2:]
        ab = b - a
        t = np.clip(((p - a) * ab).sum(1) / (ab * ab).sum(1), 0, 1)
        return np.hypot(*(a + t[:, None] * ab - p).T)

    def collides(self, x, y):
        return bool(self.seg_dist(np.array([x, y])).min() < R_ROBOT)

    def line_of_sight(self, p, q, ignore=()):
        p, q = np.asarray(p, float), np.asarray(q, float)
        a, e = self.S[:, :2], self.S[:, 2:] - self.S[:, :2]
        d = q - p
        denom = d[0] * e[:, 1] - d[1] * e[:, 0]
        ao = a - p
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (ao[:, 0] * e[:, 1] - ao[:, 1] * e[:, 0]) / denom
            u = (ao[:, 0] * d[1] - ao[:, 1] * d[0]) / denom
        hit = (np.abs(denom) > 1e-12) & (t > 0) & (t < 1) & (u >= 0) & (u <= 1)
        for i in ignore:
            hit[i] = False
        return not hit.any()


# ==========================================================================
# The lesson's functions (the same as solutions.py, vectorized where it matters)


def pose_matrix(x, y, z, roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                 [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                 [-sp, cp * sr, cp * cr]]
    T[:3, 3] = [x, y, z]
    return T


def base_matrix(pose):
    return pose_matrix(pose[0], pose[1], 0.0, 0.0, 0.0, pose[2])


R_LINK_OPT = np.eye(4)
R_LINK_OPT[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]


def T_base_cam(pitch=CAM_PITCH):
    return pose_matrix(*CAM_XYZ, 0.0, pitch, 0.0) @ R_LINK_OPT


def backproject(u, v, depth, K=K_CAM):
    return np.array([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth])


def arm_fk(q):
    q1, q2, q3 = q
    r = L1 * math.cos(q2) + L2 * math.cos(q2 + q3)
    z = L1 * math.sin(q2) + L2 * math.sin(q2 + q3)
    return np.array([r * math.cos(q1), r * math.sin(q1), z])


def arm_ik(p):
    x, y, z = p
    q1 = math.atan2(y, x)
    r = math.hypot(x, y)
    c3 = (r * r + z * z - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if abs(c3) > 1:
        return None
    q3 = -math.acos(c3)
    q2 = math.atan2(z, r) - math.atan2(L2 * math.sin(q3), L1 + L2 * math.cos(q3))
    return np.array([q1, q2, q3])


def quintic(q0, q1, T, t):
    s = min(max(t / T, 0.0), 1.0)
    return q0 + (q1 - q0) * (10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5)


def integrate_scan(L, sensor, ends, hit):
    """update_log_odds, vectorized: each cell once per scan; hits win over pass-throughs."""
    d = ends - sensor
    lens = np.hypot(d[:, 0], d[:, 1])
    step = RES / 2
    n = np.ceil(lens / step).astype(int)
    k = np.arange(n.max())
    frac = k[None, :] * step / np.maximum(lens, 1e-9)[:, None]
    px = sensor[0] + d[:, 0:1] * frac
    py = sensor[1] + d[:, 1:2] * frac
    ci = np.floor((px - ORIGIN[0]) / RES).astype(int)
    cj = np.floor((py - ORIGIN[1]) / RES).astype(int)
    ei = np.floor((ends[:, 0] - ORIGIN[0]) / RES).astype(int)
    ej = np.floor((ends[:, 1] - ORIGIN[1]) / RES).astype(int)
    m = (k[None, :] < n[:, None]) & ~((ci == ei[:, None]) & (cj == ej[:, None]))
    m &= (ci >= 0) & (ci < GW) & (cj >= 0) & (cj < GH)
    free = np.unique(cj[m] * GW + ci[m])
    hm = hit & (ei >= 0) & (ei < GW) & (ej >= 0) & (ej < GH)
    occ = np.unique(ej[hm] * GW + ei[hm])
    free = np.setdiff1d(free, occ, assume_unique=True)
    Lf = L.ravel()
    Lf[free] += L_FREE
    Lf[occ] += L_OCC
    np.clip(L, -L_MAX, L_MAX, out=L)


def dilate(mask, r_cells):
    out = mask.copy()
    H, W = mask.shape
    R = int(math.ceil(r_cells))
    for di in range(-R, R + 1):
        for dj in range(-R, R + 1):
            if di * di + dj * dj > r_cells * r_cells or (di == 0 and dj == 0):
                continue
            ys, yd = (slice(0, H - dj), slice(dj, H)) if dj >= 0 else (slice(-dj, H), slice(0, H + dj))
            xs, xd = (slice(0, W - di), slice(di, W)) if di >= 0 else (slice(-di, W), slice(0, W + di))
            out[yd, xd] |= mask[ys, xs]
    return out


def likelihood_field(L):
    occ = L > 0.6
    return np.maximum.reduce([occ * 1.0, dilate(occ, 1.0) * 0.6, dilate(occ, 2.0) * 0.25])


TH_OFF = np.radians(0.5) * np.arange(-4, 5)
XY_OFF = np.array([(a * 0.025, b * 0.025) for a in range(-4, 5) for b in range(-4, 5)])


def correlative_match(field, pose0, pts):
    """correlative_match, vectorized over the whole window at once."""
    ths = pose0[2] + TH_OFF
    c, s = np.cos(ths)[:, None], np.sin(ths)[:, None]
    rx = c * pts[None, :, 0] - s * pts[None, :, 1]          # (T, N)
    ry = s * pts[None, :, 0] + c * pts[None, :, 1]
    wx = pose0[0] + XY_OFF[None, :, 0, None] + rx[:, None, :]
    wy = pose0[1] + XY_OFF[None, :, 1, None] + ry[:, None, :]
    i = np.floor((wx - ORIGIN[0]) / RES).astype(int)
    j = np.floor((wy - ORIGIN[1]) / RES).astype(int)
    ok = (i >= 0) & (i < GW) & (j >= 0) & (j < GH)
    sc = np.where(ok, field[np.clip(j, 0, GH - 1), np.clip(i, 0, GW - 1)], 0).sum(-1)
    t, a = np.unravel_index(np.argmax(sc), sc.shape)
    return (pose0[0] + XY_OFF[a, 0], pose0[1] + XY_OFF[a, 1], ths[t])


def frontier_mask(free, unknown):
    nb = np.zeros_like(unknown)
    nb[1:, :] |= unknown[:-1, :]
    nb[:-1, :] |= unknown[1:, :]
    nb[:, 1:] |= unknown[:, :-1]
    nb[:, :-1] |= unknown[:, 1:]
    return free & nb


def compose(a, d):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * d[0] - s * d[1], a[1] + s * d[0] + c * d[1], a[2] + d[2])


def between(a, b):
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return (c * dx + s * dy, -s * dx + c * dy, b[2] - a[2])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


# ==========================================================================
# Planning on the 0.1 m grid


class Planner:
    def __init__(self, L):
        P = L.reshape(PH, 2, PW, 2)
        self.occ = (P > 0.6).any(axis=(1, 3))
        self.free = (P < -0.3).all(axis=(1, 3))
        self.unknown = ~self.occ & ~self.free
        self.blocked = dilate(self.occ, INFLATE / PRES)
        self.trav = self.free & ~self.blocked
        self.hard = dilate(self.occ, (R_ROBOT + 0.05) / PRES)      # where the robot itself would touch something

    @staticmethod
    def cell(x, y):
        return min(PW - 1, max(0, int(x / PRES))), min(PH - 1, max(0, int(y / PRES)))

    @staticmethod
    def centre(c):
        return ((c[0] + 0.5) * PRES, (c[1] + 0.5) * PRES)

    def bfs(self, start):
        """Breadth-first search over traversable cells. Near the start, cells the robot's body fits in are allowed too,
        so a robot that has ended up inside the inflated margin can get out of it."""
        trav = self.trav.copy()
        sx, sy = start
        win = (slice(max(0, sy - 3), sy + 4), slice(max(0, sx - 3), sx + 4))
        trav[win] |= ~self.hard[win] & ~self.unknown[win]
        trav[sy, sx] = True
        T = trav.ravel().tolist()
        s = sy * PW + sx
        dist = {s: 0}
        prev = {s: -1}
        order = [s]
        q = deque([s])
        while q:
            u = q.popleft()
            ux, uy = u % PW, u // PW
            for v, okk in ((u + 1, ux + 1 < PW), (u - 1, ux > 0), (u + PW, uy + 1 < PH), (u - PW, uy > 0)):
                if okk and v not in dist and T[v]:
                    dist[v] = dist[u] + 1
                    prev[v] = u
                    order.append(v)
                    q.append(v)
        return dist, prev, order

    def path_to(self, prev, goal):
        out, u = [], goal
        while u != -1:
            out.append((u % PW, u // PW))
            u = prev[u]
        return out[::-1]

    def visible(self, a, b):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) * 3) + 1
        for k in range(n + 1):
            x = a[0] + (b[0] - a[0]) * k / n
            y = a[1] + (b[1] - a[1]) * k / n
            i, j = int(round(x)), int(round(y))
            if self.blocked[j, i] and not (abs(i - a[0]) <= 1 and abs(j - a[1]) <= 1):
                return False
        return True

    def smooth(self, cells):
        if len(cells) <= 2:
            return [self.centre(c) for c in cells]
        out, i = [cells[0]], 0
        while i < len(cells) - 1:
            j = len(cells) - 1
            while j > i + 1 and not self.visible(cells[i], cells[j]):
                j -= 1
            out.append(cells[j])
            i = j
        return [self.centre(c) for c in out]


def pursuit(pose, path, lookahead=0.35, v_max=0.35):
    """Pure pursuit to a polyline; slows down onto the last point."""
    x, y, th = pose
    P = np.asarray(path, float)
    d_end = math.hypot(P[-1, 0] - x, P[-1, 1] - y)
    # the closest point on the path, as a distance s along it; then the point a lookahead further on
    seg = np.diff(P, axis=0) if len(P) > 1 else np.zeros((1, 2))
    lens = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    best_s, best_d = 0.0, math.inf
    for k in range(len(lens)):
        if lens[k] < 1e-9:
            continue
        u = min(1.0, max(0.0, ((x - P[k, 0]) * seg[k, 0] + (y - P[k, 1]) * seg[k, 1]) / lens[k] ** 2))
        d = math.hypot(P[k, 0] + u * seg[k, 0] - x, P[k, 1] + u * seg[k, 1] - y)
        if d < best_d:
            best_d, best_s = d, cum[k] + u * lens[k]
    s = best_s + lookahead
    if s >= cum[-1] or len(lens) == 0:
        goal = P[-1]
    else:
        k = int(np.searchsorted(cum, s, side="right") - 1)
        u = (s - cum[k]) / lens[k]
        goal = P[k] + u * seg[k]
    alpha = wrap(math.atan2(goal[1] - y, goal[0] - x) - th)
    if abs(alpha) > math.radians(60):
        return 0.0, 1.2 * np.sign(alpha), d_end
    Ld = max(math.hypot(goal[0] - x, goal[1] - y), 1e-6)
    v = min(v_max, 0.8 * d_end + 0.05)
    return v, float(np.clip(2 * v * math.sin(alpha) / Ld, -1.5, 1.5)), d_end


# ==========================================================================
# The robot and its software


class Mission:
    def __init__(self, seed, condition="nominal", record=False):
        self.rng = np.random.default_rng(seed)
        self.cond = condition
        self.world = World()
        self.obj = OBJECT.copy()
        self.truth = list(DOCK)
        self.odom = list(DOCK)
        self.est = tuple(DOCK)
        self.L = np.zeros((GH, GW))
        self.t = 0.0
        self.k = 0
        self.matching = condition != "no scan matching"
        self.cam_pitch_true = CAM_PITCH + (math.radians(2) if condition == "camera mount 2 deg off" else 0.0)
        self.det_est, self.det_odo = [], []
        self.first_seen = None
        self.log = []
        self.phase_t = {}
        self.replans = 0
        self.stuck = 0
        self.record = record
        self.frames = []
        self.trail_true, self.trail_est = [], []
        self.path = None
        self.q = Q_STOW.copy()
        self.closed_door = None
        self.dist_driven = 0.0
        self.phase = "explore"
        self.bumped = False
        self.bumps = 0

    # ---------------------------------------------------------------- the hardware
    def drive(self, v, om):
        wl = (v - om * WHEEL_B / 2) / WHEEL_R
        wr = (v + om * WHEEL_B / 2) / WHEEL_R
        wl *= 1 + 0.02 * self.rng.normal()
        wr *= 1 + 0.02 * self.rng.normal()
        # the true motion
        vl, vr = wl * TRUE_R[0], wr * TRUE_R[1]
        tv, tom = (vl + vr) / 2, (vr - vl) / TRUE_B
        x, y, th = self.truth
        nx, ny = x + tv * DT * math.cos(th + tom * DT / 2), y + tv * DT * math.sin(th + tom * DT / 2)
        nd = self.world.seg_dist(np.array([nx, ny])).min()
        if nd < R_ROBOT and nd < self.world.seg_dist(np.array([x, y])).min():
            # the bumper: the motors stall, the wheels don't turn, and the robot stays where it is
            self.stuck += 1
            self.bumped = True
            wl = wr = 0.0
        else:
            self.bumped = False
            self.dist_driven += math.hypot(nx - x, ny - y)
            self.truth = [nx, ny, th + tom * DT]
        # odometry from the encoders, with the nominal geometry
        ov, oom = (wl + wr) / 2 * WHEEL_R, (wr - wl) * WHEEL_R / WHEEL_B
        d = (ov * DT * math.cos(oom * DT / 2), ov * DT * math.sin(oom * DT / 2), oom * DT)
        prev = tuple(self.odom)
        self.odom = list(compose(prev, d))
        self.est = compose(self.est, between(prev, self.odom))
        self.t += DT
        self.k += 1
        if self.k % 2 == 0:
            self.scan()
        if self.k % 5 == 0:
            self.look()
        if self.record and self.k % 3 == 0:
            self.snap()

    def scan(self):
        x, y, th = self.truth
        sx, sy = x + LASER[0] * math.cos(th), y + LASER[0] * math.sin(th)
        ang = np.linspace(-math.pi, math.pi, N_BEAMS, endpoint=False)
        r = self.world.raycast((sx, sy), th + ang) + RANGE_SIGMA * self.rng.normal(size=N_BEAMS)
        hit = r < MAX_RANGE
        r = np.minimum(r, MAX_RANGE)
        pts = np.column_stack([LASER[0] + r * np.cos(ang), r * np.sin(ang)])       # in base_link
        if self.matching and (self.L > 0.6).sum() > 80:
            self.est = correlative_match(likelihood_field(self.L), self.est, pts[hit])
        e = self.est if self.matching else tuple(self.odom)
        if not self.matching:
            self.est = e
        c, s = math.cos(e[2]), math.sin(e[2])
        ends = np.column_stack([e[0] + c * pts[:, 0] - s * pts[:, 1], e[1] + s * pts[:, 0] + c * pts[:, 1]])
        integrate_scan(self.L, np.array([e[0] + c * LASER[0], e[1] + s * LASER[0]]), ends, hit)

    def detect(self):
        """The object detector: the object's pixel and depth, if the camera can see it."""
        T_map_opt = base_matrix(self.truth) @ T_base_cam(self.cam_pitch_true)
        p = np.linalg.inv(T_map_opt) @ np.append(self.obj, 1.0)
        z = p[2]
        if not (0.2 < z < 4.0):
            return None
        u, v = K_CAM[0, 0] * p[0] / z + K_CAM[0, 2], K_CAM[1, 1] * p[1] / z + K_CAM[1, 2]
        if not (0 <= u < IMG_W and 0 <= v < IMG_H):
            return None
        if not self.world.line_of_sight(T_map_opt[:2, 3], self.obj[:2], ignore=self.world.table_idx):
            return None
        return (u + self.rng.normal(), v + self.rng.normal(), z + (0.002 + 0.004 * z * z) * self.rng.normal())

    def look(self):
        d = self.detect()
        if d is None:
            return
        p_cam = np.append(backproject(*d), 1.0)
        if d[2] < 2.5:
            self.det_est.append((base_matrix(self.est) @ T_base_cam() @ p_cam)[:3])
            self.det_odo.append((base_matrix(self.odom) @ T_base_cam() @ p_cam)[:3])
            if self.first_seen is None:
                self.first_seen = self.t
                self.log.append((self.t, f"object first seen, {d[2]:.2f} m away"))

    def snap(self):
        self.frames.append(dict(t=self.t, L=self.L.astype(np.float16), truth=tuple(self.truth), est=tuple(self.est),
                                path=None if self.path is None else list(self.path), q=self.q.copy(),
                                obj=self.obj.copy(), door=self.closed_door, phase=self.phase))

    def back_off(self):
        """After the bumper fires: reverse 8 cm, then let the caller plan again."""
        self.bumps += 1
        for _ in range(8):
            self.drive(-0.1, 0.0)

    # ---------------------------------------------------------------- the behaviours
    def follow(self, path, timeout, check_blocked=False, final_heading=None):
        self.path = path
        t0 = self.t
        last_check = self.t
        while self.t - t0 < timeout:
            v, om, d_end = pursuit(self.est, path)
            if d_end < 0.04:
                break
            if check_blocked and self.t - last_check > 0.5:
                last_check = self.t
                pl = Planner(self.L)
                for a, b in zip(path[:-1], path[1:]):
                    n = int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.05) + 1
                    if any(pl.hard[Planner.cell(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)[::-1]]
                           and math.hypot(a[0] + (b[0] - a[0]) * k / n - self.est[0], a[1] + (b[1] - a[1]) * k / n - self.est[1]) > 0.4
                           for k in range(n + 1)):
                        return "blocked"
            self.drive(v, om)
            if self.bumped:
                self.back_off()
                return "blocked"
        else:
            return "timeout"
        if final_heading is not None:
            t1 = self.t
            while abs(wrap(final_heading - self.est[2])) > math.radians(2) and self.t - t1 < 10:
                self.drive(0.0, float(np.clip(1.5 * wrap(final_heading - self.est[2]), -0.8, 0.8)))
        self.path = None
        return "ok"

    def explore(self, t_max=420.0):
        self.phase = "explore"
        self.bumped = False
        self.bumps = 0
        for _ in range(8):
            self.drive(0.0, 0.0)
        black = []
        while self.t < t_max:
            pl = Planner(self.L)
            start = Planner.cell(*self.est[:2])
            dist, prev, order = pl.bfs(start)
            F = frontier_mask(pl.trav, pl.unknown)
            target = None
            for u in order:
                cx, cy = u % PW, u // PW
                if F[cy, cx] and dist[u] >= 4 and F[max(0, cy - 1):cy + 2, max(0, cx - 1):cx + 2].sum() >= 3 \
                        and all(abs(cx - b[0]) > 3 or abs(cy - b[1]) > 3 for b in black):
                    target = u
                    break
            if target is None:
                break
            cells = pl.path_to(prev, target)
            path = pl.smooth(cells)
            # follow for a while, then look again for the nearest frontier
            self.path = path
            t0 = self.t
            while self.t - t0 < 2.0:
                v, om, d_end = pursuit(self.est, path)
                if d_end < 0.15:
                    break
                self.drive(v, om)
                if self.bumped:
                    self.back_off()
                    break
            tc = (target % PW, target // PW)
            if self.t - t0 >= 2.0 and math.hypot(*np.subtract(self.est[:2], Planner.centre(tc))) > 0.15:
                self._stall = getattr(self, "_stall", {})
                self._stall[target] = self._stall.get(target, 0) + 1
                if self._stall[target] > 12:
                    black.append(tc)
        self.path = None
        self.phase_t["explore"] = self.t
        self.dist_explore = self.dist_driven
        self.log.append((self.t, "exploration finished: no frontiers left" if self.t < t_max else "exploration stopped: time limit"))

    def goto(self, goal_xy, heading, timeout=150.0, block_door=False):
        """Plan with BFS on the inflated map, follow with pure pursuit, replan when the path gets blocked."""
        t_end = self.t + timeout
        first = True
        while self.t < t_end:
            pl = Planner(self.L)
            dist, prev, _ = pl.bfs(Planner.cell(*self.est[:2]))
            g = Planner.cell(*goal_xy)
            gi = g[1] * PW + g[0]
            if gi not in dist:
                self.log.append((self.t, "no path to the goal"))
                return False
            path = pl.smooth(pl.path_to(prev, gi))
            path[-1] = tuple(goal_xy)
            if first and block_door:
                door = next((n for n, (y0, y1) in DOORS.items()
                             if any(y0 < p[1] < y1 and min(a[0], p[0]) < 4 < max(a[0], p[0]) for a, p in zip(path[:-1], path[1:]))), None)
                if door:
                    y0, y1 = DOORS[door]
                    self.world.extra = [(3.9, y0, 4.1, y1)]
                    self.world.rebuild()
                    self.closed_door = door
                    self.log.append((self.t, f"someone closes the {door} door"))
            first = False
            res = self.follow(path, t_end - self.t, check_blocked=True, final_heading=heading)
            if res == "ok":
                return True
            if res == "blocked":
                self.replans += 1
                self.log.append((self.t, "path blocked: replanning"))
                continue
            return False
        return False

    def run(self):
        self.phase = "explore"
        self.bumped = False
        self.bumps = 0
        self.explore()
        if not self.det_est:
            self.log.append((self.t, "object never seen"))
            return self.finish(False)
        self.obj_map = np.mean(self.det_est, axis=0)
        self.obj_map_odo = np.mean(self.det_odo, axis=0)
        self.pose_err_explore = math.hypot(self.est[0] - self.truth[0], self.est[1] - self.truth[1])
        self.head_err_explore = abs(wrap(self.est[2] - self.truth[2]))
        # back to the dock
        self.phase = "dock"
        if not self.goto(DOCK[:2], DOCK[2]):
            return self.finish(False)
        self.phase_t["dock"] = self.t
        if self.cond == "object moved":
            self.obj = self.obj + np.array([0.0, 0.2, 0.0])
            self.log.append((self.t, "someone moves the object 20 cm along the table"))
        # where to stand
        self.phase = "fetch"
        pl = Planner(self.L)
        dist, _, _ = pl.bfs(Planner.cell(*self.est[:2]))
        best = None
        for k in range(24):
            a = 2 * math.pi * k / 24
            x, y = self.obj_map[0] + STANDOFF * math.cos(a), self.obj_map[1] + STANDOFF * math.sin(a)
            c = Planner.cell(x, y)
            ci = c[1] * PW + c[0]
            if 0 < x < W_M and 0 < y < H_M and pl.trav[c[1], c[0]] and ci in dist and (best is None or dist[ci] < best[0]):
                best = (dist[ci], (x, y, math.atan2(self.obj_map[1] - y, self.obj_map[0] - x)))
        if best is None:
            self.log.append((self.t, "no free place to stand"))
            return self.finish(False)
        self.standoff = best[1]
        t0 = self.t
        d0 = self.dist_driven
        if not self.goto(self.standoff[:2], self.standoff[2], block_door=self.cond == "door closed"):
            return self.finish(False)
        self.phase_t["fetch"] = self.t
        self.fetch_time, self.fetch_dist = self.t - t0, self.dist_driven - d0
        # look again, from where the arm is
        self.phase = "look"
        dets = []
        for _ in range(5):
            d = self.detect()
            self.drive(0.0, 0.0)
            if d is not None:
                dets.append((T_base_cam() @ np.append(backproject(*d), 1.0))[:3])
        if not dets:
            self.log.append((self.t, "can't see the object from the standoff"))
            return self.finish(False)
        p_base_look = np.mean(dets, axis=0)
        p_base_map = (np.linalg.inv(base_matrix(self.est)) @ np.append(self.obj_map, 1.0))[:3]
        p_base_odo = (np.linalg.inv(base_matrix(self.odom)) @ np.append(self.obj_map_odo, 1.0))[:3]
        true_base = (np.linalg.inv(base_matrix(self.truth)) @ np.append(self.obj, 1.0))[:3]
        self.err = {"odometry pose + map estimate": np.linalg.norm(p_base_odo - true_base),
                    "scan-matched pose + map estimate": np.linalg.norm(p_base_map - true_base),
                    "look again from the standoff": np.linalg.norm(p_base_look - true_base)}
        # reach
        self.phase = "reach"
        arm0 = np.array(ARM_XYZ)
        target = p_base_look - arm0
        q_pre, q_grasp = arm_ik(target + [0, 0, 0.08]), arm_ik(target)
        if q_pre is None or q_grasp is None:
            self.log.append((self.t, "object out of reach"))
            return self.finish(False)
        for q0, q1, T in ((Q_STOW, q_pre, 2.0), (q_pre, q_grasp, 1.0)):
            t0 = self.t
            while self.t - t0 < T - 1e-9:
                self.q = quintic(q0, q1, T, self.t - t0 + DT)
                self.t += DT
                self.k += 1
                if self.record:
                    self.snap()
        self.q = q_grasp
        self.T_map_grip_true = base_matrix(self.truth) @ pose_matrix(*ARM_XYZ, 0, 0, 0)
        grip_true = (self.T_map_grip_true @ np.append(arm_fk(self.q), 1.0))[:3]
        self.grasp_err = float(np.linalg.norm(grip_true - self.obj))
        self.q_grasp, self.q_pre = q_grasp, q_pre
        self.log.append((self.t, f"grasp: gripper {1000 * self.grasp_err:.1f} mm from the object"))
        return self.finish(self.grasp_err < GRASP_TOL)

    def finish(self, ok):
        self.ok = ok
        if self.record:
            self.snap()
        return self


# ==========================================================================
# Reports


def truth_grid():
    occ = np.zeros((GH, GW), bool)
    for x0, y0, x1, y1 in world_segments():
        n = int(math.hypot(x1 - x0, y1 - y0) / (RES / 4)) + 1
        for k in range(n + 1):
            x, y = x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n
            occ[min(GH - 1, int(y / RES)), min(GW - 1, int(x / RES))] = True
    xs = (np.arange(GW) + 0.5) * RES
    ys = (np.arange(GH) + 0.5) * RES
    X, Y = np.meshgrid(xs, ys)
    inside = np.zeros_like(occ)
    for x0, y0, x1, y1 in BOXES.values():
        inside |= (X > x0) & (X < x1) & (Y > y0) & (Y < y1)
    return occ, ~occ & ~inside


def map_quality(L):
    occ_t, free_t = truth_grid()
    near = dilate(occ_t, 1.5)
    m_occ, m_free = L > 0.6, L < -0.6
    coverage = (m_free & free_t).sum() / free_t.sum()
    false_walls = (m_occ & ~near).sum() / max(1, m_occ.sum())
    return coverage, false_walls


def rotation_text(T):
    """A rotation as an angle about an axis, which (unlike roll, pitch and yaw) stays readable past 90 degrees."""
    R = T[:3, :3]
    ang = math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2)))
    if ang < 1e-9:
        return "none"
    ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(ax) < 1e-9:                                     # 180 degrees
        ax = np.sqrt(np.maximum(np.diag(R) + 1, 0) / 2)
    ax = ax / np.linalg.norm(ax)
    for k, nm in enumerate("xyz"):
        if abs(abs(ax[k]) - 1) < 1e-6:
            return f"{math.degrees(ang) * np.sign(ax[k]):+6.1f} deg about {nm}"
    return f"{math.degrees(ang):6.1f} deg about ({ax[0]:+.2f}, {ax[1]:+.2f}, {ax[2]:+.2f})"


def tf_tree(m):
    """The transform tree at the grasp, as (indent, parent, child, T_parent_child, kind)."""
    T_map_odom = base_matrix(m.est) @ np.linalg.inv(base_matrix(m.odom))
    q1, q2, q3 = m.q
    rows = [
        (0, "map", "odom", T_map_odom, "scan matching"),
        (1, "odom", "base_link", base_matrix(m.odom), "wheel odometry"),
        (2, "base_link", "laser", pose_matrix(LASER[0], LASER[1], 0.2, 0, 0, 0), "static"),
        (2, "base_link", "camera_link", pose_matrix(*CAM_XYZ, 0, CAM_PITCH, 0), "static (calibration)"),
        (3, "camera_link", "camera_optical", R_LINK_OPT, "static (REP 103)"),
        (2, "base_link", "arm_base", pose_matrix(*ARM_XYZ, 0, 0, 0), "static"),
        (3, "arm_base", "shoulder", pose_matrix(0, 0, 0, 0, 0, q1), "joint q1 (yaw)"),
        (4, "shoulder", "upper_arm", pose_matrix(0, 0, 0, 0, -q2, 0), "joint q2 (pitch)"),
        (5, "upper_arm", "forearm", pose_matrix(L1, 0, 0, 0, -q3, 0), "joint q3 (pitch)"),
        (6, "forearm", "gripper", pose_matrix(L2, 0, 0, 0, 0, 0), "static"),
        (0, "map", "object", pose_matrix(*m.obj_map, 0, 0, 0), "detected (mean of sightings)"),
    ]
    return rows


def chain(rows, child):
    parent = {r[2]: (r[1], r[3]) for r in rows}
    T = np.eye(4)
    while child in parent:
        p, Tp = parent[child]
        T = Tp @ T
        child = p
    return T


# ==========================================================================


def run_all(args):
    T0 = time.perf_counter()
    print("Lesson 15.1: the capstone, an autonomous mobile manipulator")
    out = {}

    # ---------------------------------------------------------------- act 1
    print(f"\n1. the mission (seed {args.seed}): explore and map the flat, return to the dock, fetch the object from the table")
    m = Mission(args.seed, record=not args.headless).run()
    out["mission"] = m
    cov, fw = map_quality(m.L)
    print("   phase                     ends at    what happened")
    print(f"   explore                   {m.phase_t.get('explore', m.t):6.1f} s   {m.dist_explore:.1f} m driven;"
          f" {100 * cov:.0f} % of the floor mapped, {100 * fw:.1f} % of wall cells misplaced")
    if m.first_seen is not None:
        print(f"                                        object first seen at {m.first_seen:.1f} s; {len(m.det_est)} sightings"
              f" place it {1000 * np.linalg.norm(m.obj_map - OBJECT):.0f} mm from the truth")
    if "dock" in m.phase_t:
        print(f"   back to the dock          {m.phase_t['dock']:6.1f} s   localization error at the end of exploration:"
              f" {100 * m.pose_err_explore:.1f} cm, {math.degrees(m.head_err_explore):.2f} deg")
    if "fetch" in m.phase_t:
        print(f"   drive to the standoff     {m.phase_t['fetch']:6.1f} s   {m.fetch_dist:.2f} m in {m.fetch_time:.1f} s to"
              f" ({m.standoff[0]:.2f}, {m.standoff[1]:.2f}), facing {math.degrees(m.standoff[2]):.0f} deg")
    if hasattr(m, "grasp_err"):
        print(f"   look again, then reach    {m.t:6.1f} s   q = ({', '.join(f'{math.degrees(v):.1f}' for v in m.q_grasp)}) deg;"
              f" the gripper ends {1000 * m.grasp_err:.1f} mm from the object: {'GRASPED' if m.ok else 'MISSED'}")
    print("\n   the transform tree at the grasp: each frame relative to its parent (translation in m)")
    rows = tf_tree(m)
    print("   map")
    for ind, p, c, T, kind in rows:
        name = "    " * ind + "└─ " + c
        print(f"   {name:34s} ({T[0, 3]:+.3f}, {T[1, 3]:+.3f}, {T[2, 3]:+.3f})  {rotation_text(T):32s} {kind}")
    g_map = chain(rows, "gripper")[:3, 3]
    o_map = chain(rows, "object")[:3, 3]
    print(f"   lookups: map -> gripper ({g_map[0]:.3f}, {g_map[1]:.3f}, {g_map[2]:.3f}); map -> object ({o_map[0]:.3f},"
          f" {o_map[1]:.3f}, {o_map[2]:.3f}): {1000 * np.linalg.norm(g_map - o_map):.1f} mm apart in the robot's own belief.")
    print(f"   in truth the gripper is {1000 * m.grasp_err:.1f} mm from the object: the arm aimed at the second sighting, made"
          " from the standoff, not at the map's")
    out["tf"] = (g_map, o_map)

    # ---------------------------------------------------------------- acts 2-4: batches
    seeds = [args.seed + 100 + k for k in range(args.runs)]
    conds = ["nominal", "no scan matching", "camera mount 2 deg off", "object moved", "door closed"]
    batch = {c: [Mission(s, c).run() for s in seeds] for c in conds}

    print(f"\n2. mapping: the same exploration with and without scan matching ({args.runs} runs each)")
    print("   localization            pose error after exploring (median, worst)   floor mapped   wall cells misplaced   explored in")
    a2 = {}
    for c, lab in (("nominal", "scan matching"), ("no scan matching", "odometry only")):
        ms = batch[c]
        pe = [x.pose_err_explore for x in ms if hasattr(x, "pose_err_explore")]
        q = [map_quality(x.L) for x in ms]
        a2[lab] = (float(np.median(pe)), float(np.max(pe)), float(np.mean([v[0] for v in q])), float(np.mean([v[1] for v in q])),
                   float(np.median([x.phase_t.get("explore", x.t) for x in ms])))
        print(f"   {lab:22s}  {100 * a2[lab][0]:5.1f} cm, {100 * a2[lab][1]:5.1f} cm                          {100 * a2[lab][2]:4.0f} %"
              f"          {100 * a2[lab][3]:5.1f} %             {a2[lab][4]:5.0f} s")
    print("   odometry alone drifts (its wheels are not quite what the software assumes, and they slip a little), and")
    print("   every scan is drawn where the robot thinks it is: walls double and smear. Matching each scan against the")
    print("   map built so far keeps the pose, and so the map, consistent")
    out["act2"] = a2

    print(f"\n3. the error budget: where the arm aims, three ways, at the same standoff ({args.runs} nominal runs)")
    print("   object position in the arm's frame from          error: median    worst     grasped (within 2 cm)")
    a3 = {}
    ok_runs = [x for x in batch["nominal"] if hasattr(x, "err")]
    for k in ok_runs[0].err:
        e = np.array([x.err[k] for x in ok_runs])
        a3[k] = (float(np.median(e)), float(e.max()), int((e < GRASP_TOL).sum()), len(e))
        print(f"   {k:45s}  {1000 * a3[k][0]:6.1f} mm   {1000 * a3[k][1]:6.1f} mm   {a3[k][2]} of {a3[k][3]}")
    print("   going through the map adds every error on the way: the pose the robot believes it has, and the pose it had")
    print("   when it saw the object. Looking again from the standoff measures the object relative to the arm itself")
    print("   (through two static transforms), and the localization error drops out")
    out["act3"] = a3

    print(f"\n4. robustness: the whole mission, {args.runs} runs per condition")
    print("   condition                  missions completed   grasped   grasp error (median)   time (median)   replans")
    a4 = {}
    for c in conds:
        ms = batch[c]
        done = [x for x in ms if hasattr(x, "grasp_err")]
        e = [x.grasp_err for x in done]
        a4[c] = (len(done), sum(x.ok for x in ms), float(np.median(e)) if e else math.nan, float(np.median([x.t for x in ms])),
                 sum(x.replans for x in ms), len(ms))
        print(f"   {c:26s}  {a4[c][0]:2d} of {len(ms)}             {a4[c][1]:2d}       " +
              (f"{1000 * a4[c][2]:6.1f} mm" if e else "     –   ") + f"            {a4[c][3]:5.0f} s        {a4[c][4]}")
    print("   a camera mount 2 deg off its calibration moves every sighting about 2 cm at arm's length: the mission")
    print("   'completes' and misses. A moved object is found again by the second look. A closed door is seen by the")
    print("   lidar, the map changes and the planner goes round by the other door. Without scan matching, the map and")
    print("   the robot's belief drift apart, and it has to be lucky")
    out["act4"] = a4

    # ---------------------------------------------------------------- act 5
    print("\n5. where to stand: the standoff distance from the object (true map, 24 places around it)")
    print("   distance   free places   arm reach needed   reachable   camera sees the object")
    w = World()
    occ_t, _ = truth_grid()
    a5 = {}
    for R in (0.35, 0.45, 0.55, 0.7, 0.85):
        free_n = 0
        for k in range(24):
            a = 2 * math.pi * k / 24
            x, y = OBJECT[0] + R * math.cos(a), OBJECT[1] + R * math.sin(a)
            if 0 < x < W_M and 0 < y < H_M and w.seg_dist(np.array([x, y])).min() > INFLATE:
                free_n += 1
        p = np.array([R - ARM_XYZ[0], 0.0, OBJECT[2] - ARM_XYZ[2]])
        reach = float(np.linalg.norm(p))
        pose = (OBJECT[0] - R, OBJECT[1], 0.0)
        pc = np.linalg.inv(base_matrix(pose) @ T_base_cam()) @ np.append(OBJECT, 1)
        v = K_CAM[1, 1] * pc[1] / pc[2] + K_CAM[1, 2]
        sees = 0 <= v < IMG_H
        a5[R] = (free_n, reach, arm_ik(p) is not None and arm_ik(p + [0, 0, 0.08]) is not None, sees)
        print(f"   {R:4.2f} m      {free_n:2d} of 24      {reach:5.2f} m            {'yes' if a5[R][2] else 'no ':3s}         "
              f"{'yes' if sees else 'no'} (row {v:.0f} of {IMG_H})")
    s5 = a5[STANDOFF]
    print(f"   too close and the base doesn't fit beside the table; too far and the arm ({L1 + L2:.2f} m) can't reach the")
    print(f"   point 8 cm above the object that it approaches from. {STANDOFF} m gives {s5[0]} places to choose from,")
    print(f"   a {s5[1]:.2f} m reach and the object near the middle of the image")
    out["act5"] = a5
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        assert m.ok and m.grasp_err < GRASP_TOL and np.linalg.norm(out["tf"][0] - out["tf"][1]) < 0.03
        assert a2["scan matching"][0] < a2["odometry only"][0] and a2["scan matching"][3] < a2["odometry only"][3]
        k = list(a3)
        assert a3[k[2]][0] < a3[k[1]][0] and a3[k[2]][0] < a3[k[0]][0] and a3[k[2]][2] == a3[k[2]][3]
        assert a4["nominal"][1] == args.runs and a4["object moved"][1] >= args.runs - 1 and a4["door closed"][1] >= args.runs - 1
        assert a4["door closed"][4] >= 1 and a4["camera mount 2 deg off"][1] < args.runs
        assert a5[STANDOFF][2] and a5[STANDOFF][3] and not a5[0.85][2] and a5[0.35][0] < a5[STANDOFF][0]
        print("\nheadless checks passed")
    return out


def animate(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    m = out["mission"]
    F = m.frames
    fig = plt.figure(figsize=(14, 5.6))
    fig.suptitle("Lesson 15.1: the capstone mission", fontweight="bold")
    ax = fig.add_axes([0.03, 0.06, 0.6, 0.84])
    ax2 = fig.add_axes([0.68, 0.12, 0.3, 0.72])
    ax.set_xlim(0, W_M)
    ax.set_ylim(0, H_M)
    ax.set_aspect("equal")
    im = ax.imshow(np.zeros((GH, GW)), origin="lower", extent=[0, W_M, 0, H_M], cmap="Greys", vmin=-4, vmax=4)
    for s in world_segments():
        ax.plot([s[0], s[2]], [s[1], s[3]], color="#c0392b", lw=0.6, alpha=0.35)
    door_ln, = ax.plot([], [], color="#c0392b", lw=4)
    trail_t, = ax.plot([], [], "k-", lw=1)
    trail_e, = ax.plot([], [], "--", color="#2457d6", lw=1)
    path_ln, = ax.plot([], [], "-", color="#d9822b", lw=2)
    robot = plt.Circle((0, 0), R_ROBOT, fc="none", ec="k", lw=2)
    ax.add_patch(robot)
    head, = ax.plot([], [], "k-", lw=2)
    obj_pt, = ax.plot([], [], "*", color="#2a9d6f", ms=14)
    title = ax.set_title("", fontsize=10)
    ax2.set_xlim(-0.2, 1.0)
    ax2.set_ylim(0, 1.2)
    ax2.set_aspect("equal")
    ax2.set_title("side view along the arm", fontsize=9)
    ax2.axhline(0, color="k", lw=1)
    arm_ln, = ax2.plot([], [], "o-", color="#2457d6", lw=4, ms=6)
    tbl = ax2.add_patch(plt.Rectangle((0, 0), 0.7, TABLE_H, fc="#d8c8a8", ec="#8a7a5a"))
    obj2, = ax2.plot([], [], "*", color="#2a9d6f", ms=14)
    base2 = ax2.add_patch(plt.Rectangle((-R_ROBOT, 0.05), 2 * R_ROBOT, 0.3, fc="#bbb", ec="k"))
    tx, ty = [p["truth"][0] for p in F], [p["truth"][1] for p in F]
    ex, ey = [p["est"][0] for p in F], [p["est"][1] for p in F]

    def update(i):
        f = F[i]
        im.set_data(f["L"].astype(float))
        trail_t.set_data(tx[:i + 1], ty[:i + 1])
        trail_e.set_data(ex[:i + 1], ey[:i + 1])
        if f["path"]:
            path_ln.set_data(*zip(*f["path"]))
        else:
            path_ln.set_data([], [])
        x, y, th = f["truth"]
        robot.center = (x, y)
        head.set_data([x, x + 0.3 * math.cos(th)], [y, y + 0.3 * math.sin(th)])
        obj_pt.set_data([f["obj"][0]], [f["obj"][1]])
        if f["door"]:
            y0, y1 = DOORS[f["door"]]
            door_ln.set_data([4, 4], [y0, y1])
        title.set_text(f"t = {f['t']:.0f} s   phase: {f['phase']}   black: true path, blue dashed: estimated")
        # side view: the plane through the arm's yaw
        q = f["q"]
        bx = 0.0
        d_obj = math.hypot(f["obj"][0] - x, f["obj"][1] - y)
        p0 = (bx + ARM_XYZ[0], ARM_XYZ[2])
        p1 = (p0[0] + L1 * math.cos(q[1]), p0[1] + L1 * math.sin(q[1]))
        p2 = (p1[0] + L2 * math.cos(q[1] + q[2]), p1[1] + L2 * math.sin(q[1] + q[2]))
        arm_ln.set_data([p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]])
        near = f["phase"] in ("look", "reach") or (f["phase"] == "fetch" and d_obj < 0.8)
        tbl.set_x(d_obj - 0.1 if near else 5)
        obj2.set_data([d_obj] if near else [], [f["obj"][2]] if near else [])
        return []

    anim = FuncAnimation(fig, update, frames=len(F), interval=40, blit=False, repeat=not args.save)
    if args.save:
        anim.save(args.save, writer="pillow", fps=20)
        print(f"saved {args.save}")
    else:
        plt.show()
    return anim


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--headless", action="store_true", help="print the tables and run the checks; no animation")
    p.add_argument("--save", metavar="FILE", help="save the animation (e.g. mission.gif)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--runs", type=int, default=6, help="runs per condition in acts 2-4")
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        animate(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
