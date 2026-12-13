"""Lesson 11.4 simulation: potential fields and local minima.

A point robot slides downhill on an artificial potential: attracted by the goal, pushed away by obstacles.
No planning, no search: one force evaluation per step. In six acts:

  1. a field of posts: the robot descends to the goal; how long, how close, how fast;
  2. the parameters: repulsion range and clearance; a goal near a wall that can't be reached;
     a gap the robot won't go through;
  3. local minima: a cup in front of the goal, and 1500 starts: which ones arrive?
  4. escapes: random walks (Barraquand and Latombe) and a wavefront navigation function, which has no
     local minima at all;
  5. a moving obstacle: the field is recomputed every step, so the robot simply reacts;
  6. a 3-link arm: workspace forces on the links, mapped to joint torques by J^T (Khatib, 1986).

Usage
-----
    python potential_sim.py
    python potential_sim.py --seed 2
    python potential_sim.py --save potential.gif
    python potential_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque

import numpy as np

SIZE = 10.0
FIELD = dict(zeta=1.0, d_star=2.0, eta=1.0, rho0=1.0)
STEP = 0.05                       # metres per step; at 20 steps a second that is 1 m/s
GOAL_TOL = 0.1
WINDOW = 40

YARD = [("circle", 3.0, 3.4, 0.8), ("circle", 6.4, 6.2, 0.9), ("circle", 7.2, 2.6, 0.6),
        ("circle", 3.0, 7.4, 0.6), ("rect", 4.3, 4.6, 5.1, 5.4)]
YARD_START, YARD_GOAL = np.array([1.0, 1.0]), np.array([9.0, 9.0])

CUP = [("rect", 5.0, 3.0, 5.4, 7.0), ("rect", 3.0, 6.6, 5.4, 7.0), ("rect", 3.0, 3.0, 5.4, 3.4)]
CUP_GOAL = np.array([9.0, 5.0])


# ----------------------------------------------------------------------------- the field, vectorised
def split(obstacles):
    C = np.array([o[1:] for o in obstacles if o[0] == "circle"], float).reshape(-1, 3)
    R = np.array([o[1:] for o in obstacles if o[0] == "rect"], float).reshape(-1, 4)
    return C, R


def closest_all(Q, C, R):
    """rho (m, k) and closest points (m, k, 2), for m points and all k obstacles."""
    rhos, Ps = [], []
    if len(C):
        v = Q[:, None, :] - C[None, :, :2]
        d = np.linalg.norm(v, axis=2)
        P = C[None, :, :2] + v * (C[None, :, 2] / np.maximum(d, 1e-12))[..., None]
        rho = d - C[None, :, 2]
        inside = rho <= 0
        rhos.append(np.where(inside, 0.0, rho))
        Ps.append(np.where(inside[..., None], Q[:, None, :], P))
    if len(R):
        P = np.clip(Q[:, None, :], R[None, :, :2], R[None, :, 2:])
        rhos.append(np.linalg.norm(Q[:, None, :] - P, axis=2))
        Ps.append(P)
    if not rhos:
        return np.full((len(Q), 0), np.inf), np.zeros((len(Q), 0, 2))
    return np.concatenate(rhos, 1), np.concatenate(Ps, 1)


def force(Q, goal, C, R, zeta=1.0, d_star=2.0, eta=1.0, rho0=1.0):
    e = Q - goal
    d = np.linalg.norm(e, axis=1, keepdims=True)
    F = np.where(d <= d_star, -zeta * e, -d_star * zeta * e / np.maximum(d, 1e-12))
    rho, P = closest_all(Q, C, R)
    ok = (rho > 0) & (rho < rho0)
    r = np.where(ok, rho, 1.0)
    mag = np.where(ok, eta * (1 / r - 1 / rho0) / r ** 2, 0.0)
    return F + np.sum((mag / r)[..., None] * (Q[:, None, :] - P), axis=1)


def potential(Q, goal, C, R, zeta=1.0, d_star=2.0, eta=1.0, rho0=1.0):
    d = np.linalg.norm(Q - goal, axis=1)
    U = np.where(d <= d_star, 0.5 * zeta * d ** 2, d_star * zeta * d - 0.5 * zeta * d_star ** 2)
    rho, _ = closest_all(Q, C, R)
    r = np.where(rho > 0, rho, 1.0)
    Ur = np.where(rho <= 0, np.inf, np.where(rho < rho0, 0.5 * eta * (1 / r - 1 / rho0) ** 2, 0.0))
    return U + Ur.sum(1)


def in_collision(Q, C, R):
    rho, _ = closest_all(Q, C, R)
    return (rho <= 0).any(1)


def descend_many(Q0, goal, obstacles, prm=None, step=STEP, max_iter=3000, goal_tol=GOAL_TOL, window=WINDOW, keep=True):
    """Gradient descent for many robots at once. Returns (H, status, nsteps):
    H (T, m, 2) positions (only the last window+1 if keep=False), status 1 goal / 2 stuck / 3 out of steps."""
    prm = FIELD if prm is None else prm
    C, R = split(obstacles)
    Q = np.array(Q0, float).reshape(-1, 2).copy()
    m = len(Q)
    status = np.zeros(m, int)
    nsteps = np.zeros(m, int)
    hist = deque([Q.copy()], maxlen=None if keep else window + 1)
    for _ in range(max_iter):
        act = status == 0
        arr = act & (np.linalg.norm(Q - goal, axis=1) < goal_tol)
        status[arr] = 1
        idx = np.where(act & ~arr)[0]
        if len(idx) == 0:
            break
        F = force(Q[idx], goal, C, R, **prm)
        n = np.linalg.norm(F, axis=1)
        status[idx[n < 1e-12]] = 2
        mv, Fm, nm = idx[n >= 1e-12], F[n >= 1e-12], n[n >= 1e-12]
        Q = Q.copy()
        Q[mv] += step * Fm / nm[:, None]
        nsteps[mv] += 1
        hist.append(Q.copy())
        if len(hist) > window:
            back = hist[-1 - window]
            st = mv[(np.linalg.norm(Q[mv] - back[mv], axis=1) < 2 * step) & (nsteps[mv] >= window)]
            status[st] = 2
    left = status == 0
    status[left & (np.linalg.norm(Q - goal, axis=1) < goal_tol)] = 1
    status[status == 0] = 3
    return np.array(hist), status, nsteps


def path_of(H, nsteps, i):
    return H[: nsteps[i] + 1, i]


def plen(P):
    P = np.asarray(P)
    return float(np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))) if len(P) > 1 else 0.0


def randomized_descent(q0, goal, obstacles, rng, n_walks=40, walk_len=200, walk_step=0.2, prm=None):
    """Descend; when stuck, random-walk (staying in the field and out of obstacles), then descend again."""
    C, R = split(obstacles)
    q = np.asarray(q0, float)
    pieces, walks = [], []
    for w in range(n_walks + 1):
        H, st, ns = descend_many(q[None], goal, obstacles, prm)
        p = path_of(H, ns, 0)
        pieces.append(p)
        if st[0] == 1:
            return np.vstack(pieces), True, w, walks
        if w == n_walks:
            break
        q = p[-1].copy()
        a = rng.uniform(0, 2 * math.pi, walk_len)
        steps = walk_step * np.column_stack([np.cos(a), np.sin(a)])
        walk = [q.copy()]
        for s in steps:
            qn = q + s
            if 0 <= qn[0] <= SIZE and 0 <= qn[1] <= SIZE and not in_collision(qn[None], C, R)[0]:
                q = qn
                walk.append(q.copy())
        walk = np.array(walk)
        pieces.append(walk)
        walks.append(walk)
    return np.vstack(pieces), False, n_walks, walks


# ----------------------------------------------------------------------------- the wavefront
GRID_RES = 0.1
MARGIN = 0.15


def wave_grid(obstacles):
    n = int(SIZE / GRID_RES)
    c = (np.arange(n) + 0.5) * GRID_RES
    X, Y = np.meshgrid(c, c)                       # row = y index, col = x index
    C, R = split(obstacles)
    rho, _ = closest_all(np.column_stack([X.ravel(), Y.ravel()]), C, R)
    return rho.min(1).reshape(n, n) > MARGIN


def to_cell(q):
    n = int(SIZE / GRID_RES)
    return (min(n - 1, int(q[1] / GRID_RES)), min(n - 1, int(q[0] / GRID_RES)))


def to_xy(cell):
    return np.array([(cell[1] + 0.5) * GRID_RES, (cell[0] + 0.5) * GRID_RES])


def wavefront(free, goal):
    H, W = free.shape
    D = np.full((H, W), np.inf)
    D[goal] = 0
    queue = deque([goal])
    nb = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    while queue:
        r, c = queue.popleft()
        for dr, dc in nb:
            rr, cc = r + dr, c + dc
            if 0 <= rr < H and 0 <= cc < W and free[rr, cc] and D[rr, cc] == np.inf:
                if dr and dc and not (free[r + dr, c] and free[r, c + dc]):
                    continue
                D[rr, cc] = D[r, c] + 1
                queue.append((rr, cc))
    return D


def descend_grid(D, start):
    if not np.isfinite(D[start]):
        return None
    H, W = D.shape
    cell, path = start, [start]
    while D[cell] > 0:
        r, c = cell
        best, bv = None, D[cell]
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if (dr or dc) and 0 <= rr < H and 0 <= cc < W and D[rr, cc] < bv:
                    if dr and dc and not (np.isfinite(D[r + dr, c]) and np.isfinite(D[r, c + dc])):
                        continue
                    best, bv = (rr, cc), D[rr, cc]
        cell = best
        path.append(cell)
    return path


# ----------------------------------------------------------------------------- the arm
ARM_L = np.array([1.0, 0.8, 0.6])
ARM_OBS = np.array([(1.5, 1.5, 0.25)])
ARM_Q0 = np.array([-0.2, 0.3, 0.3])
ARM_GOALS = {"A": np.array([-0.3, 1.9]), "B": np.array([0.9, 2.0])}
ARM_FIELD = dict(zeta=1.0, d_star=0.5, eta=0.02, rho0=0.3)


def arm_joints(q):
    a = np.cumsum(q)
    return np.vstack([[0.0, 0.0], np.cumsum(ARM_L[:, None] * np.column_stack([np.cos(a), np.sin(a)]), axis=0)])


def torques_at(J, link, p, F):
    tau = np.zeros(len(J) - 1)
    for j in range(link + 1):
        tau[j] = -(p[1] - J[j][1]) * F[0] + (p[0] - J[j][0]) * F[1]
    return tau


def arm_tau(q, goal, prm=None):
    prm = ARM_FIELD if prm is None else prm
    J = arm_joints(q)
    e = J[-1] - goal
    d = np.linalg.norm(e)
    Fa = -prm["zeta"] * e if d <= prm["d_star"] else -prm["d_star"] * prm["zeta"] * e / d
    tau = torques_at(J, len(ARM_L) - 1, J[-1], Fa)
    clear = np.inf
    for cx, cy, r in ARM_OBS:
        c = np.array([cx, cy])
        for i in range(len(ARM_L)):
            a, b = J[i], J[i + 1]
            t = np.clip(np.dot(c - a, b - a) / np.dot(b - a, b - a), 0, 1)
            p = a + t * (b - a)
            v = p - c
            rho = np.linalg.norm(v) - r
            clear = min(clear, rho)
            if 0 < rho < prm["rho0"]:
                Fr = prm["eta"] * (1 / rho - 1 / prm["rho0"]) / rho ** 2 * v / np.linalg.norm(v)
                tau += torques_at(J, i, p, Fr)
    return tau, clear


def arm_descend(q0, goal, step=0.01, max_iter=4000, tol=0.03, window=60):
    q = np.array(q0, float)
    Qs, clear = [q.copy()], np.inf
    for k in range(max_iter):
        if np.linalg.norm(arm_joints(q)[-1] - goal) < tol:
            return np.array(Qs), "goal", clear
        tau, c = arm_tau(q, goal)
        clear = min(clear, c)
        n = np.linalg.norm(tau)
        if n < 1e-12:
            return np.array(Qs), "stuck", clear
        q = q + step * tau / n
        Qs.append(q.copy())
        if len(Qs) > window and np.linalg.norm(Qs[-1] - Qs[-1 - window]) < 2 * step:
            return np.array(Qs), "stuck", clear
    return np.array(Qs), "max_iter", clear


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    head = args.headless
    rng = np.random.default_rng(args.seed)
    out = {}
    T0 = time.perf_counter()

    print("Lesson 11.4: potential fields and local minima")
    print(f"field: zeta = {FIELD['zeta']}, d* = {FIELD['d_star']} m, eta = {FIELD['eta']}, rho0 = {FIELD['rho0']} m;"
          f" steps of {STEP} m (1 m/s at 20 Hz)")

    # ---------------------------------------------------------------- act 1
    print("\n1. a field of posts: descend from (1, 1) to (9, 9)")
    C, R = split(YARD)
    H, st, ns = descend_many(YARD_START[None], YARD_GOAL, YARD)
    p1 = path_of(H, ns, 0)
    rho, _ = closest_all(p1, C, R)
    clear1 = float(rho.min())
    t0 = time.perf_counter()
    for _ in range(2000):
        force(p1[:1], YARD_GOAL, C, R, **FIELD)
    us = (time.perf_counter() - t0) / 2000 * 1e6
    straight = float(np.linalg.norm(YARD_GOAL - YARD_START))
    print(f"   {['', 'reached the goal', 'stuck', 'out of steps'][st[0]]} in {ns[0]} steps: path {plen(p1):.2f} m"
          f" (straight line {straight:.2f} m, {plen(p1) / straight:.2f} ×), closest approach to an obstacle {clear1:.2f} m")
    print(f"   one force evaluation: {us:.0f} µs here (NumPy overhead, 5 obstacles; a few µs in compiled code). No search,")
    print("   no graph: just the force at the robot's current position")
    out.update(p1=p1, st1=st[0], clear1=clear1, len1=plen(p1))

    # ---------------------------------------------------------------- act 2
    print("\n2a. repulsion range rho0 (eta scaled with it so the push at 0.2 m stays the same): clearance and length")
    print("   rho0     closest approach   path length   reversals   outcome")
    a2 = []
    for r0 in (0.25, 0.5, 1.0, 2.0):
        eta = (1 / 0.2 - 1 / 1.0) / (1 / 0.2 - 1 / r0)
        prm = dict(FIELD, rho0=r0, eta=eta)
        H, s2, n2 = descend_many(YARD_START[None], YARD_GOAL, YARD, prm, max_iter=4000)
        p = path_of(H, n2, 0)
        cl = float(closest_all(p, C, R)[0].min())
        dv = np.diff(p, axis=0)
        rev = int(np.sum(np.sum(dv[1:] * dv[:-1], axis=1) < 0))
        a2.append((r0, cl, plen(p), int(s2[0]), rev))
        print(f"   {r0:4.2f} m       {cl:5.2f} m          {plen(p):6.2f} m      {rev:4d}      {['', 'goal', 'stuck', 'out of steps'][s2[0]]}")
    print("   a longer range keeps the robot further from everything. A short one makes each obstacle a steep wall the robot")
    print("   only feels when it is nearly touching: it bounces off it, turning back (reversals) step after step")
    out["act2a"] = a2

    print("\n2b. a goal 0.5 m in front of a wall (rho0 = 1 m): where does the robot stop?")
    wall = [("rect", 9.5, 2.0, 10.0, 8.0)]
    print("   eta      stops short of the goal by   outcome")
    a2b = []
    for eta in (0.02, 0.2, 1.0, 5.0):
        H, s, n = descend_many(np.array([[2.0, 5.0]]), CUP_GOAL, wall, dict(FIELD, eta=eta), max_iter=4000)
        tail = H[max(0, n[0] - WINDOW): n[0] + 1, 0]
        short = float(np.linalg.norm((H[n[0], 0] if s[0] == 1 else tail.mean(0)) - CUP_GOAL))
        a2b.append((eta, short, int(s[0])))
        print(f"   {eta:5.2f}          {short:5.2f} m              {['', 'goal', 'stuck short of it', 'out of steps'][s[0]]}")
    print("   the goal sits inside the wall's repulsion, so the minimum of the total potential is not at the goal:")
    print("   'goals non-reachable with obstacles nearby'. A larger eta pushes the minimum further away")
    out["act2b"] = a2b

    print("\n2c. a gap between two posts (radius 1 m) straight in the robot's way, from (1, 5.05) to (9, 5)")
    print("   gap      rho0 = 1 m                  rho0 = 0.5 m")
    a2c = []
    for w in (0.4, 0.6, 1.0, 1.5, 2.5):
        posts = [("circle", 5.0, 5.0 + 1.0 + w / 2, 1.0), ("circle", 5.0, 5.0 - 1.0 - w / 2, 1.0)]
        row = []
        for r0 in (1.0, 0.5):
            H, s, n = descend_many(np.array([[1.0, 5.05]]), CUP_GOAL, posts, dict(FIELD, rho0=r0), max_iter=4000)
            p = path_of(H, n, 0)
            through = bool(np.any((np.abs(p[:, 0] - 5.0) < 0.05) & (np.abs(p[:, 1] - 5.0) < w / 2)))
            res = "stuck" if s[0] != 1 else ("through the gap" if through else "round the outside")
            row.append((res, plen(p)))
        a2c.append((w, row))
        print(f"   {w:3.1f} m    {row[0][0]:18s} {row[0][1]:5.2f} m   {row[1][0]:18s} {row[1][1]:5.2f} m")
    print("   both posts push back as the robot approaches: a narrow gap becomes a wall, though the robot fits easily")
    out["act2c"] = a2c

    # ---------------------------------------------------------------- act 3
    print("\n3. local minima: a cup opening away from the goal at (9, 5); robots from a grid of starts every 0.25 m")
    C3, R3 = split(CUP)
    g = np.arange(0.11, SIZE, 0.25)               # offset, so no start lies exactly on a line through the goal and a corner
    GX, GY = np.meshgrid(g, g)
    S3 = np.column_stack([GX.ravel(), GY.ravel()])
    okS = closest_all(S3, C3, R3)[0].min(1) > 0.05
    t0 = time.perf_counter()
    H3, st3, ns3 = descend_many(S3[okS], CUP_GOAL, CUP, keep=False, max_iter=3000)
    dt3 = time.perf_counter() - t0
    ends = H3[-1]
    stuck = st3 == 2
    print(f"   {okS.sum()} starts, {dt3:.1f} s: {np.sum(st3 == 1)} reach the goal, {stuck.sum()} get stuck"
          f" ({100 * stuck.mean():.0f} %), {np.sum(st3 == 3)} run out of steps")
    if stuck.any():
        e = ends[stuck]
        print(f"   every stuck robot ends within {np.max(np.linalg.norm(e - e.mean(0), axis=1)):.2f} m of"
              f" ({e.mean(0)[0]:.2f}, {e.mean(0)[1]:.2f}): one local minimum, inside the cup, {np.linalg.norm(e.mean(0) - CUP_GOAL):.1f} m from the goal")
    print("   its basin of attraction reaches far outside the cup: the attraction is a straight pull towards the goal,")
    print("   and the cup's back wall blocks it. No setting of the gains removes the minimum")
    conv = {}
    for name, obs in (("a long wall (0.4 × 5 m)", [("rect", 5.0, 2.5, 5.4, 7.5)]), ("a round post (radius 1.6 m)", [("circle", 5.0, 5.0, 1.6)])):
        Cc, Rc = split(obs)
        ok = closest_all(S3, Cc, Rc)[0].min(1) > 0.05
        _, sc, _ = descend_many(S3[ok], CUP_GOAL, obs, keep=False)
        conv[name] = float(np.mean(sc == 2))
        print(f"   the same starts with only {name} in the way: {100 * conv[name]:.0f} % stuck")
    print("   a convex obstacle can trap too: behind the flat wall the push is straight back, so the pull's sideways part")
    print("   slides the robot to the wall's middle and holds it there. Behind a round post the push fans outwards, and")
    print("   the point behind it is only a saddle")
    out["conv"] = list(conv.values())
    basin = np.full(len(S3), 0)
    basin[np.where(okS)[0]] = st3
    out.update(S3=S3, basin=basin.reshape(GX.shape), stuck_frac=float(stuck.mean()), min3=ends[stuck].mean(0) if stuck.any() else None)

    # ---------------------------------------------------------------- act 4
    print("\n4. escapes, from 20 stuck starts")
    stuck_starts = S3[okS][stuck]
    stuck_starts = stuck_starts[closest_all(stuck_starts, C3, R3)[0].min(1) > 0.3]
    pick = stuck_starts[rng.choice(len(stuck_starts), 20, replace=False)]
    free = wave_grid(CUP)
    t0 = time.perf_counter()
    D = wavefront(free, to_cell(CUP_GOAL))
    dtw = time.perf_counter() - t0
    wlens, wok = [], 0
    for q in pick:
        cp = descend_grid(D, to_cell(q))
        if cp is not None:
            wok += 1
            wlens.append(plen(np.vstack([q, [to_xy(c) for c in cp]])))
    print(f"   random walks, then descend again (up to 40 walks, at most {40 * 200} random steps):")
    print("   walk          RMS spread   escaped    median walks   median path length")
    a4 = []
    for wl, ws in ((100, 0.1), (200, 0.2)):
        res = [randomized_descent(q, CUP_GOAL, CUP, np.random.default_rng(4000 + 97 * k + args.seed), 40, wl, ws) for k, q in enumerate(pick)]
        ok = [r for r in res if r[1]]
        mw = float(np.median([r[2] for r in ok])) if ok else float("nan")
        ml = float(np.median([plen(r[0]) for r in ok])) if ok else float("nan")
        a4.append((wl, ws, len(ok), mw, ml))
        print(f"   {wl} × {ws} m    {ws * math.sqrt(wl):4.1f} m       {len(ok):2d} of 20       {mw:5.1f}          {ml:6.1f} m (walks included)")
    print(f"   a walk must carry the robot out of the trap's basin, or descent just slides it back in")
    print(f"   wavefront on a {free.shape[1]} × {free.shape[0]} grid (10 cm cells, {MARGIN} m margin): built in {dtw * 1000:.0f} ms;"
          f" {wok} of 20 reach the goal, median path {np.median(wlens):.1f} m")
    print("   the wavefront is a navigation function: every free cell except the goal has a neighbour one step closer,")
    print("   so descending it can't get stuck. But it is a grid: in high dimensions we're back to Lesson 11.2's problem")
    # for the animation: a start well outside the cup, inside the trap's basin
    ex0 = np.array([1.6, 5.6])
    cp = descend_grid(D, to_cell(ex0))
    H, s, n = descend_many(ex0[None], CUP_GOAL, CUP)
    out["ex0_stuck"] = s[0] == 2
    out.update(act4=a4, wave_ok=wok, ex0=ex0, wave_example=np.vstack([ex0, [to_xy(c) for c in cp]]),
               stuck_example=path_of(H, n, 0),
               rw_example=randomized_descent(ex0, CUP_GOAL, CUP, np.random.default_rng(77 + args.seed)))

    # ---------------------------------------------------------------- act 5
    print("\n5. a moving obstacle: a post of radius 0.6 m crosses the robot's straight route at 0.5 m/s")
    q = np.array([1.0, 5.0]); g5 = np.array([9.0, 5.0])
    ob = np.array([5.0, 7.2]); vel = np.array([0.0, -0.025])
    rq, ro, cl5, cl_blind = [q.copy()], [ob.copy()], np.inf, np.inf
    qb = q.copy()
    for k in range(600):
        obs = [("circle", ob[0], ob[1], 0.6)]
        Cc, Rr = split(obs)
        if np.linalg.norm(q - g5) >= GOAL_TOL:
            F = force(q[None], g5, Cc, Rr, **FIELD)[0]
            q = q + STEP * F / np.linalg.norm(F)
        if np.linalg.norm(qb - g5) >= GOAL_TOL:
            qb = qb + STEP * (g5 - qb) / np.linalg.norm(g5 - qb)
        ob = ob + vel
        cl5 = min(cl5, np.linalg.norm(q - ob) - 0.6)
        cl_blind = min(cl_blind, np.linalg.norm(qb - ob) - 0.6)
        rq.append(q.copy()); ro.append(ob.copy())
        if np.linalg.norm(q - g5) < GOAL_TOL and k > 200:
            break
    arrived5 = bool(np.linalg.norm(q - g5) < GOAL_TOL)
    print(f"   driving straight at the goal, blind: closest approach {cl_blind:+.2f} m ({'collision' if cl_blind < 0 else 'clear'})")
    print(f"   following the potential, recomputed every step: closest approach {cl5:+.2f} m; {'reaches the goal' if arrived5 else 'does not arrive'}"
          f" after {len(rq) - 1} steps ({plen(np.array(rq)):.2f} m)")
    print("   this was Khatib's point (1986): a potential field is a controller, not a planner. It reacts in microseconds")
    out.update(cl5=cl5, cl_blind=cl_blind, arrived5=arrived5, rq=np.array(rq), ro=np.array(ro))

    # ---------------------------------------------------------------- act 6
    print("\n6. a 3-link arm (1.0, 0.8, 0.6 m): the tip is attracted to a goal, every link is pushed from the post,")
    print("   and tau = sum of J(p)^T F over the points where the forces act; the joints move along tau")
    a6 = {}
    for key, gl in ARM_GOALS.items():
        Qs, s6, c6 = arm_descend(ARM_Q0, gl)
        tip = arm_joints(Qs[-1])[-1]
        a6[key] = (Qs, s6, c6, float(np.linalg.norm(tip - gl)))
        print(f"   goal {key} at ({gl[0]:+.1f}, {gl[1]:.1f}): {s6:5s} after {len(Qs) - 1} steps; tip {np.linalg.norm(tip - gl):.2f} m from the goal;"
              f" closest link-to-post distance {c6:.2f} m")
    print("   to reach A the arm swings up and round the post, its links pushed clear. B lies just beyond the post: the")
    print("   tip's pull points through it, the links press into its repulsion, and the arm stalls in a local minimum")
    print("   of its own. The minima live in joint space, where the post's shape is distorted (Lesson 11.1)")
    out["arm"] = a6
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if head:
        assert out["st1"] == 1 and out["clear1"] > 0.1 and out["len1"] < 1.25 * straight
        a2 = out["act2a"]
        assert all(a[3] == 1 for a in a2) and a2[0][1] < a2[1][1] < a2[2][1] < a2[3][1] and a2[0][4] > a2[2][4]
        a2b = out["act2b"]
        assert a2b[0][2] == 1 and a2b[-1][2] == 2 and a2b[-1][1] > a2b[1][1] > 0.1
        a2c = out["act2c"]
        assert a2c[0][1][0][0] == "stuck" or a2c[0][1][0][0] == "round the outside"
        assert a2c[-1][1][0][0] == "through the gap"
        assert 0.15 < out["stuck_frac"] < 0.8 and 3.4 < out["min3"][0] < 5.0
        assert out["conv"][0] > 0.2 and out["conv"][1] < 0.01
        assert out["act4"][-1][2] >= 16 and out["act4"][-1][2] > out["act4"][0][2]
        assert out["wave_ok"] == 20 and out["ex0_stuck"]
        assert out["cl_blind"] < 0 < out["cl5"] and out["arrived5"]
        assert out["arm"]["A"][1] == "goal" and out["arm"]["A"][2] > 0 and out["arm"]["B"][1] == "stuck"
        print("\nheadless checks passed")
        return 0
    animate(out, args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Circle, Rectangle

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.04, wspace=0.08)
    fig.suptitle("Lesson 11.4: potential fields and local minima", fontsize=12, fontweight="bold")

    def draw_obs(ax, obstacles):
        for o in obstacles:
            if o[0] == "circle":
                ax.add_patch(Circle(o[1:3], o[3], color="#9aa2ad", zorder=3))
            else:
                ax.add_patch(Rectangle(o[1:3], o[3] - o[1], o[4] - o[2], color="#9aa2ad", zorder=3))

    for ax in axes:
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])

    # panel 1: the yard's potential and the descent
    ax = axes[0]
    g = np.linspace(0, SIZE, 200)
    X, Y = np.meshgrid(g, g)
    C, R = split(YARD)
    U = potential(np.column_stack([X.ravel(), Y.ravel()]), YARD_GOAL, C, R, **FIELD).reshape(X.shape)
    Uc = np.log1p(np.minimum(U, 60))
    ax.imshow(Uc, origin="lower", extent=(0, SIZE, 0, SIZE), cmap="viridis", alpha=0.85)
    ax.contour(X, Y, Uc, levels=18, colors="white", linewidths=0.4, alpha=0.6)
    draw_obs(ax, YARD)
    ax.plot(*YARD_START, "o", color="#2a9d6f", ms=7, zorder=5); ax.plot(*YARD_GOAL, "*", color="#d1242f", ms=13, zorder=5)
    p1 = d["p1"]
    tr1, = ax.plot([], [], color="#ffffff", lw=2.2, zorder=4)
    bot1, = ax.plot([], [], "o", color="#ffd166", ms=7, zorder=6, mec="#1b1f24")
    ax.set_xlim(0, SIZE); ax.set_ylim(0, SIZE)
    ax.set_title(f"descending the potential: {plen(p1):.2f} m, {len(p1) - 1} steps")

    # panel 2: the cup's basin map and three ways out
    ax = axes[1]
    cmap = ListedColormap(["#ffffff", "#cdebd9", "#f6c9cc", "#e9d3a6"])
    ax.imshow(d["basin"], origin="lower", extent=(0, SIZE, 0, SIZE), cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    draw_obs(ax, CUP)
    ax.plot(*CUP_GOAL, "*", color="#d1242f", ms=13, zorder=5)
    ax.plot(*d["ex0"], "o", color="#1b1f24", ms=6, zorder=5)
    se = d["stuck_example"]
    ax.plot(se[:, 0], se[:, 1], color="#d1242f", lw=2, zorder=4)
    rw = d["rw_example"][0]
    tr2, = ax.plot([], [], color="#d9822b", lw=0.6, alpha=0.7, zorder=4)
    we = d["wave_example"]
    tr3, = ax.plot([], [], color="#2a9d6f", lw=2.2, zorder=4)
    ax.set_xlim(0, SIZE); ax.set_ylim(0, SIZE)
    ax.set_title("starts that arrive (green) or get stuck (red);\nrandom walks (orange), wavefront (green)")

    # panel 3: the arm
    ax = axes[2]
    for cx, cy, r in ARM_OBS:
        ax.add_patch(Circle((cx, cy), r, color="#9aa2ad"))
        ax.add_patch(Circle((cx, cy), r + ARM_FIELD["rho0"], fill=False, ls=":", color="#9aa2ad"))
    Rr = ARM_L.sum()
    ax.add_patch(Circle((0, 0), Rr, fill=False, ls=":", color="#cfd4da"))
    for key, col in (("A", "#2a9d6f"), ("B", "#d1242f")):
        gl = ARM_GOALS[key]
        ax.plot(*gl, "*", color=col, ms=12)
        ax.text(gl[0] + 0.08, gl[1] + 0.06, key, color=col, fontweight="bold")
    ax.plot(0, 0, "s", color="#1b1f24", ms=8, zorder=5)
    armA, = ax.plot([], [], "-o", color="#2457d6", lw=3, ms=4)
    armB, = ax.plot([], [], "-o", color="#d1242f", lw=2, ms=3, alpha=0.6)
    ax.set_xlim(-1.6, 2.6); ax.set_ylim(-0.8, 2.6)
    ax.set_title(f"3-link arm, forces mapped by J^T: goal A {d['arm']['A'][1]},\ngoal B {d['arm']['B'][1]} behind the post")
    QA, QB = d["arm"]["A"][0], d["arm"]["B"][0]

    frames = 120

    def update(f):
        u = min(1.0, f / (frames * 0.8))
        k = int(u * (len(p1) - 1))
        tr1.set_data(p1[: k + 1, 0], p1[: k + 1, 1]); bot1.set_data([p1[k, 0]], [p1[k, 1]])
        k2 = int(u * (len(rw) - 1))
        tr2.set_data(rw[: k2 + 1, 0], rw[: k2 + 1, 1])
        k3 = int(u * (len(we) - 1))
        tr3.set_data(we[: k3 + 1, 0], we[: k3 + 1, 1])
        for arm, Q in ((armA, QA), (armB, QB)):
            J = arm_joints(Q[int(u * (len(Q) - 1))])
            arm.set_data(J[:, 0], J[:, 1])
        return []

    anim = FuncAnimation(fig, update, frames=frames, interval=60, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=15))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="random seed for the escapes in act 4")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
