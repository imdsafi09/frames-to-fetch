"""Lesson 11.5 simulation: local planning with the Dynamic Window Approach.

A differential-drive robot (a disc of radius 0.2 m; up to 1 m/s and 2 rad/s; accelerations up to 1 m/s^2 and
3 rad/s^2) picks a velocity ten times a second. Each time it rolls out every velocity it can reach in the next
0.1 s, throws away those it couldn't stop in time for, and scores the rest. In five acts:

  1. one run through a field of posts: speeds, accelerations, clearance, and the cost of a decision;
  2. why the window: choosing velocities without the robot's dynamics, or without the braking check;
  3. the weights: heading, clearance and speed traded against each other over 30 random fields;
  4. deadlocks: a goal behind a post, a cup; DWA following a global A* path instead;
  5. moving obstacles: treating people as frozen, or predicting where they will be.

Usage
-----
    python dwa_sim.py
    python dwa_sim.py --seed 2
    python dwa_sim.py --save dwa.gif
    python dwa_sim.py --headless
"""

from __future__ import annotations

import argparse
import heapq
import math
import sys
import time

import numpy as np

SIZE = 10.0
LIM = dict(v_max=1.0, w_max=2.0, a_v=1.0, a_w=3.0)
RADIUS = 0.2                # the robot's real radius: collisions are judged with this
MARGIN = 0.1                # the planner inflates the robot by this much
DT, T_H = 0.1, 2.0          # control period and rollout horizon (s)
NV, NW = 7, 15
WEIGHTS = dict(alpha=0.5, beta=2.0, gamma=1.0, d_cap=2.0)
GOAL_TOL = 0.3
MAX_STEPS = 600             # 60 s

FIELD1 = np.array([(2.5, 2.0, 0.5), (4.6, 3.4, 0.6), (3.0, 5.5, 0.5), (6.5, 5.0, 0.7), (5.4, 7.6, 0.5),
                   (7.8, 2.8, 0.5), (8.1, 7.3, 0.4), (1.6, 7.8, 0.4)])
START1, GOAL1 = np.array([1.0, 1.0, 0.0]), np.array([9.0, 9.0])


def wall(x0, y0, x1, y1, step=0.1):
    """A wall as a row of small discs, the way a laser scanner would see it."""
    n = max(2, int(math.hypot(x1 - x0, y1 - y0) / step) + 1)
    return np.column_stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n), np.full(n, 0.05)])


CUP = np.vstack([wall(6.0, 3.5, 6.0, 6.5), wall(4.0, 3.5, 6.0, 3.5), wall(4.0, 6.5, 6.0, 6.5)])
# a 3 × 3 m room around (6.5, 5) with a 1.6 m door in its east wall
ROOM = np.vstack([wall(5.0, 3.5, 5.0, 6.5), wall(5.0, 3.5, 8.0, 3.5), wall(5.0, 6.5, 8.0, 6.5),
                  wall(8.0, 3.5, 8.0, 4.2), wall(8.0, 5.8, 8.0, 6.5)])


# ----------------------------------------------------------------------------- the robot and its rollouts
def motion_step(pose, v, w, dt):
    x, y, th = pose
    if abs(w) < 1e-9:
        return np.array([x + v * dt * math.cos(th), y + v * dt * math.sin(th), th])
    R = v / w
    return np.array([x + R * (math.sin(th + w * dt) - math.sin(th)), y - R * (math.cos(th + w * dt) - math.cos(th)), th + w * dt])


def rollouts(pose, V, W, n=int(round(T_H / DT)), dt=DT):
    """(C, n+1, 3) poses for C constant (v, w) commands, in closed form."""
    x, y, th = pose
    t = np.arange(n + 1) * dt
    TH = th + W[:, None] * t[None, :]
    straight = np.abs(W) < 1e-9
    Ws = np.where(straight, 1.0, W)
    R = (V / Ws)[:, None]
    X = np.where(straight[:, None], x + V[:, None] * t * math.cos(th), x + R * (np.sin(TH) - math.sin(th)))
    Y = np.where(straight[:, None], y + V[:, None] * t * math.sin(th), y - R * (np.cos(TH) - math.cos(th)))
    return np.stack([X, Y, TH], axis=2)


def gaps(Rl, obs):
    """(C, n+1) smallest gap from each rollout pose to any obstacle. obs is (m, 3) or (n+1, m, 3) (moving)."""
    if obs.ndim == 2:
        if len(obs) == 0:
            return np.full(Rl.shape[:2], np.inf)
        d = np.linalg.norm(Rl[:, :, None, :2] - obs[None, None, :, :2], axis=3) - obs[None, None, :, 2]
    else:
        if obs.shape[1] == 0:
            return np.full(Rl.shape[:2], np.inf)
        d = np.linalg.norm(Rl[:, :, None, :2] - obs[None, :, :, :2], axis=3) - obs[None, :, :, 2]
    return d.min(axis=2)


def dwa_choose(pose, v, w, goal, obs, weights=WEIGHTS, window=True, check=True, radius=RADIUS + MARGIN):
    """One DWA decision, vectorised. Returns (v, w, info) with info holding every candidate for drawing.

    window=False: sample the whole velocity space, as if the robot could jump to any velocity.
    check=False: skip the admissibility (braking) test.
    """
    if window:
        v_lo, v_hi = max(0.0, v - LIM["a_v"] * DT), min(LIM["v_max"], v + LIM["a_v"] * DT)
        w_lo, w_hi = max(-LIM["w_max"], w - LIM["a_w"] * DT), min(LIM["w_max"], w + LIM["a_w"] * DT)
        vs, ws = np.linspace(v_lo, v_hi, NV), np.linspace(w_lo, w_hi, NW)
    else:
        vs, ws = np.linspace(0, LIM["v_max"], 11), np.linspace(-LIM["w_max"], LIM["w_max"], 21)
    VV, WW = np.meshgrid(vs, ws, indexing="ij")
    V, W = VV.ravel(), WW.ravel()
    Rl = rollouts(pose, V, W)
    g = gaps(Rl, obs) - radius
    seg = np.linalg.norm(np.diff(Rl[:, :, :2], axis=1), axis=2)
    cum = np.concatenate([np.zeros((len(V), 1)), np.cumsum(seg, axis=1)], axis=1)
    hit = g < 0
    first = np.where(hit.any(1), hit.argmax(1), -1)
    dist = np.where(first >= 0, cum[np.arange(len(V)), np.maximum(first - 1, 0)], np.inf)
    ok = (first < 0) | (V * DT + V ** 2 / (2 * LIM["a_v"]) <= dist) if check else np.ones(len(V), bool)
    end = Rl[:, -1]
    bearing = np.arctan2(goal[1] - end[:, 1], goal[0] - end[:, 0])
    head = math.pi - np.abs((bearing - end[:, 2] + math.pi) % (2 * math.pi) - math.pi)
    G = (weights["alpha"] * head / math.pi + weights["beta"] * np.minimum(dist, weights["d_cap"]) / weights["d_cap"]
         + weights["gamma"] * V / LIM["v_max"])
    G = np.where(ok, G, -np.inf)
    info = dict(R=Rl, ok=ok, G=G)
    if not ok.any():
        return None, None, info
    i = int(np.argmax(G))
    info["best"] = i
    return float(V[i]), float(W[i]), info


# ----------------------------------------------------------------------------- the global planner
GR = 0.1


def astar_path(obs, start, goal, inflate=RADIUS + MARGIN + 0.05):
    n = int(SIZE / GR)
    c = (np.arange(n) + 0.5) * GR
    X, Y = np.meshgrid(c, c)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    if len(obs):
        d = (np.linalg.norm(pts[:, None, :] - obs[None, :, :2], axis=2) - obs[None, :, 2]).min(1)
    else:
        d = np.full(len(pts), np.inf)
    free = (d > inflate).reshape(n, n)
    cell = lambda p: (min(n - 1, int(p[1] / GR)), min(n - 1, int(p[0] / GR)))
    s, g = cell(start), cell(goal)
    free[s] = free[g] = True
    h = lambda a: GR * (max(abs(a[0] - g[0]), abs(a[1] - g[1])) + (math.sqrt(2) - 1) * min(abs(a[0] - g[0]), abs(a[1] - g[1])))
    D = {s: 0.0}
    came = {}
    pq = [(h(s), s)]
    done = set()
    while pq:
        _, u = heapq.heappop(pq)
        if u in done:
            continue
        if u == g:
            break
        done.add(u)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if not (dr or dc):
                    continue
                vv = (u[0] + dr, u[1] + dc)
                if not (0 <= vv[0] < n and 0 <= vv[1] < n) or not free[vv]:
                    continue
                if dr and dc and not (free[u[0] + dr, u[1]] and free[u[0], u[1] + dc]):
                    continue
                nd = D[u] + GR * (math.sqrt(2) if dr and dc else 1)
                if nd < D.get(vv, math.inf):
                    D[vv] = nd
                    came[vv] = u
                    heapq.heappush(pq, (nd + h(vv), vv))
    if g not in D:
        return None
    path = [g]
    while path[-1] != s:
        path.append(came[path[-1]])
    P = np.array([[(cc + 0.5) * GR, (r + 0.5) * GR] for r, cc in path[::-1]])
    P[0], P[-1] = start[:2], goal
    return P


def carrot(P, q, L=1.0):
    d = P[1:] - P[:-1]
    L2 = np.maximum(np.sum(d * d, 1), 1e-12)
    t = np.clip(np.sum((q[:2] - P[:-1]) * d, 1) / L2, 0, 1)
    proj = P[:-1] + t[:, None] * d
    j = int(np.argmin(np.linalg.norm(proj - q[:2], axis=1)))
    a, left = proj[j], L
    for k in range(j, len(P) - 1):
        seg = float(np.linalg.norm(P[k + 1] - a))
        if seg >= left:
            return a + (P[k + 1] - a) * (left / seg)
        left -= seg
        a = P[k + 1]
    return P[-1]


# ----------------------------------------------------------------------------- driving
def drive(start, goal, obs, weights=WEIGHTS, window=True, check=True, path=None, walkers=None, predict=False,
          record=False, max_steps=MAX_STEPS):
    """Run DWA from rest. walkers: (k, 5) array of moving discs (x, y, r, vx, vy), wrapping round the field in y.
    Returns dict(poses, status, vs, ws, min_gap, steps, rec)."""
    pose = np.asarray(start, float)
    v = w = 0.0
    poses, vs, ws, rec = [pose], [0.0], [0.0], []
    W_ = None if walkers is None else walkers.copy()
    min_gap = math.inf
    status = "timeout"
    missed = 0
    n = int(round(T_H / DT))
    for k in range(max_steps):
        if math.hypot(goal[0] - pose[0], goal[1] - pose[1]) < GOAL_TOL:
            status = "goal"
            break
        if W_ is not None:
            if predict:
                t = np.arange(n + 1)[:, None] * DT
                mov = np.stack([W_[None, :, 0] + W_[None, :, 3] * t, W_[None, :, 1] + W_[None, :, 4] * t,
                                np.broadcast_to(W_[None, :, 2], (n + 1, len(W_)))], axis=2)
                st = np.broadcast_to(obs[None], (n + 1,) + obs.shape) if len(obs) else np.zeros((n + 1, 0, 3))
                o = np.concatenate([st, mov], axis=1)
            else:
                o = np.vstack([obs, W_[:, :3]]) if len(obs) else W_[:, :3].copy()
        else:
            o = obs
        tgt = carrot(path, pose) if path is not None else goal
        vb, wb, info = dwa_choose(pose, v, w, tgt, o, weights, window, check)
        if record:
            rec.append((pose.copy(), info, None if W_ is None else W_[:, :3].copy()))
        if vb is None:
            vb, wb = 0.0, 0.0
        # the robot's own dynamics: it can only change its speed so fast
        v = float(np.clip(vb, v - LIM["a_v"] * DT, v + LIM["a_v"] * DT))
        w = float(np.clip(wb, w - LIM["a_w"] * DT, w + LIM["a_w"] * DT))
        missed += abs(v - vb) > 1e-6 or abs(w - wb) > 1e-6
        pose = motion_step(pose, v, w, DT)
        if W_ is not None:
            W_[:, 0] += W_[:, 3] * DT
            W_[:, 1] += W_[:, 4] * DT
            W_[:, 1] = np.where(W_[:, 1] > SIZE + 0.5, -0.5, np.where(W_[:, 1] < -0.5, SIZE + 0.5, W_[:, 1]))
            allo = np.vstack([obs, W_[:, :3]]) if len(obs) else W_[:, :3]
        else:
            allo = obs
        poses.append(pose); vs.append(v); ws.append(w)
        if len(poses) > 50 and np.linalg.norm(poses[-1][:2] - poses[-51][:2]) < 0.1 and abs(poses[-1][2] - poses[-51][2]) < 0.1:
            status = "stuck"          # stood still for 5 s: a deadlock
            break
        gp = float((np.linalg.norm(allo[:, :2] - pose[:2], axis=1) - allo[:, 2]).min() - RADIUS) if len(allo) else math.inf
        min_gap = min(min_gap, gp)
        if gp < 0:
            status = "collision"
            break
    return dict(poses=np.array(poses), status=status, vs=np.array(vs), ws=np.array(ws), min_gap=min_gap,
                steps=len(poses) - 1, rec=rec, missed=missed)


def random_field(rng, n=12):
    out = []
    while len(out) < n:
        x, y, r = rng.uniform(1.0, 9.0), rng.uniform(1.0, 9.0), rng.uniform(0.3, 0.6)
        if math.hypot(x - 1, y - 1) < r + 0.9 or math.hypot(x - 9, y - 9) < r + 0.9:
            continue
        if any(math.hypot(x - a, y - b) < r + c + 0.7 for a, b, c in out):
            continue
        out.append((x, y, r))
    return np.array(out)


def summary(runs):
    goal = [r for r in runs if r["status"] == "goal"]
    t = np.median([r["steps"] * DT for r in goal]) if goal else float("nan")
    gap = np.median([r["min_gap"] for r in goal]) if goal else float("nan")
    missed = sum(r["missed"] for r in runs) / max(1, sum(r["steps"] for r in runs))
    return (len(goal), sum(r["status"] == "collision" for r in runs), sum(r["status"] in ("timeout", "stuck") for r in runs),
            t, gap, missed)


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    head = args.headless
    rng = np.random.default_rng(args.seed)
    out = {}
    T0 = time.perf_counter()
    print("Lesson 11.5: the Dynamic Window Approach")
    print(f"robot: radius {RADIUS} m (planned with a {MARGIN} m margin); v <= {LIM['v_max']} m/s, |w| <= {LIM['w_max']} rad/s;"
          f" accelerations <= {LIM['a_v']} m/s², {LIM['a_w']} rad/s²")
    print(f"every {DT} s: {NV} × {NW} velocities in the window, each rolled out {T_H} s ahead;"
          f" G = {WEIGHTS['alpha']}·heading + {WEIGHTS['beta']}·dist + {WEIGHTS['gamma']}·speed, dist capped at {WEIGHTS['d_cap']} m")

    # ---------------------------------------------------------------- act 1
    print("\n1. a field of 8 posts, from (1, 1) heading east to (9, 9)")
    t0 = time.perf_counter()
    r1 = drive(START1, GOAL1, FIELD1, record=True)
    dt1 = (time.perf_counter() - t0) / max(1, r1["steps"]) * 1000
    P = r1["poses"]
    acc = np.abs(np.diff(r1["vs"])) / DT
    wacc = np.abs(np.diff(r1["ws"])) / DT
    L1 = float(np.sum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)))
    print(f"   {r1['status']} after {r1['steps'] * DT:.1f} s; path {L1:.2f} m (straight line {math.hypot(8, 8):.2f} m);"
          f" closest approach {r1['min_gap']:.2f} m")
    print(f"   top speed {r1['vs'].max():.2f} m/s, mean {L1 / (r1['steps'] * DT):.2f} m/s;"
          f" largest accelerations {acc.max():.2f} m/s² and {wacc.max():.2f} rad/s² (limits {LIM['a_v']}, {LIM['a_w']})")
    print(f"   {NV * NW} candidate velocities per decision, {dt1:.1f} ms per decision here (NumPy): well within the 100 ms period")
    out.update(r1=r1, L1=L1, acc1=acc.max(), wacc1=wacc.max())

    # ---------------------------------------------------------------- act 2
    fields = [random_field(np.random.default_rng(100 + k)) for k in range(20)]
    print("\n2. why the window and the braking check: 20 random fields of 12 posts, (1, 1) to (9, 9)")
    print("   variant                                       goal  collision  stuck  median time  commands it couldn't follow")
    variants = [("full DWA", dict()),
                ("no braking check", dict(check=False)),
                ("no dist term (beta = 0)", dict(weights=dict(WEIGHTS, beta=0.0))),
                ("no dist term and no braking check", dict(weights=dict(WEIGHTS, beta=0.0), check=False)),
                ("no window (any velocity, reachable or not)", dict(window=False))]
    a2 = {}
    for name, kw in variants:
        runs = [drive(START1, GOAL1, f, **kw) for f in fields]
        s = summary(runs)
        a2[name] = s
        print(f"   {name:44s} {s[0]:3d}     {s[1]:3d}     {s[2]:3d}     {s[3]:5.1f} s           {100 * s[5]:4.0f} %")
    print("   the dist term keeps the robot away from obstacles; the braking check is the guarantee. With neither, the robot")
    print("   takes arcs that end in a post, trusting it can swerve later, and at speed it can't. Without the window, the")
    print("   chosen velocities are often out of the motors' reach: the robot drives something else, and the rollout that")
    print("   was checked is not the arc it follows")
    out["act2"] = a2

    # ---------------------------------------------------------------- act 3
    print("\n3. the weights (alpha heading, beta dist, gamma speed), the same 20 fields")
    print("   alpha  beta  gamma     goal   collision   stuck   median time")
    a3 = []
    for al, be, ga in ((0.5, 2.0, 1.0), (1.0, 1.0, 0.5), (1.0, 2.0, 1.0), (0.5, 2.0, 0.5), (0.5, 2.0, 2.0), (0.5, 0.0, 1.0)):
        wts = dict(WEIGHTS, alpha=al, beta=be, gamma=ga)
        runs = [drive(START1, GOAL1, f, weights=wts) for f in fields]
        s = summary(runs)
        a3.append(((al, be, ga), s))
        print(f"   {al:4.1f}  {be:4.1f}  {ga:4.1f}      {s[0]:3d}       {s[1]:3d}        {s[2]:3d}      {s[3]:5.1f} s")
    print("   heading pulls the robot at the goal, so too much of it drives the robot up to any post near the straight line,")
    print("   where it deadlocks (act 4). Dist rewards arcs with room ahead, so it turns early; speed keeps it moving.")
    print("   The braking check, not the weights, is what prevents collisions: none in any row")
    out["act3"] = a3

    # ---------------------------------------------------------------- act 4
    print("\n4. deadlocks, and a global path to follow")
    cases = [("a cup opening towards the robot", CUP, np.array([1.0, 5.0, 0.0]), np.array([9.0, 5.0])),
             ("a room whose door faces away from the robot", ROOM, np.array([1.0, 5.0, 0.0]), np.array([6.5, 5.0]))]
    a4 = {}
    for name, obs, s0, g in cases:
        plain = drive(s0, g, obs, record=False)
        P4 = astar_path(obs, s0, g)
        guided = drive(s0, g, obs, path=P4)
        a4[name] = (plain, guided, P4)
        print(f"   {name}:")
        print(f"      DWA alone: {plain['status']} ({plain['steps'] * DT:.0f} s), stopped at ({plain['poses'][-1][0]:.1f}, {plain['poses'][-1][1]:.1f})")
        print(f"      DWA following a 1 m carrot on an A* path: {guided['status']} after {guided['steps'] * DT:.1f} s, closest approach {guided['min_gap']:.2f} m")
    print("   inside the cup, or against the room's back wall, every turn lowers the heading score and every forward speed")
    print("   fails the braking check: standing still is the best DWA can find. A global plan supplies intermediate goals")
    print("   that lead out of the trap first")
    runs_g = [drive(START1, GOAL1, f, path=astar_path(f, START1, GOAL1)) for f in fields]
    sg = summary(runs_g)
    print(f"   the 20 random fields, guided by A*: {sg[0]} goal, {sg[1]} collision, {sg[2]} stuck;"
          f" median {sg[3]:.1f} s (DWA alone: {a2['full DWA'][0]} goal, median {a2['full DWA'][3]:.1f} s)")
    print("   where there is no trap the guidance costs time: the grid path hugs the inflated obstacles, and DWA's dist term")
    print("   keeps pulling away from it. Real systems trade the two with a path-following weight")
    out.update(act4=a4, guided=sg)

    # ---------------------------------------------------------------- act 5
    print("\n5. moving obstacles: 6 people (radius 0.3 m) crossing at 0.4-0.8 m/s, robot from (1, 5) to (9, 5); 20 runs")
    print("   obstacles in the rollout          goal   collision   stuck   median time   median closest")
    a5 = {}
    crowd_rng = np.random.default_rng(500 + args.seed)
    crowds = []
    for k in range(20):
        xs = crowd_rng.uniform(2.5, 7.5, 6)
        ys = crowd_rng.uniform(0, SIZE, 6)
        vy = crowd_rng.uniform(0.4, 0.8, 6) * crowd_rng.choice([-1, 1], 6)
        crowds.append(np.column_stack([xs, ys, np.full(6, 0.3), np.zeros(6), vy]))
    for name, pred in (("frozen where they are now", False), ("moved at their current velocity", True)):
        runs = [drive(np.array([1.0, 5.0, 0.0]), np.array([9.0, 5.0]), np.zeros((0, 3)), walkers=c, predict=pred) for c in crowds]
        s = summary(runs)
        a5[pred] = s
        print(f"   {name:34s} {s[0]:3d}       {s[1]:3d}      {s[2]:3d}      {s[3]:5.1f} s       {s[4]:5.2f} m")
    print("   a frozen snapshot plans arcs that pass where a person is now, not where they will be. Predicting even a")
    print("   constant velocity lets the robot slow down or swing behind them")
    out["act5"] = a5
    out["crowd_demo"] = drive(np.array([1.0, 5.0, 0.0]), np.array([9.0, 5.0]), np.zeros((0, 3)), walkers=crowds[0], predict=True, record=True)
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if head:
        assert r1["status"] == "goal" and r1["min_gap"] > 0 and out["acc1"] <= LIM["a_v"] + 1e-6 and out["wacc1"] <= LIM["a_w"] + 1e-6
        full = a2["full DWA"]
        assert full[1] == 0
        assert a2["no dist term (beta = 0)"][1] == 0 and a2["no dist term and no braking check"][1] > 0
        assert a2["no window (any velocity, reachable or not)"][5] > 0.3 and a2["no window (any velocity, reachable or not)"][0] < full[0]
        assert all(s[1] == 0 for _, s in out["act3"]) and out["act3"][0][1][0] == 20
        for name, (plain, guided, _) in a4.items():
            assert plain["status"] == "stuck" and guided["status"] == "goal"
        assert sg[1] == 0 and sg[0] >= 17
        assert a5[True][1] < a5[False][1]
        print("\nheadless checks passed")
        return 0
    animate(out, args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.9))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.04, wspace=0.08)
    fig.suptitle("Lesson 11.5: the Dynamic Window Approach", fontsize=12, fontweight="bold")
    for ax in axes:
        ax.set_xlim(0, SIZE); ax.set_ylim(0, SIZE); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])

    def obs_patches(ax, obs):
        for x, y, r in obs:
            ax.add_patch(Circle((x, y), r, color="#9aa2ad"))

    # panel 1: the candidate fan
    ax = axes[0]
    obs_patches(ax, FIELD1)
    ax.plot(*GOAL1, "*", color="#d1242f", ms=13)
    r1 = d["r1"]
    fan = LineCollection([], linewidths=0.8)
    ax.add_collection(fan)
    best, = ax.plot([], [], color="#2a9d6f", lw=2.5)
    tr1, = ax.plot([], [], color="#2457d6", lw=1.8)
    bot1 = Circle((0, 0), RADIUS, color="#2457d6", zorder=5); ax.add_patch(bot1)
    t1 = ax.set_title("")

    # panel 2: deadlock in the cup, and the guided run
    ax = axes[1]
    plain, guided, P4 = d["act4"]["a room whose door faces away from the robot"]
    obs_patches(ax, ROOM)
    ax.plot(6.5, 5, "*", color="#d1242f", ms=13)
    ax.plot(P4[:, 0], P4[:, 1], ":", color="#1b1f24", lw=1)
    trp, = ax.plot([], [], color="#d1242f", lw=1.8)
    trg, = ax.plot([], [], color="#2a9d6f", lw=1.8)
    botp = Circle((0, 0), RADIUS, color="#d1242f", zorder=5); ax.add_patch(botp)
    botg = Circle((0, 0), RADIUS, color="#2a9d6f", zorder=5); ax.add_patch(botg)
    ax.set_title("a room with its door at the back: DWA alone\ndeadlocks (red); following A* (dotted) it gets in (green)")

    # panel 3: people
    ax = axes[2]
    cd = d["crowd_demo"]
    ax.plot(9, 5, "*", color="#d1242f", ms=13)
    people = [Circle((0, 0), 0.3, color="#d9822b", alpha=0.8) for _ in range(len(cd["rec"][0][2]))]
    for p in people:
        ax.add_patch(p)
    tr3, = ax.plot([], [], color="#2457d6", lw=1.8)
    bot3 = Circle((0, 0), RADIUS, color="#2457d6", zorder=5); ax.add_patch(bot3)
    ax.set_title("people crossing (orange): DWA with\ntheir motion predicted in every rollout")

    frames = 150

    def update(f):
        u = f / (frames - 1)
        k = min(len(r1["rec"]) - 1, int(u * (len(r1["rec"]) - 1)))
        pose, info, _ = r1["rec"][k]
        R, ok = info["R"], info["ok"]
        fan.set_segments([R[i, :, :2] for i in range(len(R))])
        fan.set_color(["#9fb7e8" if o else "#f2a7ab" for o in ok])
        if "best" in info:
            b = R[info["best"]]
            best.set_data(b[:, 0], b[:, 1])
        P = r1["poses"][: k + 1]
        tr1.set_data(P[:, 0], P[:, 1]); bot1.center = (pose[0], pose[1])
        t1.set_text(f"t = {k * DT:.1f} s, v = {r1['vs'][k]:.2f} m/s: {NV * NW} rollouts,\nred ones fail the braking check; green: chosen")
        kp = min(len(plain["poses"]) - 1, int(u * 1.2 * (len(guided["poses"]) - 1)))
        kg = min(len(guided["poses"]) - 1, int(u * 1.2 * (len(guided["poses"]) - 1)))
        trp.set_data(plain["poses"][: kp + 1, 0], plain["poses"][: kp + 1, 1]); botp.center = tuple(plain["poses"][kp, :2])
        trg.set_data(guided["poses"][: kg + 1, 0], guided["poses"][: kg + 1, 1]); botg.center = tuple(guided["poses"][kg, :2])
        k3 = min(len(cd["rec"]) - 1, int(u * 1.1 * (len(cd["rec"]) - 1)))
        p3, _, ppl = cd["rec"][k3]
        for c, (x, y, _) in zip(people, ppl):
            c.center = (x, y)
        tr3.set_data(cd["poses"][: k3 + 1, 0], cd["poses"][: k3 + 1, 1]); bot3.center = (p3[0], p3[1])
        return []

    anim = FuncAnimation(fig, update, frames=frames, interval=70, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=14))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="random seed for the crowds in act 5")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
