"""Lesson 0.1 simulation: the sense-plan-act loop.

A wheeled robot drives a square tour of a room. Its wheels are not quite what its software assumes, and they slip a
little, so the same commands never give quite the same motion. Five acts, printed as tables, then an animation:

  1. Open loop against closed loop: decide all the commands in advance, or keep looking.
  2. How often to look: the sensing rate.
  3. How old the measurement is: latency.
  4. How hard to correct: the controller's gain against the sensor's noise.
  5. React or plan: a U-shaped obstacle between the robot and its goal.

Run:
    python loop_sim.py               # tables, then the animation
    python loop_sim.py --headless    # tables and checks only
    python loop_sim.py --save loop.gif
    python loop_sim.py --seed 2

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
# The lesson's functions (the same as solutions.py)


def wrap_angle(a):
    a = math.fmod(a + math.pi, 2 * math.pi)
    if a <= 0:
        a += 2 * math.pi
    return a - math.pi


def unicycle_step(pose, v, omega, dt):
    x, y, th = pose
    return (x + v * dt * math.cos(th), y + v * dt * math.sin(th), th + omega * dt)


def go_to_goal(pose, goal, k_v, k_w, v_max):
    x, y, th = pose
    dx, dy = goal[0] - x, goal[1] - y
    err = wrap_angle(math.atan2(dy, dx) - th)
    v = min(v_max, k_v * math.hypot(dx, dy)) * max(0.0, math.cos(err))
    return v, k_w * err


def reached(pose, goal, tol):
    return math.hypot(goal[0] - pose[0], goal[1] - pose[1]) <= tol


def open_loop_plan(pose0, goal, v, omega, dt):
    x, y, th = pose0
    err = wrap_angle(math.atan2(goal[1] - y, goal[0] - x) - th)
    n_turn = int(round(abs(err) / (omega * dt)))
    n_drive = int(round(math.hypot(goal[0] - x, goal[1] - y) / (v * dt)))
    return [(0.0, math.copysign(omega, err))] * n_turn + [(v, 0.0)] * n_drive


# ==========================================================================
# The world

DT = 0.05
TOUR = [(4.0, 1.0), (4.0, 3.0), (1.0, 3.0), (1.0, 1.0)]
START = (1.0, 1.0, 0.0)
SENSOR_SIGMA = (0.03, 0.03, 0.02)          # a motion-capture or GPS-like pose sensor
V_MAX = 0.5


class Robot:
    """The real robot: its motion differs from the model by a turning bias and random slip."""

    def __init__(self, rng, pose=START, bias=0.03, slip=0.05):
        self.rng, self.pose, self.bias, self.slip = rng, tuple(pose), bias, slip

    def act(self, v, w):
        v_true = v * (1 + self.slip * self.rng.normal())
        w_true = w * (1 + self.slip * self.rng.normal()) + (self.bias if abs(v) > 1e-9 or abs(w) > 1e-9 else 0.0)
        self.pose = unicycle_step(self.pose, v_true, w_true, DT)


def cross_track(p, path):
    """Distance from p to the polyline path."""
    best = math.inf
    for a, b in zip(path[:-1], path[1:]):
        ax, ay, bx, by = a[0], a[1], b[0], b[1]
        ex, ey = bx - ax, by - ay
        t = max(0.0, min(1.0, ((p[0] - ax) * ex + (p[1] - ay) * ey) / (ex * ex + ey * ey)))
        best = min(best, math.hypot(ax + t * ex - p[0], ay + t * ey - p[1]))
    return best


def closed_loop_tour(seed, rate=10.0, latency=0.0, k_w=3.0, sigma=SENSOR_SIGMA, t_max=120.0):
    """Sense at `rate` Hz (measurements `latency` s old), estimate by dead reckoning between measurements, steer with
    go_to_goal to each waypoint in turn."""
    rng = np.random.default_rng(seed)
    robot = Robot(rng)
    est = START
    queue = deque()                      # measurements in flight: (time they arrive, measured pose)
    wp, t, k = 0, 0.0, 0
    every = max(1, int(round(1 / (rate * DT))))
    traj, cmds, arrive_err = [robot.pose], [], []
    path = [START[:2]] + TOUR
    while wp < len(TOUR) and t < t_max:
        if k % every == 0:
            z = tuple(p + rng.normal(0, s) for p, s in zip(robot.pose, sigma))
            queue.append((t + latency, z))
        while queue and queue[0][0] <= t + 1e-9:
            est = queue.popleft()[1]                    # the newest measurement replaces the estimate
        if reached(est, TOUR[wp], 0.08):
            arrive_err.append(math.hypot(robot.pose[0] - TOUR[wp][0], robot.pose[1] - TOUR[wp][1]))
            wp += 1
            continue
        v, w = go_to_goal(est, TOUR[wp], 1.0, k_w, V_MAX)
        w = max(-2.5, min(2.5, w))
        robot.act(v, w)
        est = unicycle_step(est, v, w, DT)              # predict with the model until the next measurement
        cmds.append((v, w))
        traj.append(robot.pose)
        t += DT
        k += 1
    T = np.array(traj)
    ct = np.mean([cross_track(p, path) for p in T[::4]])
    W = np.array(cmds)[:, 1] if cmds else np.zeros(1)
    wiggle = float(np.sum(np.abs(np.diff(W)))) / max(t, 1e-9)
    return dict(done=wp == len(TOUR), t=t, ct=ct, arrive=arrive_err, wiggle=wiggle, traj=T,
                final=math.hypot(robot.pose[0] - TOUR[-1][0], robot.pose[1] - TOUR[-1][1]))


def open_loop_tour(seed):
    """Plan every command from the model, then execute them without looking."""
    rng = np.random.default_rng(seed)
    robot = Robot(rng)
    model = START
    traj, arrive_err = [robot.pose], []
    for g in TOUR:
        for v, w in open_loop_plan(model, g, V_MAX, 1.0, DT):
            robot.act(v, w)
            model = unicycle_step(model, v, w, DT)
            traj.append(robot.pose)
        arrive_err.append(math.hypot(robot.pose[0] - g[0], robot.pose[1] - g[1]))
    return dict(arrive=arrive_err, traj=np.array(traj), final=arrive_err[-1])


# ----------------------------------------------------------------- act 5
CUP = [((3.0, 1.0), (3.8, 1.0)), ((3.8, 1.0), (3.8, 3.0)), ((3.8, 3.0), (3.0, 3.0))]
ROOM = [((0, 0), (6, 0)), ((6, 0), (6, 4)), ((6, 4), (0, 4)), ((0, 4), (0, 0))]
CUP_START, CUP_GOAL = (1.0, 2.0, 0.0), (5.2, 2.0)


def seg_points(segs, step=0.05):
    pts = []
    for a, b in segs:
        n = int(math.hypot(b[0] - a[0], b[1] - a[1]) / step) + 1
        pts += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1)]
    return np.array(pts)


OBST = seg_points(CUP + ROOM)


def reactive(t_max=60.0):
    """No plan: every step, add a pull towards the goal and a push away from anything within 0.7 m, and steer
    along the sum (a potential field, Lesson 11.4)."""
    p = CUP_START
    traj = [p]
    t = 0.0
    while t < t_max and not reached(p, CUP_GOAL, 0.1):
        g = np.array(CUP_GOAL) - p[:2]
        F = g / np.linalg.norm(g)
        d = OBST - np.array(p[:2])
        r = np.hypot(d[:, 0], d[:, 1])
        near = r < 0.7
        if near.any():
            wgt = 0.05 * (1 / r[near] - 1 / 0.7) / r[near] ** 2
            F = F - wgt @ (d[near] / r[near][:, None])
        target = (p[0] + F[0], p[1] + F[1])
        v, w = go_to_goal(p, target, 1.0, 3.0, V_MAX)
        p = unicycle_step(p, v, max(-2.5, min(2.5, w)), DT)
        traj.append(p)
        t += DT
    return dict(done=reached(p, CUP_GOAL, 0.1), t=t, traj=np.array(traj), length=float(np.sum(np.hypot(*np.diff(np.array(traj)[:, :2], axis=0).T))))


def planned(t_max=60.0, res=0.1, inflate=0.3):
    """Plan first: breadth-first search on a grid of the room with the obstacles grown by the robot's size
    (Lessons 11.1 and 11.2), then follow the plan's corners with go_to_goal."""
    W, H = int(6 / res), int(4 / res)
    xs, ys = (np.arange(W) + 0.5) * res, (np.arange(H) + 0.5) * res
    X, Y = np.meshgrid(xs, ys)
    blocked = np.zeros((H, W), bool)
    for o in OBST:
        blocked |= np.hypot(X - o[0], Y - o[1]) < inflate
    s = (int(CUP_START[0] / res), int(CUP_START[1] / res))
    g = (int(CUP_GOAL[0] / res), int(CUP_GOAL[1] / res))
    prev = {s: None}
    q = deque([s])
    while q:
        c = q.popleft()
        if c == g:
            break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (c[0] + dx, c[1] + dy)
            if 0 <= n[0] < W and 0 <= n[1] < H and not blocked[n[1], n[0]] and n not in prev:
                prev[n] = c
                q.append(n)
    cells, c = [], g
    while c is not None:
        cells.append(c)
        c = prev[c]
    cells = cells[::-1]
    # keep only the corners
    corners = [cells[0]] + [cells[k] for k in range(1, len(cells) - 1)
                            if (cells[k][0] - cells[k - 1][0], cells[k][1] - cells[k - 1][1]) != (cells[k + 1][0] - cells[k][0], cells[k + 1][1] - cells[k][1])] + [cells[-1]]
    wps = [((c[0] + 0.5) * res, (c[1] + 0.5) * res) for c in corners[1:]]
    wps[-1] = CUP_GOAL
    p, traj, t, k = CUP_START, [CUP_START], 0.0, 0
    while t < t_max and k < len(wps):
        if reached(p, wps[k], 0.12 if k < len(wps) - 1 else 0.1):
            k += 1
            continue
        v, w = go_to_goal(p, wps[k], 1.0, 3.0, V_MAX)
        p = unicycle_step(p, v, max(-2.5, min(2.5, w)), DT)
        traj.append(p)
        t += DT
    T = np.array(traj)
    clearance = float(min(np.min(np.hypot(*(OBST - q_[:2]).T)) for q_ in T))
    return dict(done=k == len(wps), t=t, traj=T, wps=wps, cells=len(cells), clearance=clearance,
                length=float(np.sum(np.hypot(*np.diff(T[:, :2], axis=0).T))))


# ==========================================================================


def run_all(args):
    T0 = time.perf_counter()
    out = {}
    seeds = [args.seed + k for k in range(20)]
    print("Lesson 0.1: the sense-plan-act loop")
    print("a robot drives the tour (1,1) -> (4,1) -> (4,3) -> (1,3) -> (1,1); its turning is biased by 0.03 rad/s and")
    print("its wheels slip by 5 %, so the same commands give a slightly different motion every time")

    print("\n1. open loop against closed loop (20 runs each)")
    print("   loop                                     error at the corners (mean)   back at the start (mean, worst)")
    ol = [open_loop_tour(s) for s in seeds]
    cl = [closed_loop_tour(s) for s in seeds]
    a1 = {}
    for name, rs in (("open loop: every command planned first", ol), ("closed loop: sense at 10 Hz", cl)):
        corners = np.mean([np.mean(r["arrive"]) for r in rs])
        fin = [r["final"] for r in rs]
        a1[name] = (float(corners), float(np.mean(fin)), float(np.max(fin)))
        print(f"   {name:40s}  {100 * corners:7.1f} cm                      {100 * np.mean(fin):6.1f} cm, {100 * np.max(fin):6.1f} cm")
    print("   the open-loop plan is perfect for the model and wrong for the robot: the errors build up corner by corner.")
    print("   Closing the loop turns 'drive 3 m' into 'drive until you are there', and the error stays at the size of")
    print("   the sensor's noise and the arrival tolerance")
    out["act1"] = a1
    out["ol"], out["cl"] = ol[0], cl[0]

    print("\n2. how often to look: sensing rate (dead reckoning in between), 20 runs each")
    print("   rate       time for the tour   mean distance from the ideal path   tours completed")
    a2 = {}
    for rate in (0.2, 0.5, 1.0, 2.0, 10.0, 50.0):
        rs = [closed_loop_tour(s, rate=rate) for s in seeds]
        a2[rate] = (float(np.mean([r["t"] for r in rs])), float(np.mean([r["ct"] for r in rs])), sum(r["done"] for r in rs))
        print(f"   {rate:5.1f} Hz    {a2[rate][0]:6.1f} s            {100 * a2[rate][1]:6.1f} cm                          {a2[rate][2]:2d} of 20")
    print("   between measurements the robot runs on its model, and the model's error grows with time. Faster sensing")
    print("   helps until the error between looks is smaller than the sensor's own noise; after that it buys little")
    out["act2"] = a2

    print("\n3. how old the measurement is: latency, sensing at 10 Hz, 20 runs each")
    print("   latency    time for the tour   mean distance from the path   completed")
    a3 = {}
    for lat in (0.0, 0.1, 0.3, 0.6, 1.0):
        rs = [closed_loop_tour(s, latency=lat) for s in seeds]
        a3[lat] = (float(np.mean([r["t"] for r in rs])), float(np.mean([r["wiggle"] for r in rs])),
                   float(np.mean([r["ct"] for r in rs])), sum(r["done"] for r in rs))
        print(f"   {lat:4.1f} s     {a3[lat][0]:6.1f} s            {100 * a3[lat][2]:6.1f} cm                    {a3[lat][3]:2d} of 20")
    print("   an old measurement says where the robot was. Treating it as 'now' makes the robot correct errors it has")
    print("   already corrected: it overshoots, turns back, overshoots again. Latency, more than noise, is what makes")
    print("   a feedback loop unstable (Module 6); the fix is to predict the measurement forward (Modules 9 and 14)")
    out["act3"] = a3

    print("\n4. how hard to correct: the turning gain k_w, with the sensor's noise doubled, 20 runs each")
    print("   k_w        time for the tour   mean distance from the path   heading-rate wiggle   completed")
    a4 = {}
    for kw in (0.5, 1.0, 3.0, 10.0, 30.0):
        rs = [closed_loop_tour(s, k_w=kw, sigma=tuple(2 * v for v in SENSOR_SIGMA)) for s in seeds]
        a4[kw] = (float(np.mean([r["t"] for r in rs])), float(np.mean([r["ct"] for r in rs])),
                  float(np.mean([r["wiggle"] for r in rs])), sum(r["done"] for r in rs))
        print(f"   {kw:5.1f}      {a4[kw][0]:6.1f} s            {100 * a4[kw][1]:5.1f} cm                    "
              f"{a4[kw][2]:7.2f}               {a4[kw][3]:2d} of 20")
    print("   a weak correction is smooth but swings wide round the corners; a strong one follows the path but")
    print("   passes the sensor's noise straight to the motors. Every controller in this course is a choice on")
    print("   this line, and Module 6 shows how to make it on purpose")
    out["act4"] = a4

    print("\n5. react or plan: a U-shaped obstacle between the robot and its goal")
    r, p = reactive(), planned()
    out["act5"] = (r, p)
    print("   approach                                        reached   time      path length")
    print(f"   react: pull to the goal, push from obstacles       {'yes' if r['done'] else 'no ':3s}     {r['t']:5.1f} s   {r['length']:5.2f} m"
          + ("   (stuck inside the U)" if not r["done"] else ""))
    print(f"   plan: search a grid of the room, then follow       {'yes' if p['done'] else 'no ':3s}     {p['t']:5.1f} s   {p['length']:5.2f} m"
          f"   ({p['cells']} cells, {len(p['wps'])} corners)")
    print("   reacting is fast and needs no map, but it only sees what is near: inside the U, pulling forwards and")
    print("   pushing back cancel out. Planning needs a map and takes time, but it sees the way round. Real robots")
    print("   do both: a planner every second or so, and a fast reactive loop underneath it (Module 11)")
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        assert a1["open loop: every command planned first"][1] > 3 * a1["closed loop: sense at 10 Hz"][1]
        assert a1["closed loop: sense at 10 Hz"][2] < 0.25
        assert a2[0.2][1] > a2[10.0][1] and a2[10.0][2] == 20
        assert a3[1.0][3] < 20 and a3[0.6][0] > 1.5 * a3[0.0][0] and a3[0.6][2] > a3[0.0][2]
        assert a4[30.0][2] > a4[3.0][2] and a4[0.5][1] > a4[3.0][1]
        assert p["done"] and not r["done"]
        print("\nheadless checks passed")
    return out


def animate(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    ol, cl = out["ol"]["traj"], out["cl"]["traj"]
    r, p = out["act5"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle("Lesson 0.1: the sense-plan-act loop", fontweight="bold")
    ax1.set_title("open loop (red) against closed loop (blue)", fontsize=10)
    ax1.plot(*zip(*([START[:2]] + TOUR)), "k--", lw=1, alpha=0.5)
    ax1.plot(*zip(*TOUR), "ko", ms=6)
    l_ol, = ax1.plot([], [], color="#d1242f", lw=2)
    l_cl, = ax1.plot([], [], color="#2457d6", lw=2)
    ax1.set_xlim(0, 5)
    ax1.set_ylim(0, 4)
    ax1.set_aspect("equal")
    ax2.set_title("react (red) or plan (blue) around a U-shaped obstacle", fontsize=10)
    for a, b in CUP + ROOM:
        ax2.plot([a[0], b[0]], [a[1], b[1]], "k-", lw=3)
    ax2.plot(*CUP_GOAL, "g*", ms=14)
    l_r, = ax2.plot([], [], color="#d1242f", lw=2)
    l_p, = ax2.plot([], [], color="#2457d6", lw=2)
    ax2.set_xlim(0, 6)
    ax2.set_ylim(0, 4)
    ax2.set_aspect("equal")
    n = max(len(ol), len(cl), len(r["traj"]), len(p["traj"]))
    step = 4

    def update(f):
        i = f * step
        l_ol.set_data(ol[:i, 0], ol[:i, 1])
        l_cl.set_data(cl[:i, 0], cl[:i, 1])
        l_r.set_data(r["traj"][:i, 0], r["traj"][:i, 1])
        l_p.set_data(p["traj"][:i, 0], p["traj"][:i, 1])
        return []

    anim = FuncAnimation(fig, update, frames=n // step + 2, interval=40, blit=False, repeat=not args.save)
    fig.tight_layout()
    if args.save:
        anim.save(args.save, writer="pillow", fps=25)
        print(f"saved {args.save}")
    else:
        plt.show()
    return anim


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--headless", action="store_true", help="print the tables and run the checks; no animation")
    p.add_argument("--save", metavar="FILE", help="save the animation (e.g. loop.gif)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        animate(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
