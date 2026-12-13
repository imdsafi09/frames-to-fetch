"""Lesson 8.2 simulation: the car-like robot, Ackermann steering and the kinematic bicycle model.

In five acts, for a car with a 2.7 m wheelbase and 35° of steering lock:

  1. Ackermann geometry: the two front-wheel angles that share one turning centre, and how much the
     tyres must slip with simple parallel steering instead;
  2. which point turns on which circle: the rear axle, the centre of gravity and the front axle, the
     slip angle of the CG, off-tracking, and the width the car sweeps;
  3. steering at speed: how far the car may steer before the sideways acceleration is too much;
  4. turning around in a street: the width a U-turn needs, and the k-point turns for narrower streets;
  5. the shortest paths for a car that only drives forward (Dubins paths), and what happens when they
     are driven open-loop with a steering wheel that can't turn instantly.

Usage
-----
    python car_sim.py
    python car_sim.py --street 6.5
    python car_sim.py --save car.gif
    python car_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

L, W_TR, L_R = 2.7, 1.6, 1.5                    # wheelbase, front track, rear axle to CG (m)
DMAX, RATE, A_LAT = np.radians(35), 0.5, 4.0    # steering lock (rad), steering rate (rad/s), lateral acceleration limit (m/s²)
BODY = (-0.9, 3.6, 0.9)                         # body: from 0.9 m behind the rear axle to 0.9 m ahead of the front, ±0.9 m wide
RMIN = L / np.tan(DMAX)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def mod2pi(a):
    return float(np.mod(a, 2 * np.pi))


def arc(p, v, om, dt):
    """Exact unicycle step, heading NOT wrapped (the k-point turn counts how far it has turned)."""
    x, y, th = p
    if abs(om) < 1e-12:
        return np.array([x + v * dt * np.cos(th), y + v * dt * np.sin(th), th])
    t2 = th + om * dt
    return np.array([x + v / om * (np.sin(t2) - np.sin(th)), y - v / om * (np.cos(t2) - np.cos(th)), t2])


def bicycle(p, v, d, dt):
    return arc(p, v, v * np.tan(d) / L, dt)


def ackermann(d):
    t = np.tan(d)
    return np.arctan2(L * t, L - W_TR / 2 * t), np.arctan2(L * t, L + W_TR / 2 * t)


def corners(p):
    x, y, th = p
    c, s = np.cos(th), np.sin(th)
    loc = np.array([[BODY[0], -BODY[2]], [BODY[1], -BODY[2]], [BODY[1], BODY[2]], [BODY[0], BODY[2]]])
    return loc @ np.array([[c, s], [-s, c]]) + [x, y]


def run_bicycle(p0, cmds, dt=0.005, d0=0.0):
    P, D, d = [np.asarray(p0, float)], [d0], d0
    for v, dc, T in cmds:
        tgt = float(np.clip(dc, -DMAX, DMAX))
        for _ in range(int(round(T / dt))):
            d += float(np.clip(tgt - d, -RATE * dt, RATE * dt))
            P.append(bicycle(P[-1], v, d, dt))
            D.append(d)
    return np.array(P), np.array(D)


def dubins_candidates(st, g, rho):
    dx, dy = g[0] - st[0], g[1] - st[1]
    d = np.hypot(dx, dy) / rho
    th = np.arctan2(dy, dx) if d > 0 else 0.0
    a, b = mod2pi(st[2] - th), mod2pi(g[2] - th)
    sa, ca, sb, cb, cab = np.sin(a), np.cos(a), np.sin(b), np.cos(b), np.cos(a - b)
    out = {}
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        phi = np.arctan2(cb - ca, d + sa - sb); out["LSL"] = (mod2pi(phi - a), np.sqrt(p2), mod2pi(b - phi))
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        phi = np.arctan2(ca - cb, d - sa + sb); out["RSR"] = (mod2pi(a - phi), np.sqrt(p2), mod2pi(phi - b))
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = np.sqrt(p2); phi = np.arctan2(-ca - cb, d + sa + sb) - np.arctan2(-2.0, p); out["LSR"] = (mod2pi(phi - a), p, mod2pi(phi - b))
    p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = np.sqrt(p2); phi = np.arctan2(ca + cb, d - sa - sb) - np.arctan2(2.0, p); out["RSL"] = (mod2pi(a - phi), p, mod2pi(b - phi))
    c = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    if abs(c) <= 1:
        phi = np.arctan2(ca - cb, d - sa + sb); p = mod2pi(2 * np.pi - np.arccos(c)); t = mod2pi(a - phi + p / 2)
        out["RLR"] = (t, p, mod2pi(a - b - t + p))
    c = (6 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8
    if abs(c) <= 1:
        phi = np.arctan2(ca - cb, d + sa - sb); p = mod2pi(2 * np.pi - np.arccos(c)); t = mod2pi(-a - phi + p / 2)
        out["LRL"] = (t, p, mod2pi(b - a - t + p))
    return out


def dubins_sample(st, word, segs, rho, step=0.05):
    P = [np.asarray(st, float)]
    for ch, s in zip(word, segs):
        om = {"L": 1 / rho, "R": -1 / rho, "S": 0.0}[ch]
        n = max(1, int(np.ceil(s * rho / step)))
        for _ in range(n):
            P.append(arc(P[-1], 1.0, om, s * rho / n))
    return np.array(P)


def k_point_turn(width, margin=0.1, gap=0.3, ds=0.01, max_moves=25):
    """Turn around between kerbs at y = 0 and y = width: forward on full left lock until a corner
    reaches the far kerb (less a margin), reverse on full right lock until one reaches the near kerb,
    and so on until the heading has turned 180°. Returns (moves, distance, path, directions) or None."""
    p = np.array([0.0, gap + BODY[2], 0.0])
    path, dirs, dist, sgn = [p], [1], 0.0, 1
    for move in range(1, max_moves + 1):
        moved = 0.0
        while True:
            q = bicycle(p, sgn * 1.0, sgn * DMAX, ds)
            cy = corners(q)[:, 1]
            if cy.max() > width - margin or cy.min() < margin:
                break
            p = q
            moved += ds
            path.append(p); dirs.append(sgn)
            if p[2] >= np.pi:
                return move, dist + moved, np.array(path), np.array(dirs)
        if moved == 0.0:
            return None
        dist += moved
        sgn = -sgn
    return None


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    default = args.street == 7.0
    print("Lesson 8.2: the car-like robot and the bicycle model")
    print(f"   wheelbase {L} m, front track {W_TR} m, CG {L_R} m ahead of the rear axle, steering lock ±{np.degrees(DMAX):.0f}°,"
          f" steering rate {np.degrees(RATE):.1f}°/s")
    print(f"   body 4.5 m × 1.8 m; minimum turning radius of the rear axle L / tan(35°) = {RMIN:.3f} m")

    # 1. Ackermann
    print("\n1. Ackermann steering: both front wheels aimed so all four roll about one centre")
    print("   bicycle δ   radius R    left wheel   right wheel   |   parallel steering: slip angle forced on the left, right tyre")
    act1 = []
    for deg in (5, 10, 20, 30, 35):
        d = np.radians(deg)
        Rr = L / np.tan(d)
        dl, dr = ackermann(d)
        act1.append((deg, Rr, np.degrees(dl), np.degrees(dr), np.degrees(d - dl), np.degrees(d - dr)))
        print(f"   {deg:4d}°      {Rr:7.2f} m     {np.degrees(dl):6.2f}°      {np.degrees(dr):6.2f}°     |   "
              f"{np.degrees(d - dl):+6.2f}°, {np.degrees(d - dr):+6.2f}°")

    # 2. reference points
    print("\n2. one turn, several circles: each point of the car circles the same centre at its own radius")
    print("   δ      rear axle   CG (slip β)          front axle   off-tracking   outer front corner   swept width")
    act2 = []
    for deg in (10, 20, 35):
        d = np.radians(deg)
        Rr = L / np.tan(d)
        Rcg, Rf, beta = np.hypot(Rr, L_R), np.hypot(Rr, L), np.arctan(L_R * np.tan(d) / L)
        Rc = np.hypot(Rr + BODY[2], BODY[1])
        swept = Rc - (Rr - BODY[2])
        act2.append((deg, Rr, Rcg, beta, Rf, Rf - Rr, Rc, swept))
        print(f"   {deg:2d}°    {Rr:6.2f} m    {Rcg:6.2f} m ({np.degrees(beta):5.2f}°)    {Rf:6.2f} m      {Rf - Rr:5.2f} m"
              f"         {Rc:6.2f} m          {swept:5.2f} m")
    # check: the CG model integrated on its own lands where the rear-axle model puts the CG
    d, vr, T = np.radians(25), 2.0, 6.0
    beta = np.arctan(L_R * np.tan(d) / L)
    vcg = vr / np.cos(beta)
    p = np.array([0.0, 0.0, 0.0])
    q = np.array([L_R, 0.0, 0.0])
    h = 1e-3

    def f(s):
        return np.array([vcg * np.cos(s[2] + beta), vcg * np.sin(s[2] + beta), vcg * np.cos(beta) * np.tan(d) / L])
    for _ in range(int(T / h)):
        p = bicycle(p, vr, d, h)
        k1 = f(q); k2 = f(q + h / 2 * k1); k3 = f(q + h / 2 * k2); k4 = f(q + h * k3)
        q = q + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    cg_err = np.hypot(p[0] + L_R * np.cos(p[2]) - q[0], p[1] + L_R * np.sin(p[2]) - q[1])
    print(f"   (the CG model, integrated on its own for {T:g} s at δ = 25°, agrees with the rear-axle model to {cg_err:.1e} m)")

    # 3. speed
    print(f"\n3. steering at speed: keep the sideways acceleration v² tan δ / L below {A_LAT:g} m/s²")
    print("   speed            largest δ    smallest radius   time to steer there at 28.6°/s")
    act3 = []
    for v in (2, 5, 10, 15, 20, 30):
        dm = min(DMAX, np.arctan(L * A_LAT / v**2))
        act3.append((v, np.degrees(dm), L / np.tan(dm)))
        print(f"   {v:4.0f} m/s ({3.6 * v:3.0f} km/h)   {np.degrees(dm):6.2f}°      {L / np.tan(dm):7.1f} m          {dm / RATE:5.2f} s")

    # 4. turning around
    p, top, bot = np.array([0.0, 0.3 + BODY[2], 0.0]), -np.inf, np.inf
    while p[2] < np.pi:
        p = bicycle(p, 1.0, DMAX, 0.005)
        cy = corners(p)[:, 1]
        top, bot = max(top, cy.max()), min(bot, cy.min())
    w_u = top + 0.1
    print(f"\n4. turning around between kerbs (starting 0.3 m from the near kerb, keeping 0.1 m from both)")
    print(f"   a U-turn on full lock needs a street {w_u:.2f} m wide; the tail swings out to {bot:.2f} m from the near kerb on the way")
    print("   street width   moves   longest move")
    act4 = {}

    def longest(res):
        dirs = res[3]
        runs, n = [], 1
        for a, b in zip(dirs[1:], dirs[2:]):
            if a == b:
                n += 1
            else:
                runs.append(n); n = 1
        return 0.01 * max(runs + [n])
    for wd in sorted({12.0, 10.0, 8.0, 7.0, 6.0, 5.5, args.street}, reverse=True):
        res = k_point_turn(wd)
        act4[wd] = res
        if res is None:
            print(f"   {wd:6.2f} m        cannot turn round (in 25 moves)")
        else:
            print(f"   {wd:6.2f} m      {res[0]:4d}      {longest(res):5.2f} m")
    print(f"   every one drives {np.pi * RMIN:.2f} m in all: on full lock each metre turns the car 1/R_min rad, and it must turn π")

    # 5. Dubins
    print(f"\n5. shortest forward-only paths (Dubins) from (0, 0, 0°) with radius {RMIN:.3f} m")
    print("   goal                  path   segments (m)                 length    straight-line distance")
    goals = [(15.0, 0.0, 0.0), (12.0, 6.0, 0.0), (8.0, 8.0, np.pi / 2), (0.0, 7.0, np.pi), (2.0, 3.0, 0.0), (-6.0, 0.0, 0.0), (3.0, 3.0, np.pi)]
    act5 = []
    for g in goals:
        c = dubins_candidates((0, 0, 0), g, RMIN)
        word = min(c, key=lambda k: sum(c[k]))
        segs = np.array(c[word]) * RMIN
        act5.append((g, word, segs, segs.sum(), np.hypot(g[0], g[1]), c))
        print(f"   ({g[0]:5.1f}, {g[1]:4.1f}, {np.degrees(g[2]):4.0f}°)    {word}    {segs[0]:5.2f}, {segs[1]:5.2f}, {segs[2]:5.2f}            "
              f"{segs.sum():6.2f} m   {np.hypot(g[0], g[1]):6.2f} m")
    g, word, segs, length = act5[1][:4]
    print(f"   driving the path to {g[:2]} open-loop, with the steering wheel limited to {np.degrees(RATE):.1f}°/s:")
    print("   speed        miss at the end   heading error")
    act5b = {}
    for v in (0.5, 1.0, 2.0, 5.0):
        cmds = [(v, {"L": DMAX, "R": -DMAX, "S": 0.0}[ch], s / v) for ch, s in zip(word, segs)]
        P, D = run_bicycle((0, 0, 0), cmds)
        miss = np.hypot(P[-1][0] - g[0], P[-1][1] - g[1])
        act5b[v] = (miss, np.degrees(wrap(P[-1][2] - g[2])), P)
        print(f"   {v:4.1f} m/s       {miss:6.2f} m          {np.degrees(wrap(P[-1][2] - g[2])):+6.1f}°")

    if args.headless:
        assert all(r[2] > r[0] > r[3] for r in act1)  # the inner wheel steers more than the bicycle wheel
        assert np.isclose(act1[4][1], RMIN)
        assert all(r[2] > r[1] and r[4] > r[2] for r in act2) and cg_err < 1e-6
        assert act3[0][1] == np.degrees(DMAX) and act3[-1][1] < 1
        assert w_u > 10 and bot < 0.3
        mv = [act4[w][0] for w in (12.0, 10.0, 8.0, 7.0, 6.0) if act4[w]]
        assert mv[0] == 1 and all(a <= b for a, b in zip(mv, mv[1:])) and mv[-1] >= 3
        assert act5[0][1] in ("LSL", "RSR") and np.isclose(act5[0][3], 15.0)
        assert all(r[3] >= r[4] - 1e-9 for r in act5)
        assert act5b[0.5][0] < act5b[1.0][0] < act5b[2.0][0] < act5b[5.0][0]
        if default:
            assert act4[7.0] is not None
        print("\nheadless checks passed")
        return 0

    animate(dict(act4=act4, act5=act5, act5b=act5b, street=args.street), args)
    return 0


# ----------------------------------------------------------------------------
def car_outline(p):
    return corners(p)


def wheel_rects(p, d):
    """Four wheels (as 4-point polygons) for a car at rear-axle pose p with bicycle steering angle d."""
    x, y, th = p
    dl, dr = ackermann(d)
    out = []
    for (u, v, a) in ((0, 0.8, 0), (0, -0.8, 0), (L, 0.8, dl), (L, -0.8, dr)):
        cx, cy = x + u * np.cos(th) - v * np.sin(th), y + u * np.sin(th) + v * np.cos(th)
        h = th + a
        R = np.array([[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]])
        out.append(np.array([[-0.33, -0.11], [0.33, -0.11], [0.33, 0.11], [-0.33, 0.11]]) @ R + [cx, cy])
    return out


def animate(d, args):
    import matplotlib.patches as mp
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.16, left=0.05, right=0.97, top=0.9, bottom=0.06)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle("Lesson 8.2: the car-like robot and the bicycle model", fontsize=12, fontweight="bold")

    def car(ax, color):
        body = mp.Polygon(np.zeros((4, 2)), closed=True, fc=color, ec="#1b1f24", alpha=0.35, zorder=5)
        ax.add_patch(body)
        wh = [mp.Polygon(np.zeros((4, 2)), closed=True, fc="#1b1f24", zorder=6) for _ in range(4)]
        for w in wh:
            ax.add_patch(w)
        return body, wh

    def place(c, p, dl):
        c[0].set_xy(car_outline(p))
        for w, r in zip(c[1], wheel_rects(p, dl)):
            w.set_xy(r)

    # A: Ackermann geometry
    dA = np.radians(25)
    pA = np.array([0.0, 0.0, 0.0])
    RA = L / np.tan(dA)
    cA = car(axA, "#2457d6")
    place(cA, pA, dA)
    dl, dr = ackermann(dA)
    for (u, v, a) in ((0, 0.8, 0), (0, -0.8, 0), (L, 0.8, dl), (L, -0.8, dr)):
        axA.plot([u, 0], [v, RA], color="#9aa2ad", lw=1, ls="--")
    axA.plot(0, RA, "o", color="#4a525c"); axA.annotate("turning centre", (0, RA), xytext=(8, 4), textcoords="offset points")
    axA.plot([0, 0], [-1.5, RA], color="#9aa2ad", lw=0.8)
    axA.set_aspect("equal"); axA.set_xlim(-2, 6); axA.set_ylim(-1.8, RA + 0.8); axA.grid(alpha=0.3)
    axA.set_title(f"Ackermann steering at δ = 25°: left wheel {np.degrees(dl):.1f}°, right {np.degrees(dr):.1f}°")

    # B: off-tracking on a full-lock circle
    dB = DMAX
    PB = [np.zeros(3)]
    while PB[-1][2] < 2 * np.pi:
        PB.append(bicycle(PB[-1], 1.0, dB, 0.02))
    PB = np.array(PB)
    pts = {"rear axle": (0, 0), "front axle": (L, 0), "outer front corner": (BODY[1], -BODY[2]), "inner rear wheel": (0, 0.8)}
    for (name, (u, v)), col in zip(pts.items(), ("#2457d6", "#d9822b", "#d1242f", "#2a9d6f")):
        tr = np.c_[PB[:, 0] + u * np.cos(PB[:, 2]) - v * np.sin(PB[:, 2]), PB[:, 1] + u * np.sin(PB[:, 2]) + v * np.cos(PB[:, 2])]
        axB.plot(tr[:, 0], tr[:, 1], color=col, lw=1.3, label=name)
    cB = car(axB, "#9aa2ad")
    axB.set_aspect("equal"); axB.grid(alpha=0.3); axB.legend(fontsize=7, loc="center")
    axB.set_title("full lock: each part of the car on its own circle (off-tracking)")

    # C: k-point turn
    wd = d["street"]
    res = d["act4"].get(wd)
    axC.axhline(0, color="#8a7a62", lw=3); axC.axhline(wd, color="#8a7a62", lw=3)
    cC = car(axC, "#7a4cc2")
    PC = res[2] if res else np.array([[0, 1.2, 0]])
    axC.plot(PC[:, 0], PC[:, 1], color="#7a4cc2", lw=1)
    axC.set_aspect("equal"); axC.set_xlim(-4, 9); axC.set_ylim(-0.6, wd + 0.6); axC.grid(alpha=0.3)
    axC.set_title(f"turning round in a {wd:g} m street: " + (f"{res[0]} moves" if res else "impossible"))

    # D: Dubins
    g, word, segs, length, D, cands = d["act5"][1]
    for w, s in cands.items():
        P = dubins_sample((0, 0, 0), w, s, RMIN)
        axD.plot(P[:, 0], P[:, 1], lw=2.4 if w == word else 0.9, alpha=1 if w == word else 0.45,
                 label=f"{w}: {RMIN * sum(s):.2f} m" + ("  (shortest)" if w == word else ""))
    PD = dubins_sample((0, 0, 0), word, np.array(segs) / RMIN, RMIN)
    slow = d["act5b"][5.0][2]
    axD.plot(slow[:, 0], slow[:, 1], "k--", lw=1, label="driven open-loop at 5 m/s")
    axD.plot(g[0], g[1], "*", color="#d1242f", ms=13)
    axD.set_aspect("equal"); axD.grid(alpha=0.3); axD.legend(fontsize=7, loc="lower right")
    axD.set_title(f"Dubins paths to ({g[0]:g}, {g[1]:g}, 0°)")
    cD = car(axD, "#2457d6")

    N = 200

    def update(i):
        f = i / (N - 1)
        place(cB, PB[int(f * (len(PB) - 1))], dB)
        k = int(f * (len(PC) - 1))
        place(cC, PC[k], DMAX if (k == 0 or PC[min(k + 1, len(PC) - 1)][2] >= PC[k][2]) and (k + 1 < len(PC) and np.cos(PC[k][2]) * (PC[k + 1][0] - PC[k][0]) + np.sin(PC[k][2]) * (PC[k + 1][1] - PC[k][1]) >= 0) else -DMAX)
        j = int(f * (len(PD) - 1))
        place(cD, PD[j], 0.0)
        return []

    anim = FuncAnimation(fig, update, frames=N, interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--street", type=float, default=7.0, help="street width for the k-point turn drawn in act 4 (m)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
