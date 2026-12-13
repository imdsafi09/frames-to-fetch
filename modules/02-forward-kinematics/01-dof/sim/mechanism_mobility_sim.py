"""Lesson 2.1 simulation: how many ways can it move? Three ways to count.

Part 1, the gallery. Nine planar mechanisms, each modelled the way a physics
engine or CAD constraint solver sees it: moving points joined by rigid bars
(|P − Q|² = L²) and sliders (a point stays on a line). For each one we count
the degrees of freedom three ways:

  Grübler    dof = 3 (N − 1 − J) + Σ f_i          (counts parts, ignores geometry)
  rank       dof = n − rank(J_c)                  (first-order, at this configuration)
  motion     actually move it: step along the null space of J_c, then project
             back onto the constraints, and see whether it goes anywhere

They agree on most mechanisms. Three are chosen to make them disagree:
  * a parallelogram with a redundant third crank: Grübler says 0, but it moves
  * the same with one pivot nudged 0.15: now it really is locked
  * a change-point four-bar folded flat: rank says 2 at that instant (two motion
    branches cross there), but it only ever moves with 1

Part 2, the windshield wiper. A crank-rocker four-bar: the motor turns the crank
all the way round, and the rocker (with the wiper arm) swings back and forth.
Grashof's rule predicts which links can rotate fully. Try other lengths with
--links: a non-Grashof linkage can't turn its crank all the way, so it rocks
between two limit positions.

Usage
-----
    python mechanism_mobility_sim.py
    python mechanism_mobility_sim.py --links 3,1,3.5,2       # ground,crank,coupler,rocker
    python mechanism_mobility_sim.py --links 3,1.5,2,4       # non-Grashof: triple-rocker
    python mechanism_mobility_sim.py --save mobility.gif
    python mechanism_mobility_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

import numpy as np

D = np.deg2rad
JOINT_DOF = {"R": 1, "P": 1, "H": 1, "C": 2, "U": 2, "S": 3}


def grubler(m, N, joints):
    return m * (N - 1 - len(joints)) + sum(JOINT_DOF[j] for j in joints)


def rank_of(J, tol=1e-9):
    if J.size == 0:
        return 0
    s = np.linalg.svd(J, compute_uv=False)
    return int(np.sum(s > tol * max(1.0, s[0])))


# ----------------------------------------------------------------------------
# Part 1: point-and-bar models


@dataclass
class Mechanism:
    name: str
    N: int                      # links, including the ground
    joints: str                 # one letter per joint, for Grübler
    ground: dict                # fixed points
    free: dict                  # moving points: the variables (2 each)
    bars: list                  # (p, q): |p − q| stays at its initial length
    sliders: list = field(default_factory=list)   # (p, anchor, direction): p stays on that line
    plates: list = field(default_factory=list)    # point tuples drawn as rigid plates (ternary links)
    note: str = ""

    def __post_init__(self):
        self.names = list(self.free)
        self.idx = {p: 2 * i for i, p in enumerate(self.names)}
        x0 = self.x0()
        self.lengths = [float(np.linalg.norm(self.pt(x0, p) - self.pt(x0, q))) for p, q in self.bars]

    def x0(self):
        return np.concatenate([np.asarray(self.free[p], float) for p in self.names])

    def pt(self, x, p):
        if p in self.idx:
            i = self.idx[p]
            return x[i:i + 2]
        return np.asarray(self.ground[p], float)

    def constraints(self, x):
        """Residuals c(x) and their Jacobian J_c (k × n)."""
        n = len(x)
        c, rows = [], []
        for (p, q), L in zip(self.bars, self.lengths):
            d = self.pt(x, p) - self.pt(x, q)
            c.append(d @ d - L * L)
            r = np.zeros(n)
            if p in self.idx:
                r[self.idx[p]:self.idx[p] + 2] += 2 * d
            if q in self.idx:
                r[self.idx[q]:self.idx[q] + 2] -= 2 * d
            rows.append(r)
        for p, a, u in self.sliders:
            P, a, u = self.pt(x, p), np.asarray(a, float), np.asarray(u, float)
            c.append(u[0] * (P[1] - a[1]) - u[1] * (P[0] - a[0]))
            r = np.zeros(n)
            i = self.idx[p]
            r[i], r[i + 1] = -u[1], u[0]
            rows.append(r)
        return np.array(c), np.array(rows).reshape(-1, n)

    @property
    def grubler(self):
        return grubler(3, self.N, self.joints)

    def rank_mobility(self, x):
        return len(x) - rank_of(self.constraints(x)[1])


def gallery():
    th = D(70)
    A = 1.2 * np.array([np.cos(th), np.sin(th)])  # parallelogram crank tip
    lift = np.array([1.5, 0.5])
    return [
        Mechanism("four-bar", 4, "RRRR",
                  {"O2": (0, 0), "O4": (3, 0)},
                  {"A": (0.5, 0.866), "B": (3 + 2 * np.cos(D(80)), 2 * np.sin(D(80)))},
                  [("O2", "A"), ("A", "B"), ("O4", "B")]),
        Mechanism("slider-crank", 4, "RRRP",
                  {"O2": (0, 0)},
                  {"A": (0.6, 0.8), "B": (3.2, 0.0)},
                  [("O2", "A"), ("A", "B")], sliders=[("B", (0, 0), (1, 0))]),
        Mechanism("five-bar", 5, "RRRRR",
                  {"O1": (0, 0), "O5": (2, 0)},
                  {"A": (0, 1), "B": (1.1, 2.0), "C": (2.2, 1.0)},
                  [("O1", "A"), ("A", "B"), ("B", "C"), ("O5", "C")]),
        Mechanism("Watt six-bar", 6, "RRRRRRR",
                  {"O2": (0, 0), "O4": (3, 0)},
                  {"A": (0.5, 0.866), "B": (3.35, 1.97), "E": (1.8, 2.6), "C": (4.2, 1.0), "F": (3.9, 3.0)},
                  [("O2", "A"), ("A", "B"), ("A", "E"), ("B", "E"), ("O4", "B"), ("O4", "C"), ("B", "C"),
                   ("E", "F"), ("F", "C")],
                  plates=[("A", "B", "E"), ("O4", "B", "C")], note="two ternary links share joint B"),
        Mechanism("3R arm", 4, "RRR",
                  {"O": (0, 0)},
                  {"P1": (0.8, 0.6), "P2": (1.6, 1.3), "P3": (2.6, 1.2)},
                  [("O", "P1"), ("P1", "P2"), ("P2", "P3")], note="open chain: Grübler = Σ f"),
        Mechanism("triangle", 3, "RRR",
                  {"O1": (0, 0), "O2": (2, 0)},
                  {"A": (1, 1.5)},
                  [("O1", "A"), ("O2", "A")], note="a structure"),
        Mechanism("parallelogram + extra crank", 5, "RRRRRR",
                  {"O2": (0, 0), "O4": (3, 0), "O6": tuple(lift)},
                  {"A": tuple(A), "B": tuple(A + [3, 0]), "M": tuple(A + lift)},
                  [("O2", "A"), ("O4", "B"), ("O6", "M"), ("A", "B"), ("A", "M"), ("B", "M")],
                  plates=[("A", "B", "M")], note="special geometry: three equal parallel cranks"),
        Mechanism("same, pivot O6 nudged", 5, "RRRRRR",
                  {"O2": (0, 0), "O4": (3, 0), "O6": tuple(lift + [0.15, 0])},
                  {"A": tuple(A), "B": tuple(A + [3, 0]), "M": tuple(A + lift)},
                  [("O2", "A"), ("O4", "B"), ("O6", "M"), ("A", "B"), ("A", "M"), ("B", "M")],
                  plates=[("A", "B", "M")], note="generic geometry: Grübler is right"),
        Mechanism("change-point, folded flat", 4, "RRRR",
                  {"O2": (0, 0), "O4": (2, 0)},
                  {"A": (1, 0), "B": (3, 0)},
                  [("O2", "A"), ("A", "B"), ("O4", "B")], note="singular pose: two branches cross"),
    ]


def explore(m: Mechanism, steps, h=0.012, seed=0):
    """Move the mechanism without breaking it: a small step in the null space of J_c
    (to first order, violates no constraint), then Gauss-Newton back onto c(x) = 0.
    A momentum term keeps 1-dof mechanisms going the same way; a slowly varying
    'wish' steers multi-dof ones."""
    rng = np.random.default_rng(seed)
    x = m.x0()
    n = len(x)
    w, ph = rng.uniform(0.4, 1.2, n), rng.uniform(0, 2 * np.pi, n)
    u = np.sin(ph)
    traj, mob, resid = [x.copy()], [], []
    for k in range(steps):
        _, J = m.constraints(x)
        _, s, Vt = np.linalg.svd(J)
        r = int(np.sum(s > 1e-9 * max(1.0, s[0]))) if s.size else 0
        mob.append(n - r)
        Nb = Vt[r:].T
        if Nb.shape[1] == 0:
            traj.append(x.copy())
            resid.append(np.abs(m.constraints(x)[0]).max())
            continue
        wish = np.sin(w * k * h * 3 + ph)
        guide = u / (np.linalg.norm(u) + 1e-12) + 0.3 * wish / np.linalg.norm(wish)
        d = Nb @ (Nb.T @ guide)
        if np.linalg.norm(d) < 1e-9:
            d = Nb[:, 0]
        xn = x + d / np.linalg.norm(d) * h
        for _ in range(20):
            c, Jn = m.constraints(xn)
            if np.abs(c).max() < 1e-13:
                break
            xn = xn - np.linalg.lstsq(Jn, c, rcond=1e-10)[0]
        u = xn - x
        x = xn
        traj.append(x.copy())
        resid.append(np.abs(m.constraints(x)[0]).max())
    return np.array(traj), np.array(mob), np.array(resid)


# ----------------------------------------------------------------------------
# Part 2: the four-bar windshield wiper


def grashof(g, a, b, c):
    L = {"ground": g, "crank": a, "coupler": b, "rocker": c}
    s, p, q, l = sorted(L.values())
    if np.isclose(s + l, p + q):
        return "change-point"
    if s + l > p + q:
        return "triple-rocker"
    return {"ground": "double-crank", "crank": "crank-rocker", "rocker": "rocker-crank",
            "coupler": "double-rocker"}[min(L, key=L.get)]


def assemble(th2, g, a, b, c, branch):
    """Closed form: B is where the circle (A, b) meets the circle (O4, c). branch = ±1 picks
    the open or crossed assembly. Returns None where the circles don't meet."""
    A = a * np.array([np.cos(th2), np.sin(th2)])
    O4 = np.array([g, 0.0])
    d = np.linalg.norm(O4 - A)
    if d > b + c + 1e-12 or d < abs(b - c) - 1e-12 or d < 1e-12:
        return None
    e = (O4 - A) / d
    along = (b * b - c * c + d * d) / (2 * d)
    h = np.sqrt(max(0.0, b * b - along * along))
    return A, A + along * e + branch * h * np.array([-e[1], e[0]])


def solve_fourbar(th2, g, a, b, c, guess, tol=1e-12, max_iter=50):
    """Newton's method on the loop-closure equation (exercise 5)."""
    th3, th4 = guess
    for _ in range(max_iter):
        A = a * np.array([np.cos(th2), np.sin(th2)])
        r = A + b * np.array([np.cos(th3), np.sin(th3)]) - np.array([g, 0]) - c * np.array([np.cos(th4), np.sin(th4)])
        if np.linalg.norm(r) < tol:
            return th3, th4
        Jm = np.array([[-b * np.sin(th3), c * np.sin(th4)], [b * np.cos(th3), -c * np.cos(th4)]])
        d = np.linalg.solve(Jm, -r)
        th3, th4 = th3 + d[0], th4 + d[1]
    raise ValueError("no convergence")


def sweep(g, a, b, c, samples=1440):
    """The crank's motion. If it can turn fully: one turn on the open branch. If not: it
    rocks between its limit positions, swapping branch at each (that is where the two
    assemblies meet)."""
    th = np.linspace(0, 2 * np.pi, samples, endpoint=False)
    ok = np.array([assemble(t, g, a, b, c, 1) is not None for t in th])
    if ok.all():
        path = [(t, 1) for t in th]
        full = True
    elif not ok.any():
        return None, False
    else:
        # the longest run of feasible crank angles (on a circle)
        start = int(np.argmin(ok))  # an infeasible index, so runs don't wrap past it
        order = np.roll(np.arange(samples), -start)
        best, run = [], []
        for i in order:
            if ok[i]:
                run.append(i)
                if len(run) > len(best):
                    best = list(run)
            else:
                run = []
        arc = th[best]
        arc = np.unwrap(arc)
        path = [(t, 1) for t in arc] + [(t, -1) for t in arc[::-1]]
        full = False
    out = []
    for t, br in path:
        A, B = assemble(t, g, a, b, c, br)
        O4 = np.array([g, 0.0])
        th4 = np.arctan2(*(B - O4)[::-1])
        th3 = np.arctan2(*(B - A)[::-1])
        u, v = A - B, O4 - B
        mu = np.degrees(np.arccos(np.clip(u @ v / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))
        out.append((t, th3, th4, mu, A, B))
    return out, full


def limit_swing(g, a, b, c):
    """Rocker extremes of a crank-rocker: crank and coupler collinear (|O2 B| = b ± a)."""
    phi = lambda dd: np.arccos((g * g + c * c - dd * dd) / (2 * g * c))
    return abs(phi(b + a) - phi(b - a))


# ----------------------------------------------------------------------------


def run(args):
    mechs = gallery()
    steps = args.frames * 3
    results = []
    print(f"{'mechanism':36s} {'N':>2s} {'J':>2s}  {'joints':8s} {'Grübler':>7s} {'n−rank':>7s} {'moves?':>7s}")
    for i, m in enumerate(mechs):
        traj, mob, resid = explore(m, steps, seed=i)
        moved = float(np.abs(traj - traj[0]).max())
        g0, r0 = m.grubler, int(mob[0])
        results.append(dict(m=m, traj=traj[::3], mob=mob[::3], resid=resid, moved=moved, g=g0, r=r0, mob_all=mob))
        flag = "" if g0 == r0 else "   <- disagree"
        print(f"{m.name:36s} {m.N:2d} {len(m.joints):2d}  {m.joints:8s} {g0:7d} {r0:7d} {'yes' if moved > 0.05 else 'no':>7s}{flag}")

    g, a, b, c = args.links
    kind = grashof(g, a, b, c)
    path, full = sweep(g, a, b, c)
    print(f"\nfour-bar ground={g:g} crank={a:g} coupler={b:g} rocker={c:g}:  Grashof says {kind}")
    if path is None:
        print("  these lengths cannot be assembled at any crank angle")
    else:
        th4 = np.unwrap([p[2] for p in path])
        mu = np.array([p[3] for p in path])
        mu_q = np.minimum(mu, 180 - mu)
        span = np.degrees(th4.max() - th4.min())
        if full:
            print(f"  the crank turns fully; the rocker swings through {span:.1f}°")
        else:
            th2 = np.degrees(np.unwrap([p[0] for p in path]))
            print(f"  the crank cannot turn fully: it rocks through {th2.max() - th2.min():.1f}° between two limit positions")
        print(f"  worst transmission angle: {mu_q.min():.1f}° (designers like to keep it above ~40°)")

    if args.headless:
        expect = {"four-bar": (1, 1), "slider-crank": (1, 1), "five-bar": (2, 2), "Watt six-bar": (1, 1),
                  "3R arm": (3, 3), "triangle": (0, 0), "parallelogram + extra crank": (0, 1),
                  "same, pivot O6 nudged": (0, 0), "change-point, folded flat": (1, 2)}
        for r in results:
            name = r["m"].name
            assert (r["g"], r["r"]) == expect[name], f"{name}: got Grübler {r['g']}, rank {r['r']}"
            assert r["resid"].max() < 1e-8, f"{name}: the explorer broke a constraint"
            if expect[name][1] > 0:
                assert r["moved"] > 0.5, f"{name} should move"
            else:
                assert r["moved"] < 1e-9, f"{name} should be locked"
        cp = results[-1]
        assert cp["mob_all"][0] == 2 and np.median(cp["mob_all"]) == 1, "off the singular pose the change-point linkage has 1 dof"
        par = results[6]
        assert np.all(par["mob_all"] == 1), "the redundant parallelogram keeps 1 dof everywhere"
        if tuple(args.links) == (3.0, 1.0, 3.5, 2.0):
            assert kind == "crank-rocker" and full
            th4 = np.unwrap([p[2] for p in path])
            # the lesson text relies on this: swing from the two collinear (limit) positions
            assert abs((th4.max() - th4.min()) - limit_swing(g, a, b, c)) < 1e-3
            for t, th3, t4, *_ in path[::97]:
                n3, n4 = solve_fourbar(t, g, a, b, c, guess=(th3 + 0.1, t4 - 0.1))
                assert abs(np.angle(np.exp(1j * (n3 - th3)))) < 1e-8 and abs(np.angle(np.exp(1j * (n4 - t4)))) < 1e-8, \
                    "Newton and the closed form must agree"
        return 0

    animate(results, path, full, kind, args)
    return 0


# ----------------------------------------------------------------------------

INK, MUTED, BLUE, RED, GREEN = "#1b1f24", "#9aa2ad", "#2457d6", "#d1242f", "#1f883d"


def draw_mechanism(ax, m, x, artists=None):
    """Draw (or update) a point-and-bar mechanism."""
    P = lambda p: m.pt(x, p)
    if artists is None:
        artists = {"bars": [ax.plot([], [], color=INK, lw=2.2, solid_capstyle="round", zorder=3)[0] for _ in m.bars],
                   "plates": [ax.fill([0], [0], color="#c9d6f2", ec=BLUE, lw=1, zorder=2)[0] for _ in m.plates],
                   "free": ax.plot([], [], "o", ms=4.5, mfc="white", mec=INK, zorder=4)[0]}
        for name in m.ground:
            gx, gy = m.ground[name]
            ax.plot(gx, gy, "^", ms=8, color=MUTED, zorder=1)
            ax.plot(gx, gy, "o", ms=4, mfc="white", mec=INK, zorder=4)
        for p, a, u in m.sliders:
            a, u = np.asarray(a, float), np.asarray(u, float)
            ax.plot(*np.array([a - 1.2 * u, a + 5 * u]).T, color=MUTED, lw=1, ls="--", zorder=1)
        artists["slider"] = [ax.plot([], [], "s", ms=11, mfc="#e6e9ee", mec=INK, zorder=2)[0] for _ in m.sliders]
    for line, (p, q) in zip(artists["bars"], m.bars):
        line.set_data(*np.array([P(p), P(q)]).T)
    for poly, pts in zip(artists["plates"], m.plates):
        poly.set_xy(np.array([P(p) for p in pts]))
    F = np.array([P(p) for p in m.names])
    artists["free"].set_data(F[:, 0], F[:, 1])
    for s, (p, *_rest) in zip(artists["slider"], m.sliders):
        s.set_data([P(p)[0]], [P(p)[1]])
    return artists


def animate(results, path, full, kind, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Wedge

    plt.rcParams.update({"font.size": 8})
    fig = plt.figure(figsize=(15, 8.6))
    gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1.15, 1.15], hspace=0.5, wspace=0.12,
                          left=0.02, right=0.98, top=0.9, bottom=0.07)
    fig.suptitle("Lesson 2.1: how many ways can it move? Grübler's count vs the constraint-Jacobian rank vs actual motion",
                 fontsize=11, fontweight="bold")

    panels = []
    for i, r in enumerate(results):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        m, traj = r["m"], r["traj"]
        pts = np.vstack([traj.reshape(len(traj), -1, 2).reshape(-1, 2), np.array(list(m.ground.values()), float)])
        lo, hi = pts.min(0) - 0.4, pts.max(0) + 0.4
        ctr, (w, h) = (lo + hi) / 2, hi - lo
        pos = ax.get_position()
        cell = (pos.height * fig.get_figheight()) / (pos.width * fig.get_figwidth())  # height / width of the panel
        w, h = max(w, h / cell), max(h, w * cell)
        ax.set_xlim(ctr[0] - w / 2, ctr[0] + w / 2)
        ax.set_ylim(ctr[1] - h / 2, ctr[1] + h / 2)
        ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#d0d7de")
        ax.set_title(f"{m.name}  ({m.joints}, N={m.N})", fontsize=8.5)
        art = draw_mechanism(ax, m, traj[0])
        agree = r["g"] == r["r"]
        txt = ax.xaxis.label
        txt.set_family("monospace"); txt.set_fontsize(7.5); txt.set_color(INK if agree else RED)
        if m.note:
            ax.text(0.98, 0.97, m.note, transform=ax.transAxes, fontsize=7, color="#57606a", ha="right", va="top")
        panels.append((ax, m, traj, r, art, txt))

    # --- the wiper
    axW = fig.add_subplot(gs[0:2, 3:5])
    axP = fig.add_subplot(gs[2, 3:5])
    g, a, b, c = args.links
    axW.set_aspect("equal")
    axW.set_xticks([]); axW.set_yticks([])
    if path is None:
        axW.text(0.5, 0.5, "these link lengths can't be assembled", transform=axW.transAxes, ha="center")
        wiper = None
    else:
        th4s = np.unwrap([p[2] for p in path])
        arm = 1.7 * c
        axW.add_patch(Wedge((g, 0), arm + 0.15, np.degrees(th4s.min()), np.degrees(th4s.max()),
                            width=arm * 0.55, color="#dbe6fb", zorder=0))
        allB = np.array([p[5] for p in path])
        allA = np.array([p[4] for p in path])
        pts = np.vstack([allA, allB, [[0, 0], [g, 0]], [[g + arm * np.cos(t), arm * np.sin(t)] for t in th4s]])
        lo, hi = pts.min(0) - 0.5, pts.max(0) + 0.5
        axW.set_xlim(lo[0], hi[0]); axW.set_ylim(lo[1], hi[1])
        axW.plot([0, g], [0, 0], color=MUTED, lw=1, ls="--")
        for O in ([0, 0], [g, 0]):
            axW.plot(*O, "^", ms=11, color=MUTED, zorder=1)
        axW.plot(*allB.T, color="#c9ced6", lw=0.8)
        crank, = axW.plot([], [], color=RED, lw=3, solid_capstyle="round")
        coup, = axW.plot([], [], color=INK, lw=3, solid_capstyle="round")
        rock, = axW.plot([], [], color=BLUE, lw=3, solid_capstyle="round")
        warm, = axW.plot([], [], color=BLUE, lw=1.5, alpha=0.6)
        blade, = axW.plot([], [], color=INK, lw=5, solid_capstyle="butt")
        joints, = axW.plot([], [], "o", ms=6, mfc="white", mec=INK, zorder=5)
        verdict = "crank turns fully" if full else "crank can't turn fully: it rocks"
        axW.set_title(f"four-bar wiper: ground {g:g}, crank {a:g} (red), coupler {b:g}, rocker {c:g} (blue)\n"
                      f"Grashof: {kind}  ·  {verdict}", fontsize=9)
        winfo = axW.text(0.02, 0.97, "", transform=axW.transAxes, family="monospace", va="top", fontsize=8)
        wiper = (crank, coup, rock, warm, blade, joints, winfo, arm)

        th2 = np.degrees(np.unwrap([p[0] for p in path]))
        mu = np.array([p[3] for p in path])
        k = np.arange(len(path))
        xs = th2 if full else k
        axP.plot(xs, np.degrees(th4s), color=BLUE, label="rocker angle θ₄")
        axP.plot(xs, mu, color=GREEN, lw=1, label="transmission angle μ")
        axP.axhline(40, color=GREEN, lw=0.6, ls=":")
        axP.axhline(140, color=GREEN, lw=0.6, ls=":")
        if full and kind == "crank-rocker":
            ext = np.degrees(limit_swing(g, a, b, c))
            axP.text(0.99, 0.04, f"swing {np.degrees(th4s.max() - th4s.min()):.1f}°  (law of cosines at the two collinear poses: {ext:.1f}°)",
                     transform=axP.transAxes, ha="right", fontsize=7.5)
        cursor = axP.axvline(xs[0], color=INK, lw=0.8)
        axP.set_xlabel("crank angle θ₂ (deg)" if full else "time (the crank rocks back and forth)")
        axP.set_ylabel("degrees")
        axP.legend(fontsize=7.5, loc="upper left", ncol=2)
        axP.grid(alpha=0.3)
        wiper = wiper + (cursor, xs)

    F = len(panels[0][2])

    def update(k):
        for ax, m, traj, r, art, txt in panels:
            draw_mechanism(ax, m, traj[k], art)
            now = int(r["mob"][min(k, len(r["mob"]) - 1)])
            was = f" ({r['r']} at start)" if now != r["r"] else ""
            txt.set_text(f"Grübler {r['g']:+d}   n − rank {now}{was}\n"
                         f"moves: {'yes' if r['moved'] > 0.05 else 'no, locked'}")
        if wiper is not None:
            crank, coup, rock, warm, blade, joints, winfo, arm, cursor, xs = wiper
            j = int(k * len(path) / F) % len(path)
            t, th3, th4, mu, A, B = path[j]
            O2, O4 = np.zeros(2), np.array([g, 0.0])
            crank.set_data(*np.array([O2, A]).T)
            coup.set_data(*np.array([A, B]).T)
            rock.set_data(*np.array([O4, B]).T)
            tip = O4 + arm * np.array([np.cos(th4), np.sin(th4)])
            warm.set_data(*np.array([B, tip]).T)
            nrm = np.array([-np.sin(th4), np.cos(th4)])
            base = O4 + arm * 0.45 * np.array([np.cos(th4), np.sin(th4)])
            blade.set_data(*np.array([base, tip]).T)
            joints.set_data(*np.array([O2, A, B, O4]).T)
            winfo.set_text(f"θ₂ = {np.degrees(t) % 360:6.1f}°\nθ₄ = {np.degrees(th4):6.1f}°\nμ  = {mu:6.1f}°")
            cursor.set_xdata([xs[j], xs[j]])
        return []

    anim = FuncAnimation(fig, update, frames=F, interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--links", type=lambda s: [float(v) for v in s.split(",")], default=[3.0, 1.0, 3.5, 2.0],
                   help="four-bar lengths: ground,crank,coupler,rocker (default 3,1,3.5,2)")
    p.add_argument("--frames", type=int, default=300, help="animation length")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    args = p.parse_args(argv)
    if len(args.links) != 4:
        p.error("--links needs four numbers")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
