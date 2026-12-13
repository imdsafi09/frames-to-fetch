"""Lesson 10.1 simulation: occupancy grid mapping.

A robot with a 180-beam lidar drives through Lesson 9.5's two-room building (14 × 9 m) and builds a map
from its scans, knowing its pose. In five acts:

  1. mapping with known poses: coverage, accuracy and entropy as the map fills in;
  2. a changing world: an obstacle appears and later leaves, with and without clamping the log-odds;
  3. resolution: memory, time and accuracy at 5, 10, 20 and 40 cm cells;
  4. the poses are wrong: mapping from dead-reckoned odometry instead of the true poses;
  5. no-return beams: ignore them, or use them to clear free space?

Usage
-----
    python ogm_sim.py
    python ogm_sim.py --seed 3
    python ogm_sim.py --save ogm.gif
    python ogm_sim.py --headless
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

# ----------------------------------------------------------------------------- the world
W, H = 14.0, 9.0
BOXES = np.array([(0, 0, W, 0.2), (0, H - 0.2, W, H), (0, 0, 0.2, H), (W - 0.2, 0, W, H),
                  (6, 0, 6.2, 3.5), (6, 5.5, 6.2, H), (9, 5, W, 5.2),
                  (1.5, 6, 3, 7.5), (3.5, 1, 4.2, 2.2), (10, 1.5, 11, 2.5), (12, 6.5, 13.2, 7), (8, 7, 8.4, 7.4),
                  (9.6, 3.4, 9.7, 3.5)], float)          # the last is a 10 cm pole
WP = [(2, 3), (4.5, 4.5), (7.5, 4.5), (7.5, 8), (11.3, 8), (11.3, 6), (13.1, 5.9), (9, 6), (7.5, 6), (7.5, 3), (8.5, 1),
      (12.8, 1), (12.8, 3.8), (9, 3.8), (7.5, 4.5), (4.5, 4.5), (4.5, 8.2), (1, 8.2), (1, 4)]
ORIGIN = (-0.512, -0.523)          # not a multiple of any cell size: walls don't line up with cell borders
EXTENT = (W + 1.0, H + 1.0)
NB = 180
ANG = np.linspace(-math.pi, math.pi, NB, endpoint=False)
L_OCC, L_FREE = math.log(0.7 / 0.3), math.log(0.4 / 0.6)
DT = 0.1


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def cast(x, y, th, boxes, z_max):
    """Exact ranges from (x, y) along th + ANG against axis-aligned boxes (slab method)."""
    a = th + ANG
    dx, dy = np.cos(a)[:, None], np.sin(a)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        tx1, tx2 = (boxes[:, 0] - x) / dx, (boxes[:, 2] - x) / dx
        ty1, ty2 = (boxes[:, 1] - y) / dy, (boxes[:, 3] - y) / dy
    tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
    tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
    t = np.where((tmax >= tmin) & (tmin > 0), tmin, np.inf)
    return np.minimum(t.min(axis=1), z_max)


def truth_grid(res, boxes=BOXES):
    rows, cols = int(round(EXTENT[1] / res)), int(round(EXTENT[0] / res))
    g = np.zeros((rows, cols), bool)
    for x0, y0, x1, y1 in boxes:
        i0, i1 = int(math.floor((y0 - ORIGIN[1]) / res + 1e-9)), int(math.ceil((y1 - ORIGIN[1]) / res - 1e-9))
        j0, j1 = int(math.floor((x0 - ORIGIN[0]) / res + 1e-9)), int(math.ceil((x1 - ORIGIN[0]) / res - 1e-9))
        g[max(i0, 0):i1, max(j0, 0):j1] = True
    return g


def inside_mask(res):
    rows, cols = int(round(EXTENT[1] / res)), int(round(EXTENT[0] / res))
    yc = ORIGIN[1] + (np.arange(rows) + 0.5) * res
    xc = ORIGIN[0] + (np.arange(cols) + 0.5) * res
    return ((yc > 0) & (yc < H))[:, None] & ((xc > 0) & (xc < W))[None, :]


def integrate(L, pose, ranges, res, z_max, l_occ=L_OCC, l_free=L_FREE, l_min=-2.0, l_max=3.5, use_maxrange=True):
    """One scan into the log-odds map: every cell at most once per scan, hits win over free."""
    x, y, th = pose
    rows, cols = L.shape
    hit = ranges < z_max
    use = hit | use_maxrange
    r, a = ranges[use], th + ANG[use]
    step = res / 3
    n = np.ceil(r / step).astype(int)
    tt = np.concatenate([np.arange(k) * step for k in n]) if len(n) else np.zeros(0)
    aa = np.repeat(a, n)
    rr = np.repeat(r, n)
    keep = tt < rr - 0.5 * res                                      # stop short of the endpoint's cell
    fx, fy = x + tt[keep] * np.cos(aa[keep]), y + tt[keep] * np.sin(aa[keep])
    fi, fj = np.floor((fy - ORIGIN[1]) / res).astype(int), np.floor((fx - ORIGIN[0]) / res).astype(int)
    ok = (fi >= 0) & (fj >= 0) & (fi < rows) & (fj < cols)
    free = np.unique(fi[ok] * cols + fj[ok])
    hx, hy = x + ranges[hit] * np.cos(th + ANG[hit]), y + ranges[hit] * np.sin(th + ANG[hit])
    hi, hj = np.floor((hy - ORIGIN[1]) / res).astype(int), np.floor((hx - ORIGIN[0]) / res).astype(int)
    ok = (hi >= 0) & (hj >= 0) & (hi < rows) & (hj < cols)
    occ = np.unique(hi[ok] * cols + hj[ok])
    free = np.setdiff1d(free, occ, assume_unique=True)
    L.flat[free] += l_free
    L.flat[occ] += l_occ
    np.clip(L, l_min, l_max, out=L)
    return L


def prob(L):
    return 0.5 * (1 + np.tanh(L / 2))


def scores(L, truth, mask):
    p = prob(L[mask])
    occ, free = p > 0.65, p < 0.35
    known = occ | free
    n = known.sum()
    t = truth[mask]
    return n / mask.sum(), ((occ & t).sum() + (free & ~t).sum()) / max(n, 1)


def entropy_bits(L):
    p = prob(L)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return float(np.nansum(h))


def drive(seed, T, odo_noise=(0.03, 0.02), gyro_bias=0.0):
    """True poses following the waypoints, and the poses dead reckoning would give from noisy wheel
    odometry (Lesson 8.3)."""
    g = np.random.default_rng(seed)
    x = np.array([2.0, 3.0, math.atan2(1.5, 2.5)])
    od = x.copy()
    wi = 1
    xs, ods = [], []
    for k in range(int(round(T / DT))):
        tgt = np.array(WP[wi])
        if np.hypot(*(tgt - x[:2])) < 0.3:
            wi = (wi + 1) % len(WP)
            tgt = np.array(WP[wi])
        he = float(wrap(math.atan2(tgt[1] - x[1], tgt[0] - x[0]) - x[2]))
        v, w = (0.5 if abs(he) < 0.8 else 0.1), float(np.clip(2 * he, -1, 1))
        x = np.array([x[0] + v * DT * math.cos(x[2]), x[1] + v * DT * math.sin(x[2]), float(wrap(x[2] + w * DT))])
        vm, wm = v + odo_noise[0] * g.standard_normal(), w + gyro_bias + odo_noise[1] * g.standard_normal()
        od = np.array([od[0] + vm * DT * math.cos(od[2]), od[1] + vm * DT * math.sin(od[2]), float(wrap(od[2] + wm * DT))])
        xs.append(x.copy())
        ods.append(od.copy())
    return np.array(xs), np.array(ods)


def scan(g, pose, boxes=BOXES, z_max=8.0, sigma=0.02):
    r = cast(pose[0], pose[1], pose[2], boxes, z_max)
    return np.where(r < z_max, np.minimum(r + sigma * g.standard_normal(NB), z_max - 1e-6), z_max)


def build(poses, scans_at, res, z_max=8.0, every=2, seed=0, **kw):
    """Map from the poses given, with scans taken at the TRUE poses `scans_at` every `every` steps."""
    g = np.random.default_rng(seed)
    rows, cols = int(round(EXTENT[1] / res)), int(round(EXTENT[0] / res))
    L = np.zeros((rows, cols))
    for k in range(every - 1, len(poses), every):
        integrate(L, poses[k], scan(g, scans_at[k], z_max=z_max), res, z_max, **kw)
    return L


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    default = args.seed == 1
    print("Lesson 10.1: occupancy grid mapping")
    print(f"building {W:.0f} × {H:.0f} m; lidar {NB} beams, range 8 m, σ 0.02 m, a scan every 0.2 s;"
          f" l_occ = {L_OCC:.3f} (p 0.7), l_free = {L_FREE:.3f} (p 0.4), clamped to [−2, 3.5]")
    T = 150.0
    xs, ods = drive(args.seed, T)
    res = 0.1
    truth, mask = truth_grid(res), inside_mask(res)

    # 1. known poses
    print(f"\n1. mapping with known poses at {res * 100:.0f} cm cells ({mask.sum()} cells inside the building)")
    print("   time     coverage   accuracy of known cells   entropy")
    g = np.random.default_rng(10 + args.seed)
    L = np.zeros(truth.shape)
    hist, frames = [], []
    t0 = time.perf_counter()
    for k in range(1, len(xs), 2):
        integrate(L, xs[k], scan(g, xs[k]), res, 8.0)
        cov, acc = scores(L, truth, mask)
        hist.append(((k + 1) * DT, cov, acc, entropy_bits(L[mask])))
        if k % 20 == 19:
            frames.append((k, L.copy()))
    ms = 1000 * (time.perf_counter() - t0) / len(hist)
    for t in (0.2, 2, 10, 30, 60, 100, 150):
        h = min(hist, key=lambda r: abs(r[0] - t))
        print(f"   {h[0]:5.1f} s    {100 * h[1]:5.1f} %          {100 * h[2]:6.2f} %             {h[3] / 1000:6.2f} kbit")
    act1 = hist[-1]
    print(f"   one scan takes {ms:.1f} ms here; the map started at {mask.sum() / 1000:.2f} kbit (1 bit per unknown cell)")
    wrong = (prob(L) > 0.65) & ~truth | (prob(L) < 0.35) & truth
    nb = _near_boundary(truth)
    print(f"   {int(wrong[mask].sum())} cells are wrong; {100 * float(np.mean(nb[wrong & mask])):.0f} % of them lie on the boundary of an obstacle")
    # 2. a changing world
    print("\n2. a changing world: the robot parked at (3, 4.5) looking at the room; a 0.5 m box appears at t = 60 s"
          " in front of it, and is taken away at t = 120 s")
    print("   clamp [l_min, l_max]     box shows (p > 0.65)   box gone (p < 0.35)   log-odds of a box cell at 120 s")
    box = np.array([[4.4, 4.2, 4.9, 4.7]])
    cell = (int((4.45 - ORIGIN[1]) / res), int((4.45 - ORIGIN[0]) / res))
    act2 = {}
    traces = {}
    for name, lo, hi in (("none", -1e9, 1e9), ("[−5, 10]", -5.0, 10.0), ("[−2, 3.5] (default)", -2.0, 3.5)):
        gg = np.random.default_rng(20 + args.seed)
        L2 = np.zeros(truth.shape)
        pose = np.array([3.0, 4.5, 0.0])
        on = off = None
        tr = []
        for k in range(int(240 / 0.2)):
            t = (k + 1) * 0.2
            b = np.vstack([BOXES, box]) if 60 <= t < 120 else BOXES
            integrate(L2, pose, scan(gg, pose, boxes=b), res, 8.0, l_min=lo, l_max=hi)
            p = prob(L2[cell])
            if t >= 60 and on is None and p > 0.65:
                on = t - 60
            if t >= 120 and off is None and p < 0.35:
                off = t - 120
            tr.append(L2[cell])
            if abs(t - 120) < 1e-9:
                l120 = L2[cell]
        act2[name] = (on, off, l120)
        traces[name] = np.array(tr)
        print(f"   {name:22s}       {on:5.1f} s               {off:6.1f} s               {l120:7.1f}")

    # 3. resolution
    print("\n3. resolution (the same 150 s drive, known poses)")
    print("   cell     cells      memory (float32)   ms per scan   coverage   accuracy   the 10 cm pole")
    act3 = {}
    for r in (0.05, 0.1, 0.2, 0.4):
        tr_, mk = truth_grid(r), inside_mask(r)
        t0 = time.perf_counter()
        Lr = build(xs, xs, r, seed=30 + args.seed)
        el = 1000 * (time.perf_counter() - t0) / (len(xs) // 2)
        cov, acc = scores(Lr, tr_, mk)
        pi, pj = int((3.45 - ORIGIN[1]) / r), int((9.65 - ORIGIN[0]) / r)
        pole = prob(Lr[pi, pj]) > 0.65
        act3[r] = (Lr.size, cov, acc, pole, el)
        print(f"   {100 * r:3.0f} cm   {Lr.size:7d}    {Lr.size * 4 / 1024:7.0f} KiB         {el:6.1f}        {100 * cov:5.1f} %   "
              f"{100 * acc:6.2f} %   {'mapped' if pole else 'missed'}")

    # 4. wrong poses
    print("\n4. mapping from dead-reckoned odometry instead of the true poses (scans are the same)")
    print("   poses                                   final pose error   accuracy of known cells   wrongly occupied cells")
    act4 = {}
    maps4 = {}
    for name, kw in (("true", None), ("odometry, σ 0.03 m/s, 0.02 rad/s", dict(odo_noise=(0.03, 0.02))),
                     ("odometry + 0.5°/s gyro bias", dict(odo_noise=(0.03, 0.02), gyro_bias=math.radians(0.5)))):
        if kw is None:
            P = xs
        else:
            _, P = drive(args.seed, T, **kw)
        Lw = build(P, xs, res, seed=40 + args.seed)
        cov, acc = scores(Lw, truth, mask)
        ghost = int(((prob(Lw) > 0.65) & ~truth & mask).sum())
        perr = float(np.hypot(*(P[-1, :2] - xs[-1, :2])))
        act4[name] = (perr, acc, ghost)
        maps4[name] = Lw
        print(f"   {name:38s}  {perr:6.2f} m            {100 * acc:6.2f} %               {ghost:5d}")

    # 5. no-return beams
    print("\n5. a short-range lidar (3 m): what to do with beams that return nothing")
    print("   no-return beams                       coverage   accuracy")
    act5 = {}
    for name, use in (("ignored", False), ("clear free space to 3 m", True)):
        L5 = build(xs, xs, res, z_max=3.0, seed=50 + args.seed, use_maxrange=use)
        act5[name] = scores(L5, truth, mask)
        print(f"   {name:36s}  {100 * act5[name][0]:5.1f} %   {100 * act5[name][1]:6.2f} %")

    if args.headless:
        assert act1[1] > 0.85 and act1[2] > 0.97
        assert hist[0][3] > hist[-1][3] * 1.6
        a, c = act2["none"], act2["[−2, 3.5] (default)"]
        assert c[0] is not None and c[1] is not None and c[1] < 3 and (a[1] is None or a[1] > 10 * c[1])
        assert act3[0.05][2] > act3[0.4][2]
        assert act3[0.05][0] == 16 * act3[0.2][0] and act3[0.1][3]
        assert act4["true"][1] > act4["odometry + 0.5°/s gyro bias"][1] + 0.02 and act4["odometry + 0.5°/s gyro bias"][2] > 5 * max(act4["true"][2], 1)
        assert act5["clear free space to 3 m"][0] > act5["ignored"][0] + 0.02
        print("\nheadless checks passed")
        return 0

    animate(dict(frames=frames, xs=xs, hist=np.array(hist), traces=traces, maps4=maps4), args)
    return 0


def _near_boundary(truth):
    t = truth
    out = t.copy()
    out[1:] |= t[:-1]; out[:-1] |= t[1:]; out[:, 1:] |= t[:, :-1]; out[:, :-1] |= t[:, 1:]
    inner = t.copy()
    inner[1:] &= t[:-1]; inner[:-1] &= t[1:]; inner[:, 1:] &= t[:, :-1]; inner[:, :-1] &= t[:, 1:]
    return out & ~inner


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1], hspace=0.3, wspace=0.22, left=0.05, right=0.98, top=0.9, bottom=0.07)
    axM = fig.add_subplot(gs[0, :2])
    axE = fig.add_subplot(gs[0, 2])
    axC = fig.add_subplot(gs[1, :2])
    axO = fig.add_subplot(gs[1, 2])
    fig.suptitle("Lesson 10.1: occupancy grid mapping", fontsize=12, fontweight="bold")
    ext = (ORIGIN[0], ORIGIN[0] + EXTENT[0], ORIGIN[1], ORIGIN[1] + EXTENT[1])
    k0, L0 = d["frames"][0]
    img = axM.imshow(1 - prob(L0), origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1)
    xs = d["xs"]
    trail, = axM.plot([], [], color="#2457d6", lw=1)
    rob, = axM.plot([], [], "o", color="#d1242f", ms=6)
    title = axM.set_title("")
    h = d["hist"]
    axE.plot(h[:, 0], 100 * h[:, 1], color="#2457d6", label="coverage (%)")
    axE.plot(h[:, 0], 100 * h[:, 2], color="#2a9d6f", label="accuracy of known cells (%)")
    axE2 = axE.twinx()
    axE2.plot(h[:, 0], h[:, 3] / 1000, color="#d9822b", label="entropy (kbit)")
    axE2.set_ylabel("entropy (kbit)", color="#d9822b")
    axE.set_xlabel("time (s)"); axE.set_ylim(0, 102); axE.grid(alpha=0.3); axE.legend(fontsize=7, loc="center right")
    axE.set_title("the map filling in")
    vline = axE.axvline(0, color="k", lw=0.8)
    t = np.arange(1, len(next(iter(d["traces"].values()))) + 1) * 0.2
    for (name, tr), col in zip(d["traces"].items(), ("#d1242f", "#d9822b", "#2a9d6f")):
        axC.plot(t, tr, color=col, lw=1.5, label=f"clamp {name}")
    axC.axvspan(60, 120, color="#9aa2ad", alpha=0.2, label="box present")
    axC.axhline(0, color="k", lw=0.6)
    axC.set_yscale("symlog", linthresh=4)
    axC.set_xlabel("time (s)"); axC.set_ylabel("log-odds of a box cell"); axC.grid(alpha=0.3); axC.legend(fontsize=7)
    axC.set_title("a changing world: the box appears, then goes")
    Lo = d["maps4"]["odometry + 0.5°/s gyro bias"]
    axO.imshow(1 - prob(Lo), origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1)
    axO.set_title("mapped from odometry (0.5°/s gyro bias)")
    for ax in (axM, axO):
        ax.set_aspect("equal")

    def update(i):
        k, L = d["frames"][i]
        img.set_data(1 - prob(L))
        trail.set_data(xs[:k + 1, 0], xs[:k + 1, 1])
        rob.set_data([xs[k, 0]], [xs[k, 1]])
        title.set_text(f"t = {(k + 1) * DT:5.1f} s: the map from known poses (black = occupied, white = free, grey = unknown)")
        vline.set_xdata([(k + 1) * DT])
        return []

    anim = FuncAnimation(fig, update, frames=len(d["frames"]), interval=60, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=15))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=1, help="random seed for the drive and the noise")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
