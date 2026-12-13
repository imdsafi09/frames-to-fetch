"""Lesson 0.3 simulation: numerical Python for robotics.

A robot with a lidar drives round a room. Its scans go through every array operation this course uses: polar to
Cartesian, masking, transforming to the world, distances, nearest neighbours, a whole trajectory by cumulative sums,
and counting hits in map cells. Six acts, printed as tables, then an animation:

  1. A lidar scan's journey through arrays: shapes, masks, transforms.
  2. Loops against whole arrays: the same results, timed.
  3. Broadcasting: which shapes combine, and into what.
  4. Five pitfalls: views, integer arrays, (N,) against (N, 1), float32, and ==.
  5. Random arrays you can reproduce.
  6. Plotting and animation: the robot mapping the room, drawn with Matplotlib's FuncAnimation.

Run:
    python numpy_sim.py               # tables, then the animation
    python numpy_sim.py --headless    # tables and checks only
    python numpy_sim.py --save numpy.gif
    python numpy_sim.py --seed 2

This file is self-contained: it does not import solutions.py.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

# ==========================================================================
# The lesson's functions (the same as solutions.py)


def rotation_matrix(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def transform_points(pose, pts):
    x, y, th = pose
    return np.asarray(pts, float) @ rotation_matrix(th).T + np.array([x, y])


def ranges_to_points(ranges, angle_min, angle_increment):
    r = np.asarray(ranges, float)
    a = angle_min + angle_increment * np.arange(r.size)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def valid_mask(ranges, r_min, r_max):
    r = np.asarray(ranges, float)
    with np.errstate(invalid="ignore"):
        return np.isfinite(r) & (r >= r_min) & (r <= r_max)


def pairwise_distances(A, B):
    D = np.asarray(A, float)[:, None, :] - np.asarray(B, float)[None, :, :]
    return np.sqrt((D ** 2).sum(axis=-1))


def nearest_neighbors(A, B):
    D = pairwise_distances(A, B)
    idx = np.argmin(D, axis=1)
    return idx, D[np.arange(len(idx)), idx]


def integrate_unicycle(pose0, v, omega, dt):
    v, w = np.asarray(v, float), np.asarray(omega, float)
    th = pose0[2] + np.concatenate([[0.0], np.cumsum(w * dt)])
    x = pose0[0] + np.concatenate([[0.0], np.cumsum(v * dt * np.cos(th[:-1]))])
    y = pose0[1] + np.concatenate([[0.0], np.cumsum(v * dt * np.sin(th[:-1]))])
    return np.column_stack([x, y, th])


def moving_average(x, k):
    return np.convolve(np.asarray(x, float), np.ones(k) / k, mode="valid")


def grid_cells(pts, origin, res, shape):
    P = np.asarray(pts, float)
    i = np.floor((P[:, 0] - origin[0]) / res).astype(int)
    j = np.floor((P[:, 1] - origin[1]) / res).astype(int)
    inside = (i >= 0) & (i < shape[1]) & (j >= 0) & (j < shape[0])
    return i, j, inside


# ==========================================================================
# The room and the lidar

WALLS = np.array([(0, 0, 6, 0), (6, 0, 6, 4), (6, 4, 0, 4), (0, 4, 0, 0),             # the room
                  (2.0, 1.2, 2.8, 1.2), (2.8, 1.2, 2.8, 2.0), (2.8, 2.0, 2.0, 2.0), (2.0, 2.0, 2.0, 1.2),   # a box
                  (4.2, 2.6, 5.2, 3.2)], float)                                       # a slanted shelf
N_BEAMS, R_MIN, R_MAX = 360, 0.15, 5.0


def raycast(o, angles):
    """Ranges from o along every angle to the nearest wall: all beams against all walls, one array operation."""
    d = np.column_stack([np.cos(angles), np.sin(angles)])                     # (N, 2)
    a, e = WALLS[:, :2], WALLS[:, 2:] - WALLS[:, :2]                          # (M, 2)
    den = d[:, None, 0] * e[None, :, 1] - d[:, None, 1] * e[None, :, 0]       # (N, M)
    ao = a[None] - np.asarray(o)[None, None]                                   # (1, M, 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (ao[..., 0] * e[None, :, 1] - ao[..., 1] * e[None, :, 0]) / den
        u = (ao[..., 0] * d[:, None, 1] - ao[..., 1] * d[:, None, 0]) / den
    t = np.where((np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1), t, np.inf)
    return t.min(axis=1)


def scan(pose, rng, dropout=0.03):
    ang = np.linspace(-math.pi, math.pi, N_BEAMS, endpoint=False)
    r = raycast(pose[:2], pose[2] + ang) + 0.01 * rng.normal(size=N_BEAMS)
    r[rng.random(N_BEAMS) < dropout] = np.nan                                 # some beams return nothing
    r[r > R_MAX] = np.inf
    return r, ang[0], ang[1] - ang[0]


def timeit(f, repeat=3):
    best = math.inf
    for _ in range(repeat):
        t = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t)
    return best, out


# ==========================================================================


def run_all(args):
    T0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    out = {}
    print("Lesson 0.3: numerical Python for robotics")

    # ---------------------------------------------------------------- act 1
    print("\n1. a lidar scan's journey through arrays (robot at (1.0, 3.0), facing 30 deg)")
    pose = (1.0, 3.0, math.radians(30))
    r, a0, da = scan(pose, rng)
    m = valid_mask(r, R_MIN, R_MAX)
    P = ranges_to_points(np.where(m, r, 0.0), a0, da)[m]
    Wp = transform_points(pose, P)
    i, j, inside = grid_cells(Wp, (0.0, 0.0), 0.1, (40, 60))
    rows = [("ranges", r), ("valid = valid_mask(ranges, 0.15, 5.0)", m), ("pts = ranges_to_points(...)[valid]", P),
            ("world = transform_points(pose, pts)", Wp), ("i, j, inside = grid_cells(world, ...)", i)]
    print("   step                                         shape        dtype     what")
    what = ["one range per beam, inf or nan where nothing came back", f"{m.sum()} beams kept of {m.size}",
            "end points in the lidar's frame, one row each", "the same points in the room's frame", "a map column for each point"]
    for (lab, arr), w in zip(rows, what):
        print(f"   {lab:44s} {str(arr.shape):12s} {str(arr.dtype):8s}  {w}")
    seg_d = []
    for (x0, y0, x1, y1) in WALLS:
        ab = np.array([x1 - x0, y1 - y0])
        t = np.clip(((Wp - [x0, y0]) @ ab) / (ab @ ab), 0, 1)
        seg_d.append(np.hypot(*(np.array([x0, y0]) + t[:, None] * ab - Wp).T))
    on_wall = np.min(seg_d, axis=0)
    print(f"   every transformed point lies on a wall: {1000 * np.median(on_wall):.1f} mm off in the median, {1000 * on_wall.max():.1f} mm"
          f" at worst of {len(on_wall)} (the lidar's noise is 10 mm)")
    out["act1"] = (r.shape, m.sum(), P.shape, float(on_wall.max()))

    # ---------------------------------------------------------------- act 2
    print("\n2. loops against whole arrays: the same results, timed (best of 3)")
    print("   task                                        Python loop    NumPy        faster    largest difference")
    a2 = {}
    pts = rng.normal(size=(100_000, 2))
    pz = (0.5, -0.2, 0.7)

    def loop_transform():
        c, s = math.cos(pz[2]), math.sin(pz[2])
        return [(pz[0] + c * x - s * y, pz[1] + s * x + c * y) for x, y in pts.tolist()]
    A, B = rng.normal(size=(400, 2)), rng.normal(size=(400, 2))

    def loop_dist():
        Al, Bl = A.tolist(), B.tolist()
        return [[math.hypot(a[0] - b[0], a[1] - b[1]) for b in Bl] for a in Al]
    v, w = rng.uniform(0, 1, 100_000), rng.uniform(-1, 1, 100_000)

    def loop_integrate():
        p = [0.0, 0.0, 0.0]
        out_ = [tuple(p)]
        for vk, wk in zip(v.tolist(), w.tolist()):
            p = [p[0] + vk * 0.01 * math.cos(p[2]), p[1] + vk * 0.01 * math.sin(p[2]), p[2] + wk * 0.01]
            out_.append(tuple(p))
        return out_
    sig = rng.normal(size=100_000)

    def loop_avg():
        return [sum(sig[k:k + 25].tolist()) / 25 for k in range(len(sig) - 24)]
    tasks = [("transform 100 000 points", loop_transform, lambda: transform_points(pz, pts)),
             ("400 x 400 distance matrix", loop_dist, lambda: pairwise_distances(A, B)),
             ("integrate 100 000 time steps", loop_integrate, lambda: integrate_unicycle((0, 0, 0), v, w, 0.01)),
             ("moving average of 25, 100 000 samples", loop_avg, lambda: moving_average(sig, 25))]
    for name, fl, fn in tasks:
        tl, rl = timeit(fl, 1)
        tn, rn = timeit(fn, 3)
        diff = float(np.max(np.abs(np.asarray(rl) - rn)))
        a2[name] = (tl, tn, tl / tn, diff)
        print(f"   {name:42s} {1000 * tl:8.1f} ms  {1000 * tn:8.2f} ms   {tl / tn:6.0f} x    {diff:.1e}")
    print("   a Python loop handles one number at a time, checking its type at every step; NumPy runs one compiled")
    print("   loop over the whole array. The answers agree to rounding. The distance matrix gains least: NumPy builds a")
    print("   (400, 400, 2) array of differences first, and moving that much memory costs time too")
    out["act2"] = a2

    # ---------------------------------------------------------------- act 3
    print("\n3. broadcasting: which shapes combine (compare from the right; each pair must be equal, or one must be 1)")
    print("   a              b              a - b          used for")
    combos = [((3,), (3,), "one vector minus another"), ((360, 2), (2,), "every point minus the robot's position"),
              ((360, 1), (1, 3), "a table of every pair"), ((50, 1, 2), (1, 80, 2), "every point of A minus every point of B"),
              ((360, 2), (360,), "the classic mistake: subtracting a row-length vector"), ((360, 2), (360, 1), "...and its fix: a column")]
    a3 = {}
    for sa, sb, use in combos:
        try:
            res = (np.zeros(sa) - np.zeros(sb)).shape
            txt = str(res)
        except ValueError:
            res, txt = None, "ERROR"
        a3[(sa, sb)] = res
        print(f"   {str(sa):14s} {str(sb):14s} {txt:14s} {use}")
    out["act3"] = a3

    # ---------------------------------------------------------------- act 4
    print("\n4. five pitfalls")
    a4 = {}
    ranges = np.array([1.0, 2.0, 3.0])
    first_two = ranges[:2]
    first_two[0] = 99.0
    a4["view"] = ranges[0] == 99.0
    print(f"   a slice is a view:      first_two = ranges[:2]; first_two[0] = 99  ->  ranges = {ranges.tolist()}")
    print("                           a slice shares memory with its array. Use ranges[:2].copy() to get your own")
    cells = np.zeros(3, dtype=int)
    cells[0] = 0.7
    a4["int"] = cells[0] == 0
    print(f"   integer arrays truncate: cells = np.zeros(3, dtype=int); cells[0] = 0.7  ->  cells = {cells.tolist()}")
    print("                           no error, no warning. np.zeros(3) is float; ask for int only for indices and counts")
    x = np.arange(4.0)
    bad = x - x[:, None]
    a4["shape"] = bad.shape
    print(f"   (N,) against (N, 1):    x - x[:, None] has shape {bad.shape}, not (4,): a silent table of every pair")
    print("                           check .shape whenever a result is surprising; most NumPy bugs are shape bugs")
    s32 = np.float32(0.0)
    s64 = 0.0
    for _ in range(100_000):
        s32 += np.float32(0.1)
        s64 += 0.1
    a4["f32"] = (float(s32), s64)
    print(f"   float32 adds up badly:  0.1 added 100 000 times: float32 {float(s32):.3f}, float64 {s64:.9f} (exact: 10000)")
    print("                           NumPy uses float64 by default; float32 comes from images, GPUs and some sensors")
    c = 0.1 * 3
    a4["eq"] = (c == 0.3, bool(np.isclose(c, 0.3)))
    print(f"   == on floats:           0.1 * 3 == 0.3 is {c == 0.3}; np.isclose(0.1 * 3, 0.3) is {bool(np.isclose(c, 0.3))}")
    out["act4"] = a4

    # ---------------------------------------------------------------- act 5
    print("\n5. random arrays you can reproduce")
    r1 = np.random.default_rng(7).normal(0, 0.01, size=(1000, N_BEAMS))
    r2 = np.random.default_rng(7).normal(0, 0.01, size=(1000, N_BEAMS))
    print(f"   1000 scans of lidar noise in one call: shape {r1.shape}, mean {1000 * r1.mean():+.3f} mm,"
          f" std {1000 * r1.std():.3f} mm (asked for 10)")
    print(f"   the same seed again gives identical arrays: {np.array_equal(r1, r2)}")
    print("   make one generator, rng = np.random.default_rng(seed), and pass it to everything that needs noise")
    out["act5"] = np.array_equal(r1, r2)

    # ---------------------------------------------------------------- act 6
    print("\n6. the robot maps the room (the animation): commands -> trajectory by cumsum -> scans -> world -> map cells")
    # one lap of the room as command arrays: straight runs and quarter turns of radius 0.5 m
    vel, dt = 0.35, 0.05
    straight = lambda L: (np.full(int(round(L / (vel * dt))), vel), np.zeros(int(round(L / (vel * dt)))))
    turn = lambda: (np.full(int(round((math.pi / 2) / (vel / 0.5 * dt))), vel), np.full(int(round((math.pi / 2) / (vel / 0.5 * dt))), vel / 0.5))
    parts = [straight(4.0), turn(), straight(1.9), turn(), straight(4.0), turn(), straight(1.9), turn()]
    v = np.concatenate([p_[0] for p_ in parts])
    wcmd = np.concatenate([p_[1] for p_ in parts])
    traj = integrate_unicycle((1.0, 0.6, 0.0), v, wcmd, dt)
    hits = np.zeros((40, 60), int)
    scans = []
    for k in range(0, len(traj), 5):
        rr, a0, da = scan(traj[k], rng)
        mm = valid_mask(rr, R_MIN, R_MAX)
        Wk = transform_points(traj[k], ranges_to_points(np.where(mm, rr, 0.0), a0, da)[mm])
        ii, jj, ins = grid_cells(Wk, (0.0, 0.0), 0.1, hits.shape)
        np.add.at(hits, (jj[ins], ii[ins]), 1)           # count, even when several points share a cell
        scans.append((traj[k], Wk))
    print(f"   {len(traj)} poses integrated in one call; {len(scans)} scans; {int((hits > 0).sum())} map cells hit"
          f" ({int(hits.sum())} hits counted with np.add.at)")
    print("   np.add.at matters: hits[jj, ii] += 1 counts a cell only once even when many points land in it")
    dup = np.zeros(3, int)
    dup[[0, 0, 1]] += 1
    dup2 = np.zeros(3, int)
    np.add.at(dup2, [0, 0, 1], 1)
    print(f"   (a[[0, 0, 1]] += 1 gives {dup.tolist()}; np.add.at(a, [0, 0, 1], 1) gives {dup2.tolist()})")
    out["act6"] = (traj, scans, hits, dup.tolist(), dup2.tolist())
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        assert out["act1"][3] < 0.06
        assert all(v_[2] > 1.5 and v_[3] < 1e-6 for v_ in a2.values()) and a2["transform 100 000 points"][2] > 5
        assert a3[((360, 2), (360,))] is None and a3[((50, 1, 2), (1, 80, 2))] == (50, 80, 2) and a3[((360, 2), (360, 1))] == (360, 2)
        assert a4["view"] and a4["int"] and a4["shape"] == (4, 4) and abs(a4["f32"][0] - 10000) > 1 and a4["eq"] == (False, True)
        assert out["act5"] and dup.tolist() == [1, 1, 0] and dup2.tolist() == [2, 1, 0] and len(traj) > 200
        print("\nheadless checks passed")
    return out


def animate(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    traj, scans, hits, _, _ = out["act6"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle("Lesson 0.3: arrays all the way down", fontweight="bold")
    for x0, y0, x1, y1 in [tuple(w) for w in WALLS]:
        ax1.plot([x0, x1], [y0, y1], "k-", lw=2)
    ax1.set_xlim(-0.2, 6.2)
    ax1.set_ylim(-0.2, 4.2)
    ax1.set_aspect("equal")
    ax1.set_title("the robot, its path (cumsum) and its scan (transform_points)", fontsize=10)
    path, = ax1.plot([], [], "-", color="#2457d6", lw=1.5)
    pts = ax1.scatter([], [], s=4, color="#d9822b")
    rob, = ax1.plot([], [], "o", color="#1b1f24", ms=10)
    cum, live = [], np.zeros_like(hits)                  # the map after each scan, computed once up front
    for _, Wk in scans:
        ii, jj, ins = grid_cells(Wk, (0.0, 0.0), 0.1, live.shape)
        np.add.at(live, (jj[ins], ii[ins]), 1)
        cum.append(live.copy())
    im = ax2.imshow(cum[0], origin="lower", extent=[0, 6, 0, 4], cmap="Greys", vmin=0, vmax=max(1, int(np.percentile(hits[hits > 0], 90))))
    ax2.set_title("hits per 10 cm cell (grid_cells + np.add.at)", fontsize=10)

    # FuncAnimation calls update(frame) for frame = 0, 1, 2, ...; update changes the artists' data, nothing else
    def update(f):
        pose, Wk = scans[f]
        k = min(len(traj) - 1, 5 * f)
        path.set_data(traj[:k + 1, 0], traj[:k + 1, 1])
        pts.set_offsets(Wk)
        rob.set_data([pose[0]], [pose[1]])
        im.set_data(cum[f])
        return path, pts, rob, im

    anim = FuncAnimation(fig, update, frames=len(scans), interval=50, blit=False, repeat=False)
    fig.tight_layout()
    if args.save:
        anim.save(args.save, writer="pillow", fps=20)
        print(f"saved {args.save}")
    else:
        plt.show()
    return anim


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--headless", action="store_true", help="print the tables and run the checks; no animation")
    p.add_argument("--save", metavar="FILE", help="save the animation (e.g. numpy.gif)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        animate(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
