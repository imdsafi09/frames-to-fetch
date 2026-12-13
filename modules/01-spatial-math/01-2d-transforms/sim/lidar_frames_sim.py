"""Lesson 1.1 simulation: building a map by chaining frames.

A robot drives a loop around a room. Its lidar is mounted off-centre and
rotated. Every scan arrives in the SENSOR frame {S}; to put it on the map we
need the WORLD frame {W}:

    p_W = T_W_R @ T_R_S @ p_S

The left plot shows the map built from transformed scans; the right plot shows
the raw scan exactly as the sensor reports it.

Usage
-----
    python lidar_frames_sim.py                    # watch it run
    python lidar_frames_sim.py --bug wrong-order  # T_R_S @ T_W_R
    python lidar_frames_sim.py --bug no-mount     # forget where the lidar is
    python lidar_frames_sim.py --bug degrees      # pass degrees to cos/sin
    python lidar_frames_sim.py --save scan.gif    # save an animation
    python lidar_frames_sim.py --headless         # no window; print the map error

Each run prints the mean distance between mapped points and the real walls.
The correct pipeline gets close to the sensor noise (about 1 cm); each bug is
much worse. Try to explain *why* each bug distorts the map the way it does.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

# ----------------------------------------------------------------------------
# SE(2) helpers (same maths as the lesson; exercises.py asks you to write these)


def se2(theta: float, x: float, y: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return pts @ T[:2, :2].T + T[:2, 2]


# ----------------------------------------------------------------------------
# The world: walls as line segments


def box(x0, y0, x1, y1):
    c = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [(c[i], c[(i + 1) % 4]) for i in range(4)]


def circle(cx, cy, r, n=14):
    a = np.linspace(0, 2 * np.pi, n + 1)
    pts = [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in a]
    return [(pts[i], pts[i + 1]) for i in range(n)]


def build_room() -> np.ndarray:
    segs = []
    segs += box(0, 0, 8, 6)  # outer walls
    segs += box(2.0, 2.0, 3.0, 3.0)  # crate
    segs += box(4.6, 3.3, 5.6, 3.9)  # table
    segs += box(0.3, 4.8, 1.2, 5.6)  # cabinet in a corner
    segs += circle(7.3, 1.0, 0.3)  # pillar
    segs += [((6.0, 6.0), (6.0, 5.2))]  # short wall stub
    return np.array(segs, dtype=float)  # (M, 2 endpoints, 2 coords)


# ----------------------------------------------------------------------------
# The robot's path and its lidar


def robot_pose(s: float) -> tuple[float, float, float]:
    """Pose (theta, x, y) at path parameter s in [0, 2π): an ellipse, driven counter-clockwise."""
    cx, cy, rx, ry = 4.0, 3.0, 2.8, 1.9
    x, y = cx + rx * np.cos(s), cy + ry * np.sin(s)
    dx, dy = -rx * np.sin(s), ry * np.cos(s)  # tangent: the robot faces where it's going
    return float(np.arctan2(dy, dx)), float(x), float(y)


# Lidar mounted 15 cm forward, 10 cm left of the robot centre, yawed 30° to the right.
MOUNT = (np.deg2rad(-30.0), 0.15, 0.10)
FOV = np.deg2rad(270.0)
N_BEAMS = 181
MAX_RANGE = 6.0
NOISE_STD = 0.01


def raycast(origin: np.ndarray, dirs: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Distance along each ray to the nearest segment (np.inf if none within MAX_RANGE).

    Solves  origin + t·d = a + u·(b − a)  for every (ray, segment) pair at once.
    """
    a, b = segs[:, 0], segs[:, 1]
    e = b - a  # (M, 2)
    ao = a - origin  # (M, 2)
    cross = lambda p, q: p[..., 0] * q[..., 1] - p[..., 1] * q[..., 0]
    denom = cross(dirs[:, None, :], e[None, :, :])  # (N, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(ao[None], e[None]) / denom
        u = cross(ao[None], dirs[:, None, :]) / denom
    hit = (np.abs(denom) > 1e-12) & (t > 1e-9) & (u >= 0) & (u <= 1)
    t = np.where(hit, t, np.inf).min(axis=1)
    t[t > MAX_RANGE] = np.inf
    return t


def simulate_scan(T_W_S_true: np.ndarray, segs: np.ndarray, rng: np.random.Generator):
    """What the real sensor measures: ranges at fixed beam angles in its own frame."""
    angles = np.linspace(-FOV / 2, FOV / 2, N_BEAMS)
    th = np.arctan2(T_W_S_true[1, 0], T_W_S_true[0, 0])
    dirs = np.column_stack([np.cos(angles + th), np.sin(angles + th)])
    ranges = raycast(T_W_S_true[:2, 2], dirs, segs)
    ranges = ranges + rng.normal(0, NOISE_STD, size=ranges.shape)
    return ranges, angles


# ----------------------------------------------------------------------------
# The pipeline under study: sensor frame -> world frame


def estimate_T_W_S(theta: float, x: float, y: float, bug: str) -> np.ndarray:
    T_R_S = se2(*MOUNT)
    if bug == "degrees":
        T_W_R = se2(np.degrees(theta), x, y)  # cos/sin of degrees: nonsense rotation
        return T_W_R @ T_R_S
    T_W_R = se2(theta, x, y)
    if bug == "wrong-order":
        return T_R_S @ T_W_R  # frames don't cancel: R ≠ W
    if bug == "no-mount":
        return T_W_R  # pretends the lidar sits at the robot centre, facing forward
    return T_W_R @ T_R_S  # ✓ W←R←S


def scan_points_sensor(ranges, angles):
    ok = np.isfinite(ranges)
    r, a = ranges[ok], angles[ok]
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def map_error(points: np.ndarray, segs: np.ndarray) -> float:
    """Mean distance from each mapped point to the closest real wall."""
    if len(points) == 0:
        return float("nan")
    a, b = segs[:, 0], segs[:, 1]
    e = b - a
    ap = points[:, None, :] - a[None]
    u = np.clip((ap * e[None]).sum(-1) / (e * e).sum(-1)[None], 0, 1)
    closest = a[None] + u[..., None] * e[None]
    return float(np.linalg.norm(points[:, None, :] - closest, axis=-1).min(axis=1).mean())


# ----------------------------------------------------------------------------


def run(args) -> int:
    rng = np.random.default_rng(args.seed)
    segs = build_room()
    T_R_S_true = se2(*MOUNT)
    steps = np.linspace(0, 2 * np.pi, args.steps, endpoint=False)

    # Pre-compute everything so the animation (or headless run) just replays it.
    frames = []
    for s in steps:
        th, x, y = robot_pose(s)
        T_W_R_true = se2(th, x, y)
        ranges, angles = simulate_scan(T_W_R_true @ T_R_S_true, segs, rng)
        p_S = scan_points_sensor(ranges, angles)
        T_W_S_est = estimate_T_W_S(th, x, y, args.bug)
        p_W = transform_points(T_W_S_est, p_S)
        frames.append(dict(pose=(th, x, y), T_W_R=T_W_R_true, T_W_S=T_W_S_est, p_S=p_S, p_W=p_W))

    all_pts = np.vstack([f["p_W"] for f in frames])
    err = map_error(all_pts, segs)
    label = "correct pipeline" if args.bug == "none" else f"bug = {args.bug}"
    print(f"[{label}] {len(all_pts)} mapped points, mean distance to walls: {err * 100:.1f} cm")

    if args.headless:
        assert np.isfinite(err), "map error should be finite"
        if args.bug == "none":
            assert err < 0.05, f"correct pipeline should map walls within 5 cm, got {err:.3f} m"
        return 0

    animate(frames, segs, args, err)
    return 0


def animate(frames, segs, args, err):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle, Wedge

    plt.rcParams.update({"font.size": 9})
    fig, (axW, axS) = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [1.45, 1]})
    title = "Correct: T_W_S = T_W_R @ T_R_S" if args.bug == "none" else f"BUG ({args.bug})"
    fig.suptitle(f"Lesson 1.1, mapping by chaining frames: {title}", fontsize=12, fontweight="bold",
                 color="black" if args.bug == "none" else "#b3261e")

    # --- world view
    axW.set_title("World frame {W}: scans transformed and accumulated")
    for (a, b) in segs:
        axW.plot([a[0], b[0]], [a[1], b[1]], color="#c9ced6", lw=3, solid_capstyle="round", zorder=1)
    axW.set_aspect("equal")
    axW.set_xlim(-0.7, 8.7)
    axW.set_ylim(-0.7, 6.7)
    axW.grid(alpha=0.25)
    map_sc = axW.scatter([], [], s=1.5, c="#1b1f24", alpha=0.35, zorder=2, label="map (all scans)")
    cur_sc = axW.scatter([], [], s=7, c="#8b3fd1", zorder=4, label="current scan")
    path = np.array([f["pose"][1:] for f in frames])
    axW.plot(path[:, 0], path[:, 1], ":", color="#9aa2ad", lw=1, zorder=1)
    body = Circle((0, 0), 0.3, fc="#e8eefc", ec="#2457d6", lw=1.5, zorder=5)
    axW.add_patch(body)
    arrows_W = []
    info = axW.text(0.01, 0.99, "", transform=axW.transAxes, va="top", ha="left", family="monospace", fontsize=8,
                    bbox=dict(boxstyle="round", fc="white", ec="#dfe3e8", alpha=0.92), zorder=10)
    axW.text(0.99, 0.01, f"mean distance to walls: {err * 100:.1f} cm", transform=axW.transAxes, ha="right",
             va="bottom", fontsize=9, color="#1d6a33" if err < 0.05 else "#b3261e", zorder=10,
             bbox=dict(boxstyle="round", fc="white", ec="#dfe3e8"))
    axW.legend(loc="upper right", fontsize=8, markerscale=3)
    draw_frame(axW, np.eye(3), "W", 0.8)

    # --- sensor view
    axS.set_title("Sensor frame {S}: what the lidar actually reports")
    axS.set_aspect("equal")
    lim = MAX_RANGE * 0.95
    axS.set_xlim(-lim, lim)
    axS.set_ylim(-lim, lim)
    axS.grid(alpha=0.25)
    axS.add_patch(Wedge((0, 0), MAX_RANGE, np.degrees(-FOV / 2), np.degrees(FOV / 2), fc="#f3f0fb", ec="none", zorder=0))
    sens_sc = axS.scatter([], [], s=6, c="#8b3fd1", zorder=3)
    draw_frame(axS, np.eye(3), "S", 0.8)
    axS.text(0.02, 0.02, "Same points as the purple scan on the left,\nbefore any transform.",
             transform=axS.transAxes, fontsize=8, color="#4a525c")

    trail = max(1, len(frames) // 120)  # thin the accumulated map for speed

    def update(i):
        f = frames[i]
        acc = np.vstack([g["p_W"] for g in frames[: i + 1 : trail]] + [f["p_W"]])
        map_sc.set_offsets(acc)
        cur_sc.set_offsets(f["p_W"])
        sens_sc.set_offsets(f["p_S"])
        body.center = f["T_W_R"][:2, 2]
        for a in arrows_W:
            a.remove()
        arrows_W.clear()
        arrows_W.extend(draw_frame(axW, f["T_W_R"], "R", 0.55))
        arrows_W.extend(draw_frame(axW, f["T_W_S"], "S", 0.35, lw=1.4))
        th, x, y = f["pose"]
        T = f["T_W_S"]
        info.set_text(
            f"robot pose  θ={np.degrees(th):7.1f}°  x={x:5.2f}  y={y:5.2f}\n"
            f"T_W_S (used to map this scan)\n"
            f"[{T[0,0]:6.2f} {T[0,1]:6.2f} {T[0,2]:6.2f}]\n"
            f"[{T[1,0]:6.2f} {T[1,1]:6.2f} {T[1,2]:6.2f}]\n"
            f"[{T[2,0]:6.2f} {T[2,1]:6.2f} {T[2,2]:6.2f}]"
        )
        return [map_sc, cur_sc, sens_sc, body, info, *arrows_W]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=40, blit=False, repeat=not args.save)
    fig.tight_layout()
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def draw_frame(ax, T, label, size, lw=2.0):
    o = T[:2, 2]
    ex, ey = T[:2, 0] * size, T[:2, 1] * size
    hw = size * 0.12
    arts = [
        ax.arrow(*o, *ex, color="#d63b3b", width=0.0, head_width=hw, length_includes_head=True, lw=lw, zorder=6),
        ax.arrow(*o, *ey, color="#2e9d4a", width=0.0, head_width=hw, length_includes_head=True, lw=lw, zorder=6),
        ax.text(*(o - (ex + ey) * 0.28), f"{{{label}}}", fontsize=8, ha="center", va="center", zorder=7),
    ]
    return arts


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bug", choices=["none", "wrong-order", "no-mount", "degrees"], default="none",
                   help="introduce a classic frame bug into the pipeline")
    p.add_argument("--steps", type=int, default=240, help="number of scans around the loop")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", metavar="FILE.gif", help="save the animation instead of showing it")
    p.add_argument("--headless", action="store_true", help="no window; just compute and report")
    args = p.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
