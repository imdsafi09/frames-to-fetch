"""Lesson 1.4 simulation: a smooth camera move through keyframes.

A drone films a statue. A camera operator has set 7 keyframes (one every 2 s):
where the drone is and which way the camera points, including a crane shot that
looks almost straight down and a tilted "Dutch angle" at the end. The keyframe
orientations are stored as quaternions with w ≥ 0, which is what most
matrix-to-quaternion converters return.

Between keyframes the position follows a smooth spline (the same for everyone)
and the orientation is filled in four ways:

  euler       linear interpolation of yaw-pitch-roll (differences wrapped to ±180°)
  slerp-raw   SLERP between the stored quaternions, without the sign check
  slerp       SLERP after making the signs continuous (short way every time)
  squad       Shoemake's SQUAD: a spline through the same keyframes

Every method hits every keyframe exactly. The differences are in between: how
far the camera turns, how fast, whether its turn rate jumps at a keyframe (a
visible jerk in the footage), and whether the statue stays in the picture.

Usage
-----
    python camera_path_sim.py
    python camera_path_sim.py --methods slerp,squad
    python camera_path_sim.py --fps 30
    python camera_path_sim.py --save camera.gif
    python camera_path_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

# ----------------------------------------------------------------------------
# Quaternion helpers ([w, x, y, z], Hamilton): the same maths as exercises.py


def q_mul(p, q):
    return np.r_[p[0] * q[0] - p[1:] @ q[1:], p[0] * q[1:] + q[0] * p[1:] + np.cross(p[1:], q[1:])]


def q_conj(q):
    return np.r_[q[0], -q[1:]]


def q_to_R(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def R_to_q(R):
    """Shepperd's method, returned with w ≥ 0 (like most libraries)."""
    t = np.trace(R)
    cand = [1 + t, 1 + R[0, 0] - R[1, 1] - R[2, 2], 1 - R[0, 0] + R[1, 1] - R[2, 2], 1 - R[0, 0] - R[1, 1] + R[2, 2]]
    i = int(np.argmax(cand))
    s = 2 * np.sqrt(cand[i])
    q = [
        [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s],
        [(R[2, 1] - R[1, 2]) / s, s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s],
        [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s],
        [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4],
    ][i]
    q = np.array(q)
    return -q if q[0] < 0 else q


def q_log(q):
    """Unit quaternion → 3-vector u with q = exp(u) = (cos|u|, sin|u| û). (u is HALF the rotation vector.)"""
    n = np.linalg.norm(q[1:])
    if n < 1e-12:
        return np.zeros(3)
    return np.arctan2(n, q[0]) * q[1:] / n


def q_exp(u):
    th = np.linalg.norm(u)
    if th < 1e-12:
        return np.r_[1.0, u]
    return np.r_[np.cos(th), np.sin(th) * u / th]


def slerp(q0, q1, s, shortest=True):
    d = q0 @ q1
    if shortest and d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = (1 - s) * q0 + s * q1
        return q / np.linalg.norm(q)
    om = np.arccos(np.clip(d, -1, 1))
    return (np.sin((1 - s) * om) * q0 + np.sin(s * om) * q1) / np.sin(om)


def make_continuous(qs):
    qs = np.array(qs, float)
    for i in range(1, len(qs)):
        if qs[i - 1] @ qs[i] < 0:
            qs[i] = -qs[i]
    return qs


def angle_between(q1, q2):
    return 2 * np.arccos(np.clip(abs(q1 @ q2), 0, 1))


def rot(axis, t):
    c, s = np.cos(t), np.sin(t)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def ypr_to_R(y, p, r):
    return rot("z", y) @ rot("y", p) @ rot("x", r)


def R_to_ypr(R):
    return np.array([np.arctan2(R[1, 0], R[0, 0]), np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0])),
                     np.arctan2(R[2, 1], R[2, 2])])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------
# The shot

SUBJECT = np.array([0.0, 0.0, 1.0])  # the statue's head
KEY_DT = 2.0
# (drone position, Dutch-angle roll in degrees). The camera looks at SUBJECT.
KEYS = [
    ([-8.0, 0.0, 2.0], 0),
    ([-5.0, -6.0, 3.0], 0),
    ([2.0, -7.0, 4.0], 0),
    ([7.0, -1.0, 5.0], 0),    # heading ≈ 172°
    ([5.0, 5.0, 6.0], 0),     # heading ≈ -135°: the path crosses ±180°
    ([0.0, 1.5, 10.0], 0),    # crane shot, looking down at ≈ 80°
    ([-6.0, 4.0, 3.0], 25),   # finish on a tilted Dutch angle
]
DURATION = KEY_DT * (len(KEYS) - 1)
HALF_FOV_H, HALF_FOV_V = np.radians(35), np.radians(24)


def look_at(pos, target, roll_deg=0.0):
    """Camera frame: x forward (optical axis), y left, z up in the image."""
    x = target - pos
    x /= np.linalg.norm(x)
    y = np.cross([0, 0, 1.0], x)
    y /= np.linalg.norm(y)
    z = np.cross(x, y)
    return np.column_stack([x, y, z]) @ rot("x", np.radians(roll_deg))


KEY_POS = np.array([p for p, _ in KEYS])
KEY_R = [look_at(np.array(p), SUBJECT, r) for p, r in KEYS]
KEY_Q = np.array([R_to_q(R) for R in KEY_R])  # w ≥ 0, as a converter stores them


def position(t):
    """Uniform Catmull-Rom spline through the keyframe positions."""
    i = min(int(t // KEY_DT), len(KEYS) - 2)
    h = t / KEY_DT - i
    P = KEY_POS
    p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, len(P) - 1)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * h + (2 * p0 - 5 * p1 + 4 * p2 - p3) * h ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * h ** 3)


def segment(t):
    i = min(int(t // KEY_DT), len(KEYS) - 2)
    return i, t / KEY_DT - i


# ----------------------------------------------------------------------------
# Four ways to fill in the orientation


def make_euler():
    ypr = [R_to_ypr(R) for R in KEY_R]

    def f(t):
        i, h = segment(t)
        a, b = ypr[i], ypr[i + 1]
        return R_to_q(ypr_to_R(*(a + wrap(b - a) * h)))
    return f


def make_slerp(raw):
    Q = KEY_Q if raw else make_continuous(KEY_Q)

    def f(t):
        i, h = segment(t)
        return slerp(Q[i], Q[i + 1], h, shortest=not raw)
    return f


def make_squad():
    Q = make_continuous(KEY_Q)
    S = [Q[0]]
    for i in range(1, len(Q) - 1):
        qi_inv = q_conj(Q[i])
        S.append(q_mul(Q[i], q_exp(-(q_log(q_mul(qi_inv, Q[i + 1])) + q_log(q_mul(qi_inv, Q[i - 1]))) / 4)))
    S.append(Q[-1])
    S = np.array(S)

    def f(t):
        i, h = segment(t)
        # no sign flips inside SQUAD: the keyframes are already continuous
        return slerp(slerp(Q[i], Q[i + 1], h, False), slerp(S[i], S[i + 1], h, False), 2 * h * (1 - h), False)
    return f


MAKERS = {"euler": make_euler, "slerp-raw": lambda: make_slerp(True), "slerp": lambda: make_slerp(False),
          "squad": make_squad}
COLORS = {"euler": "#d9822b", "slerp-raw": "#b3261e", "slerp": "#2457d6", "squad": "#2e9d4a"}


def body_rates(qs, dt):
    """ω_body between consecutive samples: q_{k+1} = q_k ⊗ exp(ω dt / 2)."""
    rel = [q_mul(q_conj(a), b) for a, b in zip(qs[:-1], qs[1:])]
    rel = [r if r[0] >= 0 else -r for r in rel]  # the short way between samples
    return np.array([2 * q_log(r) / dt for r in rel])


def subject_view(q, pos):
    """Where the statue appears: (off-axis angle, image u to the right, image v up), u, v in tan units."""
    d = q_to_R(q).T @ (SUBJECT - pos)
    off = np.arccos(np.clip(d[0] / np.linalg.norm(d), -1, 1))
    if d[0] <= 1e-6:
        return off, np.nan, np.nan
    return off, -d[1] / d[0], d[2] / d[0]


# ----------------------------------------------------------------------------


def run(args):
    dt = 1.0 / args.fps
    times = np.arange(0, DURATION + 1e-9, dt)
    pos = np.array([position(t) for t in times])
    names = [m.strip() for m in args.methods.split(",")]
    key_idx = [int(round(k * KEY_DT / dt)) for k in range(len(KEYS))]

    print(f"Camera move through {len(KEYS)} keyframes, {DURATION:g} s, rendered at {args.fps:g} frames/s.")
    seg_turn = [np.degrees(angle_between(KEY_Q[i], KEY_Q[i + 1])) for i in range(len(KEYS) - 1)]
    dots = [KEY_Q[i] @ KEY_Q[i + 1] for i in range(len(KEYS) - 1)]
    print("Keyframe to keyframe, the camera needs to turn " + ", ".join(f"{a:.0f}°" for a in seg_turn)
          + f" (total {sum(seg_turn):.0f}°).")
    neg = [i for i, d in enumerate(dots) if d < 0]
    if neg:
        print("Stored keyframes with a NEGATIVE dot product (w ≥ 0 convention): "
              + ", ".join(f"{i}→{i + 1} (q·q = {dots[i]:+.2f})" for i in neg))
    print()

    results = {}
    for n in names:
        f = MAKERS[n]()
        qs = np.array([f(t) for t in times])
        w = body_rates(qs, dt)
        speed = np.degrees(np.linalg.norm(w, axis=1))
        jumps = np.degrees(np.linalg.norm(np.diff(w, axis=0), axis=1))  # change of ω between frames
        views = np.array([subject_view(q, p) for q, p in zip(qs, pos)])
        key_err = max(np.degrees(angle_between(qs[k], KEY_Q[j])) for j, k in enumerate(key_idx))
        in_frame = (np.abs(views[:, 1]) <= np.tan(HALF_FOV_H)) & (np.abs(views[:, 2]) <= np.tan(HALF_FOV_V))
        results[n] = dict(q=qs, speed=speed, jump=jumps, view=views, in_frame=in_frame,
                          turned=np.degrees(np.sum(np.linalg.norm(w, axis=1)) * dt), key_err=key_err)

    print(f"  {'':<10}{'turned':>9}{'peak |ω|':>11}{'largest jump':>15}{'statue':>14}{'worst':>10}{'keyframe':>10}")
    print(f"  {'':<10}{'(°)':>9}{'(°/s)':>11}{'in ω (°/s)':>15}{'in frame':>14}{'off-axis':>10}{'error':>10}")
    for n, r in results.items():
        print(f"  {n:<10}{r['turned']:>9.0f}{r['speed'].max():>11.0f}{r['jump'].max():>15.1f}"
              f"{100 * r['in_frame'].mean():>13.0f}%{np.degrees(r['view'][:, 0].max()):>9.0f}°{r['key_err']:>9.4f}°")
    print("\n'largest jump in ω' is the biggest change in turn rate from one frame to the next: a jerk in the footage.")

    if args.headless:
        for n, r in results.items():
            assert r["key_err"] < 1e-3, f"{n} must pass through every keyframe"
        if {"slerp", "slerp-raw", "squad"} <= set(results):
            s, raw, sq = results["slerp"], results["slerp-raw"], results["squad"]
            assert raw["turned"] > s["turned"] + 200, "without the sign check, one segment should go the long way"
            assert raw["in_frame"].mean() < s["in_frame"].mean(), "the long way loses the statue"
            # the lesson text relies on these: SLERP's turn rate jumps at keyframes, SQUAD's does not
            assert sq["jump"].max() < s["jump"].max() / 5, "SQUAD should remove the jumps in turn rate"
            assert s["in_frame"].all() and sq["in_frame"].all(), "SLERP and SQUAD keep the statue in frame"
        return 0

    animate(times, pos, results, args)
    return 0


# ----------------------------------------------------------------------------


def animate(times, pos, results, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    names = list(results)
    fig = plt.figure(figsize=(13.5, 7.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1], hspace=0.6)
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    axW = fig.add_subplot(gs[0, 1])
    axO = fig.add_subplot(gs[1, 1])
    axV = fig.add_subplot(gs[2, 1])
    fig.suptitle("Lesson 1.4: interpolating a camera's orientation between keyframes", fontsize=12, fontweight="bold")

    # --- 3D scene
    ax3.plot(*pos.T, color="#9aa2ad", lw=1, ls="--")
    ax3.plot([0, 0], [0, 0], [0, SUBJECT[2]], color="#4a525c", lw=5)
    ax3.scatter(*SUBJECT, color="#4a525c", s=60)
    for p, R in zip(KEY_POS, KEY_R):
        ax3.quiver(*p, *(R[:, 0] * 1.6), color="#1b1f24", lw=1, arrow_length_ratio=0.25, alpha=0.5)
        ax3.scatter(*p, color="#1b1f24", s=12)
    for k, p in enumerate(KEY_POS):
        ax3.text(*(p + [0, 0, 0.6]), f"K{k}", fontsize=8, color="#4a525c")
    ax3.set_xlim(-9, 9); ax3.set_ylim(-9, 9); ax3.set_zlim(0, 11)
    ax3.set_box_aspect((1, 1, 0.62))
    ax3.view_init(elev=24, azim=-60)
    ax3.set_title("keyframes (black) and each method's camera axis now")
    drone = ax3.scatter([], [], [], color="#1b1f24", s=30)
    arrows = {n: ax3.plot([], [], [], color=COLORS[n], lw=2.4, label=n)[0] for n in names}
    ax3.legend(loc="upper left", fontsize=8)
    clock = ax3.text2D(0.02, 0.02, "", transform=ax3.transAxes, family="monospace")

    # --- time plots
    tw = times[:-1] + (times[1] - times[0]) / 2
    for ax in (axW, axO):
        for k in range(len(KEYS)):
            ax.axvline(k * KEY_DT, color="#c9ced6", lw=1, zorder=0)
        ax.grid(alpha=0.3)
    for n, r in results.items():
        axW.plot(tw, r["speed"], color=COLORS[n], lw=1.5, label=n)
        axO.plot(times, np.degrees(r["view"][:, 0]), color=COLORS[n], lw=1.5)
    axW.set_title("camera turn rate |ω| (°/s): a corner at a keyframe is a jerk")
    axW.set_ylim(0, min(200, max(r["speed"].max() for r in results.values()) * 1.05))
    axW.legend(fontsize=7, ncol=4, loc="upper right")
    axO.axhline(np.degrees(HALF_FOV_V), color="#1b1f24", lw=1, ls=":")
    axO.text(0.1, np.degrees(HALF_FOV_V) + 3, "edge of picture (vertical)", fontsize=7)
    axO.set_title("statue's angle off the camera axis (°)")
    axO.set_xlabel("time (s)")
    cursors = [ax.axvline(0, color="#1b1f24", lw=1, alpha=0.5) for ax in (axW, axO)]

    # --- viewfinder
    tw_h, tw_v = np.tan(HALF_FOV_H), np.tan(HALF_FOV_V)
    axV.add_patch(plt.Rectangle((-tw_h, -tw_v), 2 * tw_h, 2 * tw_v, fill=False, lw=1.5, color="#1b1f24"))
    axV.set_xlim(-tw_h * 1.6, tw_h * 1.6); axV.set_ylim(-tw_v * 1.4, tw_v * 1.4)
    axV.set_aspect("equal"); axV.set_xticks([]); axV.set_yticks([])
    axV.set_title("viewfinder: where the statue appears in each camera's picture")
    trails = {n: axV.plot([], [], color=COLORS[n], lw=1, alpha=0.6)[0] for n in names}
    dots = {n: axV.plot([], [], "o", color=COLORS[n], ms=7)[0] for n in names}

    idx = np.arange(0, len(times), max(1, len(times) // 300))

    def update(k):
        i = idx[k]
        p = pos[i]
        drone._offsets3d = ([p[0]], [p[1]], [p[2]])
        for n in names:
            x = q_to_R(results[n]["q"][i])[:, 0] * 3.2
            arrows[n].set_data_3d([p[0], p[0] + x[0]], [p[1], p[1] + x[1]], [p[2], p[2] + x[2]])
            v = results[n]["view"]
            lo = max(0, i - 25)
            trails[n].set_data(v[lo:i + 1, 1], v[lo:i + 1, 2])
            dots[n].set_data([v[i, 1]], [v[i, 2]])
        clock.set_text(f"t = {times[i]:5.2f} s   segment K{min(int(times[i] // KEY_DT), len(KEYS) - 2)}→"
                       f"K{min(int(times[i] // KEY_DT), len(KEYS) - 2) + 1}")
        for c in cursors:
            c.set_xdata([times[i], times[i]])
        return []

    anim = FuncAnimation(fig, update, frames=len(idx), interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", default="euler,slerp-raw,slerp,squad",
                   help="comma-separated: euler, slerp-raw, slerp, squad")
    p.add_argument("--fps", type=float, default=60.0, help="frames per second of the rendered move")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    args = p.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
