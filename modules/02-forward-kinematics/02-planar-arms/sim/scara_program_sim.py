"""Lesson 2.2 simulation: a SCARA robot replays a taught pick-and-place program.

Seen from above, a SCARA arm is a planar 3R chain: upper arm (0.35 m), forearm
(0.30 m), and a wrist joint that turns a gripper whose suction cup sits 0.06 m off
the wrist axis. Its vertical axis only moves the cup up and down, so the cup's
position on the table is pure planar forward kinematics:

    T_base_cup = Rot(θ1) Trans(l1) · Rot(θ2) Trans(l2) · Rot(θ3) Trans(l3)

An operator taught the program by jogging the arm to each pick and place spot and
saving the joint angles. The robot's controller replays the angles. Our job is the
"digital twin": compute, from the joint angles alone, where the cup will be. Every
bug below is one students (and production code) really make:

  correct           the chain above
  absolute-angles   treats each θ_i as the link's angle from the base, not from the previous link
  degrees           the program stores degrees; the code hands them straight to cos and sin
  wrong-order       each link as Trans(l) · Rot(θ) instead of Rot(θ) · Trans(l)
  no-tool           forgets the suction cup's 6 cm offset
  joint1-offset     joint 1's encoder zero is off by 0.5°: small, realistic, and it grows with reach

Then it plays the program the way the controller does: every move is a straight line
in JOINT space. The cup's path in the world is a curve, and a camera post placed
beside the straight line between two stations is hit by the real move.

Usage
-----
    python scara_program_sim.py
    python scara_program_sim.py --variants correct,joint1-offset --offset 0.1
    python scara_program_sim.py --save scara.gif
    python scara_program_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

D = np.deg2rad
L = np.array([0.35, 0.30, 0.06])
LIMITS = np.array([[-130, 130], [-145, 145], [-360, 360]])  # degrees

# The taught program: (name, θ1, θ2, θ3) in degrees, as saved by the teach pendant
PROGRAM = [
    ("pick 1", -70, 80, 0),
    ("bin A", 40, 60, -20),
    ("pick 2", -55, 55, 10),
    ("bin B", 75, 45, 0),
    ("pick 3", -85, 100, -15),
    ("bin C", 110, 30, 20),
]
VARIANTS = ["correct", "absolute-angles", "degrees", "wrong-order", "no-tool", "joint1-offset"]
COLORS = {"correct": "#1f883d", "absolute-angles": "#d1242f", "degrees": "#8b3fd1", "wrong-order": "#d9822b",
          "no-tool": "#2457d6", "joint1-offset": "#bf8700"}


def rot(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def trans(x):
    return np.array([[1, 0, x], [0, 1, 0], [0, 0, 1.0]])


def fk(q_rad, lengths=L, wrong_order=False):
    """All frames of the chain: list of 3×3 poses, base first, cup last."""
    T = np.eye(3)
    out = [T]
    for qi, li in zip(q_rad, lengths):
        T = T @ (trans(li) @ rot(qi) if wrong_order else rot(qi) @ trans(li))
        out.append(T)
    return out


def cup(q_deg, variant="correct", offset_deg=0.5):
    q = D(np.asarray(q_deg, float))
    if variant == "correct":
        return fk(q)[-1][:2, 2]
    if variant == "absolute-angles":
        return np.array([np.sum(L * np.cos(q)), np.sum(L * np.sin(q))])
    if variant == "degrees":
        return fk(np.asarray(q_deg, float))[-1][:2, 2]
    if variant == "wrong-order":
        return fk(q, wrong_order=True)[-1][:2, 2]
    if variant == "no-tool":
        return fk(q, lengths=L * [1, 1, 0])[-1][:2, 2]
    if variant == "joint1-offset":
        return fk(q + D([offset_deg, 0, 0]))[-1][:2, 2]
    raise ValueError(variant)


def joint_move(qa, qb, steps):
    s = np.linspace(0, 1, steps)
    return np.asarray(qa, float) + s[:, None] * (np.asarray(qb, float) - np.asarray(qa, float))


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab), 0, 1)
    return float(np.linalg.norm(p - (a + t * ab)))


def make_post(qa, qb):
    """A camera post beside the straight line from station a to station b: centred where
    the real (joint-space) move bulges furthest from that line, with a radius that leaves
    the straight line clear."""
    path = np.array([cup(q) for q in joint_move(qa, qb, 400)])
    a, b = path[0], path[-1]
    dev = np.array([seg_dist(p, a, b) for p in path])
    k = int(np.argmax(dev))
    ab = b - a
    foot = a + np.clip((path[k] - a) @ ab / (ab @ ab), 0, 1) * ab
    centre = path[k] + 0.3 * (foot - path[k])  # 30 % of the way from the bulge towards the line
    return centre, 0.4 * dev[k], dev[k]


# ----------------------------------------------------------------------------


def run(args):
    names = [v.strip() for v in args.variants.split(",")]
    qs = np.array([w[1:] for w in PROGRAM], float)
    truth = np.array([cup(q) for q in qs])
    print(f"SCARA: l1 = {L[0]} m, l2 = {L[1]} m, cup offset = {L[2]} m;  {len(PROGRAM)} taught stations\n")
    print(f"{'variant':18s} {'mean error':>11s} {'worst':>9s}")
    results = {}
    for v in names:
        est = np.array([cup(q, v, args.offset) for q in qs])
        err = np.linalg.norm(est - truth, axis=1)
        results[v] = dict(est=est, err=err)
        print(f"{v:18s} {1000 * err.mean():9.1f} mm {1000 * err.max():6.1f} mm")

    reach = np.linalg.norm(truth, axis=1)
    if "joint1-offset" in results:
        print(f"\njoint1-offset: error / reach = {np.mean(results['joint1-offset']['err'] / reach) * 1000:.2f} mm per metre "
              f"(the lever arm: {np.radians(args.offset) * 1000:.2f} mm per metre for {args.offset:g}°)")

    # joint-space moves
    moves = [(i, i + 1) for i in range(len(PROGRAM) - 1)]
    devs = []
    print("\nevery move is a straight line in joint space; the cup's path is not:")
    for i, j in moves:
        path = np.array([cup(q) for q in joint_move(qs[i], qs[j], 400)])
        dev = max(seg_dist(p, path[0], path[-1]) for p in path)
        devs.append(dev)
        print(f"  {PROGRAM[i][0]:>7s} -> {PROGRAM[j][0]:<7s} chord {np.linalg.norm(path[-1] - path[0]):.3f} m, "
              f"bulges {1000 * dev:5.0f} mm off it")
    post_c, post_r, post_dev = make_post(qs[0], qs[1])
    path01 = np.array([cup(q) for q in joint_move(qs[0], qs[1], 400)])
    clear_line = seg_dist(post_c, truth[0], truth[1])
    clear_move = np.min(np.linalg.norm(path01 - post_c, axis=1))
    hit = clear_move < post_r
    print(f"\ncamera post (radius {1000 * post_r:.0f} mm) beside the pick 1 -> bin A line:")
    print(f"  straight line clears its centre by {1000 * clear_line:.0f} mm -> {'clear' if clear_line > post_r else 'HIT'}")
    print(f"  joint-space move passes {1000 * clear_move:.0f} mm from its centre -> {'HIT' if hit else 'clear'}")

    # workspace with joint limits
    rng = np.random.default_rng(args.seed)
    samp = rng.uniform(LIMITS[:, 0], LIMITS[:, 1], size=(30000, 3))
    ws = np.array([cup(q) for q in samp])
    inside = np.all((qs >= LIMITS[:, 0]) & (qs <= LIMITS[:, 1]), axis=1)
    print(f"\nworkspace with joint limits: {len(ws)} random joint vectors; furthest {np.linalg.norm(ws, axis=1).max():.3f} m "
          f"(reach {L.sum():.2f} m). All stations within joint limits: {bool(inside.all())}")

    if args.headless:
        if "correct" in results:
            assert results["correct"]["err"].max() < 1e-12
        if "no-tool" in results:
            assert np.allclose(results["no-tool"]["err"], L[2]), "forgetting the tool is off by exactly its length"
        for bug in ("absolute-angles", "degrees", "wrong-order"):
            if bug in results:
                assert results[bug]["err"].mean() > 0.05, f"{bug} should be clearly wrong"
        if "joint1-offset" in results:
            # a base rotation by δ moves the cup along an arc of its radius: chord 2 r sin(δ/2)
            np.testing.assert_allclose(results["joint1-offset"]["err"], 2 * reach * np.sin(D(args.offset) / 2), rtol=1e-9)
        assert clear_line > post_r and hit, "the post must catch the joint move but not the straight line"
        assert min(devs) > 0.005, "every move should bend"
        assert inside.all()
        assert abs(np.linalg.norm(ws, axis=1).max() - L.sum()) < 0.02 * L.sum()
        return 0

    animate(qs, truth, results, (post_c, post_r), ws, args)
    return 0


# ----------------------------------------------------------------------------


def animate(qs, truth, results, post, ws, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle

    plt.rcParams.update({"font.size": 9})
    names = list(results)
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.42, wspace=0.2, left=0.04, right=0.97, top=0.9, bottom=0.08)
    ax = fig.add_subplot(gs[:, 0])
    axW = fig.add_subplot(gs[0, 1])
    axB = fig.add_subplot(gs[1, 1])
    fig.suptitle("Lesson 2.2: a SCARA replays its program. Where does the suction cup really go?", fontsize=12, fontweight="bold")

    R = L.sum()
    for a in (ax, axW):
        a.set_aspect("equal")
        a.add_patch(Circle((0, 0), R, fill=False, ls="--", color="#9aa2ad", lw=0.8))
    ax.set_xlim(-0.55, 0.8); ax.set_ylim(-0.75, 0.8)
    ax.add_patch(Circle(post[0], post[1], color="#d1242f", alpha=0.25))
    ax.text(*post[0], "camera\npost", ha="center", va="center", fontsize=7.5, color="#d1242f")
    from matplotlib.patches import Rectangle
    ys = truth[[0, 2, 4], 1]
    ax.add_patch(Rectangle((0.2, ys.mean() - 0.04), 0.55, 0.08, color="#e6e9ee", zorder=0))
    ax.text(0.74, ys.mean() - 0.07, "conveyor", ha="right", fontsize=7.5, color="#6e7781")
    label_off = {"pick 1": (0, 12), "pick 2": (6, -14), "pick 3": (-10, -14)}
    for (nm, *_), p in zip(PROGRAM, truth):
        ax.plot(*p, "s", color="#1b1f24", ms=7, mfc="none")
        ax.annotate(nm, p, xytext=label_off.get(nm, (8, -12)), textcoords="offset points", fontsize=8,
                    ha="center" if nm in label_off else "left")
    for i in range(len(qs) - 1):
        path = np.array([cup(q) for q in joint_move(qs[i], qs[i + 1], 120)])
        ax.plot(*path.T, color="#6d8fd8", lw=1, alpha=0.45)
    ax.plot(*np.array([truth[0], truth[1]]).T, ls=":", color="#1b1f24", lw=1)
    for n in names:
        if n == "correct":
            continue
        e = results[n]["est"]
        ax.plot(e[:, 0], e[:, 1], "o", color=COLORS[n], ms=5, alpha=0.85, label=f"{n}")
    ax.legend(loc="lower left", fontsize=7.5, title="where each bug thinks the cup is", title_fontsize=7.5)
    ax.plot(0, 0, "^", ms=12, color="#9aa2ad")
    arm, = ax.plot([], [], "-o", color="#4a525c", lw=5, ms=6, mfc="white", solid_capstyle="round")
    trace, = ax.plot([], [], color="#2457d6", lw=1.5)
    info = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", family="monospace", fontsize=8.5)
    ax.set_title("top view: joint-space moves (blue) bend; the dotted line is the straight path")

    axW.plot(ws[:, 0], ws[:, 1], ",", color="#6d8fd8", alpha=0.35)
    axW.plot(*truth.T, "s", color="#1b1f24", ms=5, mfc="none")
    axW.set_xlim(-0.8, 0.8); axW.set_ylim(-0.8, 0.8)
    axW.set_title("workspace with joint limits (30 000 random joint vectors)")

    means = [max(1000 * results[n]["err"].mean(), 0.1) for n in names]
    axB.barh(names, means, color=[COLORS[n] for n in names])
    axB.set_xscale("log")
    axB.invert_yaxis()
    for i, m in enumerate(means):
        axB.text(m * 1.15, i, "exact (0 mm)" if m <= 0.1 else f"{m:.0f} mm" if m >= 10 else f"{m:.1f} mm", va="center", fontsize=8)
    axB.set_xlim(0.1, max(means) * 10)
    axB.set_xlabel("mm")
    axB.set_title("mean distance from the true cup position (log scale)")
    axB.grid(alpha=0.3, axis="x")

    steps = 40
    seq = []
    order = list(range(len(qs))) + [0]
    for i, j in zip(order[:-1], order[1:]):
        seq += [(i, j, q) for q in joint_move(qs[i], qs[j], steps)]
    pts_hist = []

    def update(k):
        i, j, q = seq[k]
        frames = fk(D(q))
        P = np.array([F[:2, 2] for F in frames])
        arm.set_data(P[:, 0], P[:, 1])
        if k % steps == 0:
            pts_hist.clear()
        pts_hist.append(P[-1])
        trace.set_data(*np.array(pts_hist).T)
        info.set_text(f"{PROGRAM[i][0]} -> {PROGRAM[j][0]}\nθ = ({q[0]:6.1f}°, {q[1]:6.1f}°, {q[2]:6.1f}°)")
        return []

    anim = FuncAnimation(fig, update, frames=len(seq), interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--offset", type=float, default=0.5, help="joint-1 encoder zero error in degrees (joint1-offset)")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
