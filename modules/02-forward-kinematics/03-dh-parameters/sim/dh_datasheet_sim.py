"""Lesson 2.3 simulation: build a six-axis arm's digital twin from its datasheet.

A collaborative arm arrives with a Denavit–Hartenberg table in its datasheet: four
numbers per joint, 24 in all. That table IS the arm's forward kinematics:

    0T6(q) = A1(q1) A2(q2) ... A6(q6),   A_i = Rot_z(θ_i) Trans_z(d_i) Trans_x(a_i) Rot_x(α_i)

The table used here is the one Universal Robots publishes for the UR5.

The simulation
  1. walks through the 24 elementary motions that build the arm's frames, one by one;
  2. checks the DH twin against an independent model (turn the arm about each joint
     axis in turn, from its zero pose: a preview of Lesson 2.4);
  3. computes where the tool goes with four ways of misreading the table:
        modified-formula  the rows fed to the modified (Craig) formula Rot_x Trans_x Rot_z Trans_z
        reversed-product  A6 ⋯ A1 instead of A1 ⋯ A6
        a-d-swapped       the a and d columns read the wrong way round
        alpha5-sign       row 5's α = −90° typed as +90°
  4. shows DH's weak spot. Joints 2 and 3 are parallel, 0.425 m apart. If the real joint 3
     is tilted by a tiny angle ε, its DH parameters jump: d ≈ −0.425 / tan ε (hundreds of
     metres for ε = 0.1°), although the tool moves by about a millimetre. That's why
     calibration doesn't fit DH parameters directly.

Usage
-----
    python dh_datasheet_sim.py
    python dh_datasheet_sim.py --pose 30,-60,80,-110,-90,0
    python dh_datasheet_sim.py --save dh.gif
    python dh_datasheet_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

D = np.deg2rad
# The UR5's published standard DH table: rows (θ offset, d, a, α), metres and radians
DH = np.array([
    [0, 0.089159, 0, np.pi / 2],
    [0, 0, -0.425, 0],
    [0, 0, -0.39225, 0],
    [0, 0.10915, 0, np.pi / 2],
    [0, 0.09465, 0, -np.pi / 2],
    [0, 0.0823, 0, 0],
])
BUGS = ["modified-formula", "reversed-product", "a-d-swapped", "alpha5-sign"]
COLORS = {"modified-formula": "#d1242f", "reversed-product": "#8b3fd1", "a-d-swapped": "#d9822b", "alpha5-sign": "#2457d6"}
PROGRAM = [[0, -90, 0, -90, 0, 0], [30, -60, 80, -110, -90, 0], [-40, -100, 110, -100, -90, 30], [0, -90, 0, -90, 0, 0]]


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


def Tz(d):
    T = np.eye(4)
    T[2, 3] = d
    return T


def Tx(a):
    T = np.eye(4)
    T[0, 3] = a
    return T


def A(theta, d, a, alpha):
    return Rz(theta) @ Tz(d) @ Tx(a) @ Rx(alpha)


def frames(q, dh=DH, link=A, reverse=False):
    """All frames 0 … n (4×4 each) for joint angles q (radians)."""
    mats = [link(th + qi, d, a, al) for (th, d, a, al), qi in zip(dh, q)]
    out = [np.eye(4)]
    for M in (mats[::-1] if reverse else mats):
        out.append(out[-1] @ M)
    return out


def tool(q, variant="correct"):
    if variant == "correct":
        return frames(q)[-1]
    if variant == "modified-formula":
        return frames(q, link=lambda th, d, a, al: Rx(al) @ Tx(a) @ Rz(th) @ Tz(d))[-1]
    if variant == "reversed-product":
        return frames(q, reverse=True)[-1]
    if variant == "a-d-swapped":
        return frames(q, dh=DH[:, [0, 2, 1, 3]])[-1]
    if variant == "alpha5-sign":
        dh = DH.copy()
        dh[4, 3] *= -1
        return frames(q, dh=dh)[-1]
    raise ValueError(variant)


def screw_model(q):
    """Independent check: take the arm's zero pose, then turn everything beyond joint i
    about joint i's axis (a fixed line in space), from the last joint to the first."""
    F0 = frames(np.zeros(6))
    T = np.eye(4)
    for i, qi in enumerate(q):
        p, w = F0[i][:3, 3], F0[i][:3, 2]
        K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
        R = np.eye(3) + np.sin(qi) * K + (1 - np.cos(qi)) * K @ K
        E = np.eye(4)
        E[:3, :3], E[:3, 3] = R, (np.eye(3) - R) @ p
        T = T @ E
    return T @ F0[-1]


def dh_step(T_prev, p, u, tol=1e-12):
    """Place the next DH frame (the lesson's exercise 8), with a relative tolerance."""
    x0, z0, o0 = T_prev[:3, 0], T_prev[:3, 2], T_prev[:3, 3]
    u = u / np.linalg.norm(u)
    c = np.cross(z0, u)
    if np.linalg.norm(c) < tol:
        f2 = p + ((o0 - p) @ u) * u
        origin, x = f2, (f2 - o0) / np.linalg.norm(f2 - o0)
    else:
        w = p - o0
        b, d1, d2 = z0 @ u, z0 @ w, u @ w
        f1 = o0 + (d1 - b * d2) / (1 - b * b) * z0
        f2 = p + (b * d1 - d2) / (1 - b * b) * u
        gap = np.linalg.norm(f2 - f1)
        if gap < 1e-9 * max(1.0, np.linalg.norm(f1)):
            origin, x = f1, c / np.linalg.norm(c)
        else:
            origin, x = f2, (f2 - f1) / gap
    theta = np.arctan2(np.cross(x0, x) @ z0, x0 @ x)
    alpha = np.arctan2(np.cross(z0, u) @ x, z0 @ u)
    return theta, (origin - o0) @ z0, (origin - o0) @ x, alpha


def tilted_joint3(eps):
    """Refit row 2 (frame 1 → frame 2) when joint 3's axis is tilted by eps towards joint 2's
    axis, in the plane of both. Also: how far does that tilt move the tool, at the zero pose?"""
    F = frames(np.zeros(6))
    T1 = F[1]
    p, u = F[2][:3, 3], F[2][:3, 2]
    # tilt about the line through o2 along y1 (perpendicular to the plane of the two axes)
    k = T1[:3, 1]
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(eps) * K + (1 - np.cos(eps)) * K @ K
    params = dh_step(T1, p, R @ u)
    # the real arm: everything beyond joint 3 turned by eps about that line
    tip = F[-1][:3, 3]
    moved = p + R @ (tip - p)
    return params, float(np.linalg.norm(moved - tip))


# ----------------------------------------------------------------------------


def run(args):
    pose = D(np.array([float(v) for v in args.pose.split(",")]))
    print("standard DH table (UR5 datasheet):")
    print(f"  {'i':>2s} {'θ (offset)':>11s} {'d (m)':>9s} {'a (m)':>9s} {'α (°)':>7s}")
    for i, (th, d, a, al) in enumerate(DH, 1):
        print(f"  {i:2d} {np.rad2deg(th):9.0f}°  {d:9.5f} {a:9.5f} {np.rad2deg(al):7.0f}")

    T = tool(pose)
    print(f"\npose q = ({', '.join(f'{v:g}' for v in np.rad2deg(pose))})°")
    print(f"  tool at ({T[0, 3]:.4f}, {T[1, 3]:.4f}, {T[2, 3]:.4f}) m, approach axis z6 = ({T[0, 2]:.3f}, {T[1, 2]:.3f}, {T[2, 2]:.3f})")

    rng = np.random.default_rng(args.seed)
    Q = rng.uniform(-np.pi, np.pi, (args.samples, 6))
    check = max(np.abs(tool(q) - screw_model(q)).max() for q in Q)
    print(f"\nDH twin vs. turning the arm about its joint axes, {args.samples} random poses: largest difference {check:.1e}")

    print(f"\nmisreading the table ({args.samples} random poses):")
    print(f"  {'variant':18s} {'mean tool error':>15s} {'worst':>9s}")
    errs = {}
    for v in BUGS:
        e = np.array([np.linalg.norm(tool(q, v)[:3, 3] - tool(q)[:3, 3]) for q in Q])
        errs[v] = e
        print(f"  {v:18s} {1000 * e.mean():12.0f} mm {1000 * e.max():6.0f} mm")

    print("\njoints 2 and 3 are parallel, 0.425 m apart. Tilt the real joint 3 by ε and refit its row:")
    print(f"  {'ε':>8s} {'θ2':>7s} {'d2 (m)':>11s} {'a2 (m)':>8s} {'α2':>7s} {'tool moves':>11s}")
    sweep = []
    for eps_deg in [0.0, 0.01, 0.1, 1.0, -0.1]:
        (th, d, a, al), moved = tilted_joint3(D(eps_deg))
        sweep.append((eps_deg, th, d, a, al, moved))
        a = 0.0 if abs(a) < 5e-7 else a  # print 0.000, not −0.000
        print(f"  {eps_deg:7.2f}° {np.rad2deg(th):6.0f}° {d:11.3f} {a:8.3f} {np.rad2deg(al):6.2f}° {1000 * moved:8.2f} mm")
    print("  (ε = 0 gives θ = 180°, a = +0.425: the datasheet's θ = 0°, a = −0.425 with x₂ flipped. The rules make a ≥ 0.)")

    if args.headless:
        assert check < 1e-9, "the DH twin must match the screw model"
        for v in BUGS:
            assert errs[v].mean() > 0.05, f"{v} should be clearly wrong"
        by = {s[0]: s for s in sweep}
        assert abs(by[0.0][2]) < 1e-9 and abs(by[0.0][3] - 0.425) < 1e-9 and abs(abs(by[0.0][1]) - np.pi) < 1e-9, \
            "untilted: the datasheet's row, with x flipped"
        assert abs(by[0.1][2]) > 200 and abs(by[0.1][3]) < 1e-6, "0.1° tilt: the frame runs off by hundreds of metres"
        assert np.sign(by[0.1][2]) != np.sign(by[-0.1][2]), "and it jumps to the other side when the tilt changes sign"
        assert by[0.1][5] < 0.002, "while the tool moves by about a millimetre"
        return 0

    animate(pose, errs, sweep, args)
    return 0


# ----------------------------------------------------------------------------


def animate(pose, errs, sweep, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.3, 1], hspace=0.45, wspace=0.18, left=0.02, right=0.97, top=0.9, bottom=0.08)
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    axB = fig.add_subplot(gs[0, 1])
    axS = fig.add_subplot(gs[1, 1])
    fig.suptitle("Lesson 2.3: a six-axis arm built from its DH table, 4 numbers per joint", fontsize=12, fontweight="bold")

    # --- bar chart of the misreadings
    means = [1000 * errs[v].mean() for v in BUGS]
    axB.barh(BUGS, means, color=[COLORS[v] for v in BUGS])
    axB.invert_yaxis()
    for i, m in enumerate(means):
        axB.text(m + 15, i, f"{m:.0f} mm", va="center", fontsize=8)
    axB.set_xlim(0, max(means) * 1.25)
    axB.set_xlabel("mean tool position error (mm)")
    axB.set_title("misreading the table: the arm is 0.85 m long, so these are huge")
    axB.grid(alpha=0.3, axis="x")

    # --- sensitivity of the DH parameters to a tiny tilt
    eps = np.logspace(-3, 0.5, 60)
    dvals, moved = [], []
    for e in eps:
        (th, d, a, al), m = tilted_joint3(D(e))
        dvals.append(abs(d))
        moved.append(1000 * m)
    axS.loglog(eps, dvals, color="#d1242f", lw=2, label="|d₂| of the refitted DH row (m)")
    axS.loglog(eps, moved, color="#1f883d", lw=2, label="how far the tool really moves (mm)")
    axS.axvline(0.1, color="#9aa2ad", ls=":", lw=1)
    (_, d01, _, _), m01 = tilted_joint3(D(0.1))
    axS.text(0.11, 3e3, f"0.1°: |d₂| = {abs(d01):.1f} m\ntool: {1000 * m01:.1f} mm", fontsize=8, color="#4a525c")
    axS.set_xlabel("tilt of joint 3's axis, ε (degrees)")
    axS.set_title("DH's weak spot: nearly parallel axes")
    axS.legend(fontsize=7.5, loc="center left")
    axS.grid(alpha=0.3, which="both")

    # --- the 3D view
    elem = []  # (label, 4×4 elementary transform, row, kind) for each of the 24 steps
    for i, (th, d, a, al) in enumerate(DH):
        t = th + pose[i]
        elem += [(f"Rot_z(θ{i + 1} = {np.rad2deg(t):.0f}°)", ("Rz", t), i), (f"Trans_z(d{i + 1} = {d:.3f})", ("Tz", d), i),
                 (f"Trans_x(a{i + 1} = {a:.3f})", ("Tx", a), i), (f"Rot_x(α{i + 1} = {np.rad2deg(al):.0f}°)", ("Rx", al), i)]
    mk = {"Rz": Rz, "Tz": Tz, "Tx": Tx, "Rx": Rx}
    sub = 6
    seq = [("build", k, (j + 1) / sub) for k in range(len(elem)) for j in range(sub)]
    moves = []
    for qa, qb in zip(PROGRAM[:-1], PROGRAM[1:]):
        for s in np.linspace(0, 1, 36):
            moves.append(D(np.array(qa) + s * (np.array(qb) - np.array(qa))))
    seq += [("move", k, 1.0) for k in range(len(moves))]

    def draw_frame(T, size=0.08, alpha=1.0, lw=2):
        o = T[:3, 3]
        for j, c in enumerate(("#d63b3b", "#2e9d4a", "#2f6fd6")):
            e = o + size * T[:3, j]
            ax.plot(*np.array([o, e]).T, color=c, lw=lw, alpha=alpha)

    def draw_arm(F, color="#4a525c", lw=5, alpha=1.0, ls="-"):
        pts = [F[0][:3, 3]]
        for i in range(1, len(F)):
            d = DH[i - 1, 1] if i - 1 < len(DH) else 0
            pts += [F[i - 1][:3, 3] + d * F[i - 1][:3, 2], F[i][:3, 3]]
        P = np.array(pts)
        ax.plot(*P.T, color=color, lw=lw, alpha=alpha, ls=ls, solid_capstyle="round")

    trace = []

    def setup():
        ax.cla()
        ax.set_xlim(-0.7, 0.7); ax.set_ylim(-0.7, 0.7); ax.set_zlim(-0.2, 1.1)
        ax.set_box_aspect((1.4, 1.4, 1.3))
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.view_init(elev=22, azim=-60)
        g = np.linspace(-0.6, 0.6, 7)
        for v in g:
            ax.plot([v, v], [-0.6, 0.6], [0, 0], color="#e6e9ee", lw=0.6)
            ax.plot([-0.6, 0.6], [v, v], [0, 0], color="#e6e9ee", lw=0.6)

    def update(n):
        phase, k, s = seq[n]
        setup()
        if phase == "build":
            T = np.eye(4)
            walk = [T[:3, 3]]
            for kk in range(k):
                kind, val = elem[kk][1]
                T = T @ mk[kind](val)
                walk.append(T[:3, 3])
            kind, val = elem[k][1]
            Tm = T @ mk[kind](s * val)
            walk.append(Tm[:3, 3])
            ax.plot(*np.array(walk).T, color="#d9822b", lw=3, solid_capstyle="round")  # the path walked so far
            F = frames(pose)
            row = elem[k][2]
            for i in range(row + 1):
                draw_frame(F[i], size=0.08, lw=1.8)
                ax.text(*(F[i][:3, 3] + [0, 0, 0.035]), f"{{{i}}}", fontsize=8, color="#4a525c")
            draw_frame(Tm, size=0.15, lw=3.5)
            ax.set_title(f"building frame {row + 1} from frame {row}:  step {k % 4 + 1} of 4\n{elem[k][0]}", fontsize=10)
            if k == len(elem) - 1 and s == 1.0:
                trace.clear()
        else:
            q = moves[k]
            F = frames(q)
            draw_arm(F)
            for T in F:
                draw_frame(T, size=0.07, lw=1.6)
            Fbad = frames(q, link=lambda th, d, a, al: Rx(al) @ Tx(a) @ Rz(th) @ Tz(d))
            draw_arm(Fbad, color=COLORS["modified-formula"], lw=2, alpha=0.6, ls="--")
            trace.append(F[-1][:3, 3])
            ax.plot(*np.array(trace).T, color="#2457d6", lw=1.2)
            ax.set_title("the twin replays a program (grey).  Dashed red: the same table fed\n"
                         f"to the modified-DH formula.  q = ({', '.join(f'{v:.0f}' for v in np.rad2deg(q))})°", fontsize=10)
        return []

    anim = FuncAnimation(fig, update, frames=len(seq), interval=45, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=22))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pose", default="30,-60,80,-110,-90,0", help="joint angles in degrees for the build animation")
    p.add_argument("--samples", type=int, default=500)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
