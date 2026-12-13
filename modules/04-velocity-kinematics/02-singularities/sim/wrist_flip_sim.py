"""Lesson 4.2 simulation: the six-axis arm's singularities, and the wrist flip.

A six-axis arm is singular wherever det J = 0. For this arm (Lessons 2.3 to 4.1) the
determinant factors into three pieces, one for each kind of singularity:

    det J = −a2 a3 · sin θ3 · sin θ5 · (a2 cos θ2 + a3 cos(θ2+θ3) + d5 sin(θ2+θ3+θ4))
                     elbow     wrist          shoulder

The one met most often in practice is the WRIST singularity, θ5 = 0, where axes 4 and 6 line
up. A straight-line move that passes close to it makes joints 4 and 6 spin half a turn in
opposite directions in a fraction of a second: the "wrist flip".

This sim:

  1. checks the factored determinant against det J at random configurations, and at each kind
     of singularity prints the tool motion that is lost and the joint motion that does nothing;
  2. drives the gripper along a 30 cm straight line at 250 mm/s with a fixed orientation,
     passing ever closer to the wrist singularity: peak joint speeds, and how much slower the
     move must run to keep every joint under 180°/s;
  3. compares three ways to get through the closest pass: exact IK, the same move slowed
     down, and adaptive damped least squares at full speed;
  4. follows the manipulability and the velocity ellipsoid along the move.

Usage
-----
    python wrist_flip_sim.py
    python wrist_flip_sim.py --speed 0.5
    python wrist_flip_sim.py --save wrist_flip.gif
    python wrist_flip_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

D = np.deg2rad
DH = np.array([
    [0, 0.089159, 0, np.pi / 2],
    [0, 0, -0.425, 0],
    [0, 0, -0.39225, 0],
    [0, 0.10915, 0, np.pi / 2],
    [0, 0.09465, 0, -np.pi / 2],
    [0, 0.0823, 0, 0],
])
A2, A3, D5 = -0.425, -0.39225, 0.09465
TOOL = np.eye(4)
TOOL[2, 3] = 0.15
DT = 0.002
JOINT_LIMIT = D(180)  # °/s, a typical joint speed limit
Q_SING = D(np.array([10, -80, 100, -110, 0, 30.0]))  # a wrist-singular configuration (θ5 = 0)


# ----------------------------------------------------------------------------- kinematics
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def dh_A(th, d, a, al):
    ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


def frames(q):
    F = [np.eye(4)]
    for (th, d, a, al), qi in zip(DH, q):
        F.append(F[-1] @ dh_A(th + qi, d, a, al))
    return F


def fk(q):
    return frames(q)[-1] @ TOOL


def jacobian(q):
    """Geometric Jacobian (rows ω; v) at the gripper tip."""
    F = frames(q)
    p = (F[-1] @ TOOL)[:3, 3]
    return np.array([np.r_[F[i][:3, 2], np.cross(F[i][:3, 2], p - F[i][:3, 3])] for i in range(6)]).T


def det_factored(q):
    return -A2 * A3 * np.sin(q[2]) * np.sin(q[4]) * (A2 * np.cos(q[1]) + A3 * np.cos(q[1] + q[2]) + D5 * np.sin(q[1] + q[2] + q[3]))


def vee(K):
    return np.array([K[2, 1], K[0, 2], K[1, 0]])


def rot_log(R):
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    return np.zeros(3) if th < 1e-12 else vee(R - R.T) / (2 * np.sin(th)) * th


def rodrigues(k, t):
    K = skew(k / np.linalg.norm(k))
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def pose_error(T, Td):
    return np.r_[rot_log(Td[:3, :3] @ T[:3, :3].T), Td[:3, 3] - T[:3, 3]]


def ik_track(Td, q):
    """Newton from the previous solution: stays on the same branch."""
    for _ in range(50):
        e = pose_error(fk(q), Td)
        if np.linalg.norm(e) < 1e-12:
            break
        q = q + np.linalg.lstsq(jacobian(q), e, rcond=None)[0]
    return q


def points(q):
    F = frames(q)
    return np.array([f[:3, 3] for f in F] + [(F[-1] @ TOOL)[:3, 3]])


# ----------------------------------------------------------------------------- the move
def line_move(alpha, speed, length=0.30):
    """Desired poses: a straight sideways line (around the base) through the singular pose's
    position, with the gripper's orientation held fixed but tilted by `alpha` away from the
    singular one. With alpha = 0 the line runs straight through θ5 = 0."""
    T0 = fk(Q_SING)
    p0 = T0[:3, 3]
    d = np.array([-p0[1], p0[0], 0.0])
    d /= np.linalg.norm(d)
    # tilt about the axis whose rotation changes θ5 fastest (row 5 of J⁻¹, just off the singularity)
    k = np.linalg.inv(jacobian(Q_SING + np.r_[0, 0, 0, 0, 1e-3, 0]))[4, :3]
    R = rodrigues(k, alpha) @ T0[:3, :3]
    T = 1.5 * length / speed  # cubic profile: peak speed = 1.5 × average
    t = np.arange(0, T + 1e-12, DT)
    s = t / T
    # a smooth (cubic) speed profile along the line
    along = (3 * s ** 2 - 2 * s ** 3 - 0.5) * length
    poses = []
    for a in along:
        Td = np.eye(4)
        Td[:3, :3] = R
        Td[:3, 3] = T0[:3, 3] + a * d
        poses.append(Td)
    return t, poses, d


def exact_ik(poses):
    q = ik_track(poses[0], D(np.array([-2, -56, 81, -196, 12, 111.0])))  # the θ5 > 0 branch
    Q = [q]
    for Td in poses[1:]:
        Q.append(ik_track(Td, Q[-1]))
    return np.array(Q)


def dls_track(poses, q0, kp=50.0, eps=0.06, lam_max=0.08):
    """Resolved-rate control along the poses with adaptive damping; returns joints and errors."""
    q = q0.copy()
    Q, ep, er = [q.copy()], [0.0], [0.0]
    for k in range(1, len(poses)):
        Td0, Td1 = poses[k - 1], poses[k]
        V = pose_error(Td0, Td1) / DT + kp * pose_error(fk(q), Td0)
        J = jacobian(q)
        smin = np.linalg.svd(J, compute_uv=False)[-1]
        lam = 0.0 if smin >= eps else lam_max * np.sqrt(1 - (smin / eps) ** 2)
        qd = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), V)
        q = q + qd * DT
        e = pose_error(fk(q), Td1)
        Q.append(q.copy()); ep.append(np.linalg.norm(e[3:])); er.append(np.linalg.norm(e[:3]))
    return np.array(Q), np.array(ep), np.array(er)


# ----------------------------------------------------------------------------


def run(args):
    rng = np.random.default_rng(args.seed)

    # 1. the factored determinant -------------------------------------------------
    worst = max(abs(np.linalg.det(jacobian(q)) - det_factored(q)) for q in rng.uniform(-np.pi, np.pi, (500, 6)))
    print("1. det J = −a2 a3 · sin θ3 · sin θ5 · (a2 c2 + a3 c23 + d5 s234)")
    print(f"   against the numerical determinant at 500 random configurations: largest difference {worst:.1e}")
    q2, q3 = D(-90.0), D(10.0)
    q4 = np.arcsin(-(A2 * np.cos(q2) + A3 * np.cos(q2 + q3)) / D5) - q2 - q3
    examples = {
        "elbow (θ3 = 0)": D(np.array([10, -80, 0, -110, 60, 30.0])),
        "wrist (θ5 = 0)": Q_SING,
        "shoulder (wrist centre over the base axis)": np.array([D(10), q2, q3, q4, D(60), D(30)]),
    }
    lost = {}
    for name, q in examples.items():
        U, s, Vt = np.linalg.svd(jacobian(q))
        lost[name] = (s, U[:, -1], Vt[-1])
        print(f"   {name}: σ_min = {s[-1]:.1e}; lost tool motion (ω; v) = ({', '.join(f'{x:5.2f}' for x in U[:, -1])}); "
              f"null joint motion = ({', '.join(f'{x:5.2f}' for x in Vt[-1])})")

    # 2. closer and closer to the wrist singularity -----------------------------------
    print(f"\n2. a 30 cm straight line at {1000 * args.speed:.0f} mm/s (peak), fixed orientation tilted α from the singular one:")
    print(f"   {'α':>6s} {'min |θ5|':>9s} {'peak q̇4':>10s} {'peak q̇6':>10s} {'Δθ4 in the pass':>16s} {'slow down by':>13s}")
    table, runs = [], {}
    for a in args.alphas:
        t, poses, d = line_move(D(a), args.speed)
        Q = exact_ik(poses)
        qd = np.gradient(Q, DT, axis=0)
        peak = np.abs(qd).max(axis=0)
        k = int(np.argmin(np.abs(np.sin(Q[:, 4]))))
        win = slice(max(0, k - 50), k + 50)  # ±0.1 s around the closest pass
        swing = np.ptp(Q[win, 3])
        slow = max(1.0, peak.max() / JOINT_LIMIT)
        table.append((a, np.degrees(np.abs(Q[k, 4])), np.degrees(peak[3]), np.degrees(peak[5]), np.degrees(swing), slow))
        runs[a] = dict(t=t, Q=Q, qd=qd, poses=poses)
        print(f"   {a:5.1f}° {np.degrees(abs(Q[k, 4])):8.2f}° {np.degrees(peak[3]):8.0f}°/s {np.degrees(peak[5]):8.0f}°/s "
              f"{np.degrees(swing):14.0f}° {slow:12.1f}×")
    print("   (peak q̇4 grows like 1/α, and joints 4 and 6 turn in opposite directions: the wrist flips over)")

    # 3. three ways through the closest pass --------------------------------------------
    a = args.alphas[-1]
    r = runs[a]
    t, poses, Q = r["t"], r["poses"], r["Q"]
    slow = table[-1][5]
    Qd, ep, er = dls_track(poses, Q[0])
    qd_dls = np.gradient(Qd, DT, axis=0)
    print(f"\n3. through the closest pass (α = {a}°):")
    print(f"   exact IK at full speed:      fastest joint {np.degrees(np.abs(r['qd']).max()):6.0f}°/s, on the path")
    print(f"   exact IK slowed {slow:4.1f}×:       fastest joint {np.degrees(np.abs(r['qd']).max() / slow):6.0f}°/s, on the path, "
          f"move takes {t[-1] * slow:.1f} s instead of {t[-1]:.1f} s")
    print(f"   adaptive DLS at full speed:  fastest joint {np.degrees(np.abs(qd_dls).max()):6.0f}°/s, "
          f"off the path by up to {1000 * ep.max():.1f} mm and {np.degrees(er.max()):.1f}°")

    # 4. manipulability along the move -------------------------------------------------
    r1 = runs[args.alphas[0]]
    w = np.array([np.sqrt(abs(np.linalg.det(jacobian(q) @ jacobian(q).T))) for q in Q])
    smin = np.array([np.linalg.svd(jacobian(q), compute_uv=False)[-1] for q in Q])
    w1 = np.array([np.sqrt(abs(np.linalg.det(jacobian(q) @ jacobian(q).T))) for q in r1["Q"]])
    print(f"\n4. along the α = {a}° move, manipulability w = √det(JJᵀ) falls from {w[0]:.2e} to {w.min():.2e} "
          f"({w.min() / w[0]:.1%}), σ_min from {smin[0]:.3f} to {smin.min():.4f}")
    print(f"   along the α = {args.alphas[0]}° move it only falls to {w1.min() / w1[0]:.0%}: w collapses only very close to θ5 = 0")

    if args.headless:
        assert worst < 1e-12
        assert all(s[-1] < 1e-9 for s, _, _ in lost.values())
        peaks = [row[2] for row in table]
        assert all(b > a_ for a_, b in zip(peaks, peaks[1:])), "closer passes need faster wrists"
        assert peaks[-1] > 10 * 180, "the closest pass should exceed the joint limit"
        assert table[-1][4] > 120, "the wrist should flip by well over 90°"
        assert table[-1][5] > 3
        assert np.degrees(np.abs(qd_dls).max()) < np.degrees(np.abs(r["qd"]).max()) / 3
        assert ep.max() > 1e-4, "damping pays with a path error"
        assert w.min() < 0.1 * w[0]
        return 0

    animate(dict(runs=runs, alphas=args.alphas, table=table, ep=ep, er=er, qd_dls=qd_dls, w=w, smin=smin), args)
    return 0


# ----------------------------------------------------------------------------


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.18, left=0.03, right=0.97, top=0.9, bottom=0.08, width_ratios=[1, 1.15])
    axA = fig.add_subplot(gs[:, 0], projection="3d")
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 1])
    axD = fig.add_subplot(gs[2, 1])
    fig.suptitle("Lesson 4.2: passing a wrist singularity", fontsize=12, fontweight="bold")

    a = d["alphas"][-1]
    r = d["runs"][a]
    Q, t = r["Q"], r["t"]
    axA.set_title(f"a straight line {a}° from the wrist singularity: the wrist flips")
    P0 = np.array([p[:3, 3] for p in r["poses"]])
    c = P0.mean(axis=0) / 2  # halfway between the base and the line
    axA.set_xlim(c[0] - 0.42, c[0] + 0.42); axA.set_ylim(c[1] - 0.42, c[1] + 0.42); axA.set_zlim(0, 0.84)
    axA.set_box_aspect((1, 1, 1))
    axA.view_init(elev=20, azim=-35)
    axA.plot(*P0.T, color="#1f883d", lw=1.5, ls="--")
    arm, = axA.plot([], [], [], "-o", color="#4a525c", lw=4, ms=4, mfc="white")
    tool, = axA.plot([], [], [], color="#d1242f", lw=3)
    info = axA.text2D(0.02, 0.95, "", transform=axA.transAxes, family="monospace", fontsize=8.5)

    cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(d["alphas"])))
    for al, cc in zip(d["alphas"], cols):
        rr = d["runs"][al]
        axB.semilogy(rr["t"], np.degrees(np.abs(rr["qd"][:, 3])) + 1e-3, color=cc, label=f"α = {al}°")
    axB.axhline(180, color="#d1242f", ls="--", lw=1)
    axB.set_ylabel("|q̇4| (°/s)"); axB.set_ylim(1, None)
    axB.set_title("joint 4's speed on lines closer and closer to the singularity")
    axB.legend(fontsize=7, ncol=3, loc="upper left"); axB.grid(alpha=0.3, which="both")

    axC.plot(t, np.degrees(Q[:, 3]), color="#2457d6", label="θ4")
    axC.plot(t, np.degrees(Q[:, 5]), color="#d9822b", label="θ6")
    axC.plot(t, np.degrees(Q[:, 4]), color="#8b3fd1", label="θ5")
    marker = axC.axvline(0, color="#4a525c", lw=0.8)
    axC.set_ylabel("°"); axC.set_title("joints 4 and 6 swing half a turn in opposite directions as θ5 nears 0")
    axC.legend(fontsize=7.5, ncol=3, loc="lower left"); axC.grid(alpha=0.3)

    axD.semilogy(t, d["w"] / d["w"][0], color="#2457d6", label="manipulability w / w₀")
    axD.semilogy(t, np.degrees(np.abs(r["qd"]).max(axis=1)) / 180, color="#d1242f", label="fastest joint / 180°/s, exact IK")
    axD.semilogy(t, np.degrees(np.abs(d["qd_dls"]).max(axis=1)) / 180, color="#1f883d", label="fastest joint / 180°/s, adaptive DLS")
    axD.axhline(1, color="#9aa2ad", lw=0.8)
    axD.set_xlabel("time (s)"); axD.set_title("the ellipsoid flattens; exact IK pays in speed, DLS in path error")
    axD.legend(fontsize=7, loc="lower left"); axD.grid(alpha=0.3, which="both")

    frames_ = list(range(0, len(Q), 4))

    def update(i):
        k = frames_[i]
        P = points(Q[k])
        arm.set_data(P[:-1, 0], P[:-1, 1]); arm.set_3d_properties(P[:-1, 2])
        tool.set_data(P[-2:, 0], P[-2:, 1]); tool.set_3d_properties(P[-2:, 2])
        marker.set_xdata([t[k], t[k]])
        info.set_text(f"t = {t[k]:4.2f} s\n" + " ".join(f"{v:5.0f}" for v in np.degrees(Q[k])))
        return []

    anim = FuncAnimation(fig, update, frames=len(frames_), interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speed", type=float, default=0.25, help="peak tool speed along the line (m/s)")
    p.add_argument("--alphas", type=float, nargs="+", default=[10.0, 5.0, 2.0, 1.0, 0.5], help="orientation tilts (°), far to near")
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
