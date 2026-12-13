"""Lesson 2.4 simulation: calibrate a six-axis arm with DH and with the product of exponentials.

The arm is the six-axis arm of Lesson 2.3 (the UR5's published DH table). Its PoE model is

    T(θ) = e^{[S1] θ1} ⋯ e^{[S6] θ6} M

with one screw axis S_i = (ω_i, −ω_i × q_i) per joint, written in the base frame at home.

The REAL arm differs from its datasheet by small manufacturing errors: joint 3's axis is
tilted by 0.1° (towards joint 2's, in their common plane: the case Lesson 2.3 showed DH
can't handle), joint 2's axis is tilted 0.05° the other way, joint 1's encoder zero is off by
0.3°, joint 4's axis sits 0.4 mm off, and the flange is 0.5 mm further out.

A laser tracker measures the flange's position at 40 random poses, with 0.02 mm noise per
axis. We then fit two models to those measurements by least squares (Levenberg–Marquardt):
  DH:   the 24 table entries, plus the tool point in frame 6       (27 parameters)
  PoE:  the 6 screw axes, plus the home pose M                     (42 parameters)
and compare them on 300 fresh poses. The DH fit stalls: no small change of the DH table can
tilt joint 3 in that plane. The PoE fit reaches the tracker's noise.

Usage
-----
    python poe_calibration_sim.py
    python poe_calibration_sim.py --poses 20 --noise 0.05
    python poe_calibration_sim.py --save calib.gif
    python poe_calibration_sim.py --headless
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


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def rodrigues(k, t):
    K = skew(k / np.linalg.norm(k))
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def exp_twist(S, th):
    w, v = S[:3], S[3:]
    T = np.eye(4)
    if np.linalg.norm(w) < 1e-12:
        T[:3, 3] = v * th
        return T
    K = skew(w)
    T[:3, :3] = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    T[:3, 3] = (np.eye(3) * th + (1 - np.cos(th)) * K + (th - np.sin(th)) * K @ K) @ v
    return T


def screw(w, q):
    w = w / np.linalg.norm(w)
    return np.concatenate([w, -np.cross(w, q)])


def dh_A(th, d, a, al):
    ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


def fk_dh(q, table, tool=np.zeros(3)):
    T = np.eye(4)
    for (th, d, a, al), qi in zip(table, q):
        T = T @ dh_A(th + qi, d, a, al)
    return T[:3, :3] @ tool + T[:3, 3]


def dh_frames(q, table=DH):
    F = [np.eye(4)]
    for (th, d, a, al), qi in zip(table, q):
        F.append(F[-1] @ dh_A(th + qi, d, a, al))
    return F


def fk_poe(q, S, M):
    T = np.eye(4)
    for Si, qi in zip(S, q):
        T = T @ exp_twist(Si, qi)
    return T @ M


def nominal_poe():
    F = dh_frames(np.zeros(6))
    S = np.array([screw(F[i][:3, 2], F[i][:3, 3]) for i in range(6)])
    return S, F[-1]


def true_arm():
    """The real arm: the datasheet arm plus small manufacturing errors, as screw axes and M."""
    F = dh_frames(np.zeros(6))
    S, M = nominal_poe()
    S = S.copy()
    M = M.copy()
    y1 = F[1][:3, 1]  # perpendicular to the plane of joints 2 and 3
    # joint 3 (index 2): tilted 0.1° in the plane of joints 2 and 3, pivoting at o2
    S[2] = screw(rodrigues(y1, D(0.1)) @ F[2][:3, 2], F[2][:3, 3])
    # joint 2: tilted 0.05° about the line joining it to joint 3 (out of that plane)
    S[1] = screw(rodrigues(F[1][:3, 0], D(-0.05)) @ F[1][:3, 2], F[1][:3, 3])
    # joint 4: its axis passes 0.4 mm off where the datasheet says
    S[3] = screw(F[3][:3, 2], F[3][:3, 3] + 0.0004 * F[3][:3, 0])
    # flange 0.5 mm further out along its own z
    M[:3, 3] += 0.0005 * M[:3, 2]
    offset = np.array([D(0.3), 0, 0, 0, 0, 0])  # joint 1's encoder zero
    return S, M, offset


# ----------------------------------------------------------------------------- the two fits


def poe_apply(x, S0, M0):
    S = S0.copy()
    for i in range(6):
        w = S0[i, :3] + x[6 * i: 6 * i + 3]
        w /= np.linalg.norm(w)
        v = S0[i, 3:] + x[6 * i + 3: 6 * i + 6]
        S[i] = np.concatenate([w, v - (w @ v) * w])  # keep zero pitch: revolute joints
    return S, M0 @ exp_twist(x[36:42], 1.0)


def dh_apply(x, table0, tool0):
    return table0 + x[:24].reshape(6, 4), tool0 + x[24:27]


def levenberg_marquardt(predict, x0, Q, meas, iters=8, h=1e-7):
    """Least squares by Levenberg-Marquardt: Gauss-Newton steps, damped, and only accepted if
    they lower the error. The damping also keeps parameters that the measurements can't see
    (M's rotation, joint 6's axis when we only measure a point on it, ...) where they are."""
    res = lambda x: (predict(x, Q) - meas).ravel()
    rms_of = lambda r: np.sqrt(np.mean(np.sum(r.reshape(-1, 3) ** 2, axis=1)))
    x = x0.copy()
    r = res(x)
    hist = [rms_of(r)]
    lam = None
    for _ in range(iters):
        J = np.empty((r.size, x.size))
        for j in range(x.size):
            dx = np.zeros_like(x)
            dx[j] = h
            J[:, j] = (predict(x + dx, Q) - predict(x - dx, Q)).ravel() / (2 * h)
        if lam is None:
            lam = 1e-6 * np.linalg.norm(J, 2) ** 2
        for _ in range(12):
            A = np.vstack([J, np.sqrt(lam) * np.eye(x.size)])
            step, *_ = np.linalg.lstsq(A, np.concatenate([-r, np.zeros(x.size)]), rcond=None)
            r_new = res(x + step)
            if r_new @ r_new < r @ r:
                x, r, lam = x + step, r_new, lam / 3
                break
            lam *= 5
        hist.append(rms_of(r))
    return x, np.array(hist)


def rms(err):
    return float(np.sqrt(np.mean(err ** 2)))


# -----------------------------------------------------------------------------


def run(args):
    rng = np.random.default_rng(args.seed)
    S0, M0 = nominal_poe()
    St, Mt, off = true_arm()
    lim = np.array([np.pi, 2.0, 2.4, np.pi, np.pi, np.pi])

    def measure(Q, noise=0.0):
        P = np.array([fk_poe(q + off, St, Mt)[:3, 3] for q in Q])
        return P + rng.normal(0, noise, P.shape)

    Qc = rng.uniform(-lim, lim, (args.poses, 6))
    meas = measure(Qc, args.noise * 1e-3)
    Qv = rng.uniform(-lim, lim, (300, 6))
    truth_v = measure(Qv)

    pred_poe = lambda x, Q: np.array([fk_poe(q, *poe_apply(x, S0, M0))[:3, 3] for q in Q])
    pred_dh = lambda x, Q: np.array([fk_dh(q, *dh_apply(x, DH, np.zeros(3))) for q in Q])

    print(f"six-axis arm, {args.poses} measured poses, tracker noise {args.noise} mm per axis\n")
    nominal_check = max(np.abs(fk_poe(q, S0, M0)[:3, 3] - fk_dh(q, DH)).max() for q in Qv[:50])
    print(f"datasheet PoE model vs datasheet DH model: largest difference {nominal_check:.1e} m (the same arm)")

    x_dh, h_dh = levenberg_marquardt(pred_dh, np.zeros(27), Qc, meas)
    x_poe, h_poe = levenberg_marquardt(pred_poe, np.zeros(42), Qc, meas)

    err = {
        "datasheet": np.linalg.norm(pred_dh(np.zeros(27), Qv) - truth_v, axis=1),
        "DH fit": np.linalg.norm(pred_dh(x_dh, Qv) - truth_v, axis=1),
        "PoE fit": np.linalg.norm(pred_poe(x_poe, Qv) - truth_v, axis=1),
    }
    print("\nfit to the measured poses (RMS position error, mm) by Levenberg-Marquardt iteration:")
    print("  iteration " + " ".join(f"{i:>7d}" for i in range(len(h_dh))))
    print("  DH        " + " ".join(f"{1000 * v:7.3f}" for v in h_dh))
    print("  PoE       " + " ".join(f"{1000 * v:7.3f}" for v in h_poe))
    print("\nchecked on 300 fresh poses (position error, mm):")
    print(f"  {'model':10s} {'RMS':>8s} {'worst':>8s}")
    for k, e in err.items():
        print(f"  {k:10s} {1000 * rms(e):8.3f} {1000 * e.max():8.3f}")

    # what did the PoE fit find for joint 3? Joint 1's zero offset δ is absorbed into the axes
    # after it: e^{[S1](θ1+δ)} e^{[S2]θ2}⋯ = e^{[S1]θ1} e^{[S2']θ2}⋯ e^{[S1]δ}, with S_j' = Ad(e^{[S1]δ}) S_j.
    S_fit, _ = poe_apply(x_poe, S0, M0)
    E = exp_twist(St[0], off[0])
    R, p = E[:3, :3], E[:3, 3]
    Ad = np.block([[R, np.zeros((3, 3))], [skew(p) @ R, R]])
    S_eff = np.array([St[0]] + [Ad @ s for s in St[1:]])
    ang = lambda a, b: np.degrees(np.arccos(np.clip(a[:3] @ b[:3], -1, 1)))
    found = ang(S_fit[2], S_eff[2])
    print(f"\njoint 3's axis: datasheet → real arm {ang(S0[2], S_eff[2]):.3f}° (its 0.1° tilt plus joint 1's 0.3° offset carried along); "
          f"PoE fit lands within {found:.4f}° of the real axis")
    table_fit, _ = dh_apply(x_dh, DH, np.zeros(3))
    print(f"DH fit: largest change in any d or a {1000 * np.abs(table_fit[:, 1:3] - DH[:, 1:3]).max():.2f} mm; "
          f"it would need d = {0.425 / np.tan(D(0.1)):.0f} m to describe the tilt exactly (Lesson 2.3).")

    if args.headless:
        assert nominal_check < 1e-12
        assert rms(err["datasheet"]) > 1e-3, "the datasheet model should be millimetres off"
        assert rms(err["PoE fit"]) < 3 * args.noise * 1e-3, "PoE should reach the noise floor"
        assert rms(err["DH fit"]) > 3 * rms(err["PoE fit"]), "DH should stall well above PoE"
        assert found < 0.01, "the PoE fit should find joint 3's real axis"
        return 0

    animate(Qc, St, Mt, off, S0, h_dh, h_poe, err, args)
    return 0


# -----------------------------------------------------------------------------


def animate(Qc, St, Mt, off, S0, h_dh, h_poe, err, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1], hspace=0.45, wspace=0.2, left=0.02, right=0.97, top=0.9, bottom=0.08)
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    axC = fig.add_subplot(gs[0, 1])
    axV = fig.add_subplot(gs[1, 1])
    fig.suptitle("Lesson 2.4: calibrating a six-axis arm. DH stalls; the product of exponentials doesn't",
                 fontsize=12, fontweight="bold")

    it = np.arange(len(h_dh))
    axC.semilogy(it, 1000 * h_dh, "o-", color="#d1242f", label="DH model (27 parameters)")
    axC.semilogy(it, 1000 * h_poe, "o-", color="#1f883d", label="PoE model (42 parameters)")
    axC.axhline(args.noise * np.sqrt(3), color="#9aa2ad", ls=":", lw=1)
    axC.text(it[-1], args.noise * np.sqrt(3) * 1.25, "tracker noise", ha="right", fontsize=8, color="#6e7781")
    axC.set_xlabel("Levenberg-Marquardt iteration")
    axC.set_ylabel("RMS error at the measured poses (mm)")
    axC.set_title("fitting the model to 40 tracker measurements")
    axC.legend(fontsize=8)
    axC.grid(alpha=0.3, which="both")

    colors = {"datasheet": "#6e7781", "DH fit": "#d1242f", "PoE fit": "#1f883d"}
    for k, e in err.items():
        s = np.sort(1000 * e)
        axV.semilogx(s, np.linspace(0, 1, len(s)), color=colors[k], lw=2, label=f"{k}: RMS {1000 * rms(e):.3f} mm")
    axV.set_xlabel("position error on 300 fresh poses (mm, log scale)")
    axV.set_ylabel("fraction of poses")
    axV.set_title("does the fitted model predict NEW poses?")
    axV.set_ylim(0, 1.5)
    axV.set_yticks([0, 0.25, 0.5, 0.75, 1])
    axV.legend(fontsize=8, loc="upper left", ncol=1)
    axV.grid(alpha=0.3, which="both")

    tracker = np.array([0.9, -0.9, 0.0])
    seq = []
    for a, b in zip(Qc[:8], Qc[1:9]):
        seq += [a + s * (b - a) for s in np.linspace(0, 1, 30)]
    COLS = ["#2457d6", "#2e9d4a", "#d9822b", "#8b3fd1", "#bf8700", "#d1242f"]

    def update(k):
        q = seq[k]
        ax.cla()
        ax.set_xlim(-0.8, 0.8); ax.set_ylim(-0.8, 0.8); ax.set_zlim(-0.3, 1.0)
        ax.set_box_aspect((1.6, 1.6, 1.3))
        ax.view_init(elev=20, azim=-55)
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
        # the arm, through its joint origins (from the datasheet frames)
        P = np.array([F[:3, 3] for F in dh_frames(q)])
        ax.plot(*P.T, "-o", color="#4a525c", lw=5, ms=4, mfc="white")
        # the screw axes at this configuration: S_i(θ) = Ad(e^{[S1]θ1}⋯) S_i, drawn as lines
        T = np.eye(4)
        for i in range(6):
            w = T[:3, :3] @ S0[i, :3]
            o = T[:3, :3] @ np.cross(S0[i, :3], S0[i, 3:]) + T[:3, 3]  # a point on the axis: ω × v
            ax.plot(*np.array([o - 0.25 * w, o + 0.25 * w]).T, color=COLS[i], lw=1.6, ls="--")
            T = T @ exp_twist(S0[i], q[i])
        tip = fk_poe(q, S0, (dh_frames(np.zeros(6))[-1]))[:3, 3]
        ax.plot(*np.array([tracker, tip]).T, color="#d1242f", lw=0.8, alpha=0.7)
        ax.scatter(*tracker, color="#d1242f", s=40, marker="^")
        ax.text(*tracker, "  laser tracker", fontsize=8, color="#d1242f")
        ax.set_title("measurement poses: the dashed lines are the six screw axes,\n"
                     "carried along by the joints before them", fontsize=10)
        return []

    anim = FuncAnimation(fig, update, frames=len(seq), interval=50, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=20))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--poses", type=int, default=40, help="number of measured poses")
    p.add_argument("--noise", type=float, default=0.02, help="tracker noise per axis, mm")
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
