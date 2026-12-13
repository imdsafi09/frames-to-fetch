"""Lesson 5.1 simulation: inertia of a real payload, a tumbling body, and the torques of a fast move.

Newton–Euler in three acts:

  1. a gripper holding a tilted part, built from boxes: its mass, centre of mass and inertia
     tensor by the composite rules (parallel axis, rotation), checked against brute-force
     integration over a cloud of points; the numbers a robot's payload settings ask for;
  2. a phone-shaped box thrown spinning about each of its three principal axes: Euler's
     equations and a quaternion, integrated with RK4. Spins about the largest and smallest
     axes stay put; the intermediate axis flips over and over (the "tennis racket theorem"),
     while energy and angular momentum stay constant;
  3. a two-link arm in a vertical plane making the same move in 2 s, 1 s and 0.5 s: recursive
     Newton–Euler torques split into gravity, inertia and velocity (Coriolis/centripetal)
     parts, checked by the power balance τ · q̇ = dE/dt, and the error of a point-mass model.

Usage
-----
    python rigid_body_sim.py
    python rigid_body_sim.py --spin 6
    python rigid_body_sim.py --kick 0.001
    python rigid_body_sim.py --save rigid_body.gif
    python rigid_body_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

D = np.deg2rad


# ----------------------------------------------------------------------------- inertia tools
def box_inertia(m, size):
    a, b, c = size
    return np.diag([m * (b * b + c * c), m * (a * a + c * c), m * (a * a + b * b)]) / 12.0


def parallel_axis(I, m, d):
    d = np.asarray(d, float)
    return I + m * (d @ d * np.eye(3) - np.outer(d, d))


def rot_y(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def composite(parts):
    m = sum(p[0] for p in parts)
    c = sum(p[0] * np.asarray(p[1]) for p in parts) / m
    I = sum(parallel_axis(R @ box_inertia(mi, s) @ R.T, mi, np.asarray(ci) - c) for mi, ci, s, R in parts)
    return m, c, I


def sampled(parts, n=30):
    """Brute force: fill every box with a grid of equal point masses and sum m r²."""
    P, W = [], []
    for mi, ci, s, R in parts:
        ax = [(np.arange(n) + 0.5) / n * si - si / 2 for si in s]
        X, Y, Z = np.meshgrid(*ax, indexing="ij")
        pts = np.c_[X.ravel(), Y.ravel(), Z.ravel()] @ R.T + ci
        P.append(pts)
        W.append(np.full(len(pts), mi / len(pts)))
    P, W = np.vstack(P), np.concatenate(W)
    c = (W[:, None] * P).sum(0) / W.sum()
    r = P - c
    I = np.einsum("i,ij->", W, r * r) * np.eye(3) - np.einsum("i,ij,ik->jk", W, r, r)
    return W.sum(), c, I


# ----------------------------------------------------------------------------- rotation tools
def qmul(a, b):
    w1, v1, w2, v2 = a[0], a[1:], b[0], b[1:]
    return np.r_[w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)]


def qmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def tumble(I, w0, T, dt=1e-3):
    """Torque-free rigid body: RK4 on (quaternion, body ω). Returns t, R(t), ω(t)."""
    Iinv = np.linalg.inv(I)

    def f(s):
        q, w = s[:4], s[4:]
        return np.r_[0.5 * qmul(q, np.r_[0, w]), Iinv @ (-np.cross(w, I @ w))]

    s = np.r_[1.0, 0, 0, 0, w0]
    n = int(round(T / dt))
    ts, Rs, ws = [0.0], [qmat(s[:4])], [s[4:].copy()]
    for k in range(n):
        k1 = f(s); k2 = f(s + dt / 2 * k1); k3 = f(s + dt / 2 * k2); k4 = f(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        s[:4] /= np.linalg.norm(s[:4])
        ts.append((k + 1) * dt); Rs.append(qmat(s[:4])); ws.append(s[4:].copy())
    return np.array(ts), np.array(Rs), np.array(ws)


# ----------------------------------------------------------------------------- the 2R arm
L2, M2, LC2, IC2 = [0.4, 0.3], [3.0, 2.0], [0.18, 0.14], [0.05, 0.02]


def rne_planar(q, qd, qdd, L, m, lc, Ic, g=9.81):
    n = len(q)
    th, w, al = np.cumsum(q), np.cumsum(qd), np.cumsum(qdd)
    gv = np.array([0.0, -g])
    cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
    zx = lambda s, r: s * np.array([-r[1], r[0]])
    a_joint = np.zeros(2)
    ac, rc, rn = [], [], []
    for i in range(n):
        u = np.array([np.cos(th[i]), np.sin(th[i])])
        ac.append(a_joint + zx(al[i], lc[i] * u) - w[i] ** 2 * lc[i] * u)
        rc.append(lc[i] * u); rn.append(L[i] * u)
        a_joint = a_joint + zx(al[i], L[i] * u) - w[i] ** 2 * L[i] * u
    tau, f_next, n_next = np.zeros(n), np.zeros(2), 0.0
    for i in reversed(range(n)):
        F = m[i] * (ac[i] - gv)
        n_i = Ic[i] * al[i] + cross(rc[i], F) + n_next + cross(rn[i], f_next)
        f_next, n_next, tau[i] = F + f_next, n_i, n_i
    return tau


def energy2(q, qd):
    th, w = np.cumsum(q), np.cumsum(qd)
    p, v, E = np.zeros(2), np.zeros(2), 0.0
    for i in range(2):
        u, du = np.array([np.cos(th[i]), np.sin(th[i])]), np.array([-np.sin(th[i]), np.cos(th[i])])
        pc, vc = p + LC2[i] * u, v + LC2[i] * w[i] * du
        E += 0.5 * M2[i] * vc @ vc + 0.5 * IC2[i] * w[i] ** 2 + M2[i] * 9.81 * pc[1]
        p, v = p + L2[i] * u, v + L2[i] * w[i] * du
    return E


def quintic(q0, q1, T, n=600):
    t = np.linspace(0, T, n)
    s = t / T
    p = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    dp = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / T
    ddp = (60 * s - 180 * s ** 2 + 120 * s ** 3) / T ** 2
    dq = q1 - q0
    return t, q0 + np.outer(p, dq), np.outer(dp, dq), np.outer(ddp, dq)


def split_torques(q, qd, qdd, Ic=IC2):
    """Gravity, inertia (M q̈) and velocity (Coriolis/centripetal) parts, by calling RNE with
    some inputs set to zero; their sum is the full torque."""
    z = np.zeros(2)
    grav = rne_planar(q, z, z, L2, M2, LC2, Ic)
    iner = rne_planar(q, z, qdd, L2, M2, LC2, Ic, g=0.0)
    vel = rne_planar(q, qd, z, L2, M2, LC2, Ic, g=0.0)
    return grav, iner, vel


# ----------------------------------------------------------------------------


def run(args):
    # 1. a gripper and its part ------------------------------------------------------------
    parts = [  # (mass, centre in flange frame, box size, orientation)
        (0.90, [0.0, 0.0, 0.040], [0.12, 0.08, 0.08], np.eye(3)),       # gripper body
        (0.06, [0.035, 0.0, 0.110], [0.015, 0.03, 0.06], np.eye(3)),    # finger
        (0.06, [-0.035, 0.0, 0.110], [0.015, 0.03, 0.06], np.eye(3)),   # finger
        (1.20, [0.0, 0.0, 0.130], [0.05, 0.05, 0.20], rot_y(D(30))),    # the part, held at 30°
    ]
    m, c, I = composite(parts)
    ms, cs, Is = sampled(parts)
    mom, V = np.linalg.eigh(I)
    tilt = np.degrees(np.arccos(abs(V[:, 0] @ [0, 0, 1])))
    print("1. gripper (0.90 kg) + two fingers + a 1.2 kg part held at 30°:")
    print(f"   mass {m:.2f} kg, centre of mass ({1000 * c[0]:.1f}, {1000 * c[1]:.1f}, {1000 * c[2]:.1f}) mm from the flange")
    print("   inertia about the centre of mass (kg·m²):")
    for row in I:
        print("     " + "  ".join(f"{x:9.5f}" for x in row))
    print(f"   brute-force integration over {sum(1 for _ in parts) * 30 ** 3} points: largest difference {np.abs(I - Is).max():.1e} kg·m² "
          f"({np.abs(I - Is).max() / np.abs(I).max():.2%})")
    print(f"   principal moments {mom[0]:.5f}, {mom[1]:.5f}, {mom[2]:.5f} kg·m²; the axis of least inertia is tilted {tilt:.1f}° from the flange z axis")
    I_flange = parallel_axis(I, m, c)
    print(f"   about the flange instead: I_zz {I[2, 2]:.5f} → {I_flange[2, 2]:.5f}, I_xx {I[0, 0]:.5f} → {I_flange[0, 0]:.5f} kg·m² "
          f"(the parallel-axis term m|d|² dominates)")

    # 2. tumbling ---------------------------------------------------------------------------
    size, mp = np.array([0.075, 0.150, 0.010]), 0.2  # a phone: x across, y along, z through the screen
    Ip = box_inertia(mp, size)
    idx = np.argsort(np.diag(Ip))  # smallest, intermediate, largest
    names = ["smallest", "intermediate", "largest"]
    spin = 2 * np.pi * args.spin
    results = {}
    print(f"\n2. a {1000 * size[0]:.0f} × {1000 * size[1]:.0f} × {1000 * size[2]:.0f} mm phone ({mp} kg) thrown spinning at {args.spin} rev/s, "
          f"with a {args.kick:.0%} wobble, for {args.time} s:")
    for name, k in zip(names, idx):
        w0 = np.full(3, args.kick * spin)
        w0[k] = spin
        t, R, w = tumble(Ip, w0, args.time)
        axis0 = np.eye(3)[k]
        # the angle between the body's spin axis now and where it started, in the world
        dev = np.degrees(np.arccos(np.clip(np.einsum("nij,j,i->n", R, axis0, axis0), -1, 1)))
        Lw = np.einsum("nij,jk,nk->ni", R, Ip, w)
        E = 0.5 * np.einsum("ni,ij,nj->n", w, Ip, w)
        flips = np.sum(np.diff(np.sign(w[:, k])) != 0)
        results[name] = dict(t=t, R=R, w=w, dev=dev, k=k, flips=flips,
                             dL=np.abs(Lw - Lw[0]).max() / np.linalg.norm(Lw[0]), dE=np.abs(E - E[0]).max() / E[0])
        print(f"   about the {name:>12s} axis (I = {Ip[k, k]:.2e}): spin axis wanders up to {dev.max():5.1f}°, "
              f"ω along it changes sign {flips} times; drift: L {results[name]['dL']:.1e}, energy {results[name]['dE']:.1e}")
    fl = results["intermediate"]
    if fl["flips"] >= 2:
        crossings = fl["t"][1:][np.diff(np.sign(fl["w"][:, fl["k"]])) != 0]
        period = 2 * np.mean(np.diff(crossings))
        print(f"   the intermediate-axis spin flips over every {period / 2:.2f} s: a full flip-and-back every {period:.2f} s")

    # 3. a fast move of a two-link arm ---------------------------------------------------------
    q0, q1 = D(np.array([-60.0, 90.0])), D(np.array([60.0, -30.0]))
    print("\n3. a two-link arm (0.4 m, 3 kg + 0.3 m, 2 kg) in a vertical plane moving 120° at both joints:")
    print(f"   {'duration':>8s} {'peak τ1':>9s} {'gravity':>9s} {'inertia':>9s} {'velocity':>9s} {'point masses err':>17s} {'power check':>12s}")
    moves = {}
    for T in [2.0, 1.0, 0.5]:
        t, q, qd, qdd = quintic(q0, q1, T)
        parts_ = [np.array(x) for x in zip(*[split_torques(*s) for s in zip(q, qd, qdd)])]
        total = parts_[0] + parts_[1] + parts_[2]
        full = np.array([rne_planar(a, b, c_, L2, M2, LC2, IC2) for a, b, c_ in zip(q, qd, qdd)])
        pm = np.array([rne_planar(a, b, c_, L2, M2, LC2, [0, 0]) for a, b, c_ in zip(q, qd, qdd)])
        # power balance: ∫ τ·q̇ dt = ΔE (trapezoid)
        P = np.einsum("ni,ni->n", full, qd)
        work = np.sum((P[1:] + P[:-1]) / 2 * np.diff(t))
        dE = energy2(q[-1], qd[-1]) - energy2(q[0], qd[0])
        pk = lambda a: np.abs(a[:, 0]).max()
        err = np.abs(pm - full).max() / np.abs(full).max()
        moves[T] = dict(t=t, q=q, grav=parts_[0], iner=parts_[1], vel=parts_[2], full=full, split_ok=np.abs(total - full).max(),
                        work=work, dE=dE, err=err)
        print(f"   {T:6.1f} s {pk(full):7.1f} N·m {pk(parts_[0]):7.1f} {pk(parts_[1]):9.1f} {pk(parts_[2]):9.1f} {err:15.1%} "
              f"{abs(work - dE):10.1e} J")
    print("   gravity doesn't care how fast you go; the inertia and velocity torques grow 4× each time the move halves")

    if args.headless:
        assert np.isclose(m, ms) and np.allclose(c, cs) and np.abs(I - Is).max() < 0.01 * np.abs(I).max()
        assert 5 < tilt < 30
        assert results["smallest"]["dev"].max() < 15 and results["largest"]["dev"].max() < 15, "stable spins only wobble"
        assert results["intermediate"]["dev"].max() > 170 and results["intermediate"]["flips"] >= 2
        assert all(r["dL"] < 1e-6 and r["dE"] < 1e-6 for r in results.values())
        for T, mv in moves.items():
            assert mv["split_ok"] < 1e-9 and abs(mv["work"] - mv["dE"]) < 1e-3
        r = np.abs(moves[0.5]["iner"]).max() / np.abs(moves[1.0]["iner"]).max()
        assert 3.9 < r < 4.1
        assert np.isclose(np.abs(moves[0.5]["grav"]).max(), np.abs(moves[2.0]["grav"]).max())
        return 0

    animate(dict(results=results, Ip=Ip, size=size, moves=moves), args)
    return 0


# ----------------------------------------------------------------------------


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.2, left=0.03, right=0.97, top=0.9, bottom=0.08, width_ratios=[1, 1.15])
    axA = fig.add_subplot(gs[:, 0], projection="3d")
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 1])
    fig.suptitle("Lesson 5.1: the tennis-racket flip, and the torques of a fast move", fontsize=12, fontweight="bold")

    r = d["results"]["intermediate"]
    t, R, w = r["t"], r["R"], r["w"]
    size = d["size"] * 4  # draw it larger than life
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * size / 2
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8) if np.sum(np.abs(np.array(list(f"{i:03b}"), int) - np.array(list(f"{j:03b}"), int))) == 1]
    axA.set_xlim(-0.35, 0.35); axA.set_ylim(-0.35, 0.35); axA.set_zlim(-0.35, 0.35)
    axA.set_box_aspect((1, 1, 1))
    axA.set_title(f"spun about its intermediate axis (across the screen) at {args.spin} rev/s")
    lines = [axA.plot([], [], [], color="#4a525c", lw=1.5)[0] for _ in edges]
    axis_line, = axA.plot([], [], [], color="#d1242f", lw=2.5)
    info = axA.text2D(0.02, 0.9, "", transform=axA.transAxes, family="monospace", fontsize=9)

    cols = ["#2457d6", "#d9822b", "#2e9d4a"]
    for j, nm in enumerate(["ω about x, across (intermediate)", "ω about y, the long side (smallest I)", "ω about z, through the screen (largest I)"]):
        axB.plot(t, w[:, j] / (2 * np.pi), color=cols[j], label=nm, lw=1.2)
    marker = axB.axvline(0, color="#4a525c", lw=0.8)
    axB.set_ylabel("rev/s"); axB.set_xlabel("time (s)")
    axB.set_title("body-frame angular velocity: the spin keeps reversing, with no torque at all")
    axB.legend(fontsize=7.5, loc="lower right"); axB.grid(alpha=0.3)

    for T, ls in zip([2.0, 0.5], ["--", "-"]):
        mv = d["moves"][T]
        tt = mv["t"] / T
        axC.plot(tt, mv["full"][:, 0], color="#4a525c", ls=ls, lw=1.6, label=f"total, {T} s")
        axC.plot(tt, mv["grav"][:, 0], color="#8b3fd1", ls=ls, lw=1.1, label=f"gravity, {T} s")
        axC.plot(tt, mv["iner"][:, 0] + mv["vel"][:, 0], color="#d1242f", ls=ls, lw=1.1, label=f"inertia + velocity, {T} s")
    axC.set_xlabel("fraction of the move"); axC.set_ylabel("τ₁ (N·m)")
    axC.set_title("shoulder torque for the same move in 2 s and 0.5 s")
    axC.legend(fontsize=7, ncol=2); axC.grid(alpha=0.3)

    step = max(1, int(0.02 / (t[1] - t[0])))
    frames = list(range(0, len(t), step))

    def update(i):
        k = frames[i]
        P = corners @ R[k].T
        for ln, (a, b) in zip(lines, edges):
            ln.set_data([P[a, 0], P[b, 0]], [P[a, 1], P[b, 1]]); ln.set_3d_properties([P[a, 2], P[b, 2]])
        ax = R[k] @ np.array([0.3, 0, 0])
        axis_line.set_data([-ax[0], ax[0]], [-ax[1], ax[1]]); axis_line.set_3d_properties([-ax[2], ax[2]])
        marker.set_xdata([t[k], t[k]])
        info.set_text(f"t = {t[k]:5.2f} s\nred: the spin axis (across)")
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spin", type=float, default=2.0, help="spin rate of the thrown phone (rev/s)")
    p.add_argument("--kick", type=float, default=0.01, help="wobble, as a fraction of the spin rate")
    p.add_argument("--time", type=float, default=8.0, help="how long to follow the tumble (s)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
