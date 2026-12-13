"""Lesson 8.3 simulation: odometry and dead reckoning, and why it drifts.

In five acts, for a differential-drive robot whose real wheels differ slightly from its specification:

  1. encoders and systematic errors: what one tick is worth, and a 4 m square driven clockwise and
     counter-clockwise, measured by odometry that assumes the nominal wheel radius and track width;
  2. calibration: a measured straight run and spin give the real radii and track width, and the
     squares again;
  3. random errors: wheel noise propagated as a covariance and checked by Monte Carlo along a 20 m run,
     with the sideways error growing as distance^1.5;
  4. the banana: with more noise the cloud of true positions bends, and the linearised ellipse no
     longer covers it;
  5. slip: a wheel spins on a slippery patch; wheels alone, a gyro alone, and gyrodometry.

Usage
-----
    python odometry_sim.py
    python odometry_sim.py --noise 5e-4
    python odometry_sim.py --save odometry.gif
    python odometry_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

N_TICKS = 2000                                  # encoder ticks per wheel revolution (quadrature)
R_NOM, B_NOM = 0.05, 0.30                       # what the specification says
R_L, R_R, B_TRUE = 0.0499, 0.0502, 0.305        # what the robot really has
K_NOISE = 2e-6                                  # wheel noise: variance per metre rolled (m)
ODO_DT = 0.02                                   # encoders read at 50 Hz


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def update(p, ds, dth):
    a = p[..., 2] + dth / 2
    return np.stack([p[..., 0] + ds * np.cos(a), p[..., 1] + ds * np.sin(a), p[..., 2] + dth], axis=-1)


def drive(cmds, slip=None, dt=ODO_DT):
    """The true robot following (v, omega, T) commands. Returns true poses at each encoder reading, the
    cumulative (integer) tick counts, the true wheel ground distances per step, and the true turn per step.
    slip = (t0, t1, extra): the right wheel turns `extra` times more than it rolls between t0 and t1."""
    P, tl, tr, gl, gr, om_true = [np.zeros(3)], [0.0], [0.0], [], [], []
    t = 0.0
    for v, om, T in cmds:
        for _ in range(int(round(T / dt))):
            sl, sr = (v - om * B_TRUE / 2) * dt, (v + om * B_TRUE / 2) * dt  # ground distances
            spin_r = sr * (1 + (slip[2] if slip and slip[0] <= t < slip[1] else 0.0))
            tl.append(tl[-1] + sl / (2 * np.pi * R_L) * N_TICKS)
            tr.append(tr[-1] + spin_r / (2 * np.pi * R_R) * N_TICKS)
            P.append(update(P[-1], (sl + sr) / 2, (sr - sl) / B_TRUE))
            gl.append(sl); gr.append(sr); om_true.append(om)
            t += dt
    return np.array(P), np.floor(tl).astype(int), np.floor(tr).astype(int), np.array(gl), np.array(gr), np.array(om_true)


def odometry(tl, tr, r_l, r_r, b, p0=(0.0, 0.0, 0.0)):
    sl = 2 * np.pi * r_l * np.diff(tl) / N_TICKS
    sr = 2 * np.pi * r_r * np.diff(tr) / N_TICKS
    P = [np.asarray(p0, float)]
    for a, c in zip(sl, sr):
        P.append(update(P[-1], (a + c) / 2, (c - a) / b))
    return np.array(P)


def square(sign, side=4.0):
    return [(0.3, 0.0, side / 0.3), (0.0, sign * 0.5, np.pi)] * 4  # turn 90° at 0.5 rad/s


def calibrate(straight, spin, D, dth, turns):
    pl, pr = 2 * np.pi * np.asarray(straight, float) / N_TICKS
    ql, qr = 2 * np.pi * np.asarray(spin, float) / N_TICKS
    S = D if abs(dth) < 1e-12 else D * (dth / 2) / np.sin(dth / 2)
    A = np.array([[pl, pr, 0.0], [-pl, pr, -dth], [-ql, qr, -2 * np.pi * turns]])
    return np.linalg.solve(A, [2 * S, 0.0, 0.0])


def propagate(p, P, sl, sr, b, k):
    ds, dth = (sl + sr) / 2, (sr - sl) / b
    a = p[2] + dth / 2
    c, s = np.cos(a), np.sin(a)
    Fp = np.array([[1, 0, -ds * s], [0, 1, ds * c], [0, 0, 1.0]])
    Fs = np.array([[c / 2 + ds * s / (2 * b), c / 2 - ds * s / (2 * b)], [s / 2 - ds * c / (2 * b), s / 2 + ds * c / (2 * b)], [-1 / b, 1 / b]])
    return update(p, ds, dth), Fp @ P @ Fp.T + Fs @ np.diag([k * abs(sl), k * abs(sr)]) @ Fs.T


def straight_run(k, length=20.0, step=0.05, n=3000, marks=(1, 2, 5, 10, 20), seed=0):
    """Monte Carlo of the true end poses, and the propagated covariance, at the marked distances."""
    rng = np.random.default_rng(seed)
    X, p, P = np.zeros((n, 3)), np.zeros(3), np.zeros((3, 3))
    out = {}
    for i in range(1, int(round(length / step)) + 1):
        el = step + rng.normal(0, np.sqrt(k * step), n)
        er = step + rng.normal(0, np.sqrt(k * step), n)
        X = update(X, (el + er) / 2, (er - el) / B_NOM)
        p, P = propagate(p, P, step, step, B_NOM, k)
        d = round(i * step, 6)
        if d in marks:
            out[d] = (X.copy(), p.copy(), P.copy())
    return out


def inside(X, p, P, n_sigma=2.0):
    e = X[:, :2] - p[:2]
    m = np.einsum("ij,jk,ik->i", e, np.linalg.inv(P[:2, :2]), e)
    return np.mean(m <= n_sigma**2)


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    default = args.noise == K_NOISE
    print("Lesson 8.3: odometry and dead reckoning")
    print(f"   specification: wheel radius {R_NOM * 1000:.1f} mm, track {B_NOM * 1000:.0f} mm; "
          f"the real robot: left {R_L * 1000:.1f} mm, right {R_R * 1000:.1f} mm, track {B_TRUE * 1000:.0f} mm")

    # 1. encoders and systematic error
    tick = 2 * np.pi * R_NOM / N_TICKS
    print(f"\n1. {N_TICKS} ticks per revolution: one tick is {tick * 1000:.3f} mm of travel, or {np.degrees(tick / B_NOM):.3f}° of heading "
          f"(one wheel's tick)")
    print("   a 4 m square, driven exactly, measured by odometry with the nominal parameters:")
    print("   direction             odometry's end position       position error   heading error")
    act1 = {}
    for name, sg in (("counter-clockwise", 1), ("clockwise", -1)):
        T, tl, tr, *_ = drive(square(sg))
        O = odometry(tl, tr, R_NOM, R_NOM, B_NOM)
        err = np.hypot(*(O[-1, :2] - T[-1, :2]))
        act1[name] = (O, T, err, np.degrees(wrap(O[-1, 2] - T[-1, 2])))
        print(f"   {name:18s}    ({O[-1, 0]:+.3f}, {O[-1, 1]:+.3f}) m           {err * 1000:6.0f} mm        {act1[name][3]:+6.2f}°")

    # 2. calibration
    rng = np.random.default_rng(7)
    _, sl, sr, *_ = drive([(0.3, 0.0, 5.0 / 0.3)])
    D_meas = 5.0 + rng.normal(0, 0.002)                  # tape measure, ±2 mm
    dth_meas = np.radians(rng.normal(0, 0.1))            # heading from floor marks, ±0.1°
    _, ql, qr, *_ = drive([(0.0, 1.0, 10 * np.pi)])      # five full turns
    est = calibrate((sl[-1], sr[-1]), (ql[-1], qr[-1]), D_meas, dth_meas, 5)
    print(f"\n2. calibration: a 5 m straight run (measured {D_meas:.4f} m, heading {np.degrees(dth_meas):+.2f}°) and five spins in place")
    print("                  specification   calibrated    true")
    for lab, a, b_, c in (("left radius", R_NOM, est[0], R_L), ("right radius", R_NOM, est[1], R_R), ("track width", B_NOM, est[2], B_TRUE)):
        print(f"   {lab:14s}  {a * 1000:8.2f} mm    {b_ * 1000:8.2f} mm   {c * 1000:7.2f} mm")
    print("   the squares again, with the calibrated parameters:")
    act2 = {}
    for name, sg in (("counter-clockwise", 1), ("clockwise", -1)):
        T, tl, tr, *_ = drive(square(sg))
        O = odometry(tl, tr, *est)
        err = np.hypot(*(O[-1, :2] - T[-1, :2]))
        act2[name] = (O, err, np.degrees(wrap(O[-1, 2] - T[-1, 2])))
        print(f"   {name:18s}    position error {err * 1000:5.1f} mm (was {act1[name][2] * 1000:.0f}),  heading error {act2[name][2]:+.3f}°")

    # 3. random error
    k = args.noise
    runs = straight_run(k)
    print(f"\n3. random wheel noise (variance {k:g} m per metre rolled, σ = {1000 * np.sqrt(k):.1f} mm per metre per wheel), along a straight run:")
    print("   distance    σ along (prop / MC)    σ sideways (prop / MC)    σ heading (prop / MC)    inside 2σ ellipse")
    act3 = {}
    for d, (X, p, P) in runs.items():
        C = np.cov(X.T)
        frac = inside(X, p, P)
        act3[d] = (np.sqrt(P[0, 0]), np.sqrt(C[0, 0]), np.sqrt(P[1, 1]), np.sqrt(C[1, 1]), np.sqrt(P[2, 2]), np.sqrt(C[2, 2]), frac)
        r = act3[d]
        print(f"   {d:5.0f} m      {r[0] * 1000:6.1f} / {r[1] * 1000:6.1f} mm       {r[2] * 1000:7.1f} / {r[3] * 1000:7.1f} mm"
              f"         {np.degrees(r[4]):5.2f} / {np.degrees(r[5]):5.2f}°          {100 * frac:5.1f} %")
    g_side = np.log(act3[20][2] / act3[2][2]) / np.log(10)
    g_along = np.log(act3[20][0] / act3[2][0]) / np.log(10)
    print(f"   growth from 2 m to 20 m: along ∝ d^{g_along:.2f}, sideways ∝ d^{g_side:.2f}, heading ∝ d^{np.log(act3[20][4] / act3[2][4]) / np.log(10):.2f}")

    # 4. the banana
    print("\n4. more noise: after 20 m the true positions bend into a banana, and the linearised 2σ ellipse (which should hold 86.5 %) misses")
    print("   noise k (m)     σ heading     MC mean behind the estimate     inside 2σ ellipse")
    act4 = {}
    for kk in (2e-6, 2e-5, 2e-4, 1e-3):
        X, p, P = straight_run(kk, marks=(20,), n=4000, seed=2)[20]
        act4[kk] = (X, p, P, inside(X, p, P), p[0] - X[:, 0].mean())
        print(f"   {kk:8.0e}        {np.degrees(np.sqrt(P[2, 2])):6.2f}°           {1000 * act4[kk][4]:7.1f} mm                    {100 * act4[kk][3]:5.1f} %")

    # 5. slip and a gyro
    T5 = 60.0
    cmds = [(0.3, 0.25 * np.sin(2 * np.pi * (i + 0.5) * ODO_DT / 30), ODO_DT) for i in range(int(T5 / ODO_DT))]
    slip = (20.0, 21.5, 0.4)
    bias, gnoise, thr = 0.001, 0.005, 0.004
    print(f"\n5. a wheel slips: from {slip[0]:g} s to {slip[1]:g} s the right wheel spins {100 * slip[2]:.0f} % faster than it rolls ({T5:g} s route, calibrated odometry)")
    print(f"   gyro: bias {bias} rad/s ({np.degrees(bias):.3f}°/s), noise {gnoise} rad/s per reading; gyrodometry switches to the gyro when they differ by > {thr} rad in a step")
    print("   method                      mean end error (100 runs)    worst heading error")
    res5 = {"wheels only": [], "gyro heading only": [], "gyrodometry": []}
    hd5 = {k_: [] for k_ in res5}
    paths5 = {}
    for run in range(100):
        rr = np.random.default_rng(100 + run)
        T, tl, tr, gl, gr, om = drive(cmds, slip=slip)
        s_l = 2 * np.pi * R_L * np.diff(tl) / N_TICKS + rr.normal(0, np.sqrt(k * np.abs(gl)))
        s_r = 2 * np.pi * R_R * np.diff(tr) / N_TICKS + rr.normal(0, np.sqrt(k * np.abs(gr)))
        gyro = (om + bias + rr.normal(0, gnoise, len(om))) * ODO_DT
        W, G, Y = [np.zeros(3)], [np.zeros(3)], [np.zeros(3)]
        for a, c, g in zip(s_l, s_r, gyro):
            ds, dth = (a + c) / 2, (c - a) / B_TRUE
            W.append(update(W[-1], ds, dth))
            G.append(update(G[-1], ds, g))
            Y.append(update(Y[-1], ds, g if abs(g - dth) > thr else dth))
        for name, Pp in (("wheels only", W), ("gyro heading only", G), ("gyrodometry", Y)):
            Pp = np.array(Pp)
            res5[name].append(np.hypot(*(Pp[-1, :2] - T[-1, :2])))
            hd5[name].append(np.abs(np.degrees(wrap(Pp[:, 2] - T[:, 2]))).max())
            if run == 0:
                paths5[name] = Pp
        if run == 0:
            paths5["truth"] = T
    act5 = {}
    for name in res5:
        act5[name] = (np.mean(res5[name]), np.max(hd5[name]))
        print(f"   {name:25s}       {1000 * act5[name][0]:7.0f} mm                 {act5[name][1]:6.2f}°")
    print(f"   left alone, the gyro's bias turns its heading by {np.degrees(bias * 600):.0f}° in 10 minutes; the wheels' heading has no such bias once calibrated")

    if args.headless:
        assert act1["clockwise"][2] > 0.05 and act1["counter-clockwise"][2] > 0.05
        assert abs(act1["clockwise"][3] + act1["counter-clockwise"][3]) < 2 * max(abs(act1["clockwise"][3]), abs(act1["counter-clockwise"][3]))
        assert np.allclose(est, (R_L, R_R, B_TRUE), rtol=5e-3)
        assert all(act2[n][1] < 0.25 * act1[n][2] for n in act2)
        for d, r in act3.items():
            assert np.isclose(r[4], r[5], rtol=0.1)  # heading error is a plain sum: linearisation is exact
        r = act3[1]
        assert np.isclose(r[0], r[1], rtol=0.1) and np.isclose(r[2], r[3], rtol=0.1)  # short runs: the covariance fits
        fr = [act4[kk][3] for kk in sorted(act4)]
        assert all(a > b for a, b in zip(fr, fr[1:])) and fr[-1] < 0.2 and act4[1e-3][4] > 10 * abs(act4[2e-6][4])
        assert act3[1][6] > 0.84 and act3[20][6] < act3[1][6] - 0.05
        assert act5["gyrodometry"][0] < act5["wheels only"][0] / 3
        if default:
            assert 0.84 < act3[1][6] < 0.89 and act3[20][6] < 0.8
            for d, r in act3.items():  # with little noise the covariance fits the sideways spread all the way
                assert (d > 5 or np.isclose(r[0], r[1], rtol=0.1)) and np.isclose(r[2], r[3], rtol=0.1)
            assert 1.3 < g_side < 1.7 and 0.4 < g_along < 0.6
            assert act5["gyrodometry"][0] < act5["gyro heading only"][0]  # with little wheel noise, the wheels beat the gyro
        print("\nheadless checks passed")
        return 0

    animate(dict(act1=act1, act2=act2, act3=act3, act4=act4, paths5=paths5, slip=slip), args)
    return 0


# ----------------------------------------------------------------------------
def ellipse_pts(p, P, n_sigma=2.0):
    w, V = np.linalg.eigh(P[:2, :2])
    t = np.linspace(0, 2 * np.pi, 100)
    return p[:2] + (V @ (n_sigma * np.sqrt(np.clip(w, 0, None))[:, None] * np.array([np.cos(t), np.sin(t)]))).T


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.18, left=0.05, right=0.97, top=0.9, bottom=0.07)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle("Lesson 8.3: odometry and dead reckoning", fontsize=12, fontweight="bold")

    T = d["act1"]["counter-clockwise"][1]
    axA.plot(T[:, 0], T[:, 1], color="#1b1f24", lw=3, alpha=0.25, label="true square")
    for name, col in (("counter-clockwise", "#2457d6"), ("clockwise", "#d1242f")):
        O = d["act1"][name][0]
        axA.plot(O[:, 0], O[:, 1], color=col, lw=1.4, label=f"{name}, nominal: {1000 * d['act1'][name][2]:.0f} mm off")
        O2 = d["act2"][name][0]
        axA.plot(O2[:, 0], O2[:, 1], color=col, lw=1, ls="--", label=f"{name}, calibrated: {1000 * d['act2'][name][1]:.0f} mm off")
    axA.plot(*T[0, :2], "ko")
    axA.set_aspect("equal"); axA.grid(alpha=0.3); axA.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    axA.set_title("a 4 m square as odometry sees it")

    X, p, P, frac, _ = d["act4"][2e-4]
    axB.plot(X[:, 0], X[:, 1], ".", ms=1.5, color="#2457d6", alpha=0.35)
    E = ellipse_pts(p, P)
    axB.plot(E[:, 0], E[:, 1], color="#d1242f", lw=1.8, label=f"linearised 2σ ellipse: holds {100 * frac:.0f} %")
    axB.plot(p[0], p[1], "k+", ms=12, label="odometry's estimate")
    axB.grid(alpha=0.3); axB.legend(fontsize=7, loc="lower left")
    axB.set_xlabel("x (m): along the run"); axB.set_ylabel("y (m): sideways (axes not to scale)")
    axB.set_title("where the robot really is after 20 m (noise k = 2e-4 m)")

    ds = sorted(d["act3"])
    r = np.array([d["act3"][x] for x in ds])
    axC.loglog(ds, 1000 * r[:, 2], "-", color="#d1242f", label="sideways (propagated)")
    axC.loglog(ds, 1000 * r[:, 3], "o", color="#d1242f", ms=5, label="sideways (Monte Carlo)")
    axC.loglog(ds, 1000 * r[:, 0], "-", color="#2457d6", label="along (propagated)")
    axC.loglog(ds, 1000 * r[:, 1], "o", color="#2457d6", ms=5, label="along (Monte Carlo)")
    axC.set_xlabel("distance driven (m)"); axC.set_ylabel("σ position (mm)")
    axC.grid(alpha=0.3, which="both"); axC.legend(fontsize=7)
    axC.set_title("random error growth: sideways ∝ d^1.5, along ∝ d^0.5")

    pth = d["paths5"]
    cols = {"truth": "#1b1f24", "wheels only": "#d9822b", "gyro heading only": "#7a4cc2", "gyrodometry": "#2a9d6f"}
    lines = {}
    for name, Pp in pth.items():
        lines[name], = axD.plot([], [], color=cols[name], lw=2.6 if name == "truth" else 1.4, alpha=0.4 if name == "truth" else 1, label=name)
    t0, t1 = d["slip"][0], d["slip"][1]
    i0, i1 = int(t0 / ODO_DT), int(t1 / ODO_DT)
    axD.plot(pth["truth"][i0:i1, 0], pth["truth"][i0:i1, 1], color="#d1242f", lw=6, alpha=0.35, label="slippery patch")
    allp = np.vstack(list(pth.values()))
    axD.set_xlim(allp[:, 0].min() - 0.5, allp[:, 0].max() + 0.5); axD.set_ylim(allp[:, 1].min() - 0.5, allp[:, 1].max() + 0.5)
    axD.set_aspect("equal"); axD.grid(alpha=0.3); axD.legend(fontsize=7, loc="upper left")
    axD.set_title("a wheel slips: wheels, gyro and gyrodometry")

    N = 200

    def update_(i):
        k = int((i + 1) / N * (len(pth["truth"]) - 1))
        for name, Pp in pth.items():
            lines[name].set_data(Pp[: k + 1, 0], Pp[: k + 1, 1])
        return []

    anim = FuncAnimation(fig, update_, frames=N, interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--noise", type=float, default=K_NOISE, help="wheel noise k: variance per metre rolled (m), for acts 3 and 5")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
