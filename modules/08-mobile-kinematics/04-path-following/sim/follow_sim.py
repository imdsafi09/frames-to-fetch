"""Lesson 8.4 simulation: path following with pure pursuit and the Stanley controller.

A car (Lesson 8.2's bicycle: 2.7 m wheelbase, ±35° lock) with a real steering actuator (a 0.15 s lag,
at most 0.6 rad/s) follows a 219 m test course: a straight, a 90° left curve of radius 25 m, a straight,
a 3.5 m lane change, a 90° right curve and a final straight. In five acts:

  1. pure pursuit at 10 m/s, with a little localisation noise, and lookahead distances from 1.5 m to 20 m:
     cutting corners against a busy, unstable steering wheel;
  2. speed: a fixed lookahead against one that grows with speed, from 3 to 14 m/s;
  3. the Stanley controller, with gains from 0.5 to 10;
  4. recovering from a 2 m offset, and Stanley's exponential convergence;
  5. stability: pure pursuit with a slow steering actuator, the kinematic prediction (ζ = 0.707) and
     what the lag does to it.

Usage
-----
    python follow_sim.py
    python follow_sim.py --speed 10
    python follow_sim.py --save follow.gif
    python follow_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

L, DMAX, TAU, RATE, DT = 2.7, np.radians(35), 0.15, 0.6, 0.01


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def course(ds=0.2):
    """The test course as a polyline, and the arc length where each part begins."""
    pts, marks = [np.zeros(2)], {}
    th = 0.0

    def straight(n_m):
        nonlocal th
        for _ in range(int(round(n_m / ds))):
            pts.append(pts[-1] + ds * np.array([np.cos(th), np.sin(th)]))

    def arc(R, ang):
        nonlocal th
        n = int(round(abs(ang) * R / ds))
        for _ in range(n):
            th += ang / n
            pts.append(pts[-1] + ds * np.array([np.cos(th - ang / n / 2), np.sin(th - ang / n / 2)]))

    def lane_change(shift, length):
        n = int(round(length / ds))
        base = pts[-1].copy()
        u = np.array([np.cos(th), np.sin(th)]); w = np.array([-np.sin(th), np.cos(th)])
        for i in range(1, n + 1):
            pts.append(base + u * length * i / n + w * shift * (1 - np.cos(np.pi * i / n)) / 2)

    s = lambda: len(pts) * ds
    straight(30); marks["left curve"] = s(); arc(25, np.pi / 2); marks["straight"] = s(); straight(30)
    marks["lane change"] = s(); lane_change(-3.5, 30); straight(20); marks["right curve"] = s(); arc(25, -np.pi / 2)
    marks["final straight"] = s(); straight(30)
    P = np.array(pts)
    return P, np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))], marks


class Path:
    def __init__(self, P):
        self.P = P
        self.s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
        self.i = 0

    def project(self, q, window=(30, 80)):
        """Nearest point near the last one found: (s, e (positive = left), path heading)."""
        P = self.P
        a, b = max(0, self.i - window[0]), min(len(P) - 1, self.i + window[1])
        A, D = P[a:b], P[a + 1:b + 1] - P[a:b]
        dd = np.einsum("ij,ij->i", D, D)
        t = np.clip(np.einsum("ij,ij->i", q - A, D) / dd, 0, 1)
        F = A + t[:, None] * D
        k = int(np.argmin(np.hypot(*(F - q).T)))
        self.i = a + k
        psi = np.arctan2(D[k, 1], D[k, 0])
        r = q - F[k]
        return self.s[a + k] + t[k] * np.sqrt(dd[k]), -r[0] * np.sin(psi) + r[1] * np.cos(psi), psi

    def at(self, s):
        s = np.clip(s, 0, self.s[-1])
        return np.array([np.interp(s, self.s, self.P[:, 0]), np.interp(s, self.s, self.P[:, 1])])


def step(p, v, d, dt=DT):
    x, y, th = p
    om = v * np.tan(d) / L
    if abs(om) < 1e-12:
        return np.array([x + v * dt * np.cos(th), y + v * dt * np.sin(th), th])
    t2 = th + om * dt
    return np.array([x + v / om * (np.sin(t2) - np.sin(th)), y - v / om * (np.cos(t2) - np.cos(th)), t2])


NOISE = (0.03, np.radians(0.3))                 # localisation noise: σ position (m), σ heading (rad), each control step


def actuator(d, cmd, tau=TAU, rate=RATE):
    tgt = float(np.clip(cmd, -DMAX, DMAX))
    move = tgt - d if tau <= DT else (tgt - d) * DT / tau
    return d + float(np.clip(move, -rate * DT, rate * DT))


def run(P, v, kind, gain, pose0=None, tau=TAU, rate=RATE, T=None, ksoft=1.0, noise=None, seed=1):
    """Drive the path with pure pursuit (gain = lookahead, or a function of v) or Stanley (gain = k).
    The controller sees the pose with `noise` added; the errors are measured from the true pose at the
    controller's reference point (rear axle for pure pursuit, front axle for Stanley).
    Returns poses, errors, arc lengths and steering angles; stops at the end of the path or if the car
    leaves the road (more than 5 m off)."""
    rng = np.random.default_rng(seed)
    ctrl_path, true_path = Path(P), Path(P)
    p = np.array([0.0, 0.0, 0.0]) if pose0 is None else np.array(pose0, float)
    d = 0.0
    poses, errs, ss, ds_ = [p], [], [], []
    T = T if T is not None else true_path.s[-1] / v + 5
    off = 0.0 if kind == "pp" else L
    for _ in range(int(round(T / DT))):
        q = p if noise is None else p + np.r_[rng.normal(0, noise[0], 2), rng.normal(0, noise[1])]
        if kind == "pp":
            s_c, _, _ = ctrl_path.project(q[:2])
            Ld = gain(v) if callable(gain) else gain
            g = ctrl_path.at(s_c + Ld)
            alpha = wrap(np.arctan2(g[1] - q[1], g[0] - q[0]) - q[2])
            cmd = np.arctan2(2 * L * np.sin(alpha), np.hypot(g[0] - q[0], g[1] - q[1]))
        else:
            f = q[:2] + L * np.array([np.cos(q[2]), np.sin(q[2])])
            _, e_c, psi = ctrl_path.project(f)
            cmd = -wrap(q[2] - psi) - np.arctan2(gain * e_c, ksoft + v)
        s, e, _ = true_path.project(p[:2] + off * np.array([np.cos(p[2]), np.sin(p[2])]))
        errs.append(e); ss.append(s)
        d = actuator(d, cmd, tau, rate)
        ds_.append(d)
        p = step(p, v, d)
        poses.append(p)
        if s >= true_path.s[-1] - 0.5 or abs(e) > 5:
            break
    return np.array(poses), np.array(errs), np.array(ss), np.array(ds_)


def metrics(errs, ss, marks, end, D=None):
    """worst |e|, RMS e, and the RMS steering rate (deg/s): how hard the steering works. inf if the car left the road."""
    if ss[-1] < end - 1:
        return np.inf, np.inf, np.inf
    act = np.degrees(np.sqrt(np.mean((np.diff(D) / DT) ** 2))) if D is not None else np.nan
    return np.max(np.abs(errs)), np.sqrt(np.mean(errs**2)), act


def where_worst(errs, ss, marks):
    s = ss[np.argmax(np.abs(errs))]
    name = "start"
    for k, v in sorted(marks.items(), key=lambda kv: kv[1]):
        if s >= v:
            name = k
    return name


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    default = args.speed == 10.0
    v = args.speed
    P, S, marks = course()
    end = S[-1]
    print("Lesson 8.4: path following with pure pursuit and Stanley")
    print(f"   car: wheelbase {L} m, lock ±35°, steering lag {TAU} s, steering rate ≤ {RATE} rad/s;  course {end:.0f} m:"
          " straight, 90° left (R 25 m), straight, 3.5 m lane change, 90° right (R 25 m), straight")

    # 1. pure pursuit lookahead
    print(f"\n1. pure pursuit at {v:g} m/s, with localisation noise (σ {100 * NOISE[0]:.0f} cm, {np.degrees(NOISE[1]):.1f}°): the lookahead distance")
    print("   lookahead   worst |e|   where              RMS e      steering activity (RMS rate)")
    act1 = {}
    for Ld in (1.5, 2.5, 4.0, 6.0, 10.0, 20.0):
        poses, E, ss, D = run(P, v, "pp", Ld, noise=NOISE)
        m = metrics(E, ss, marks, end, D)
        act1[Ld] = (*m, where_worst(E, ss, marks), poses)
        if np.isinf(m[0]):
            print(f"   {Ld:5.1f} m     left the road at s = {ss[-1]:.0f} m (unstable)")
        else:
            print(f"   {Ld:5.1f} m     {m[0]:6.3f} m   {act1[Ld][3]:16s}  {m[1]:6.3f} m      {m[2]:6.1f}°/s")

    # 2. speed
    print("\n2. speed: a fixed 2.5 m lookahead against L_d = max(2.5 m, 0.5 s × v), with the same noise")
    print("   speed      fixed 2.5 m: worst |e|, steering activity      scaled: lookahead, worst |e|, steering activity")
    act2 = {}
    fmt = lambda m: "left the road" if np.isinf(m[0]) else f"{m[0]:6.3f} m, {m[2]:5.1f}°/s"
    for vv in (3.0, 6.0, 10.0, 14.0):
        a = run(P, vv, "pp", 2.5, noise=NOISE)
        b = run(P, vv, "pp", lambda u: max(2.5, 0.5 * u), noise=NOISE)
        ma, mb = metrics(a[1], a[2], marks, end, a[3]), metrics(b[1], b[2], marks, end, b[3])
        act2[vv] = (ma, mb)
        print(f"   {vv:4.0f} m/s    {fmt(ma):>24s}                     {max(2.5, 0.5 * vv):4.1f} m, {fmt(mb):>22s}")

    # 3. Stanley
    print(f"\n3. Stanley at {v:g} m/s with the same noise (errors at the front axle; k_soft = 1 m/s)")
    print("   gain k     worst |e|   where              RMS e      steering activity")
    act3 = {}
    for k in (0.5, 1.0, 2.5, 5.0, 10.0):
        poses, E, ss, D = run(P, v, "st", k, noise=NOISE)
        m = metrics(E, ss, marks, end, D)
        act3[k] = (*m, where_worst(E, ss, marks), poses)
        if np.isinf(m[0]):
            print(f"   {k:5.1f}      left the road at s = {ss[-1]:.0f} m (unstable)")
        else:
            print(f"   {k:5.1f}      {m[0]:6.3f} m   {act3[k][3]:16s}  {m[1]:6.3f} m      {m[2]:6.1f}°/s")

    # 4. recovery
    LINE = np.c_[np.linspace(-5, 200, 1026), np.zeros(1026)]
    print(f"\n4. recovering from a 2 m offset on a straight road at {v:g} m/s (no noise)")
    print("   controller               to within 0.1 m: time, distance     overshoot")
    act4 = {}
    for name, kind, g in (("pure pursuit, L_d = 5", "pp", 5.0), ("pure pursuit, L_d = 10", "pp", 10.0), ("Stanley, k = 1", "st", 1.0), ("Stanley, k = 2.5", "st", 2.5)):
        poses, E, ss, D = run(LINE, v, kind, g, pose0=(0.0, 2.0, 0.0), T=12.0)
        inside = np.abs(E) < 0.1
        idx = next((i for i in range(len(E)) if inside[i:].all()), None)
        t_in = np.nan if idx is None else idx * DT
        over = max(0.0, -E.min()) / 2.0
        act4[name] = (t_in, t_in * v, over, poses, E)
        print(f"   {name:22s}   {t_in:5.2f} s, {t_in * v:5.1f} m                {100 * over:5.1f} %")
    # Stanley's linear behaviour: for small errors e(t) = e0 exp(-k v t / (k_soft + v))
    _, E, _, _ = run(LINE, v, "st", 1.0, pose0=(0.0, 0.2, 0.0), tau=0.0, rate=1e9, T=3.0)
    lin = (E[100] / E[0], np.exp(-1.0 * v / (1.0 + v)))
    print(f"   Stanley, k = 1, from 0.2 m with ideal steering: after 1 s the error is {lin[0]:.3f} of the start; "
          f"exp(−k v t / (k_soft + v)) = {lin[1]:.3f}")

    # 5. stability with lag
    print("\n5. stability at 10 m/s from a 0.5 m offset: overshoot of pure pursuit (kinematic theory: ζ = 0.707, 4.3 %)")
    print("   lookahead     ideal steering     lag 0.15 s     lag 0.4 s      (lags with the 0.6 rad/s rate limit)")
    act5 = {}
    for Ld in (2.0, 4.0, 6.0, 10.0):
        row = []
        for tau, rate in ((0.0, 1e9), (0.15, RATE), (0.4, RATE)):
            poses, E, ss, D = run(LINE, 10.0, "pp", Ld, pose0=(0.0, 0.5, 0.0), tau=tau, rate=rate, T=10.0)
            over = max(0.0, -E.min()) / 0.5
            grows = len(E) < 999 or np.max(np.abs(E[-200:])) > 0.25
            row.append((over, grows, E))
        act5[Ld] = row
        txt = ["unstable" if g else f"{100 * o:5.1f} %" for o, g, _ in row]
        print(f"   {Ld:5.1f} m        {txt[0]:>9s}          {txt[1]:>9s}      {txt[2]:>9s}")

    if args.headless:
        r = act1
        assert r[20.0][0] > 5 * r[4.0][0] and r[20.0][3] != "start"      # a long lookahead cuts corners
        assert r[2.5][2] > 2 * r[10.0][2]                                 # a short one works the steering hard
        assert act3[10.0][2] > 2 * act3[1.0][2] and act3[0.5][0] > act3[5.0][0]
        assert act4["Stanley, k = 2.5"][0] < act4["Stanley, k = 1"][0]
        assert act4["pure pursuit, L_d = 5"][0] < act4["pure pursuit, L_d = 10"][0]
        assert abs(lin[0] - lin[1]) < 0.02
        assert all(0.03 < act5[Ld][0][0] < 0.06 for Ld in act5)            # ζ = 0.707 without lag, any lookahead
        assert act5[2.0][2][1] and not act5[10.0][2][1]                    # short lookahead + slow steering: unstable
        assert act5[4.0][1][0] < act5[4.0][2][0]
        if default:
            assert np.isinf(act1[1.5][0])
            assert act2[14.0][1][2] < act2[14.0][0][2]
        print("\nheadless checks passed")
        return 0

    animate(dict(P=P, act1=act1, act3=act3, act4=act4, act5=act5, v=v), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.6))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.16, left=0.05, right=0.97, top=0.9, bottom=0.07)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle(f"Lesson 8.4: path following at {d['v']:g} m/s", fontsize=12, fontweight="bold")
    P = d["P"]
    runs = []
    for ax, items, title in ((axA, [("pure pursuit, L_d = 4 m", d["act1"][4.0][4], "#2457d6"), ("pure pursuit, L_d = 20 m", d["act1"][20.0][4], "#d1242f")], "pure pursuit: short and long lookahead"),
                             (axB, [("Stanley, k = 0.5", d["act3"][0.5][4], "#7a4cc2"), ("Stanley, k = 2.5", d["act3"][2.5][4], "#2a9d6f")], "Stanley: low and high gain")):
        ax.plot(P[:, 0], P[:, 1], color="#1b1f24", lw=4, alpha=0.18, label="path")
        for lab, poses, col in items:
            line, = ax.plot([], [], color=col, lw=1.4, label=lab)
            dot, = ax.plot([], [], "o", color=col, ms=5)
            runs.append((line, dot, poses))
        ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="upper left"); ax.set_title(title + " (the left curve)")
        ax.set_xlim(22, 66); ax.set_ylim(-4, 36)

    for name, (t_in, dist, over, poses, E) in d["act4"].items():
        axC.plot(np.arange(len(E)) * DT, E, lw=1.4, label=f"{name}: {t_in:.1f} s")
    axC.axhline(0, color="#1b1f24", lw=0.8); axC.axhspan(-0.1, 0.1, color="#2a9d6f", alpha=0.1)
    axC.set_xlabel("time (s)"); axC.set_ylabel("cross-track error (m)"); axC.grid(alpha=0.3); axC.legend(fontsize=7)
    axC.set_title("recovering from a 2 m offset"); axC.set_xlim(0, 8)

    for Ld, col in ((2.0, "#d1242f"), (6.0, "#2457d6"), (10.0, "#2a9d6f")):
        for (over, grows, E), ls, lab in zip(d["act5"][Ld], ("-", "--", ":"), ("ideal", "lag 0.15 s", "lag 0.4 s")):
            if lab == "lag 0.15 s":
                continue
            axD.plot(np.arange(len(E)) * DT, E, color=col, ls=ls, lw=1.3, label=f"L_d = {Ld:g} m, {lab}")
    axD.axhline(0, color="#1b1f24", lw=0.8)
    axD.set_ylim(-0.8, 0.8); axD.set_xlim(0, 6); axD.grid(alpha=0.3); axD.legend(fontsize=7, ncol=2)
    axD.set_xlabel("time (s)"); axD.set_ylabel("cross-track error (m)")
    axD.set_title("pure pursuit at 10 m/s: steering lag needs a longer lookahead")

    N = 220

    def update(i):
        for line, dot, poses in runs:
            k = int((i + 1) / N * (len(poses) - 1))
            line.set_data(poses[: k + 1, 0], poses[: k + 1, 1])
            dot.set_data([poses[k, 0]], [poses[k, 1]])
        return []

    anim = FuncAnimation(fig, update, frames=N, interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speed", type=float, default=10.0, help="speed for acts 1, 3 and 4 (m/s)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
