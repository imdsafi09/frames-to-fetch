"""Lesson 8.1 simulation: a differential-drive robot and the unicycle model.

In five acts:

  1. wheel speeds to motion: straight, spinning, arcs and pivots, with the turning radius and centre;
  2. odometry: a two-loop drive measured by wheel encoders read at 5–100 Hz, integrated by Euler,
     midpoint and exact-arc steps, against the true path;
  3. wheel-speed limits: a turn asked for beyond the motors, with each wheel clipped or both scaled;
  4. moving sideways, which the wheels forbid: a forward–turn–back–turn wiggle, and a parallel-parking
     S-manoeuvre;
  5. driving to a point: a simple controller from four start poses, one facing away from the goal.

Usage
-----
    python diffdrive_sim.py
    python diffdrive_sim.py --rate 20
    python diffdrive_sim.py --save diffdrive.gif
    python diffdrive_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

R_W, B_W, W_MAX = 0.05, 0.30, 10.0  # wheel radius (m), track width (m), wheel speed limit (rad/s)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def to_body(wl, wr):
    return R_W * (wr + wl) / 2, R_W * (wr - wl) / B_W


def to_wheels(v, om):
    return (v - om * B_W / 2) / R_W, (v + om * B_W / 2) / R_W


def step(kind, p, v, om, dt):
    x, y, th = p
    if kind == "euler":
        return np.array([x + v * np.cos(th) * dt, y + v * np.sin(th) * dt, th + om * dt])
    if kind == "midpoint":
        tm = th + om * dt / 2
        return np.array([x + v * np.cos(tm) * dt, y + v * np.sin(tm) * dt, th + om * dt])
    if abs(om) < 1e-9:
        return np.array([x + v * dt * np.cos(th), y + v * dt * np.sin(th), th])
    t2 = th + om * dt
    return np.array([x + v / om * (np.sin(t2) - np.sin(th)), y - v / om * (np.cos(t2) - np.cos(th)), t2])


def run(cmds, p0=(0.0, 0.0, 0.0), dt=0.005):
    P = [np.array(p0, float)]
    for v, om, T in cmds:
        n = max(1, int(round(T / dt)))
        for _ in range(n):
            P.append(step("exact", P[-1], v, om, T / n))
    return np.array(P)


def go_to_point(p, goal, k_rho=0.8, k_alpha=2.5, v_max=0.5):
    dx, dy = goal[0] - p[0], goal[1] - p[1]
    rho, alpha = np.hypot(dx, dy), float(wrap(np.arctan2(dy, dx) - p[2]))
    return max(0.0, min(k_rho * rho, v_max) * np.cos(alpha)), k_alpha * alpha


# a two-loop drive from wheel commands: v constant, ω a sine (one lobe left, one right)
T8 = 16.0


def fig8_cmd(t):
    v, om = 0.4, 1.2 * np.sin(2 * np.pi * t / T8)
    return to_wheels(v, om)


def fig8_avg(t, dt):
    """The wheel speeds averaged over [t, t + dt]: what the encoders measure (angle turned / dt)."""
    w = 2 * np.pi / T8
    om = 1.2 * (np.cos(w * t) - np.cos(w * (t + dt))) / (w * dt)
    return to_wheels(0.4, om)


# ----------------------------------------------------------------------------- the acts
def run_all(args):
    default = args.rate == 10.0
    print("Lesson 8.1: the differential-drive robot and the unicycle model")
    print(f"   wheel radius {R_W} m, track width {B_W} m, wheel speed limit {W_MAX} rad/s "
          f"(so at most {R_W * W_MAX} m/s, or {2 * R_W * W_MAX / B_W:.2f} rad/s spinning)")

    # 1. wheel speeds to motion
    print("\n1. wheel speeds to motion")
    print("   w_l, w_r (rad/s)   v (m/s)   ω (rad/s)   turning radius   motion")
    cases = [((4, 4), "straight"), ((-4, -4), "straight back"), ((-3, 3), "spin in place"), ((2, 6), "arc left"),
             ((6, 2), "arc right"), ((0, 6), "pivot on the left wheel"), ((-2, 6), "tight arc, centre between the wheels")]
    act1 = []
    for (wl, wr), what in cases:
        v, om = to_body(wl, wr)
        Rr = np.inf if abs(om) < 1e-12 else v / om
        act1.append((wl, wr, v, om, Rr))
        print(f"   {wl:4.0f}, {wr:4.0f}          {v:5.2f}     {om:6.2f}       {'∞' if np.isinf(Rr) else f'{Rr:+.3f} m':>9s}       {what}")

    # 2. integration
    T = T8
    truth = [np.zeros(3)]
    h = 1e-4
    for k in range(int(round(T / h))):
        wl, wr = fig8_cmd((k + 0.5) * h)
        truth.append(step("exact", truth[-1], *to_body(wl, wr), h))
    truth = np.array(truth)
    tt = np.arange(len(truth)) * h
    print(f"\n2. odometry of a two-loop drive ({T:g} s, 0.4 m/s, turning left then right): wheel encoders read at different rates, integrated three ways")
    print("   rate      worst position error (mm):  Euler      midpoint      exact arc")
    act2, paths = {}, {}
    for rate in sorted({5.0, 10.0, 20.0, 50.0, 100.0, args.rate}):
        dt = 1 / rate
        row = []
        for kind in ("euler", "midpoint", "exact"):
            p, P = np.zeros(3), [np.zeros(3)]
            for k in range(int(round(T / dt))):
                wl, wr = fig8_avg(k * dt, dt)  # encoder angle turned over the step / dt
                p = step(kind, p, *to_body(wl, wr), dt)
                P.append(p)
            P = np.array(P)
            ref = truth[np.round(np.arange(len(P)) * dt / h).astype(int)]
            err = np.hypot(*(P[:, :2] - ref[:, :2]).T)
            row.append((err.max(), err[-1]))
            if rate == args.rate:
                paths[kind] = P
        act2[rate] = row
        print(f"   {rate:5.0f} Hz                              {1000 * row[0][0]:8.2f}    {1000 * row[1][0]:8.3f}      {1000 * row[2][0]:8.3f}")
    print("   (the exact arc assumes constant wheel speeds within a step: the only error left is that they change)")

    # 3. limits
    v_c, om_c = 0.45, 2.0
    wl, wr = to_wheels(v_c, om_c)
    clip = to_body(np.clip(wl, -W_MAX, W_MAX), np.clip(wr, -W_MAX, W_MAX))
    k = max(abs(wl), abs(wr)) / W_MAX
    scaled = (v_c / k, om_c / k)
    print(f"\n3. asked for v = {v_c} m/s, ω = {om_c} rad/s (radius {v_c / om_c:.3f} m): wheels {wl:.1f}, {wr:.1f} rad/s, beyond ±{W_MAX:g}")
    print("   method                     v (m/s)   ω (rad/s)   radius     after 1.5 s: off the intended arc")
    ideal = run([(v_c, om_c, 1.5)])
    act3 = {}
    for name, (v, om) in (("clip each wheel", clip), ("scale both (same arc)", scaled)):
        P = run([(v, om, 1.5)])
        cx, cy = 0.0, v_c / om_c  # the intended circle
        off = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - v_c / om_c).max()
        act3[name] = (v, om, v / om, off, P)
        print(f"   {name:25s}  {v:6.3f}    {om:6.3f}     {v / om:.3f} m    {1000 * off:6.1f} mm")

    # 4. sideways
    print("\n4. moving 0.20 m sideways, which the wheels never do directly")
    print("   wiggle (forward d = 0.10 m, turn φ, back d, turn back): side shift per cycle d·sin φ")
    print("   φ        shift per cycle   forward creep   cycles for 0.20 m   distance driven")
    act4 = {}
    d = 0.10
    for phi_deg in (5, 10, 20, 45, 90):
        phi = np.radians(phi_deg)
        P = run([(0.2, 0.0, d / 0.2), (0.0, 1.0, phi), (-0.2, 0.0, d / 0.2), (0.0, -1.0, phi)])
        side, fwd = abs(P[-1][1]), P[-1][0]
        n = int(np.ceil(0.20 / side))
        act4[phi_deg] = (side, fwd, n, P)
        print(f"   {phi_deg:3d}°      {1000 * side:6.1f} mm          {1000 * fwd:5.1f} mm         {n:4d}            {2 * d * n:5.2f} m")
    Rp = 0.30
    phi = np.arccos(1 - 0.20 / (2 * Rp))
    park = run([(-0.2, 0.2 / Rp, Rp * phi / 0.2), (-0.2, -0.2 / Rp, Rp * phi / 0.2)])  # reverse into a space on the right
    print(f"   parallel parking: two reverse arcs of radius {Rp} m and {np.degrees(phi):.1f}° each shift it {1000 * abs(park[-1][1]):.0f} mm sideways,")
    print(f"   using {1000 * abs(park[-1][0]):.0f} mm of length along the kerb, heading back to {np.degrees(wrap(park[-1][2])):.1f}°")

    # 5. go to point
    goal = (2.0, 1.0)
    print(f"\n5. driving to the point {goal} from four starting poses (k_ρ = 0.8, k_α = 2.5, at most 0.5 m/s)")
    print("   start pose                 time     path length   straight-line distance   final error")
    act5 = []
    for p0 in ((0.0, 0.0, 0.0), (0.0, 2.0, -np.pi / 2), (3.5, 0.0, np.pi / 2), (2.5, 1.2, 0.0)):
        p, P, t = np.array(p0), [np.array(p0)], 0.0
        while np.hypot(p[0] - goal[0], p[1] - goal[1]) > 0.01 and t < 30:
            p = step("exact", p, *go_to_point(p, goal), 0.01)
            P.append(p)
            t += 0.01
        P = np.array(P)
        L = np.sum(np.hypot(*np.diff(P[:, :2], axis=0).T))
        D = np.hypot(p0[0] - goal[0], p0[1] - goal[1])
        act5.append((p0, t, L, D, np.hypot(p[0] - goal[0], p[1] - goal[1]), P))
        print(f"   ({p0[0]:.1f}, {p0[1]:.1f}, {np.degrees(p0[2]):5.0f}°)        {t:5.2f} s   {L:5.2f} m        {D:5.2f} m                 {1000 * act5[-1][4]:4.1f} mm")

    if args.headless:
        assert np.isclose(act1[2][2], 0) and np.isclose(act1[5][4], B_W / 2) and abs(act1[6][4]) < B_W / 2
        e, m, x = act2[10.0]
        assert e[0] > 20 * m[0] and e[0] > 20 * x[0]
        assert np.isclose(act2[20.0][0][0] / act2[10.0][0][0], 0.5, atol=0.08)  # Euler: first order in dt
        assert act3["clip each wheel"][3] > 0.05 and act3["scale both (same arc)"][3] < 1e-6
        sides = [act4[k][0] for k in (5, 10, 20)]
        assert sides[1] / sides[0] > 1.9 and np.isclose(abs(park[-1][1]), 0.20, atol=1e-3) and abs(wrap(park[-1][2])) < 1e-6
        assert all(r[4] < 0.011 for r in act5) and all(r[2] >= r[3] - 1e-9 for r in act5)
        if default:
            assert act2[10.0][0][0] > 0.02
        print("\nheadless checks passed")
        return 0

    animate(dict(truth=truth, paths=paths, act3=act3, ideal=ideal, act4=act4, park=park, act5=act5, goal=goal, rate=args.rate), args)
    return 0


# ----------------------------------------------------------------------------
def robot_patch(ax, color):
    import matplotlib.patches as mp
    body = mp.Polygon(np.zeros((5, 2)), closed=True, fc=color, ec="#1b1f24", alpha=0.85, zorder=5)
    ax.add_patch(body)
    return body


def robot_shape(p, s=1.0):
    x, y, th = p
    pts = np.array([[0.2, 0], [0.08, 0.15], [-0.12, 0.15], [-0.12, -0.15], [0.08, -0.15]]) * s
    c, si = np.cos(th), np.sin(th)
    return pts @ np.array([[c, si], [-si, c]]) + [x, y]


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.18, left=0.05, right=0.97, top=0.9, bottom=0.07)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle("Lesson 8.1: the differential-drive robot", fontsize=12, fontweight="bold")
    cols = {"euler": "#d9822b", "midpoint": "#2a9d6f", "exact": "#2457d6"}

    tr = d["truth"]
    axA.plot(tr[:, 0], tr[:, 1], color="#1b1f24", lw=2.5, alpha=0.25, label="true path")
    for k, P in d["paths"].items():
        axA.plot(P[:, 0], P[:, 1], color=cols[k], lw=1.3, label=f"{k}, {d['rate']:g} Hz")
    axA.set_aspect("equal"); axA.grid(alpha=0.3); axA.legend(fontsize=7, loc="upper right")
    axA.set_title(f"odometry of a two-loop drive at {d['rate']:g} Hz, integrated three ways")
    rA = robot_patch(axA, "#9aa2ad")

    for name, (v, om, Rr, off, P) in d["act3"].items():
        axB.plot(P[:, 0], P[:, 1], lw=1.6, label=f"{name}: radius {Rr:.3f} m", color="#d1242f" if "clip" in name else "#2457d6")
    axB.plot(d["ideal"][:, 0], d["ideal"][:, 1], "k--", lw=1, label="intended arc")
    axB.set_aspect("equal"); axB.grid(alpha=0.3); axB.legend(fontsize=7, loc="lower right")
    axB.set_title("a turn beyond the wheel limits: clip or scale")

    for phi, (side, fwd, n, P) in d["act4"].items():
        if phi in (10, 45):
            axC.plot(P[:, 0], P[:, 1], lw=1.4, label=f"wiggle, φ = {phi}°: {1000 * side:.0f} mm per cycle")
    pk = d["park"]
    axC.plot(pk[:, 0], pk[:, 1], color="#7a4cc2", lw=2, label="parallel parking (two reverse arcs)")
    axC.set_aspect("equal"); axC.grid(alpha=0.3); axC.legend(fontsize=7, loc="upper left")
    axC.set_title("moving sideways takes a manoeuvre"); axC.set_ylim(-0.32, 0.1)
    rC = robot_patch(axC, "#7a4cc2")

    axD.plot(*d["goal"], "*", color="#d1242f", ms=14, zorder=6)
    rD = []
    for p0, t, L, D, err, P in d["act5"]:
        line, = axD.plot(P[:, 0], P[:, 1], lw=1.3)
        rD.append((robot_patch(axD, line.get_color()), P))
    axD.set_aspect("equal"); axD.grid(alpha=0.3)
    axD.set_title("driving to a point from four starting poses")

    N = 200

    def update(i):
        f = i / (N - 1)
        rA.set_xy(robot_shape(tr[int(f * (len(tr) - 1))], 0.5))
        rC.set_xy(robot_shape(pk[int(f * (len(pk) - 1))], 0.4))
        for patch, P in rD:
            patch.set_xy(robot_shape(P[min(len(P) - 1, int(f * 1.3 * (len(P) - 1)))], 0.8))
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
    p.add_argument("--rate", type=float, default=10.0, help="the command and integration rate drawn in act 2 (Hz)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run_all(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
