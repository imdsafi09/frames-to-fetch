"""Lesson 1.3 simulation: gimbal lock in flight.

An aircraft flies level, rolls to a 90° knife-edge, rolls back, then flies a
full vertical loop, with a pilot's small corrections throughout. Its gyro is
sampled at a fixed rate (100 Hz by default) and each sample feeds four attitude
integrators:

  ZYX     yaw-pitch-roll: one update of the Euler-angle rate equations per sample
  XYZ     another Tait-Bryan sequence, same method
  ZXZ     a proper Euler sequence, same method
  matrix  R ← R exp([ω]x Δt)  (Lesson 1.2): no angles, no singularity

Each Euler sequence has its singularity in a different place. As the flight
passes near one, that sequence's angle rates spike far above the body's real
rotation rate, and the fixed-rate update can't keep up. The error it picks up
there never goes away. The report shows how much error each part of the flight
adds to each integrator.

Usage
-----
    python aerobatics_euler_sim.py
    python aerobatics_euler_sim.py --rate 1000          # faster helps... at 10x the cost
    python aerobatics_euler_sim.py --method rk4         # a better update helps too
    python aerobatics_euler_sim.py --wobble 0.1         # a smoother pilot passes closer to lock
    python aerobatics_euler_sim.py --sequences ZYX
    python aerobatics_euler_sim.py --save flight.gif
    python aerobatics_euler_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

# ----------------------------------------------------------------------------
# Rotation helpers


def rot(axis, t):
    c, s = np.cos(t), np.sin(t)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


E = {"x": np.array([1.0, 0, 0]), "y": np.array([0, 1.0, 0]), "z": np.array([0, 0, 1.0])}


def euler_to_R(seq, q):
    a, b, c = seq.lower()
    return rot(a, q[0]) @ rot(b, q[1]) @ rot(c, q[2])


def rate_matrix(seq, q):
    a, b, c = seq.lower()
    R2t, R3t = rot(b, q[1]).T, rot(c, q[2]).T
    return np.column_stack([R3t @ R2t @ E[a], R3t @ E[b], E[c]])


def R_to_euler(seq, R):
    """Initial angles for the three sequences used here (formulas derived in the lesson)."""
    if seq == "ZYX":
        return np.array([np.arctan2(R[1, 0], R[0, 0]), np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0])),
                         np.arctan2(R[2, 1], R[2, 2])])
    if seq == "XYZ":  # R = Rx(a) Ry(b) Rz(c): r13 = sin b
        return np.array([np.arctan2(-R[1, 2], R[2, 2]), np.arctan2(R[0, 2], np.hypot(R[0, 0], R[0, 1])),
                         np.arctan2(-R[0, 1], R[0, 0])])
    if seq == "ZXZ":  # R = Rz(a) Rx(b) Rz(c): r33 = cos b
        return np.array([np.arctan2(R[0, 2], -R[1, 2]), np.arctan2(np.hypot(R[2, 0], R[2, 1]), R[2, 2]),
                         np.arctan2(R[2, 0], R[2, 1])])
    raise ValueError(seq)


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def angle_between(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1))))


# ----------------------------------------------------------------------------
# The flight: body frame x forward, y left, z up

def bump(t, t0, T, angle):
    """Raised-cosine rate profile on [t0, t0+T] whose integral is `angle`."""
    if t < t0 or t > t0 + T:
        return 0.0
    return angle / T * (1 - np.cos(2 * np.pi * (t - t0) / T))


PHASES = [  # (start, duration, label)
    (0.0, 1.5, "level"),
    (1.5, 2.0, "roll to knife-edge"),
    (3.5, 1.0, "knife-edge"),
    (4.5, 2.0, "roll back"),
    (6.5, 1.0, "level"),
    (7.5, 6.0, "vertical loop"),
    (13.5, 1.5, "level"),
]
DURATION = 15.0
R0 = rot("z", np.radians(90)) @ rot("y", np.radians(-3))  # heading 90°, nose 3° up


WOBBLE = 1.0  # scale of the pilot's small corrections (set by --wobble)


def omega_body(t):
    p = bump(t, 1.5, 2.0, np.pi / 2) + bump(t, 4.5, 2.0, -np.pi / 2)  # roll out and back
    q = bump(t, 7.5, 6.0, -2 * np.pi)  # loop: nose up (negative pitch with z up)
    # small pilot corrections, so nothing is ever perfectly aligned. The smoother the
    # pilot, the closer the flight passes to each sequence's singularity.
    p += WOBBLE * 0.04 * np.sin(1.3 * t + 0.4)
    q += WOBBLE * 0.03 * np.sin(0.9 * t + 1.1)
    r = WOBBLE * 0.05 * np.sin(0.7 * t + 2.0)
    return np.array([p, q, r])


def truth(times, substeps=20):
    R = R0.copy()
    out = [R]
    for t0, t1 in zip(times[:-1], times[1:]):
        h = (t1 - t0) / substeps
        for i in range(substeps):
            R = R @ exp_so3(omega_body(t0 + (i + 0.5) * h) * h)
        out.append(R)
    return np.array(out)


# ----------------------------------------------------------------------------
# Integrators

def gyro_samples(times):
    """One reading per interval, held constant until the next (what a real IMU delivers)."""
    h = times[1] - times[0]
    return np.array([omega_body(t + h / 2) for t in times[:-1]])


def integrate_euler(seq, times, omegas, method):
    """Per-sample update of the Euler angles from  q̇ = J(q)⁻¹ ω.

    method "euler": q ← q + Δt q̇        (what most hand-written flight code does)
    method "rk4":   classic RK4 with the sample held over the step
    Returns angles, |det J| and the angle-rate magnitude |q̇| at every step.
    """
    q = R_to_euler(seq, R0)
    qs, dets, rates = [q.copy()], [abs(np.linalg.det(rate_matrix(seq, q)))], [0.0]
    for h, w in zip(np.diff(times), omegas):
        f = lambda q: np.linalg.solve(rate_matrix(seq, q), w)
        k1 = f(q)
        if method == "euler":
            q = q + h * k1
        else:
            k2 = f(q + h / 2 * k1)
            k3 = f(q + h / 2 * k2)
            k4 = f(q + h * k3)
            q = q + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        qs.append(q.copy())
        dets.append(abs(np.linalg.det(rate_matrix(seq, q))))
        rates.append(float(np.linalg.norm(k1)))
    return np.array(qs), np.array(dets), np.degrees(rates)


def integrate_matrix(times, omegas):
    """Lesson 1.2's update: exact for a held gyro sample."""
    R = R0.copy()
    out = [R]
    for h, w in zip(np.diff(times), omegas):
        R = R @ exp_so3(w * h)
        out.append(R)
    return np.array(out)


COLORS = {"ZYX": "#2457d6", "XYZ": "#d9822b", "ZXZ": "#8b3fd1", "matrix": "#2e9d4a"}


def run(args):
    global WOBBLE
    WOBBLE = args.wobble
    dt = 1.0 / args.rate
    times = np.arange(0, DURATION + 1e-9, dt)
    Rtrue = truth(times, substeps=max(2, int(4000 / args.rate)))
    omegas = gyro_samples(times)
    body_rate = np.degrees(np.r_[0.0, np.linalg.norm(omegas, axis=1)])
    seqs = [s.strip().upper() for s in args.sequences.split(",")]

    results = {}
    for seq in seqs:
        qs, dets, rates = integrate_euler(seq, times, omegas, args.method)
        Rs = np.array([euler_to_R(seq, q) for q in qs])
        results[seq] = dict(R=Rs, err=np.array([angle_between(R, T) for R, T in zip(Rs, Rtrue)]), det=dets, rate=rates)
    Rm = integrate_matrix(times, omegas)
    results["matrix"] = dict(R=Rm, err=np.array([angle_between(R, T) for R, T in zip(Rm, Rtrue)]),
                             det=np.ones(len(times)), rate=body_rate)

    # ---- report: where does each integrator pick up its error?
    report = [(lbl, t0, t0 + T) for (t0, T, lbl) in PHASES if lbl in ("roll to knife-edge", "knife-edge", "roll back", "vertical loop")]
    print(f"Aerobatic flight, {DURATION:g} s. Gyro at {args.rate:g} Hz, Euler-angle update: {args.method}, wobble {args.wobble:g}")
    print(f"The aircraft itself never turns faster than {body_rate.max():.0f}°/s.\n")
    hdr = "".join(f"{lbl:>20}" for lbl, *_ in report)
    print(f"  {'':<8}{'closest to lock':>17}{'peak angle rate':>17}   error added during:{'':>3}{'final':>8}")
    print(f"  {'':<8}{'min |det J|':>17}{'(°/s)':>17}{hdr}")
    for name, r in results.items():
        added = []
        for lbl, a, b in report:
            ia, ib = np.searchsorted(times, a), min(np.searchsorted(times, b), len(times) - 1)
            added.append(f"{r['err'][ib] - r['err'][ia]:>+19.3f}°")
        closest = "never" if name == "matrix" else f"{np.min(r['det']):.1e}"
        print(f"  {name:<8}{closest:>17}{r['rate'].max():>17.0f}{''.join(added)}{r['err'][-1]:>8.3f}°")

    if args.headless:
        assert results["matrix"]["err"].max() < 0.05, "the rotation-matrix integrator should track the flight"
        if "ZYX" in results and (args.rate, args.method, args.wobble) == (100.0, "euler", 1.0):
            # the lesson text relies on this: the loop leaves ZYX with a lasting error of several degrees
            assert results["ZYX"]["err"][-1] > 2.0, "expected the loop to leave ZYX with a lasting error"
        return 0

    animate(times, Rtrue, results, args)
    return 0


# ----------------------------------------------------------------------------

def aircraft_lines(R, o, k=0.55):
    """Stick aircraft: fuselage, wing, fin (each a 2-point segment)."""
    segs = [([0.9, 0, 0], [-0.7, 0, 0]), ([0.1, 0.95, 0], [0.1, -0.95, 0]), ([-0.7, 0, 0], [-0.7, 0, 0.4]),
            ([-0.68, 0.35, 0], [-0.68, -0.35, 0])]
    return [(o + R @ (np.array(a) * k), o + R @ (np.array(b) * k)) for a, b in segs]


def animate(times, Rtrue, results, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    names = list(results)
    fig = plt.figure(figsize=(13.5, 7.2))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.3, 1], hspace=0.55)
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    axE = fig.add_subplot(gs[0, 1])
    axR = fig.add_subplot(gs[1, 1])
    axD = fig.add_subplot(gs[2, 1])
    fig.suptitle("Lesson 1.3: gimbal lock in flight", fontsize=12, fontweight="bold")

    spacing = 1.6
    offs = {n: np.array([0.0, (i - (len(names) - 1) / 2) * spacing, 0.0]) for i, n in enumerate(names)}
    half = spacing * len(names) / 2
    ax3.set_xlim(-1, 1)
    ax3.set_ylim(-half, half)
    ax3.set_zlim(-1, 1)
    ax3.set_box_aspect((2, 2 * half, 2))
    ax3.view_init(elev=16, azim=-25)
    ax3.set_xticks([]); ax3.set_yticks([]); ax3.set_zticks([])
    ax3.set_title("each integrator (colour) vs the true attitude (grey)")
    art = {}
    for n in names:
        art[n] = dict(
            est=[ax3.plot([], [], [], color=COLORS[n], lw=2.4)[0] for _ in range(4)],
            true=[ax3.plot([], [], [], color="#9aa2ad", lw=1, ls="--")[0] for _ in range(4)],
        )
        ax3.text(*(offs[n] + [0, 0, 0.85]), n, ha="center", color=COLORS[n], fontweight="bold")
    clock = ax3.text2D(0.02, 0.02, "", transform=ax3.transAxes, family="monospace")

    for ax in (axE, axR, axD):
        for t0, T, lbl in PHASES:
            if lbl in ("knife-edge", "vertical loop"):
                ax.axvspan(t0, t0 + T, color="#f3f0fb" if lbl == "vertical loop" else "#fdf0e6", zorder=0)
        ax.grid(alpha=0.3, which="both")
    for n, r in results.items():
        axE.semilogy(times, np.maximum(r["err"], 1e-6), color=COLORS[n], lw=1.6, label=n)
        if n == "matrix":
            axR.semilogy(times, np.maximum(r["rate"], 1e-3), color="#1b1f24", lw=1.2, ls="--", label="body |ω|")
        else:
            axR.semilogy(times, np.maximum(r["rate"], 1e-3), color=COLORS[n], lw=1.3, label=f"{n} |q̇|")
            axD.plot(times, r["det"], color=COLORS[n], lw=1.6, label=n)
    axE.set_title("attitude error vs truth (degrees)")
    axE.set_ylim(1e-6, 100)
    axE.legend(fontsize=8, ncol=4, loc="upper left")
    axR.set_title("angle rates the integrator must follow (°/s) vs the body's actual rate")
    axR.set_ylim(1, None)
    axR.legend(fontsize=7, ncol=4, loc="upper left")
    axD.set_title("|det J|: distance from each sequence's singularity (0 = locked)")
    axD.set_xlabel("time (s)")
    axD.set_ylim(-0.05, 1.05)
    axD.text(3.4, 0.88, "knife-edge", fontsize=8, color="#8a4a12")
    axD.text(9.6, 0.88, "loop", fontsize=8, color="#5b2d91")
    cursors = [ax.axvline(0, color="#1b1f24", lw=1, alpha=0.5) for ax in (axE, axR, axD)]

    idx = np.arange(0, len(times), max(1, len(times) // 260))

    def put(lines, segs):
        for ln, (a, b) in zip(lines, segs):
            ln.set_data_3d([a[0], b[0]], [a[1], b[1]], [a[2], b[2]])

    def update(k):
        i = idx[k]
        for n in names:
            put(art[n]["true"], aircraft_lines(Rtrue[i], offs[n]))
            R = results[n]["R"][i]
            if np.all(np.isfinite(R)):
                put(art[n]["est"], aircraft_lines(R, offs[n]))
        phase = next(lbl for (t0, T, lbl) in PHASES if t0 <= times[i] <= t0 + T)
        clock.set_text(f"t = {times[i]:5.2f} s   {phase}")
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
    p.add_argument("--sequences", default="ZYX,XYZ,ZXZ", help="comma-separated Euler sequences (ZYX, XYZ, ZXZ)")
    p.add_argument("--rate", type=float, default=100.0, help="gyro sample rate = update rate, in Hz")
    p.add_argument("--method", choices=["euler", "rk4"], default="euler", help="Euler-angle update per gyro sample")
    p.add_argument("--wobble", type=float, default=1.0,
                   help="size of the pilot's small corrections (smaller = flight passes closer to the singularities)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    args = p.parse_args(argv)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
