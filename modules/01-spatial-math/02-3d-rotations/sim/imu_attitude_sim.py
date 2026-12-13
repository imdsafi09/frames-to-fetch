"""Lesson 1.2 simulation: integrating a gyroscope into 3D orientation.

A body tumbles for 20 seconds with a time-varying angular velocity. A simulated
gyroscope reports the BODY-frame rate ω_b at a fixed sample rate. Three
integrators try to track the true orientation:

  euler        R ← R (I + [ω]x Δt)                  forward Euler: leaves SO(3)
  euler-ortho  same, then project back onto SO(3)   (SVD)
  exp          R ← R exp([ω]x Δt)                   exact for constant ω over a step

Left: each estimate (RGB axes) drawn over the truth (grey dashed).
Right: orientation error and distance from SO(3) over time.

Usage
-----
    python imu_attitude_sim.py                          # all three integrators
    python imu_attitude_sim.py --methods euler          # just the naive one
    python imu_attitude_sim.py --bias 0.01 --noise 0.005
    python imu_attitude_sim.py --bug space-frame        # treat ω_b as a world-frame rate
    python imu_attitude_sim.py --rate 20                # slower IMU
    python imu_attitude_sim.py --save imu.gif
    python imu_attitude_sim.py --headless               # no window; print a report
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

# ----------------------------------------------------------------------------
# SO(3) helpers (exercises.py asks you to write these yourself)


def skew(w):
    x, y, z = w
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)


def exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def orthonormalize(M):
    U, _, Vt = np.linalg.svd(M)
    if np.linalg.det(U @ Vt) < 0:
        U[:, -1] *= -1
    return U @ Vt


def angle_between(R1, R2):
    c = np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)
    return float(np.arccos(c))


def ortho_error(R):
    return float(np.linalg.norm(R.T @ R - np.eye(3)))


# ----------------------------------------------------------------------------
# The motion and the sensor

DURATION = 20.0


def omega_body(t):
    """True body angular velocity (rad/s): smooth, time-varying, about 1-1.7 rad/s."""
    return np.array([1.2 * np.sin(0.7 * t), 0.8 * np.cos(0.5 * t) + 0.3, 0.6 * np.sin(1.1 * t + 1.0)])


def true_orientation(times, substeps=40):
    """Ground truth by fine exponential integration (error ≪ anything we study)."""
    R = np.eye(3)
    out = [R]
    for t0, t1 in zip(times[:-1], times[1:]):
        h = (t1 - t0) / substeps
        for i in range(substeps):
            R = R @ exp_so3(omega_body(t0 + (i + 0.5) * h) * h)
        out.append(R)
    return np.array(out)


def gyro_readings(times, noise, bias, rng):
    """One reading per interval: the rate at the interval midpoint, plus bias and white noise."""
    mids = (times[:-1] + times[1:]) / 2
    w = np.array([omega_body(t) for t in mids])
    b = np.array([bias, -0.6 * bias, 0.8 * bias])  # a fixed bias on all three axes
    return w + b + rng.normal(0, noise, size=w.shape)


# ----------------------------------------------------------------------------
# The integrators under study

def integrate(method, omegas, dt, bug):
    R = np.eye(3)
    out = [R]
    for w in omegas:
        if method == "exp":
            dR = exp_so3(w * dt)
        else:
            dR = np.eye(3) + skew(w) * dt
        # Gyro rates are body-frame → post-multiply. The bug pre-multiplies.
        R = dR @ R if bug == "space-frame" else R @ dR
        if method == "euler-ortho":
            R = orthonormalize(R)
        out.append(R)
    return np.array(out)


LABELS = {"euler": "forward Euler", "euler-ortho": "Euler + re-orthonormalise", "exp": "exponential map"}
COLORS = {"euler": "#b3261e", "euler-ortho": "#d9822b", "exp": "#2457d6"}


def run(args):
    rng = np.random.default_rng(args.seed)
    dt = 1.0 / args.rate
    times = np.arange(0, DURATION + 1e-9, dt)
    truth = true_orientation(times)
    omegas = gyro_readings(times, args.noise, args.bias, rng)

    methods = [m.strip() for m in args.methods.split(",")]
    results = {}
    for m in methods:
        Rs = integrate(m, omegas, dt, args.bug)
        err = np.degrees([angle_between(orthonormalize(Re), Rt) for Re, Rt in zip(Rs, truth)])
        orth = np.array([ortho_error(R) for R in Rs])
        results[m] = dict(R=Rs, err=err, orth=orth, det=np.linalg.det(Rs))

    tag = [f"{args.rate:g} Hz"]
    if args.noise or args.bias:
        tag.append(f"noise {args.noise:g} rad/s, bias {args.bias:g} rad/s")
    if args.bug != "none":
        tag.append(f"BUG: {args.bug}")
    print(f"IMU attitude integration over {DURATION:g} s ({', '.join(tag)})")
    print(f"  {'method':<28}{'final error':>12}{'max error':>11}{'det R':>9}{'‖RᵀR−I‖':>10}")
    for m, r in results.items():
        print(f"  {LABELS[m]:<28}{r['err'][-1]:>10.2f}°{r['err'].max():>10.2f}°{r['det'][-1]:>9.3f}{r['orth'][-1]:>10.4f}")

    if args.headless:
        if "exp" in results and args.bug == "none" and args.noise == 0 and args.bias == 0:
            assert results["exp"]["err"].max() < 0.5, "exp integration should track the truth closely"
            assert results["exp"]["orth"].max() < 1e-9, "exp integration must stay on SO(3)"
        if "euler" in results and args.bug == "none":
            assert results["euler"]["orth"][-1] > 0.05, "forward Euler should visibly drift off SO(3)"
        return 0

    animate(times, truth, results, args)
    return 0


# ----------------------------------------------------------------------------

def animate(times, truth, results, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    methods = list(results)
    fig = plt.figure(figsize=(13, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.35)
    ax3 = fig.add_subplot(gs[:, 0], projection="3d")
    axE = fig.add_subplot(gs[0, 1])
    axO = fig.add_subplot(gs[1, 1])
    title = "Lesson 1.2: integrating a gyroscope"
    if args.bug != "none":
        title += f" (BUG: {args.bug})"
    fig.suptitle(title, fontsize=12, fontweight="bold", color="#b3261e" if args.bug != "none" else "black")

    # --- 3D view: one body per method, side by side
    spacing = 2.4
    offsets = {m: np.array([0.0, (i - (len(methods) - 1) / 2) * spacing, 0.0]) for i, m in enumerate(methods)}
    half = spacing * len(methods) / 2 + 0.3
    ax3.set_xlim(-1.4, 1.4)
    ax3.set_ylim(-half, half)
    ax3.set_zlim(-1.4, 1.4)
    ax3.set_box_aspect((2.8, 2 * half, 2.8))
    ax3.set_xlabel("x")
    ax3.set_ylabel("y")
    ax3.set_zlabel("z")
    ax3.view_init(elev=18, azim=-20)
    ax3.set_title("estimate (RGB) over truth (grey dashed)")
    axis_rgb = ["#d63b3b", "#2e9d4a", "#2f6fd6"]
    lines = {}
    for m in methods:
        o = offsets[m]
        lines[m] = {
            "est": [ax3.plot([], [], [], color=c, lw=2.6)[0] for c in axis_rgb],
            "true": [ax3.plot([], [], [], color="#7b8490", lw=1.2, ls="--")[0] for _ in range(3)],
        }
        ax3.text(*(o + [0, 0, 1.55]), LABELS[m], ha="center", fontsize=9, color=COLORS[m], fontweight="bold")
    readout = ax3.text2D(0.02, 0.02, "", transform=ax3.transAxes, family="monospace", fontsize=8)

    # --- error plots
    for m, r in results.items():
        axE.plot(times, r["err"], color=COLORS[m], lw=1.6, label=LABELS[m])
        axO.semilogy(times, np.maximum(r["orth"], 1e-16), color=COLORS[m], lw=1.6, label=LABELS[m])
    axE.set_title("orientation error vs truth")
    axE.set_ylabel("degrees")
    axE.grid(alpha=0.3)
    axE.legend(fontsize=8)
    axO.set_title("distance from SO(3):  ‖RᵀR − I‖")
    axO.set_xlabel("time (s)")
    axO.grid(alpha=0.3, which="both")
    cursors = [ax.axvline(0, color="#1b1f24", lw=1, alpha=0.5) for ax in (axE, axO)]

    idx = np.arange(0, len(times), max(1, len(times) // 240))

    def set_frame(lns, R, o, scale=1.0):
        for j, ln in enumerate(lns):
            tip = o + R[:, j] * scale
            ln.set_data_3d([o[0], tip[0]], [o[1], tip[1]], [o[2], tip[2]])

    def update(k):
        i = idx[k]
        txt = [f"t = {times[i]:5.2f} s"]
        for m in methods:
            r = results[m]
            set_frame(lines[m]["true"], truth[i], offsets[m])
            set_frame(lines[m]["est"], r["R"][i], offsets[m])
            txt.append(f"{m:<12} err {r['err'][i]:6.2f}°  det {r['det'][i]:5.3f}")
        readout.set_text("\n".join(txt))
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
    p.add_argument("--methods", default="euler,euler-ortho,exp", help="comma-separated: euler, euler-ortho, exp")
    p.add_argument("--rate", type=float, default=50.0, help="gyro sample rate in Hz")
    p.add_argument("--noise", type=float, default=0.0, help="gyro white-noise std (rad/s)")
    p.add_argument("--bias", type=float, default=0.0, help="gyro bias (rad/s)")
    p.add_argument("--bug", choices=["none", "space-frame"], default="none")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    args = p.parse_args(argv)
    for m in args.methods.split(","):
        if m.strip() not in LABELS:
            p.error(f"unknown method {m!r}; choose from {', '.join(LABELS)}")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
