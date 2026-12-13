"""Lesson 6.1 simulation: PID control of a robot joint.

A single link driven by a torque-limited motor, J θ̈ + b θ̇ = τ − m g l_c cos θ, under feedback,
in six acts:

  1. the gains from pole placement, and the second-order formulas for overshoot, peak time and
     settling time checked against simulated step responses;
  2. P, PD, PID and PD + gravity feed-forward lifting the link from −30° to +30°: PD alone droops
     under gravity, the integral removes the droop;
  3. the integral gain and stability: the closed-loop poles as Ki grows, Routh–Hurwitz's limit
     Ki < (b + Kd) Kp / J, and simulations either side of it;
  4. a big move against a torque limit: integrator windup, and anti-windup;
  5. a 4096-count encoder: the derivative's chatter, and a low-pass filter on it;
  6. how fast the controller must run: a stiffer loop at sample periods from 1 to 50 ms.

Usage
-----
    python pid_joint_sim.py
    python pid_joint_sim.py --ki 30
    python pid_joint_sim.py --umax 2.5
    python pid_joint_sim.py --save pid.gif
    python pid_joint_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

G = 9.81
J, B = 0.05, 0.1  # joint inertia (kg·m², link + reflected motor) and viscous friction (N·m·s/rad)
M, LC = 1.0, 0.2  # link mass (kg) and distance from the joint to its centre of mass (m)
MGL = M * G * LC  # largest gravity torque, with the link horizontal (N·m)


def gravity(th):
    """Gravity torque on the link at angle th from the horizontal (positive lifts the link)."""
    return -MGL * np.cos(th)


def no_load(th):
    return 0.0


def pd_gains(wn, zeta):
    return J * wn**2, 2 * zeta * wn * J - B


# ----------------------------------------------------------------------------- the controller
class PID:
    """A discrete PID controller: derivative on the measurement, optional first-order filter on
    the derivative, output limit, and conditional-integration anti-windup."""

    def __init__(self, kp, ki, kd, u_max=np.inf, tau_f=0.0, antiwindup=True, ff=None):
        self.kp, self.ki, self.kd, self.u_max, self.tau_f, self.aw, self.ff = kp, ki, kd, u_max, tau_f, antiwindup, ff
        self.integral, self.y_prev, self.d = 0.0, None, 0.0

    def __call__(self, r, y, dt):
        e = r - y
        if self.y_prev is not None:
            self.d = (self.tau_f * self.d + (y - self.y_prev)) / (self.tau_f + dt)
        self.y_prev = y
        ff = self.ff(r) if self.ff else 0.0  # feed-forward torque, added before the limit
        trial = self.integral + e * dt
        u = self.kp * e + self.ki * trial - self.kd * self.d + ff
        if self.aw and abs(u) > self.u_max and np.sign(u) == np.sign(e):
            u = self.kp * e + self.ki * self.integral - self.kd * self.d + ff
        else:
            self.integral = trial
        return float(np.clip(u, -self.u_max, self.u_max))


def simulate(ctrl, r, T, theta0=0.0, Ts=0.001, h=1e-4, load=gravity, quant=0.0):
    """The joint under control: plant integrated with semi-implicit Euler at h, controller sampled
    every Ts with its torque held in between (zero-order hold). quant > 0 rounds the measured
    angle to the encoder's resolution. Returns t, θ, u sampled at h (stops early if it blows up)."""
    n, every = int(round(T / h)), max(1, int(round(Ts / h)))
    th, om, u = float(theta0), 0.0, 0.0
    t, ths, us = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    for k in range(n + 1):
        if k % every == 0:
            y = quant * np.round(th / quant) if quant else th
            u = ctrl(r, y, Ts)
        t[k], ths[k], us[k] = k * h, th, u
        om += h * (u + load(th) - B * om) / J
        th += h * om
        if abs(th) > 50:
            return t[: k + 1], ths[: k + 1], us[: k + 1]
    return t, ths, us


def metrics(t, y, target, y0):
    step = target - y0
    frac = (y - y0) / step
    over = max(0.0, float(frac.max() - 1))
    i10, i90 = np.argmax(frac >= 0.1), np.argmax(frac >= 0.9)
    rise = float(t[i90] - t[i10]) if frac.max() >= 0.9 else np.inf
    out = np.abs(y - target) > 0.02 * abs(step)
    settle = np.inf if out[-1] else (float(t[np.nonzero(out)[0][-1] + 1]) if out.any() else 0.0)
    return dict(over=over, rise=rise, settle=settle, ss=float(target - y[-1]))


def fmt_t(x):
    return f"{x:6.2f} s" if np.isfinite(x) else "   never"


# ----------------------------------------------------------------------------
def run(args):
    print("Lesson 6.1: PID control of a robot joint\n")
    print(f"the joint: J = {J} kg·m², b = {B} N·m·s/rad, a {M:.0f} kg link with its centre of mass {LC} m out")
    print(f"(gravity torque up to {MGL:.2f} N·m), a motor limited to ±{args.umax:g} N·m, a controller running at 1 kHz\n")

    # 1. gains from pole placement, and the formulas ------------------------------------------
    kp, kd = pd_gains(10, 0.7)
    print(f"1. PD gains for ωn = 10 rad/s, ζ = 0.7:  Kp = J ωn² = {kp:.2f} N·m/rad,  Kd = 2ζωn J − b = {kd:.2f} N·m·s/rad")
    print("   a 1 rad step on a horizontal joint (no gravity, no torque limit), formula vs simulation:")
    print(f"   {'ζ':>5s} {'overshoot':>19s} {'peak time':>21s} {'settling (2%)':>21s}")
    form = {}
    for z in [0.3, 0.5, 0.7, 1.0]:
        kp2, kd2 = pd_gains(10, z)
        t, y, _ = simulate(PID(kp2, 0, kd2), 1.0, 3, load=no_load)
        m = metrics(t, y, 1.0, 0.0)
        wd = 10 * np.sqrt(max(1e-12, 1 - z * z))
        po = np.exp(-z * np.pi / np.sqrt(1 - z * z)) if z < 1 else 0.0
        tp = np.pi / wd if z < 1 else np.inf
        tpk = float(t[np.argmax(y)]) if z < 1 else np.inf
        form[z] = (po, m["over"], tp, tpk, 4 / (z * 10), m["settle"])
        print(f"   {z:5.1f} {100 * po:7.1f}% vs {100 * m['over']:5.1f}%  {fmt_t(tp)} vs {fmt_t(tpk)}  {fmt_t(4 / (z * 10))} vs {fmt_t(m['settle'])}")
    print("   (4/(ζωn) is where the decay envelope enters the 2% band: an estimate, cautious at low ζ, too short near ζ = 1)")

    # 2. P, PD, PID, PD + feed-forward -----------------------------------------------------------
    r0, r1 = np.radians(-30), np.radians(30)
    ki = args.ki
    print(f"\n2. lifting the link from −30° to +30° against gravity (Ki = {ki:g} N·m/(rad·s) for PID):")
    print(f"   {'controller':>22s} {'overshoot':>10s} {'rise':>9s} {'settling':>9s} {'droop':>9s} {'peak τ':>9s}")
    cases = {
        "P": PID(kp, 0, 0, args.umax),
        "PD": PID(kp, 0, kd, args.umax),
        "PID": PID(kp, ki, kd, args.umax),
        "PD + gravity f-f": PID(kp, 0, kd, args.umax, ff=lambda r: -gravity(r)),
    }
    step = {}
    for name, c in cases.items():
        t, y, u = simulate(c, r1, 5, theta0=r0)
        m = metrics(t, y, r1, r0)
        step[name] = dict(t=t, y=y, u=u, **m)
        print(f"   {name:>22s} {100 * m['over']:9.1f}% {fmt_t(m['rise'])} {fmt_t(m['settle'])} {np.degrees(m['ss']):8.2f}° {np.abs(u).max():6.2f} N·m")
    th_eq = r1
    for _ in range(100):  # PD stops where its spring torque balances gravity: Kp (r − θ) = m g l_c cos θ
        th_eq = r1 - MGL * np.cos(th_eq) / kp
    print(f"   PD stops where its spring torque balances gravity: Kp × {np.degrees(r1 - th_eq):.1f}° = {kp * (r1 - th_eq):.2f} N·m"
          f" = m g l_c cos({np.degrees(th_eq):.1f}°). The integral keeps growing until the droop is gone;")
    print("   feed-forward cancels gravity with a model instead (Lesson 6.3 builds on that)")

    # 3. Ki and stability ------------------------------------------------------------------------
    ki_max = (B + kd) * kp / J
    print(f"\n3. the integral gain and stability (horizontal joint, small step): Routh–Hurwitz on J s³ + (b + Kd) s² + Kp s + Ki")
    print(f"   needs (b + Kd) Kp > J Ki, so Ki < {ki_max:.0f}")
    print(f"   {'Ki':>5s}   closed-loop poles {'':24s} {'error after 8 s':>16s}")
    stab = {}
    for kk in [10, 35, 60, 80]:
        poles = np.roots([J, B + kd, kp, kk])
        t, y, _ = simulate(PID(kp, kk, kd), 0.1, 10, load=no_load)
        late = float(np.abs(y[t > 8] - 0.1).max())
        stab[kk] = (poles, late)
        ps = "  ".join(f"{p.real:+6.2f}{p.imag:+6.2f}j" if abs(p.imag) > 1e-9 else f"{p.real:+6.2f}       " for p in sorted(poles, key=lambda p: p.imag))
        print(f"   {kk:5d}   {ps}   {late:10.1e} rad" + ("   unstable" if kk > ki_max else ""))

    # 4. windup ----------------------------------------------------------------------------------
    u_w, kiw = 3.0, 15.0
    r0w, r1w = np.radians(-90), np.radians(60)
    print(f"\n4. a 150° move (−90° to +60°) with the torque limited to ±{u_w:g} N·m and Ki = {kiw:g}:")
    wind = {}
    for aw in [False, True]:
        t, y, u = simulate(PID(kp, kiw, kd, u_w, antiwindup=aw), r1w, 8, theta0=r0w)
        m = metrics(t, y, r1w, r0w)
        sat = float(np.mean(np.abs(u[t < 1.5]) >= u_w - 1e-9))
        wind[aw] = dict(t=t, y=y, u=u, top=float(np.degrees(y.max())), **m)
        print(f"   {'with' if aw else 'without':>7s} anti-windup: overshoot {100 * m['over']:5.1f}%, highest {np.degrees(y.max()):6.1f}°, "
              f"settles in {fmt_t(m['settle']).strip()}  (torque at the limit {100 * sat:.0f}% of the first 1.5 s)")
    print("   while the motor is saturated the error stays large and the integral keeps growing; once the link")
    print("   arrives, that stored integral drives it far past the target. Conditional integration stops it")

    # 5. encoder noise ---------------------------------------------------------------------------
    q = 2 * np.pi / 4096
    print(f"\n5. a 4096-count encoder (resolution {np.degrees(q) * 60:.1f} arc-minutes): one count in 1 ms is {q / 0.001:.2f} rad/s to the derivative")
    print(f"   {'filter τ':>9s} {'torque chatter at rest':>24s} {'overshoot':>10s}")
    noise = {}
    for tau in [0.0, 0.002, 0.005, 0.01, 0.02]:
        t, y, u = simulate(PID(kp, 10.0, kd, 5.0, tau_f=tau), r1, 3, theta0=r0, quant=q)  # act 2's default PID
        chatter = float(u[t > 2].std())
        noise[tau] = dict(t=t, u=u, chatter=chatter, over=metrics(t, y, r1, r0)["over"])
        print(f"   {tau * 1000:6.0f} ms {chatter:18.3f} N·m {100 * noise[tau]['over']:9.1f}%")
    print("   the raw derivative turns every count into a torque spike of Kd × 1.53 rad/s; a few ms of filtering")
    print("   removes most of it and barely changes the response, because the loop is much slower than the filter")

    # 6. sample rate -----------------------------------------------------------------------------
    kps, kds = pd_gains(20, 0.7)
    print(f"\n6. a stiffer PD loop (ωn = 20 rad/s: Kp = {kps:.1f}, Kd = {kds:.2f}), a 10° step on a horizontal joint, sampled every Ts:")
    rate = {}
    for Ts in [0.001, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05]:
        t, y, _ = simulate(PID(kps, 0, kds), np.radians(10), 3, Ts=Ts, load=no_load)
        blew = np.abs(y).max() > 1.0 or not np.isfinite(y).all()
        m = metrics(t, y, np.radians(10), 0.0)
        rate[Ts] = (m["over"], blew)
        print(f"   Ts = {Ts * 1000:4.0f} ms (ωn Ts = {20 * Ts:4.2f}): " + ("unstable" if blew else f"overshoot {100 * m['over']:5.1f}%, settles in {fmt_t(m['settle']).strip()}"))
    print("   up to about 20 ms the response hardly suffers (the coarser derivative even damps it a little); beyond that")
    print("   the hold's delay of about Ts/2 eats the damping, then the stability. Rule of thumb: sample at least")
    print("   20–30 times faster than the loop's natural frequency (here ωn = 20 rad/s, about 3 Hz: 100 Hz is plenty)")

    if args.headless:
        default = np.isclose(args.ki, 10) and np.isclose(args.umax, 5)
        for z, (po, mo, tp, tpk, ts_f, ts_m) in form.items():
            assert abs(po - mo) < 0.01, (z, po, mo)
            if z < 1:
                assert abs(tp - tpk) < 0.01
        assert abs(step["PD"]["ss"] - (r1 - th_eq)) < np.radians(0.2)
        assert abs(step["PD + gravity f-f"]["ss"]) < np.radians(0.1) and not np.isfinite(step["PD"]["settle"])
        if default:  # other gains and limits just print their numbers
            assert abs(step["PID"]["ss"]) < np.radians(0.1) and step["PID"]["over"] < 0.1 and step["PID"]["settle"] < 1.5
        assert stab[10][1] < 1e-6 and stab[80][1] > 0.1 and max(stab[80][0].real) > 0 > max(stab[60][0].real)
        assert wind[False]["over"] > 2 * wind[True]["over"] and wind[False]["settle"] > wind[True]["settle"]
        assert noise[0.0]["chatter"] > 4 * noise[0.005]["chatter"]
        assert not rate[0.001][1] and rate[0.05][1] and rate[0.04][0] > rate[0.001][0]
        return 0

    animate(dict(step=step, wind=wind, stab=stab, kp=kp, kd=kd, ki_max=ki_max, r0=r0, r1=r1, r1w=r1w, ki=ki), args)
    return 0


# ----------------------------------------------------------------------------

COLORS = {"P": "#d1242f", "PD": "#d9822b", "PID": "#2457d6", "PD + gravity f-f": "#2e9d4a"}


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.4, wspace=0.22, left=0.06, right=0.97, top=0.9, bottom=0.08)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle(f"Lesson 6.1: PID control of a robot joint (Kp = {d['kp']:.1f}, Kd = {d['kd']:.2f}, Ki = {d['ki']:g})", fontsize=12, fontweight="bold")

    # A: the links
    axA.set_aspect("equal"); axA.set_xlim(-0.05, 0.45); axA.set_ylim(-0.3, 0.3); axA.grid(alpha=0.3)
    L = 0.4
    axA.plot([0, L * np.cos(d["r1"])], [0, L * np.sin(d["r1"])], "--", color="#9aa2ad", lw=1)
    axA.text(L * np.cos(d["r1"]), L * np.sin(d["r1"]) + 0.02, "target +30°", color="#6e7781", ha="center")
    links = {n: axA.plot([], [], "-o", color=COLORS[n], lw=3, ms=4, label=n)[0] for n in d["step"]}
    axA.plot([0], [0], "ks", ms=8)
    axA.legend(fontsize=7, loc="lower right"); axA.set_title("the link under each controller")
    tlabel = axA.text(0.0, 0.26, "", fontsize=9)

    # B: step responses
    for n, s in d["step"].items():
        axB.plot(s["t"], np.degrees(s["y"]), color=COLORS[n], lw=1.3, label=n)
    axB.axhline(30, color="#9aa2ad", ls="--", lw=1)
    mB = axB.axvline(0, color="#4a525c", lw=0.8)
    axB.set_xlim(0, 3); axB.set_xlabel("time (s)"); axB.set_ylabel("angle (°)")
    axB.set_title("lifting the link from −30° to +30°: PD droops, PID doesn't"); axB.grid(alpha=0.3)

    # C: windup
    for aw, col in [(False, "#d1242f"), (True, "#2457d6")]:
        w = d["wind"][aw]
        axC.plot(w["t"], np.degrees(w["y"]), color=col, lw=1.3, label=("with" if aw else "without") + " anti-windup")
    axC.axhline(np.degrees(d["r1w"]), color="#9aa2ad", ls="--", lw=1)
    axC.set_xlim(0, 6); axC.set_xlabel("time (s)"); axC.set_ylabel("angle (°)"); axC.legend(fontsize=7)
    axC.set_title("a 150° move with the torque limited to ±3 N·m: windup"); axC.grid(alpha=0.3)

    # D: poles as Ki grows
    kis = np.linspace(0.01, 100, 400)
    P = np.array([np.sort_complex(np.roots([J, B + d["kd"], d["kp"], k])) for k in kis])
    for j in range(3):
        axD.scatter(P[:, j].real, P[:, j].imag, c=kis, cmap="viridis", s=3)
    for k, (poles, _) in d["stab"].items():
        axD.plot(poles.real, poles.imag, "x", ms=7, color="#d1242f" if k > d["ki_max"] else "#1b1f24")
        top = poles[np.argmax(poles.imag)]
        axD.annotate(f"Ki={k}", (top.real, top.imag), textcoords="offset points", xytext=(4, 4), fontsize=7)
    axD.axvline(0, color="#4a525c", lw=1)
    axD.set_xlim(-16, 3); axD.set_xlabel("Re s"); axD.set_ylabel("Im s"); axD.grid(alpha=0.3)
    axD.set_title(f"closed-loop poles as Ki grows from 0 to 100 (unstable past {d['ki_max']:.0f})")

    T = d["step"]["PID"]["t"]
    frames = list(range(0, int(np.searchsorted(T, 3.0)), 300))

    def update(i):
        k = frames[i]
        for n, s in d["step"].items():
            th = s["y"][k]
            links[n].set_data([0, L * np.cos(th)], [0, L * np.sin(th)])
        mB.set_xdata([T[k], T[k]])
        tlabel.set_text(f"t = {T[k]:.2f} s")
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
    p.add_argument("--ki", type=float, default=10.0, help="integral gain for the PID in act 2 (N·m/(rad·s))")
    p.add_argument("--umax", type=float, default=5.0, help="motor torque limit (N·m)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
