"""Lesson 6.3 simulation: joint-space control of a two-link arm.

Lesson 5.2's arm (links 0.4 m and 0.3 m, 3 kg and 2 kg) in the vertical plane, driven by a digital
controller at 1 kHz, in six acts:

  1. PD alone holding the arm out: it droops until the springs carry gravity, Kp (q_des − q) = g(q),
     and stiffer gains only shrink the droop;
  2. PD + gravity compensation: no droop, and the Lyapunov function V = ½ q̇ᵀ M q̇ + ½ eᵀ Kp e never rises;
  3. tracking a quintic move: PD + gravity lags by tens of degrees; PD with model feed-forward and
     computed torque track it to hundredths of a degree;
  4. decoupling: the same 10° error recovers differently with the arm stretched or folded under PD,
     identically under computed torque;
  5. an unknown payload: computed torque is only as good as its model;
  6. torque limits: the torque a move needs grows as 1/T², and a saturated controller loses the path.

Usage
-----
    python arm_control_sim.py
    python arm_control_sim.py --T 0.5
    python arm_control_sim.py --payload 2
    python arm_control_sim.py --taumax 10
    python arm_control_sim.py --save arm_control.gif
    python arm_control_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

G = 9.81
ARM = dict(L=[0.4, 0.3], m=[3.0, 2.0], lc=[0.18, 0.14], Ic=[0.05, 0.02])
Q_HANG = np.array([-np.pi / 2, 0.0])
Q_GOAL = np.array([0.0, np.pi / 2])  # upper arm horizontal, forearm straight up
KP_PD = np.array([60.0, 15.0])  # torque gains, N·m/rad
KD_PD = np.array([8.0, 1.5])  # N·m·s/rad
WN, ZETA = 10.0, 1.0  # computed torque: every joint's error critically damped at 10 rad/s
DT = 0.001


# ----------------------------------------------------------------------------- the arm
def mass_matrix(q, arm):
    L, m, lc, Ic = arm["L"], arm["m"], arm["lc"], arm["Ic"]
    c2 = np.cos(q[1])
    m22 = Ic[1] + m[1] * lc[1] ** 2
    m12 = m22 + m[1] * L[0] * lc[1] * c2
    m11 = Ic[0] + m[0] * lc[0] ** 2 + Ic[1] + m[1] * (L[0] ** 2 + lc[1] ** 2 + 2 * L[0] * lc[1] * c2)
    return np.array([[m11, m12], [m12, m22]])


def coriolis(q, qd, arm):
    h = -arm["m"][1] * arm["L"][0] * arm["lc"][1] * np.sin(q[1])
    return np.array([[h * qd[1], h * (qd[0] + qd[1])], [-h * qd[0], 0.0]])


def gravity(q, arm):
    L, m, lc = arm["L"], arm["m"], arm["lc"]
    g2 = m[1] * lc[1] * G * np.cos(q[0] + q[1])
    return np.array([(m[0] * lc[0] + m[1] * L[0]) * G * np.cos(q[0]) + g2, g2])


def forward_dynamics(q, qd, tau, arm):
    return np.linalg.solve(mass_matrix(q, arm), tau - coriolis(q, qd, arm) @ qd - gravity(q, arm))


def add_payload(arm, mp):
    L, m, lc, Ic = arm["L"], arm["m"], arm["lc"], arm["Ic"]
    m2 = m[1] + mp
    lc2 = (m[1] * lc[1] + mp * L[1]) / m2
    return dict(L=list(L), m=[m[0], m2], lc=[lc[0], lc2], Ic=[Ic[0], Ic[1] + m[1] * (lc[1] - lc2) ** 2 + mp * (L[1] - lc2) ** 2])


def fk(q, arm):
    L = arm["L"]
    p1 = L[0] * np.array([np.cos(q[0]), np.sin(q[0])])
    return p1, p1 + L[1] * np.array([np.cos(q[0] + q[1]), np.sin(q[0] + q[1])])


def quintic(q0, q1, T, t):
    s = min(max(t / T, 0.0), 1.0)
    d = q1 - q0
    return (q0 + (10 * s**3 - 15 * s**4 + 6 * s**5) * d, (30 * s**2 - 60 * s**3 + 30 * s**4) / T * d,
            (60 * s - 180 * s**2 + 120 * s**3) / T**2 * d)


# ----------------------------------------------------------------------------- controllers
def pd(Kp=KP_PD, Kd=KD_PD, model=None, ref=None):
    """PD to ref(t) (or a fixed goal), plus gravity compensation from `model` if one is given."""
    def c(t, q, qd):
        r = ref(t)[0]
        return Kp * (r - q) - Kd * qd + (gravity(q, model) if model else 0.0)
    return c


def feedforward(model, ref, Kp=KP_PD, Kd=KD_PD):
    def c(t, q, qd):
        qr, qdr, qddr = ref(t)
        return (mass_matrix(qr, model) @ qddr + coriolis(qr, qdr, model) @ qdr + gravity(qr, model)
                + Kp * (qr - q) + Kd * (qdr - qd))
    return c


def computed_torque(model, ref, wn=WN, zeta=ZETA):
    kp, kd = wn**2, 2 * zeta * wn
    def c(t, q, qd):
        qr, qdr, qddr = ref(t)
        v = qddr + kd * (qdr - qd) + kp * (qr - q)
        return mass_matrix(q, model) @ v + coriolis(q, qd, model) @ qd + gravity(q, model)
    return c


def simulate(ctrl, q0, T, arm=ARM, tau_max=np.inf, dt=DT):
    """Digital control: τ computed from the state at the start of each step, clipped, held, RK4."""
    N = int(round(T / dt))
    t = np.arange(N + 1) * dt
    Q, QD, TAU = np.empty((N + 1, 2)), np.empty((N + 1, 2)), np.empty((N + 1, 2))
    x = np.concatenate([np.asarray(q0, float), np.zeros(2)])
    for i in range(N + 1):
        tau = np.clip(ctrl(t[i], x[:2], x[2:]), -tau_max, tau_max)
        Q[i], QD[i], TAU[i] = x[:2], x[2:], tau
        if i == N:
            break
        f = lambda x: np.concatenate([x[2:], forward_dynamics(x[:2], x[2:], tau, arm)])
        k1 = f(x); k2 = f(x + dt / 2 * k1); k3 = f(x + dt / 2 * k2); k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return dict(t=t, q=Q, qd=QD, tau=TAU)


def droop(q_des, Kp, arm):
    """Newton on Kp (q_des − q) = g(q)."""
    F = lambda q: Kp * (q_des - q) - gravity(q, arm)
    q = q_des.copy()
    for _ in range(50):
        J = np.column_stack([(F(q + e) - F(q - e)) / 2e-7 for e in np.eye(2) * 1e-7])
        step = np.linalg.solve(J, -F(q))
        q = q + step
        if np.abs(step).max() < 1e-13:
            break
    return q


def track_error(s, ref):
    return np.array([ref(ti)[0] for ti in s["t"]]) - s["q"]


def settle_time(t, e, band):
    out = np.nonzero(np.abs(e) > band)[0]
    return 0.0 if len(out) == 0 else t[out[-1]]


deg = np.degrees


# ----------------------------------------------------------------------------- the acts
def run(args):
    default = args.T == 1.0 and args.payload == 1.0 and args.taumax == 15.0
    hold = lambda t: (Q_GOAL, np.zeros(2), np.zeros(2))
    print("Lesson 6.3: joint-space control of a two-link arm (links 0.4 m / 0.3 m, 3 kg / 2 kg), 1 kHz controller")
    print(f"M(q) at the goal (upper arm level, forearm up):  M11 = {mass_matrix(Q_GOAL, ARM)[0, 0]:.3f}, "
          f"M22 = {mass_matrix(Q_GOAL, ARM)[1, 1]:.4f} kg·m²;  gravity g(q) = ({gravity(Q_GOAL, ARM)[0]:.2f}, {gravity(Q_GOAL, ARM)[1]:.2f}) N·m")

    # 1. PD alone
    print("\n1. PD alone, from hanging to (0°, 90°): it stops where the 'springs' carry gravity")
    print("   Kp (N·m/rad)    droop predicted        droop simulated (after 4 s)")
    droops = {}
    for k in (0.5, 1.0, 2.5):
        Kp = k * KP_PD
        qs = droop(Q_GOAL, Kp, ARM)
        s = simulate(pd(Kp, np.sqrt(k) * KD_PD, ref=hold), Q_HANG, 4.0)
        droops[k] = (Q_GOAL - qs, Q_GOAL - s["q"][-1])
        print(f"   ({Kp[0]:5.0f}, {Kp[1]:4.1f})   ({deg(droops[k][0][0]):5.2f}°, {deg(droops[k][0][1]):4.2f}°)       "
              f"({deg(droops[k][1][0]):5.2f}°, {deg(droops[k][1][1]):4.2f}°)")
    s_pd = simulate(pd(ref=hold), Q_HANG, 3.0)

    # 2. PD + gravity compensation
    s_pdg = simulate(pd(model=ARM, ref=hold), Q_HANG, 3.0)
    V = np.array([0.5 * s_pdg["qd"][i] @ mass_matrix(s_pdg["q"][i], ARM) @ s_pdg["qd"][i]
                  + 0.5 * (Q_GOAL - s_pdg["q"][i]) @ (KP_PD * (Q_GOAL - s_pdg["q"][i])) for i in range(len(s_pdg["t"]))])
    print("\n2. PD + gravity compensation, τ = Kp e − Kd q̇ + g(q)")
    print(f"   final error after 3 s: ({deg(Q_GOAL - s_pdg['q'][-1])[0]:.1e}°, {deg(Q_GOAL - s_pdg['q'][-1])[1]:.1e}°)")
    print(f"   Lyapunov V = ½ q̇ᵀMq̇ + ½ eᵀKp e: {V[0]:.1f} J at the start, {V[-1]:.1e} J at 3 s; "
          f"largest rise in one step {max(np.diff(V).max(), 0):.1e} J (the 1 ms hold; zero in continuous time)")

    # 3. tracking
    print(f"\n3. tracking a quintic move from hanging to (0°, 90°); largest error over the move, and the peak torques")
    print("   T (s)   PD + gravity        PD + feed-forward    computed torque      peak τ needed (N·m)")
    track = {}
    for T in sorted({0.5, 1.0, 2.0, args.T}):
        ref = lambda t, T=T: quintic(Q_HANG, Q_GOAL, T, t)
        row = {}
        for name, c in (("PD+g", pd(model=ARM, ref=ref)), ("FF", feedforward(ARM, ref)), ("CT", computed_torque(ARM, ref))):
            s = simulate(c, Q_HANG, T + 1.0)
            row[name] = (s, track_error(s, ref))
        track[T] = row
        e = {n: deg(np.abs(r[1]).max()) for n, r in row.items()}
        pk = np.abs(row["CT"][0]["tau"]).max(0)
        print(f"   {T:4.2f}    {e['PD+g']:7.3f}°            {e['FF']:7.4f}°            {e['CT']:7.4f}°            ({pk[0]:.1f}, {pk[1]:.1f})")

    # 4. decoupling
    print("\n4. the same 10° error on both joints, recovered with the arm stretched (q2 = 0) and folded (q2 = 150°)")
    print("   time to get inside 0.2° and stay there, joint 1 / joint 2")
    dec = {}
    for name, qc in (("stretched", np.array([0.0, 0.0])), ("folded", np.array([0.0, np.radians(150)]))):
        h = lambda t, qc=qc: (qc, np.zeros(2), np.zeros(2))
        for cn, c in (("PD+g", pd(model=ARM, ref=h)), ("CT", computed_torque(ARM, h))):
            s = simulate(c, qc - np.radians([10, 10]), 2.0)
            e = qc - s["q"]
            ts = [settle_time(s["t"], e[:, j], np.radians(0.2)) for j in range(2)]
            dec[(name, cn)] = (s, e, ts)
            print(f"   {name:9s}  {cn:5s}  {ts[0]:.3f} s / {ts[1]:.3f} s   overshoot {deg(max(0, -e[:, 0].min())):.2f}° / {deg(max(0, -e[:, 1].min())):.2f}°")

    # 5. payload
    mp = args.payload
    true = add_payload(ARM, mp)
    ref1 = lambda t: quintic(Q_HANG, Q_GOAL, 1.0, t)
    print(f"\n5. the arm picks up a {mp:g} kg payload at its tip that the controller doesn't know about (1 s move, 2 s hold)")
    print("   controller                      largest error        error at rest (end)")
    pay = {}
    for name, c in (("PD + gravity (nominal model)", pd(model=ARM, ref=ref1)),
                    ("computed torque (nominal)", computed_torque(ARM, ref1)),
                    ("computed torque (true model)", computed_torque(true, ref1)),
                    ("computed torque ωn = 30 (nominal)", computed_torque(ARM, ref1, wn=30.0))):
        s = simulate(c, Q_HANG, 3.0, arm=true)
        e = track_error(s, ref1)
        pay[name] = (s, e)
        print(f"   {name:33s} ({deg(np.abs(e[:, 0]).max()):5.2f}°, {deg(np.abs(e[:, 1]).max()):5.2f}°)   ({deg(e[-1, 0]):+6.3f}°, {deg(e[-1, 1]):+6.3f}°)")

    # 6. torque limits
    tm = args.taumax
    print(f"\n6. computed torque with the motors limited to ±{tm:g} N·m")
    print("   T (s)   peak τ needed (N·m)   largest error, unlimited   largest error, limited")
    sat = {}
    for T in (0.3, 0.5, 1.0):
        ref = lambda t, T=T: quintic(Q_HANG, Q_GOAL, T, t)
        su = simulate(computed_torque(ARM, ref), Q_HANG, T + 1.5)
        sl = simulate(computed_torque(ARM, ref), Q_HANG, T + 1.5, tau_max=tm)
        eu, el = track_error(su, ref), track_error(sl, ref)
        sat[T] = (su, sl, eu, el)
        pk = np.abs(su["tau"]).max(0)
        print(f"   {T:4.2f}    ({pk[0]:5.1f}, {pk[1]:4.1f})          {deg(np.abs(eu).max()):6.3f}°                  {deg(np.abs(el).max()):6.2f}°")

    if args.headless:
        # 1: the simulated droop is the predicted one, and stiffer gains droop less
        for k, (pred, sim) in droops.items():
            assert np.allclose(pred, sim, atol=np.radians(0.05)), (k, deg(pred), deg(sim))
        assert np.all(np.abs(droops[0.5][0]) > np.abs(droops[1.0][0])) and np.all(np.abs(droops[1.0][0]) > np.abs(droops[2.5][0]))
        assert deg(droops[1.0][0][0]) > 10
        # 2: gravity compensation removes it; V falls (up to the hold's tiny rounding)
        assert np.abs(Q_GOAL - s_pdg["q"][-1]).max() < np.radians(0.01)
        assert np.diff(V).max() < 1e-6 and V[-1] < 1e-6 * V[0]
        # 3: feed-forward and computed torque track a thousand times better than PD + gravity
        for T, row in track.items():
            e = {n: np.abs(r[1]).max() for n, r in row.items()}
            assert e["FF"] < e["PD+g"] / 100 and e["CT"] < e["PD+g"] / 100, (T, e)
        # 4: computed torque recovers identically in both poses; PD + gravity doesn't
        ct_s, ct_f = dec[("stretched", "CT")][1], dec[("folded", "CT")][1]
        assert np.allclose(ct_s, ct_f, atol=np.radians(0.02))
        assert abs(dec[("stretched", "PD+g")][2][0] - dec[("folded", "PD+g")][2][0]) > 0.3
        # 5: the true model fixes it; the nominal model leaves an error at rest
        e_nom, e_true = pay["computed torque (nominal)"][1], pay["computed torque (true model)"][1]
        if mp > 0:
            assert np.abs(e_true).max() < np.radians(0.2) and np.abs(e_nom[-1]).max() > np.radians(0.5)
            assert np.abs(pay["computed torque ωn = 30 (nominal)"][1][-1]).max() < np.abs(e_nom[-1]).max()
        # 6: a slow move fits inside the limit and is unaffected; a fast one is not
        assert np.allclose(sat[1.0][2], sat[1.0][3]) if np.abs(sat[1.0][0]["tau"]).max() <= tm else True
        if np.abs(sat[0.3][0]["tau"]).max() > 1.5 * tm:  # the fast move needs far more than the motors give
            assert np.abs(sat[0.3][3]).max() > 10 * np.abs(sat[0.3][2]).max()
        if default:
            assert np.abs(sat[0.3][0]["tau"]).max() > 6 * np.abs(sat[1.0][0]["tau"]).max() / 2  # ~1/T² growth
        print("\nheadless checks passed")
        return 0

    animate(dict(track=track[args.T], T=args.T, dec=dec, pay=pay, mp=mp), args)
    return 0


# ----------------------------------------------------------------------------
COLORS = {"PD+g": "#d9822b", "FF": "#2e9d4a", "CT": "#2457d6"}
NAMES = {"PD+g": "PD + gravity", "FF": "PD + feed-forward", "CT": "computed torque"}


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.22, left=0.06, right=0.97, top=0.9, bottom=0.08)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle(f"Lesson 6.3: joint-space control of a two-link arm ({d['T']:g} s quintic move, 1 kHz controller)",
                 fontsize=12, fontweight="bold")
    T = d["T"]
    ref = lambda t: quintic(Q_HANG, Q_GOAL, T, t)

    # A: the arms
    axA.set_aspect("equal"); axA.set_xlim(-0.75, 0.75); axA.set_ylim(-0.75, 0.55); axA.grid(alpha=0.3)
    ghost, = axA.plot([], [], "--o", color="#9aa2ad", lw=2, ms=3, label="reference")
    arms = {n: axA.plot([], [], "-o", color=COLORS[n], lw=3, ms=4, label=NAMES[n], alpha=0.85)[0] for n in d["track"]}
    axA.plot([0], [0], "ks", ms=8)
    axA.legend(fontsize=7, loc="lower left"); axA.set_title("the arm under each controller (FF and CT overlap the reference)")
    tlabel = axA.text(-0.72, 0.45, "", fontsize=9)

    # B: tracking errors, log scale
    for n, (s, e) in d["track"].items():
        axB.semilogy(s["t"], np.maximum(deg(np.abs(e).max(1)), 1e-6), color=COLORS[n], lw=1.3, label=NAMES[n])
    mB = axB.axvline(0, color="#4a525c", lw=0.8)
    axB.set_xlim(0, T + 1); axB.set_ylim(1e-5, 100); axB.set_xlabel("time (s)"); axB.set_ylabel("|error| (°, worse joint)")
    axB.set_title("tracking error: model-based control is ~1000× better"); axB.grid(alpha=0.3, which="both"); axB.legend(fontsize=7)

    # C: decoupling
    for (pose, cn), (s, e, _) in d["dec"].items():
        axC.plot(s["t"], deg(e[:, 0]), color=COLORS[cn], ls="-" if pose == "stretched" else "--", lw=1.3, label=f"{NAMES[cn]}, {pose}")
    axC.axhline(0, color="#9aa2ad", lw=0.8)
    axC.set_xlim(0, 1.5); axC.set_xlabel("time (s)"); axC.set_ylabel("joint 1 error (°)"); axC.legend(fontsize=7)
    axC.set_title("a 10° error, stretched vs folded: CT's two curves coincide"); axC.grid(alpha=0.3)

    # D: payload
    cols = ["#d9822b", "#d1242f", "#2457d6", "#8b3fd1"]
    for (n, (s, e)), c in zip(d["pay"].items(), cols):
        axD.plot(s["t"], deg(e[:, 1]), color=c, lw=1.3, label=n)
    axD.axhline(0, color="#9aa2ad", lw=0.8)
    axD.set_xlim(0, 3); axD.set_xlabel("time (s)"); axD.set_ylabel("joint 2 error (°)"); axD.legend(fontsize=7)
    axD.set_title(f"an unknown {d['mp']:g} kg payload: CT is only as good as its model"); axD.grid(alpha=0.3)

    t = d["track"]["CT"][0]["t"]
    frames = list(range(0, len(t), 40))

    def update(i):
        k = frames[i]
        p1, p2 = fk(ref(t[k])[0], ARM)
        ghost.set_data([0, p1[0], p2[0]], [0, p1[1], p2[1]])
        for n, (s, _) in d["track"].items():
            p1, p2 = fk(s["q"][k], ARM)
            arms[n].set_data([0, p1[0], p2[0]], [0, p1[1], p2[1]])
        mB.set_xdata([t[k], t[k]])
        tlabel.set_text(f"t = {t[k]:.2f} s")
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
    p.add_argument("--T", type=float, default=1.0, help="duration of the tracked move in act 3 (s)")
    p.add_argument("--payload", type=float, default=1.0, help="unknown payload at the tip in act 5 (kg)")
    p.add_argument("--taumax", type=float, default=15.0, help="motor torque limit in act 6 (N·m)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
