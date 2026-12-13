"""Lesson 6.4 simulation: task-space control, impedance and admittance on a two-link arm.

Lesson 6.3's arm, now controlled by where its hand is, in six acts:

  1. three ways to move the hand from A to B: joint-space PD + gravity, a Jacobian-transpose spring at
     the hand, and operational-space control, and how far each strays from the straight line;
  2. how heavy the hand feels: the task-space mass Λ = (J M⁻¹ Jᵀ)⁻¹ across the workspace;
  3. impedance control pressing on a wall: the force settles where two springs in series predict;
  4. shaping the hand's apparent mass with a force sensor: a 5 N push answered like a chosen
     mass–spring–damper, against the plain Jacobian-transpose spring;
  5. admittance control: guiding the arm by hand, and what happens when it touches a soft and a
     stiff wall as the virtual mass shrinks;
  6. impedance control against the stiff wall: stable.

Usage
-----
    python impedance_sim.py
    python impedance_sim.py --K 1000
    python impedance_sim.py --kwall 50000
    python impedance_sim.py --Ma 0.1
    python impedance_sim.py --save impedance.gif
    python impedance_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

G = 9.81
ARM = dict(L=[0.4, 0.3], m=[3.0, 2.0], lc=[0.18, 0.14], Ic=[0.05, 0.02])
DT = 0.001
XA, XB = np.array([0.30, -0.25]), np.array([0.45, 0.20])
X_HOME = np.array([0.45, 0.0])
WALL_X = 0.5


# ----------------------------------------------------------------------------- the arm
def mass_matrix(q):
    L, m, lc, Ic = ARM["L"], ARM["m"], ARM["lc"], ARM["Ic"]
    c2 = np.cos(q[1])
    m22 = Ic[1] + m[1] * lc[1] ** 2
    m12 = m22 + m[1] * L[0] * lc[1] * c2
    m11 = Ic[0] + m[0] * lc[0] ** 2 + Ic[1] + m[1] * (L[0] ** 2 + lc[1] ** 2 + 2 * L[0] * lc[1] * c2)
    return np.array([[m11, m12], [m12, m22]])


def coriolis(q, qd):
    h = -ARM["m"][1] * ARM["L"][0] * ARM["lc"][1] * np.sin(q[1])
    return np.array([[h * qd[1], h * (qd[0] + qd[1])], [-h * qd[0], 0.0]])


def gravity(q):
    L, m, lc = ARM["L"], ARM["m"], ARM["lc"]
    g2 = m[1] * lc[1] * G * np.cos(q[0] + q[1])
    return np.array([(m[0] * lc[0] + m[1] * L[0]) * G * np.cos(q[0]) + g2, g2])


def fk(q):
    L = ARM["L"]
    return np.array([L[0] * np.cos(q[0]) + L[1] * np.cos(q[0] + q[1]), L[0] * np.sin(q[0]) + L[1] * np.sin(q[0] + q[1])])


def elbow(q):
    return ARM["L"][0] * np.array([np.cos(q[0]), np.sin(q[0])])


def jacobian(q):
    L = ARM["L"]
    s1, c1, s12, c12 = np.sin(q[0]), np.cos(q[0]), np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    return np.array([[-L[0] * s1 - L[1] * s12, -L[1] * s12], [L[0] * c1 + L[1] * c12, L[1] * c12]])


def jdot_qdot(q, qd):
    L = ARM["L"]
    w1, w12, t1, t12 = qd[0], qd[0] + qd[1], q[0], q[0] + q[1]
    return -L[0] * w1**2 * np.array([np.cos(t1), np.sin(t1)]) - L[1] * w12**2 * np.array([np.cos(t12), np.sin(t12)])


def ik(x, el=1):
    L1, L2 = ARM["L"]
    c2 = np.clip((x[0] ** 2 + x[1] ** 2 - L1**2 - L2**2) / (2 * L1 * L2), -1, 1)
    q2 = el * np.arccos(c2)
    return np.array([np.arctan2(x[1], x[0]) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2)), q2])


def task_mass(q):
    J = jacobian(q)
    return np.linalg.inv(J @ np.linalg.solve(mass_matrix(q), J.T))


def wall_force(x, xd, wall):
    if wall is None or x[0] <= wall[0]:
        return np.zeros(2)
    return np.array([-max(0.0, wall[1] * (x[0] - wall[0]) + wall[2] * xd[0]), 0.0])


# ----------------------------------------------------------------------------- controllers
def jt(x_des_fn, K, D):
    return lambda t, q, qd, f: jacobian(q).T @ (K * (x_des_fn(t) - fk(q)) - D * (jacobian(q) @ qd)) + gravity(q)


def os_torque(q, qd, a):
    qdd = np.linalg.solve(jacobian(q), a - jdot_qdot(q, qd))
    return mass_matrix(q) @ qdd + coriolis(q, qd) @ qd + gravity(q)


def opspace(ref, kp=100.0, kd=20.0):
    def c(t, q, qd, f):
        xr, xdr, xddr = ref(t)
        J = jacobian(q)
        return os_torque(q, qd, xddr + kd * (xdr - J @ qd) + kp * (xr - fk(q)))
    return c


def impedance(x0, Md, Dd, Kd):
    def c(t, q, qd, f):
        J = jacobian(q)
        a = (f - Dd * (J @ qd) - Kd * (fk(q) - x0)) / Md
        return os_torque(q, qd, a) - J.T @ f
    return c


def admittance(x0, Ma, Da, Ka, xstart, kp=900.0, kd=60.0):
    st = [np.array(xstart, float), np.zeros(2)]
    def c(t, q, qd, f):
        st[1] = st[1] + DT * (f - Da * st[1] - Ka * (st[0] - x0)) / Ma
        st[0] = st[0] + DT * st[1]
        J = jacobian(q)
        return os_torque(q, qd, kd * (st[1] - J @ qd) + kp * (st[0] - fk(q)))
    return c


def simulate(ctrl, q0, T, wall=None, push=None):
    N = int(round(T / DT))
    t = np.arange(N + 1) * DT
    Q, QD, TAU, F = (np.empty((N + 1, 2)) for _ in range(4))

    def fext(ti, q, qd):
        return wall_force(fk(q), jacobian(q) @ qd, wall) + (push(ti) if push else 0.0)

    def deriv(ti, x, tau):
        q, qd = x[:2], x[2:]
        rhs = tau + jacobian(q).T @ fext(ti, q, qd) - coriolis(q, qd) @ qd - gravity(q)
        return np.concatenate([qd, np.linalg.solve(mass_matrix(q), rhs)])

    x = np.concatenate([q0, np.zeros(2)])
    for i in range(N + 1):
        q, qd = x[:2], x[2:]
        fm = fext(t[i], q, qd)
        tau = ctrl(t[i], q, qd, fm)
        Q[i], QD[i], TAU[i], F[i] = q, qd, tau, fm
        if i == N:
            break
        k1 = deriv(t[i], x, tau); k2 = deriv(t[i] + DT / 2, x + DT / 2 * k1, tau)
        k3 = deriv(t[i] + DT / 2, x + DT / 2 * k2, tau); k4 = deriv(t[i] + DT, x + DT * k3, tau)
        x = x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(x)) or np.abs(x[2:]).max() > 1e3:
            Q[i + 1:], QD[i + 1:], TAU[i + 1:], F[i + 1:] = np.nan, np.nan, np.nan, np.nan
            break
    return dict(t=t, q=Q, qd=QD, tau=TAU, f=F, x=np.array([fk(q) if np.all(np.isfinite(q)) else [np.nan] * 2 for q in Q]))


def quintic_line(xa, xb, T):
    def r(t):
        s = min(max(t / T, 0.0), 1.0)
        b, bd, bdd = 10 * s**3 - 15 * s**4 + 6 * s**5, (30 * s**2 - 60 * s**3 + 30 * s**4) / T, (60 * s - 180 * s**2 + 120 * s**3) / T**2
        return xa + b * (xb - xa), bd * (xb - xa), bdd * (xb - xa)
    return r


def line_dev(P, a=XA, b=XB):
    d = (b - a) / np.linalg.norm(b - a)
    return np.nanmax(np.abs((P - a) @ np.array([-d[1], d[0]])))


# ----------------------------------------------------------------------------- the acts
def run(args):
    default = args.K == 300.0 and args.kwall == 5000.0 and args.Ma == 1.0
    print("Lesson 6.4: task-space control, impedance and admittance (Lesson 6.3's arm, 1 kHz)")

    # 1. moving the hand
    qa, qb = ik(XA), ik(XB)
    Kq, Dq = np.array([60.0, 15.0]), np.array([8.0, 1.5])
    print(f"\n1. moving the hand from A = ({XA[0]}, {XA[1]}) to B = ({XB[0]}, {XB[1]}) m: how far each controller strays from the straight line")
    paths = {}
    for name, c in (("joint PD + gravity (to IK of B)", lambda t, q, qd, f: Kq * (qb - q) - Dq * qd + gravity(q)),
                    ("Jacobian transpose, K = 300 N/m", jt(lambda t: XB, 300.0, 30.0)),
                    ("operational space, step to B", opspace(lambda t: (XB, np.zeros(2), np.zeros(2)))),
                    ("operational space, 1 s straight line", opspace(quintic_line(XA, XB, 1.0)))):
        s = simulate(c, qa, 2.5)
        paths[name] = s
        print(f"   {name:37s} {1000 * line_dev(s['x']):6.1f} mm off the line, final error {1000 * np.linalg.norm(s['x'][-1] - XB):.3f} mm, "
              f"peak torques ({np.abs(s['tau']).max(0)[0]:.1f}, {np.abs(s['tau']).max(0)[1]:.1f}) N·m")

    # 2. task-space mass
    print("\n2. how heavy the hand feels: eigenvalues of Λ = (J M⁻¹ Jᵀ)⁻¹, hand on the x axis")
    lam = {}
    for r in (0.3, 0.5, 0.65, 0.69):
        q = ik(np.array([r, 0.0]))
        w, V = np.linalg.eigh(task_mass(q))
        lam[r] = w
        ang = np.degrees(np.arctan2(V[1, 1], V[0, 1])) % 180
        print(f"   reach {r:.2f} m: light {w[0]:.2f} kg, heavy {w[1]:5.2f} kg (heavy direction {ang:5.1f}° from x)")

    # 3. impedance on a wall
    kw = args.kwall
    wall = (WALL_X, kw, 20.0)
    x0, d = np.array([0.40, 0.0]), 0.05
    xs = np.array([WALL_X + d, 0.0])
    print(f"\n3. impedance (Jacobian transpose) pressing its set-point {100 * d:.0f} cm into a wall of {kw:g} N/m")
    print("   K (N/m)   force predicted   force simulated   penetration    impact peak")
    press = {}
    for K in sorted({100.0, 300.0, 1000.0, args.K}):
        s = simulate(jt(lambda t: x0 + min(t / 1.0, 1.0) * (xs - x0), K, 2 * np.sqrt(K)), ik(x0), 3.0, wall=wall)
        fp = K * kw / (K + kw) * d
        press[K] = (s, fp)
        print(f"   {K:6.0f}    {fp:7.2f} N         {-s['f'][-1, 0]:7.2f} N         {1000 * (s['x'][-1, 0] - WALL_X):5.2f} mm     {-np.nanmin(s['f'][:, 0]):6.2f} N")

    # 4. apparent mass
    qh = ik(X_HOME)
    push = lambda t: np.array([5.0, 0.0]) if t >= 0.2 else np.zeros(2)
    tt = lambda t: np.clip(t - 0.2, 0, None)
    print("\n4. a 5 N push along x at t = 0.2 s; the target is Md ẍ + Dd ẋ + Kd x = f with Md = 1 kg, Dd = 20 N·s/m, Kd = 100 N/m")
    print("   controller                            final (mm)   largest sideways drift   largest gap to the target response")
    app = {}
    for name, c, M_ in (("impedance with force sensor, Md = 1", impedance(X_HOME, 1.0, 20.0, 100.0), 1.0),
                        ("impedance with force sensor, Md = 0.25", impedance(X_HOME, 0.25, 10.0, 100.0), 0.25),
                        ("Jacobian transpose, K = 100, D = 20", jt(lambda t: X_HOME, 100.0, 20.0), None)):
        s = simulate(c, qh, 1.5, push=push)
        dx = s["x"][:, 0] - X_HOME[0]
        Md = 1.0 if M_ is None else M_
        wn = np.sqrt(100.0 / Md)
        target = 0.05 * (1 - (1 + wn * tt(s["t"])) * np.exp(-wn * tt(s["t"])))
        gap = np.abs(dx - target).max()
        app[name] = (s, dx, target, gap, np.abs(s["x"][:, 1]).max())
        print(f"   {name:38s} {1000 * dx[-1]:6.2f}       {1000 * app[name][4]:6.2f} mm               {1000 * gap:6.3f} mm")

    # 5. admittance
    print("\n5. admittance: the hand moves as Ma ẍc + Da ẋc + Ka (xc − x0) = f, and a stiff position loop follows xc")
    s_guide = simulate(admittance(X_HOME, 2.0, 20.0, 0.0, X_HOME), qh, 3.0, push=lambda t: np.array([5.0, 0.0]) if 0.2 <= t < 0.7 else np.zeros(2))
    moved = s_guide["x"][-1, 0] - X_HOME[0]
    print(f"   guided by hand (Ma = 2 kg, Da = 20 N·s/m, no spring): 5 N for 0.5 s moves it {1000 * moved:.1f} mm (impulse / Da = 125.0 mm)")
    print(f"   touching a wall: the virtual spring Ka = 200 N/m pulls towards 5 cm past the wall; force over the last second")
    print("   wall (N/m)   Ma (kg)    mean force   oscillation (std)   verdict")
    adm = {}
    for kwall in (5000.0, 50000.0):
        for Ma in sorted({5.0, 1.0, 0.2, 0.05, args.Ma}, reverse=True):
            Da = 2 * np.sqrt(Ma * 200.0)
            s = simulate(admittance(np.array([WALL_X + 0.05, 0.0]), Ma, Da, 200.0, X_HOME), qh, 3.0, wall=(WALL_X, kwall, 20.0))
            late = -s["f"][s["t"] > 2.0, 0]
            ok = np.all(np.isfinite(late)) and late.std() < 0.5
            adm[(kwall, Ma)] = (s, ok)
            print(f"   {kwall:7.0f}      {Ma:5.2f}      {np.nanmean(late):7.2f} N    {np.nanstd(late):8.3f} N         {'steady' if ok else 'CHATTERS'}")

    # 6. impedance on the stiff wall
    s_stiff = simulate(jt(lambda t: x0 + min(t / 1.0, 1.0) * (xs - x0), args.K, 2 * np.sqrt(args.K)), ik(x0), 3.0, wall=(WALL_X, 50000.0, 20.0))
    late = -s_stiff["f"][s_stiff["t"] > 2.0, 0]
    print(f"\n6. impedance (K = {args.K:g} N/m) on the 50 000 N/m wall: force {late.mean():.2f} N, oscillation {late.std():.1e} N: {'steady' if late.std() < 0.01 * late.mean() else 'still settling'}")

    if args.headless:
        lines = [line_dev(paths[n]["x"]) for n in paths]
        assert lines[0] > lines[1] > 10 * lines[2] and lines[3] < 1e-3, lines
        assert all(np.linalg.norm(paths[n]["x"][-1] - XB) < 1e-4 for n in paths)
        assert lam[0.69][1] > 3 * lam[0.5][1] and all(0.5 < w[0] < 0.8 for w in lam.values())
        for K, (s, fp) in press.items():
            assert np.isclose(-s["f"][-1, 0], fp, rtol=2e-3), (K, -s["f"][-1, 0], fp)
        Ks = sorted(press)
        assert all(press[a][1] < press[b][1] for a, b in zip(Ks, Ks[1:]))
        imp1 = app["impedance with force sensor, Md = 1"]
        jtc = app["Jacobian transpose, K = 100, D = 20"]
        assert imp1[3] < 5e-4 and imp1[4] < 5e-4 and jtc[4] > 5 * imp1[4] and jtc[3] > 3 * imp1[3]
        assert app["impedance with force sensor, Md = 0.25"][3] < 1e-3
        assert abs(moved - 0.125) < 2e-3
        if kw == 5000.0:
            assert all(adm[(5000.0, Ma)][1] for Ma in (5.0, 1.0, 0.2, 0.05))
        assert adm[(50000.0, 5.0)][1] and not adm[(50000.0, 0.05)][1]
        assert late.std() < 0.01 * late.mean()
        if default:
            assert adm[(50000.0, 1.0)][1] and not adm[(50000.0, 0.2)][1]
        print("\nheadless checks passed")
        return 0

    animate(dict(paths=paths, press=press, app=app, adm=adm, kw=kw, Ma=args.Ma), args)
    return 0


# ----------------------------------------------------------------------------
def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.22, left=0.06, right=0.97, top=0.9, bottom=0.08)
    axA, axB, axC, axD = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))
    fig.suptitle("Lesson 6.4: task-space control, impedance and admittance", fontsize=12, fontweight="bold")

    # A: hand paths and arms
    cols = ["#d9822b", "#2e9d4a", "#2457d6", "#8b3fd1"]
    names = list(d["paths"])[:3]
    axA.set_aspect("equal"); axA.set_xlim(-0.1, 0.7); axA.set_ylim(-0.45, 0.4); axA.grid(alpha=0.3)
    axA.plot([XA[0], XB[0]], [XA[1], XB[1]], "--", color="#9aa2ad", lw=1)
    arms = []
    for n, c in zip(names, cols):
        P = d["paths"][n]["x"]
        axA.plot(P[:, 0], P[:, 1], color=c, lw=1.2, label=n)
        arms.append(axA.plot([], [], "-o", color=c, lw=2.5, ms=3, alpha=0.8)[0])
    axA.plot([0], [0], "ks", ms=8)
    axA.legend(fontsize=7, loc="lower left"); axA.set_title("A → B: joint PD curves, operational space goes straight")
    tlabel = axA.text(-0.07, 0.33, "", fontsize=9)

    # B: pressing on the wall
    for (K, (s, fp)), c in zip(d["press"].items(), cols):
        axB.plot(s["t"], -s["f"][:, 0], color=c, lw=1.3, label=f"K = {K:g} N/m")
        axB.axhline(fp, color=c, ls=":", lw=0.8)
    axB.set_xlim(0, 3); axB.set_xlabel("time (s)"); axB.set_ylabel("contact force (N)"); axB.legend(fontsize=7)
    axB.set_title(f"impedance pressing 5 cm into a {d['kw']:g} N/m wall (dotted: series-spring prediction)"); axB.grid(alpha=0.3)
    mB = axB.axvline(0, color="#4a525c", lw=0.8)

    # C: apparent mass
    for (n, (s, dx, target, _, _)), c in zip(d["app"].items(), ["#2457d6", "#8b3fd1", "#2e9d4a"]):
        axC.plot(s["t"], 1000 * dx, color=c, lw=1.4, label=n)
        if "Md" in n:
            axC.plot(s["t"], 1000 * target, ":", color="#1b1f24", lw=1)
    axC.set_xlim(0, 1.5); axC.set_xlabel("time (s)"); axC.set_ylabel("hand displacement (mm)"); axC.legend(fontsize=7)
    axC.set_title("a 5 N push: the hand answers like the chosen mass–spring–damper (dotted)"); axC.grid(alpha=0.3)

    # D: admittance on soft and stiff walls
    for (key, c, ls) in (((5000.0, d["Ma"]), "#2e9d4a", "-"), ((50000.0, 5.0), "#2457d6", "-"), ((50000.0, d["Ma"] if d["Ma"] <= 0.2 else 0.2), "#d1242f", "-")):
        if key in d["adm"]:
            s, ok = d["adm"][key]
            axD.plot(s["t"], -s["f"][:, 0], color=c, ls=ls, lw=1.1 if ok else 0.6, alpha=1 if ok else 0.55, label=f"wall {key[0]:g} N/m, Ma = {key[1]:g} kg{'' if ok else ': chatters'}")
    axD.set_xlim(0, 3); axD.set_ylim(-5, 80); axD.set_xlabel("time (s)"); axD.set_ylabel("contact force (N)"); axD.legend(fontsize=7)
    axD.set_title("admittance touching a wall: a light virtual mass chatters on a stiff wall"); axD.grid(alpha=0.3)

    t = d["paths"][names[0]]["t"]
    frames = list(range(0, len(t), 40))

    def update(i):
        k = frames[i]
        for n, a in zip(names, arms):
            q = d["paths"][n]["q"][k]
            e, h = elbow(q), fk(q)
            a.set_data([0, e[0], h[0]], [0, e[1], h[1]])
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
    p.add_argument("--K", type=float, default=300.0, help="impedance stiffness for acts 3 and 6 (N/m)")
    p.add_argument("--kwall", type=float, default=5000.0, help="wall stiffness in act 3 (N/m)")
    p.add_argument("--Ma", type=float, default=1.0, help="an extra admittance virtual mass to try in act 5 (kg)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
