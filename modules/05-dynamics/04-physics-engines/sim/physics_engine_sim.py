"""Lesson 5.4 simulation: MuJoCo, checked against the course's own equations.

A physics engine in four acts, all with MuJoCo (pip install mujoco):

  1. the two-link arm of Lessons 5.1 and 5.2 written as an MJCF model: MuJoCo's mass matrix, bias
     forces and inverse dynamics against the closed-form Lagrangian, then the arm swinging freely
     under each of MuJoCo's integrators, with the energy drift of each;
  2. a ball dropped on the floor: how far MuJoCo's soft contacts let it sink for each contact
     time constant, and a stiff, bouncy contact that blows up when the time step is too large;
  3. a box on a slope with friction μ = 0.5: it sticks below the friction angle, slides above it,
     and its acceleration is compared with g (sin θ − μ cos θ);
  4. the arm pressing down on a table with 20 N: the contact force MuJoCo computes, against the
     joint torques τ = Jᵀ F of Lesson 4.3.

Usage
-----
    python physics_engine_sim.py
    python physics_engine_sim.py --mu 0.3
    python physics_engine_sim.py --push 40
    python physics_engine_sim.py --save physics_engine.gif
    python physics_engine_sim.py --headless

For an interactive 3D view of any model:  python -m mujoco.viewer
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

try:
    import mujoco
except ImportError:  # pragma: no cover
    mujoco = None

G = 9.81
L, M_, LC, IC = [0.4, 0.3], [3.0, 2.0], [0.18, 0.14], [0.05, 0.02]


# ----------------------------------------------------------------------------- the arm as MJCF
def arm_xml(integrator="Euler", timestep=0.001, table=False, damping=0.0):
    """The two-link arm in the x–z plane (gravity along −z). Hinge axes along −y, so a positive
    angle lifts the link from +x towards +z, exactly as q is measured in Lessons 5.1 and 5.2."""
    tbl = """<geom name="table" type="box" pos="0.55 0 -0.13" size="0.25 0.2 0.05" rgba=".75 .7 .6 1"/>""" if table else ""
    acts = """<actuator><motor joint="j1"/><motor joint="j2"/></actuator>""" if table else ""
    return f"""
<mujoco model="two-link arm">
  <option timestep="{timestep}" integrator="{integrator}">
    <flag energy="enable"/>
  </option>
  <worldbody>
    {tbl}
    <body name="link1">
      <joint name="j1" type="hinge" axis="0 -1 0" damping="{damping}"/>
      <inertial pos="{LC[0]} 0 0" mass="{M_[0]}" diaginertia="0.001 {IC[0]} {IC[0]}"/>
      <geom type="capsule" fromto="0 0 0 {L[0]} 0 0" size="0.025" contype="0" conaffinity="0"/>
      <body name="link2" pos="{L[0]} 0 0">
        <joint name="j2" type="hinge" axis="0 -1 0" damping="{damping}"/>
        <inertial pos="{LC[1]} 0 0" mass="{M_[1]}" diaginertia="0.001 {IC[1]} {IC[1]}"/>
        <geom type="capsule" fromto="0 0 0 {L[1]} 0 0" size="0.02" contype="0" conaffinity="0"/>
        <geom name="tip" type="sphere" pos="{L[1]} 0 0" size="0.02" mass="0"/>
        <site name="tip" pos="{L[1]} 0 0"/>
      </body>
    </body>
  </worldbody>
  {acts}
</mujoco>"""


def lagrange(q, qd):
    """Closed-form M, C q̇ and g of the two-link arm (Lesson 5.2)."""
    c2, s2 = np.cos(q[1]), np.sin(q[1])
    m22 = IC[1] + M_[1] * LC[1] ** 2
    m12 = m22 + M_[1] * L[0] * LC[1] * c2
    m11 = IC[0] + M_[0] * LC[0] ** 2 + IC[1] + M_[1] * (L[0] ** 2 + LC[1] ** 2 + 2 * L[0] * LC[1] * c2)
    h = -M_[1] * L[0] * LC[1] * s2
    cqd = np.array([h * qd[1] * (2 * qd[0] + qd[1]), -h * qd[0] ** 2])
    g2 = M_[1] * LC[1] * G * np.cos(q[0] + q[1])
    g = np.array([(M_[0] * LC[0] + M_[1] * L[0]) * G * np.cos(q[0]) + g2, g2])
    return np.array([[m11, m12], [m12, m22]]), cqd, g


# ----------------------------------------------------------------------------- contacts
def ball_xml(solref, timestep):
    return f"""<mujoco><option timestep="{timestep}"/>
  <worldbody><geom type="plane" size="2 2 0.1"/>
    <body pos="0 0 0.55"><freejoint/><geom type="sphere" size="0.05" mass="1" solref="{solref}"/></body>
  </worldbody></mujoco>"""


def drop(solref, timestep, T=2.0):
    """Drop a 1 kg ball (r = 5 cm) from 0.5 m. Returns the deepest penetration, the first bounce
    height, the resting penetration, and the height history."""
    m = mujoco.MjModel.from_xml_string(ball_xml(solref, timestep))
    d = mujoco.MjData(m)
    ts, zs = [], []
    while d.time < T:
        mujoco.mj_step(m, d)
        ts.append(d.time)
        zs.append(d.qpos[2] - 0.05)
        if not np.isfinite(d.qpos[2]) or abs(d.qpos[2]) > 100:
            break
    zs = np.array(zs)
    touch = int(np.argmax(zs < 0))
    rest = zs[touch:]
    leave = touch + int(np.argmax(rest >= 0)) if np.any(rest >= 0) else len(zs)
    nxt = leave + int(np.argmax(zs[leave:] < 0)) if np.any(zs[leave:] < 0) else len(zs)
    bounce = float(zs[leave:nxt].max()) if leave < len(zs) else 0.0
    return dict(pen=-float(zs[touch:leave].min()), bounce=bounce, rest=-float(zs[-1]), t=np.array(ts), z=zs, ok=bool(np.all(np.isfinite(zs)) and abs(zs[-1]) < 50))


def slope(angle_deg, mu, cone="elliptic", impratio=10):
    xml = f"""<mujoco><option timestep="0.001" cone="{cone}" impratio="{impratio}"/>
  <worldbody>
    <geom type="plane" size="5 5 0.1" euler="0 {-angle_deg} 0" friction="{mu} 0 0" condim="3"/>
    <body pos="0 0 0.06" euler="0 {-angle_deg} 0"><freejoint/>
      <geom type="box" size="0.05 0.05 0.05" mass="1" friction="{mu} 0 0" condim="3"/></body>
  </worldbody></mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    while d.time < 0.5:
        mujoco.mj_step(m, d)
    p0, v0, t0 = d.qpos[:3].copy(), d.qvel[:3].copy(), d.time
    while d.time < 1.5:
        mujoco.mj_step(m, d)
    acc = np.linalg.norm(d.qvel[:3] - v0) / (d.time - t0)
    return acc, np.linalg.norm(d.qpos[:3] - p0)


# ----------------------------------------------------------------------------
def run(args):
    if mujoco is None:
        print("This simulation needs MuJoCo:  pip install mujoco")
        return 1
    print(f"Lesson 5.4: a physics engine (MuJoCo {mujoco.__version__})\n")

    # 1. the arm --------------------------------------------------------------------------------
    m = mujoco.MjModel.from_xml_string(arm_xml())
    d = mujoco.MjData(m)
    rng = np.random.default_rng(54)
    eM = eb = einv = 0.0
    Mf = np.zeros((2, 2))
    for _ in range(200):
        q, qd, qdd = rng.uniform(-np.pi, np.pi, 2), rng.normal(0, 3, 2), rng.normal(0, 10, 2)
        d.qpos[:], d.qvel[:] = q, qd
        mujoco.mj_forward(m, d)
        try:
            mujoco.mj_fullM(m, d, Mf)  # MuJoCo 4
        except TypeError:
            mujoco.mj_fullM(m, Mf, d.qM)  # MuJoCo 3
        Ml, cqd, g = lagrange(q, qd)
        eM = max(eM, np.abs(Mf - Ml).max())
        eb = max(eb, np.abs(d.qfrc_bias - (cqd + g)).max())
        d.qacc[:] = qdd
        mujoco.mj_inverse(m, d)
        einv = max(einv, np.abs(d.qfrc_inverse - (Ml @ qdd + cqd + g)).max())
    print("1. the two-link arm (0.4 m, 3 kg + 0.3 m, 2 kg) as an MJCF model, at 200 random states:")
    print(f"   MuJoCo's mass matrix vs Lesson 5.2's M(q): {eM:.1e} kg·m²;  bias forces vs C q̇ + g: {eb:.1e} N·m;")
    print(f"   inverse dynamics (mj_inverse) vs M q̈ + C q̇ + g: {einv:.1e} N·m")

    print("\n   released straight out and swinging freely for 10 s; largest energy error ÷ the energy it swings with:")
    print(f"   {'integrator':>14s} {'dt = 1 ms':>11s} {'dt = 10 ms':>11s} {'cost (ms of CPU)':>18s}")
    import time
    energy = {}
    for integ in ["Euler", "RK4", "implicit", "implicitfast"]:
        row, cost = [], 0.0
        for dt in [0.001, 0.01]:
            m = mujoco.MjModel.from_xml_string(arm_xml(integ, dt))
            d = mujoco.MjData(m)
            d.qpos[:] = [0.0, 0.0]
            mujoco.mj_forward(m, d)
            E0 = d.energy.sum()
            scale = E0 - (-(M_[0] * LC[0] + M_[1] * (L[0] + LC[1])) * G)  # energy above hanging straight down
            Es = []
            t0 = time.perf_counter()
            while d.time < 10.0 - 1e-9:
                mujoco.mj_step(m, d)
                Es.append(d.energy.sum())
            if dt == 0.001:
                cost = 1000 * (time.perf_counter() - t0)
            row.append(np.abs(np.array(Es) - E0).max() / scale)
        energy[integ] = row
        print(f"   {integ:>14s} {row[0]:11.1e} {row[1]:11.1e} {cost:15.0f}")
    print("   MuJoCo's default \"Euler\" is the semi-implicit Euler of Lesson 5.3; RK4 is the classic method")

    # 2. contact softness ------------------------------------------------------------------------
    print("\n2. a 1 kg ball (r = 5 cm) dropped from 0.5 m onto the floor, time step 1 ms:")
    print(f"   {'solref (timeconst, dampratio)':>30s} {'sinks on impact':>16s} {'bounces to':>11s} {'sinks at rest':>14s}")
    soft = {}
    for tc in [0.02, 0.01, 0.005, 0.002]:
        r = drop(f"{tc} 1", 0.001)
        soft[tc] = r
        tag = "  (the default)" if tc == 0.02 else ""
        print(f"   {f'({tc}, 1)':>30s} {1000 * r['pen']:13.1f} mm {r['bounce']:9.3f} m {1000 * r['rest']:11.2f} mm{tag}")
    print("   MuJoCo's contacts are soft by design: a stiffer contact (smaller timeconst) sinks less but needs a")
    print("   smaller time step (keep timestep ≤ timeconst / 2). dampratio 1 is critically damped: no bounce")

    k_b, c_b = 1e5, 20.0
    print(f"\n   a bouncy contact, solref = (−{k_b:.0e}, −{c_b:.0f}) (stiffness and damping given directly), at five time steps:")
    stiff = {}
    for dt in [0.0005, 0.001, 0.002, 0.004, 0.008]:
        r = drop(f"-{k_b} -{c_b}", dt)
        stiff[dt] = r
        res = f"bounces to {r['bounce']:.3f} m" if r["ok"] and r["bounce"] < 5 else f"blows up (ball thrown to {r['bounce']:.1f} m)"
        print(f"   dt = {dt * 1000:4.1f} ms: {res}")
    w = np.sqrt(k_b)
    print(f"   ω = √(k/m) = {w:.0f} rad/s; semi-implicit Euler is stable only for dt < 2/ω = {2000 / w:.1f} ms (Lesson 5.3)")

    # 3. friction --------------------------------------------------------------------------------
    mu = args.mu
    print(f"\n3. a 1 kg box on a slope, friction μ = {mu} (friction angle {np.degrees(np.arctan(mu)):.1f}°), elliptic cone:")
    print(f"   {'slope':>6s} {'expected':>16s} {'MuJoCo':>16s} {'moved in 1 s':>13s}")
    fric = {}
    for ang in [15, 25, 30, 40]:
        a_exp = max(0.0, G * (np.sin(np.radians(ang)) - mu * np.cos(np.radians(ang))))
        acc, moved = slope(ang, mu)
        fric[ang] = (a_exp, acc, moved)
        state = "sticks" if a_exp == 0 else f"{a_exp:.3f} m/s²"
        print(f"   {ang:5d}° {state:>16s} {acc:12.3f} m/s² {1000 * moved:10.1f} mm")
    a_stick = int(np.floor(np.degrees(np.arctan(mu)))) - 2  # just below the friction angle
    _, moved_e = slope(a_stick, mu)
    _, moved_p = slope(a_stick, mu, cone="pyramidal", impratio=1)
    print(f"   at {a_stick}°, where friction should hold it still, the box creeps {1000 * moved_e:.1f} mm in 1 s; with MuJoCo's")
    print(f"   default pyramidal cone (and impratio 1) it creeps {1000 * moved_p:.1f} mm: soft constraints allow a little slip")

    # 4. pressing on a table ---------------------------------------------------------------------
    F_push = args.push
    m = mujoco.MjModel.from_xml_string(arm_xml("implicitfast", 0.001, table=True, damping=2.0))
    d = mujoco.MjData(m)
    q0 = np.radians([30.0, -90.0])
    d.qpos[:] = q0
    tip_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "tip")
    jacp = np.zeros((3, 2))
    hist = []
    while d.time < 1.5:
        mujoco.mj_forward(m, d)
        mujoco.mj_jacSite(m, d, jacp, None, tip_id)
        J = jacp[[0, 2], :]  # the x–z rows
        Ml, _, g = lagrange(d.qpos, np.zeros(2))
        d.ctrl[:] = g + J.T @ np.array([0.0, -F_push])  # hold the arm up, and push the table down with F
        mujoco.mj_step(m, d)
        hist.append((d.time, d.qpos.copy()))
    mujoco.mj_forward(m, d)
    F6, fw = np.zeros(6), np.zeros(3)
    for i in range(d.ncon):
        c = d.contact[i]
        mujoco.mj_contactForce(m, d, i, F6)
        frame = c.frame.reshape(3, 3)
        f = frame.T @ F6[:3]  # in world coordinates: the force on geom2 from geom1
        tip_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "tip")
        fw += f if c.geom2 == tip_geom else -f
    mujoco.mj_jacSite(m, d, jacp, None, tip_id)
    J = jacp[[0, 2], :]
    on_arm = fw[[0, 2]]
    print(f"\n4. the arm pressing its tip down on a table with {F_push:.0f} N: joint torques τ = g(q) + Jᵀ (0, −{F_push:.0f}) N")
    print(f"   the contact force MuJoCo finds on the tip: ({on_arm[0]:+.2f}, {on_arm[1]:+.2f}) N   (expected (0, +{F_push:.0f}))")
    print(f"   its generalized force Jᵀ f = ({(J.T @ on_arm)[0]:+.3f}, {(J.T @ on_arm)[1]:+.3f}) N·m; "
          f"MuJoCo's qfrc_constraint = ({d.qfrc_constraint[0]:+.3f}, {d.qfrc_constraint[1]:+.3f}) N·m")
    print(f"   the arm settled {np.degrees(np.abs(d.qpos - q0)).max():.2f}° from where it started")

    if args.headless:
        assert eM < 1e-10 and eb < 1e-10 and einv < 1e-9, "MuJoCo agrees with the Lagrangian"
        assert energy["RK4"][0] < 1e-4 and energy["RK4"][0] < 0.01 * energy["Euler"][0]
        assert energy["Euler"][0] < 0.1 and energy["Euler"][1] > energy["Euler"][0]
        assert soft[0.02]["pen"] > soft[0.002]["pen"] and soft[0.02]["pen"] > 0.01
        assert all(r["bounce"] < 0.02 for r in soft.values()), "dampratio 1 barely bounces"
        assert 0.25 < stiff[0.001]["bounce"] < 0.5 and (not stiff[0.008]["ok"] or stiff[0.008]["bounce"] > 1.0)
        if np.isclose(mu, 0.5):
            assert fric[15][2] < 0.002 and fric[25][2] < 0.002, "below the friction angle it sticks"
            for ang in [30, 40]:
                assert abs(fric[ang][1] - fric[ang][0]) < 0.1 * fric[ang][0] + 0.05
            assert moved_p > 3 * moved_e
        assert abs(on_arm[1] - F_push) < 0.02 * F_push and abs(on_arm[0]) < 0.02 * F_push
        assert np.abs(J.T @ on_arm - d.qfrc_constraint).max() < 1e-6
        return 0

    animate(dict(soft=soft, stiff=stiff, fric=fric, hist=hist, mu=mu, F=F_push, on_arm=on_arm), args)
    return 0


# ----------------------------------------------------------------------------


def animate(dd, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.22, left=0.06, right=0.97, top=0.9, bottom=0.08)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])
    fig.suptitle("Lesson 5.4: MuJoCo's contacts, friction and joint torques", fontsize=12, fontweight="bold")

    cols = ["#2457d6", "#2e9d4a", "#d9822b", "#d1242f"]
    for (tc, r), col in zip(dd["soft"].items(), cols):
        axA.plot(r["t"], 1000 * r["z"], color=col, lw=1.3, label=f"timeconst {tc} s")
    axA.set_xlim(0.25, 0.45); axA.set_ylim(-25, 60); axA.axhline(0, color="#4a525c", lw=0.8)
    axA.set_xlabel("time (s)"); axA.set_ylabel("height of the ball's bottom (mm)")
    axA.set_title("soft contacts: how far the ball sinks on impact"); axA.legend(fontsize=7.5); axA.grid(alpha=0.3)

    for (dt, r), col in zip(list(dd["stiff"].items())[:4], cols):
        axB.plot(r["t"], np.clip(r["z"], -0.1, 1.0), color=col, lw=1.2, label=f"dt = {dt * 1000:g} ms")
    axB.set_ylim(-0.05, 1.0); axB.set_xlabel("time (s)"); axB.set_ylabel("height (m)")
    axB.set_title("a stiff bouncy contact: too large a step adds energy"); axB.legend(fontsize=7.5); axB.grid(alpha=0.3)

    angs = sorted(dd["fric"])
    axC.bar(np.arange(len(angs)) - 0.18, [dd["fric"][a][0] for a in angs], 0.36, color="#c4c9d0", label="g (sin θ − μ cos θ)")
    axC.bar(np.arange(len(angs)) + 0.18, [dd["fric"][a][1] for a in angs], 0.36, color="#2457d6", label="MuJoCo")
    axC.set_xticks(range(len(angs)), [f"{a}°" for a in angs]); axC.set_ylabel("acceleration down the slope (m/s²)")
    axC.set_title(f"a box on a slope, μ = {dd['mu']}: sticks, then slides"); axC.legend(fontsize=7.5); axC.grid(alpha=0.3, axis="y")

    axD.add_patch(plt.Rectangle((0.3, -0.18), 0.5, 0.1, color="#d8cfc0"))
    arm, = axD.plot([], [], "o-", color="#4a525c", lw=5, ms=7)
    arrow = axD.annotate("", xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#d1242f", lw=2))
    txt = axD.text(0.02, 0.95, "", transform=axD.transAxes, va="top", family="monospace")
    axD.set_xlim(-0.1, 0.85); axD.set_ylim(-0.25, 0.4); axD.set_aspect("equal"); axD.grid(alpha=0.3)
    axD.set_title(f"pressing on a table: τ = g(q) + Jᵀ F with F = {dd['F']:.0f} N down")
    hist = dd["hist"]
    frames = list(range(0, len(hist), 15))

    def update(i):
        t, q = hist[frames[i]]
        e = np.array([L[0] * np.cos(q[0]), L[0] * np.sin(q[0])])
        tip = e + L[1] * np.array([np.cos(q[0] + q[1]), np.sin(q[0] + q[1])])
        arm.set_data([0, e[0], tip[0]], [0, e[1], tip[1]])
        f = dd["on_arm"] / dd["F"] * 0.12
        arrow.set_position((tip[0], tip[1] - 0.02 - f[1]))
        arrow.xy = (tip[0], tip[1] - 0.02)
        txt.set_text(f"t = {t:4.2f} s\ncontact force on the tip\n({dd['on_arm'][0]:+.1f}, {dd['on_arm'][1]:+.1f}) N")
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
    p.add_argument("--mu", type=float, default=0.5, help="friction coefficient of the box on the slope")
    p.add_argument("--push", type=float, default=20.0, help="how hard the arm presses on the table (N)")
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
