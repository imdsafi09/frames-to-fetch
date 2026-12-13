"""Lesson 4.1 simulation: jogging a six-axis arm, and keeping its tool under a speed limit.

Two jobs every robot controller does with the Jacobian, many times a second:

  * JOGGING. The operator holds "+X" on the teach pendant and expects the tool to glide along
    the base x axis (or along its own axis, in tool-frame mode). The controller turns that
    tool velocity into joint rates, q̇ = J⁻¹ (ω; v), every control cycle.
  * SPEED MONITORING. With a person nearby (teaching in reduced-speed mode, say) the tool may not exceed 250 mm/s. The
    controller turns measured joint rates into the tool's speed, v = J_v q̇, and slows the
    move down when needed.

This sim, on the six-axis arm of Lessons 2.3 to 3.2 with a 15 cm gripper:

  1. builds the Jacobian at the gripper tip three ways (from the DH frames, from the screw axes
     of Lesson 2.4, by finite differences) and checks that they agree;
  2. jogs the gripper along base +X at 100 mm/s, then spins it about its own axis, open loop
     (q̇ = J⁻¹V, integrated) and closed loop (plus a correction for the error so far);
  3. runs a joint move that looks gentle in joint space and measures how fast the tool, the
     wrist and the elbow actually move, then slows it down to 250 mm/s at the tool;
  4. turns the tool through an Euler-angle singularity: the arm's joint rates stay smooth
     while the Euler-angle rates (the "analytic Jacobian") explode.

Usage
-----
    python jog_and_speed_sim.py
    python jog_and_speed_sim.py --limit 0.5
    python jog_and_speed_sim.py --save jog.gif
    python jog_and_speed_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

D = np.deg2rad
DH = np.array([
    [0, 0.089159, 0, np.pi / 2],
    [0, 0, -0.425, 0],
    [0, 0, -0.39225, 0],
    [0, 0.10915, 0, np.pi / 2],
    [0, 0.09465, 0, -np.pi / 2],
    [0, 0.0823, 0, 0],
])
TOOL = np.eye(4)
TOOL[2, 3] = 0.15  # gripper tip 15 cm beyond the flange
READY = D(np.array([0, -100, 110, -100, -90, 0.0]))
DT = 0.008  # 125 Hz control cycle


# ----------------------------------------------------------------------------- kinematics
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def dh_A(th, d, a, al):
    ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


def frames(q, dh=DH):
    F = [np.eye(4)]
    for (th, d, a, al), qi in zip(dh, q):
        F.append(F[-1] @ dh_A(th + qi, d, a, al))
    return F


def fk(q):
    return frames(q)[-1] @ TOOL


def jacobian(q, dh=DH, tool=TOOL):
    """Geometric Jacobian (rows ω; v) at the tool point, from the DH frames."""
    F = frames(q, dh)
    p = (F[-1] @ tool)[:3, 3]
    cols = [np.r_[F[i][:3, 2], np.cross(F[i][:3, 2], p - F[i][:3, 3])] for i in range(len(q))]
    return np.array(cols).T


def exp_twist(S, th):
    w, v = S[:3], S[3:]
    K = skew(w)
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    T[:3, 3] = (np.eye(3) * th + (1 - np.cos(th)) * K + (th - np.sin(th)) * K @ K) @ v
    return T


def adjoint(T):
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, 3:] = R
    A[3:, :3] = skew(p) @ R
    return A


F0 = frames(np.zeros(6))
SCREWS = np.array([np.r_[F0[i][:3, 2], -np.cross(F0[i][:3, 2], F0[i][:3, 3])] for i in range(6)])


def jacobian_poe(q):
    """Space Jacobian from the screw axes (Lesson 2.4), shifted to the tool point."""
    T = np.eye(4)
    cols = []
    for S, qi in zip(SCREWS, q):
        cols.append(adjoint(T) @ S)
        T = T @ exp_twist(S, qi)
    Js = np.array(cols).T
    p = fk(q)[:3, 3]
    return np.vstack([Js[:3], Js[3:] - skew(p) @ Js[:3]])


def vee(K):
    return np.array([K[2, 1], K[0, 2], K[1, 0]])


def jacobian_numeric(q, h=1e-6):
    T = fk(q)
    cols = []
    for e in np.eye(6):
        Tp, Tm = fk(q + h * e), fk(q - h * e)
        cols.append(np.r_[vee((Tp[:3, :3] - Tm[:3, :3]) / (2 * h) @ T[:3, :3].T), (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)])
    return np.array(cols).T


def rot_log(R):
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-12:
        return np.zeros(3)
    return vee(R - R.T) / (2 * np.sin(th)) * th


def rodrigues(k, t):
    K = skew(k / np.linalg.norm(k))
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def euler_zyx(R):
    return np.array([np.arctan2(R[1, 0], R[0, 0]), -np.arcsin(np.clip(R[2, 0], -1, 1)), np.arctan2(R[2, 1], R[2, 2])])


def euler_rate_matrix(eta):
    psi, th = eta[0], eta[1]
    return np.array([[0, -np.sin(psi), np.cos(psi) * np.cos(th)], [0, np.cos(psi), np.sin(psi) * np.cos(th)], [1, 0, -np.sin(th)]])


# ----------------------------------------------------------------------------- jogging
def jog(q0, v, w, frame, seconds, closed, kp=50.0):
    """Hold a jog button for `seconds`. v, w: tool-point velocity and angular velocity, in base
    or tool coordinates. Returns joint path, TCP path, ideal TCP path, position and orientation errors."""
    q = q0.copy()
    T0 = fk(q0)
    R0, p0 = T0[:3, :3], T0[:3, 3]
    n = int(round(seconds / DT))
    Q, P, Pd, ep, er, speed = [q.copy()], [p0.copy()], [p0.copy()], [0.0], [0.0], []
    for k in range(1, n + 1):
        t = k * DT
        T = fk(q)
        R = T[:3, :3]
        vb, wb = (R @ v, R @ w) if frame == "tool" else (np.asarray(v, float), np.asarray(w, float))
        V = np.r_[wb, vb]
        if closed:
            # where the tool should be by now: the ideal motion, integrated exactly
            Rd, pd = desired(T0, v, w, frame, t - DT)
            V = V + kp * np.r_[rot_log(Rd @ R.T), pd - T[:3, 3]]
        qd = np.linalg.solve(jacobian(q), V)
        speed.append(np.max(np.abs(qd)))
        q = q + qd * DT
        T = fk(q)
        Rd, pd = desired(T0, v, w, frame, t)
        Q.append(q.copy()); P.append(T[:3, 3]); Pd.append(pd)
        ep.append(np.linalg.norm(T[:3, 3] - pd))
        er.append(np.linalg.norm(rot_log(Rd @ T[:3, :3].T)))
    return dict(Q=np.array(Q), P=np.array(P), Pd=np.array(Pd), ep=np.array(ep), er=np.array(er), speed=np.array(speed))


def desired(T0, v, w, frame, t):
    """The exact tool pose after t seconds of a constant jog (constant v and w in base or tool
    coordinates, w applied about the tool point)."""
    R0, p0 = T0[:3, :3], T0[:3, 3]
    v, w = np.asarray(v, float), np.asarray(w, float)
    nw = np.linalg.norm(w)
    if frame == "base":
        Rd = rodrigues(w, nw * t) @ R0 if nw > 0 else R0
        return Rd, p0 + v * t
    Rd = R0 @ rodrigues(w, nw * t) if nw > 0 else R0
    if nw == 0:
        return Rd, p0 + R0 @ v * t
    # v fixed in the turning tool frame: integrate R0 e^{[w]s} v over s in [0, t]
    K = skew(w / nw)
    G = np.eye(3) * t + (1 - np.cos(nw * t)) / nw * K + (t - np.sin(nw * t) / nw) * K @ K
    return Rd, p0 + R0 @ G @ v


# ----------------------------------------------------------------------------- speed monitoring
def point_speed(q, qd, k):
    """Speed of the origin of DH frame k (joints beyond k don't move it)."""
    J = jacobian(q[:k], DH[:k], np.eye(4))
    return np.linalg.norm(J[3:] @ qd[:k])


def joint_move(qa, qb, peak_joint_speed):
    """Cubic joint move whose fastest joint peaks at peak_joint_speed (rad/s)."""
    dq = qb - qa
    T = 1.5 * np.max(np.abs(dq)) / peak_joint_speed  # cubic: peak rate = 1.5 Δq / T
    t = np.arange(0, T + 1e-12, DT)
    s = t / T
    qs = qa + np.outer(3 * s ** 2 - 2 * s ** 3, dq)
    qds = np.outer((6 * s - 6 * s ** 2) / T, dq)
    return t, qs, qds, T


# ----------------------------------------------------------------------------


def run(args):
    rng = np.random.default_rng(args.seed)
    T_ready = fk(READY)
    print(f"ready configuration: gripper tip at ({', '.join(f'{v:.3f}' for v in T_ready[:3, 3])}) m, "
          f"pointing ({', '.join(f'{v:.2f}' for v in T_ready[:3, 2])})")

    # 1. three Jacobians -----------------------------------------------------------
    d_poe, d_num = 0.0, 0.0
    for q in rng.uniform(-np.pi, np.pi, (args.configs, 6)):
        J = jacobian(q)
        d_poe = max(d_poe, np.abs(J - jacobian_poe(q)).max())
        d_num = max(d_num, np.abs(J - jacobian_numeric(q)).max())
    Jr = jacobian(READY)
    print(f"\n1. the Jacobian at the gripper tip, {args.configs} random configurations:")
    print(f"   DH formula vs screw axes (Lesson 2.4) shifted to the tip: largest difference {d_poe:.1e}")
    print(f"   DH formula vs finite differences of FK (h = 1e-6):        largest difference {d_num:.1e}")
    print("   at the ready configuration (rows ωx ωy ωz vx vy vz; columns joints 1–6):")
    for i, row in enumerate(Jr):
        print("     " + ["ω", "ω", "ω", "v", "v", "v"][i] + "xyz"[i % 3] + "  " + " ".join(f"{x:7.3f}" for x in row))

    # 2. jogging ---------------------------------------------------------------------
    print(f"\n2. jogging, control cycle {1000 * DT:.0f} ms:")
    jx = {c: jog(READY, [0.1, 0, 0], [0, 0, 0], "base", 3.0, c) for c in (False, True)}
    jr = {c: jog(READY, [0, 0, 0], [D(20), 0, 0], "tool", 3.0, c) for c in (False, True)}
    jz = jog(READY, [0, 0, 0], [0, 0, D(30)], "tool", 3.0, False)
    for name, res in (("+X in the base frame, 100 mm/s for 3 s", jx), ("tilt about the tool's own x, 20°/s for 3 s (the tip should stay put)", jr)):
        print(f"   {name}:")
        for c in (False, True):
            r = res[c]
            print(f"     {'closed loop' if c else 'open loop  '}: tip off the ideal path by {1000 * r['ep'].max():.3f} mm "
                  f"(at the end {1000 * r['ep'][-1]:.3f} mm), orientation off by {np.degrees(r['er'].max()):.3f}°; "
                  f"fastest joint {np.degrees(r['speed'].max()):.1f}°/s")
    qd0 = np.linalg.solve(Jr, np.r_[0, 0, 0, 0.1, 0, 0])
    print("   joint rates for the +X jog at the start (°/s): " + ", ".join(f"{v:.1f}" for v in np.degrees(qd0)))
    print("   (open loop, each step follows the tangent and the small errors pile up; the closed loop removes them)")
    moved = np.flatnonzero(np.ptp(jz["Q"], axis=0) > 1e-9) + 1
    print(f"   spinning about the tool's own z at 30°/s moves only joint(s) {', '.join(map(str, moved))}: "
          f"the last axis already is the tool axis")

    # 3. speed monitoring ----------------------------------------------------------------
    qa = READY.copy()
    qb = D(np.array([75, -55, 70, -105, -90, 40.0]))
    t, qs, qds, Tm = joint_move(qa, qb, D(args.joint_speed))
    tcp = np.array([np.linalg.norm(jacobian(q)[3:] @ qd) for q, qd in zip(qs, qds)])
    wrist = np.array([point_speed(q, qd, 4) for q, qd in zip(qs, qds)])
    elbow = np.array([point_speed(q, qd, 2) for q, qd in zip(qs, qds)])
    s = 1.0 if tcp.max() <= args.limit else args.limit / tcp.max()
    print(f"\n3. a joint move from ready, {Tm:.2f} s long, fastest joint peaking at {args.joint_speed:.0f}°/s:")
    print(f"   peak speeds: gripper tip {1000 * tcp.max():.0f} mm/s, wrist {1000 * wrist.max():.0f} mm/s, elbow {1000 * elbow.max():.0f} mm/s")
    print(f"   speed limit {1000 * args.limit:.0f} mm/s at the tool: scale every joint rate by {s:.3f}, "
          f"so the move takes {Tm / s:.2f} s instead of {Tm:.2f} s")
    print(f"   after scaling, the elbow still moves at up to {1000 * s * elbow.max():.0f} mm/s"
          + (" — faster than the tool: a limit on the tool alone doesn't limit the whole arm" if s * elbow.max() > args.limit else ""))

    # 4. through an Euler-angle singularity -----------------------------------------------
    # turn the tool about a horizontal axis so that its ZYX pitch passes close to 90°
    R0 = T_ready[:3, :3]
    xt = R0[:, 0]
    axis = np.cross(xt, [0, 0, -1.0])
    axis = rodrigues(np.array([0, 0, 1.0]), D(3)) @ (axis / np.linalg.norm(axis))  # 3° off, so it just misses 90°
    w = D(30) * axis
    res = jog(READY, [0, 0, 0], w, "base", 4.0, True)
    etas = np.array([euler_zyx(fk(q)[:3, :3]) for q in res["Q"]])
    rates = np.array([np.linalg.solve(euler_rate_matrix(e), w) for e in etas])
    condJ = max(np.linalg.cond(jacobian(q)) for q in res["Q"])
    condA = max(np.linalg.cond(np.vstack([np.linalg.solve(euler_rate_matrix(e), jacobian(q)[:3]), jacobian(q)[3:]]))
                for q, e in zip(res["Q"], etas))
    k = int(np.argmax(np.abs(etas[:, 1])))
    print(f"\n4. the tool turned at a steady 30°/s about a horizontal axis for 4 s:")
    print(f"   ZYX pitch reaches {np.degrees(etas[k, 1]):.1f}° at t = {k * DT:.2f} s")
    print(f"   Euler-angle rates peak at yaw {np.degrees(np.abs(rates[:, 0]).max()):.0f}°/s, "
          f"pitch {np.degrees(np.abs(rates[:, 1]).max()):.0f}°/s, roll {np.degrees(np.abs(rates[:, 2]).max()):.0f}°/s")
    print(f"   the joints never exceed {np.degrees(res['speed'].max()):.0f}°/s; condition number: geometric Jacobian ≤ {condJ:.0f}, "
          f"analytic Jacobian up to {condA:.0f}")
    print("   (nothing happens to the arm: the singularity is in the angles used to describe the orientation)")

    if args.headless:
        assert d_poe < 1e-12 and d_num < 1e-7, "three Jacobians should agree"
        for res_ in (jx, jr):
            assert res_[True]["ep"].max() < res_[False]["ep"].max() / 20
            assert res_[True]["ep"].max() < 2e-5
        assert jx[False]["ep"][-1] > 1e-4, "open-loop jogging should drift"
        assert list(np.flatnonzero(np.ptp(jz["Q"], axis=0) > 1e-9)) == [5], "a spin about the tool axis is joint 6 alone"
        assert tcp.max() > args.limit and 0 < s < 1
        assert elbow.max() > 0 and wrist.max() > 0
        assert abs(np.degrees(etas[k, 1])) > 85
        assert np.degrees(np.abs(rates[:, [0, 2]]).max()) > 10 * 30
        assert np.degrees(res["speed"].max()) < 200
        assert condA > 10 * condJ
        return 0

    animate(dict(jx=jx, tcp=tcp, wrist=wrist, elbow=elbow, t=t, s=s, Tm=Tm, limit=args.limit,
                 etas=etas, rates=rates, res=res), args)
    return 0


# ----------------------------------------------------------------------------


def arm_points(q):
    F = frames(q)
    return np.array([f[:3, 3] for f in F] + [(F[-1] @ TOOL)[:3, 3]])


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.18, left=0.03, right=0.97, top=0.9, bottom=0.08, width_ratios=[1, 1.15])
    axA = fig.add_subplot(gs[:, 0], projection="3d")
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 1])
    axD = fig.add_subplot(gs[2, 1])
    fig.suptitle("Lesson 4.1: the manipulator Jacobian at work", fontsize=12, fontweight="bold")

    # A: the +X jog in 3D
    jo, jc = d["jx"][False], d["jx"][True]
    axA.set_title("jogging +X at 100 mm/s: q̇ = J⁻¹ V every 8 ms")
    axA.set_xlim(-0.75, 0.25); axA.set_ylim(-0.5, 0.5); axA.set_zlim(-0.1, 0.9)
    axA.set_box_aspect((1, 1, 1))
    axA.view_init(elev=20, azim=-125)
    axA.plot(*jc["Pd"].T, color="#1f883d", lw=1, ls="--")
    arm, = axA.plot([], [], [], "-o", color="#4a525c", lw=4, ms=4, mfc="white")
    trail, = axA.plot([], [], [], color="#2457d6", lw=2)
    info = axA.text2D(0.02, 0.95, "", transform=axA.transAxes, family="monospace", fontsize=8.5)

    # B: drift
    tj = np.arange(len(jo["ep"])) * DT
    axB.semilogy(tj, np.maximum(1e3 * jo["ep"], 1e-6), color="#d1242f", label="open loop")
    axB.semilogy(tj, np.maximum(1e3 * jc["ep"], 1e-6), color="#2457d6", label="closed loop")
    axB.set_ylabel("tip off the line (mm)")
    axB.set_title("jog +X: integrating q̇ = J⁻¹V drifts; feeding back the error doesn't")
    axB.legend(fontsize=7.5, loc="lower right"); axB.grid(alpha=0.3, which="both")

    # C: speed monitoring
    axC.plot(d["t"], 1000 * d["tcp"], color="#2457d6", label="gripper tip")
    axC.plot(d["t"], 1000 * d["wrist"], color="#8b3fd1", label="wrist")
    axC.plot(d["t"], 1000 * d["elbow"], color="#d9822b", label="elbow")
    axC.axhline(1000 * d["limit"], color="#d1242f", ls="--", lw=1)
    axC.text(0.01, 1000 * d["limit"], f" {1000 * d['limit']:.0f} mm/s limit", color="#d1242f", va="bottom", fontsize=7.5)
    axC.set_ylabel("speed (mm/s)"); axC.set_xlabel("time (s)")
    axC.set_title(f"a joint move: v = J_v q̇ along the arm (scale by {d['s']:.2f} to obey the limit)")
    axC.legend(fontsize=7.5, loc="upper right"); axC.grid(alpha=0.3)

    # D: Euler rates
    te = np.arange(len(d["rates"])) * DT
    for i, (nm, c) in enumerate(zip(["yaw ψ̇", "pitch θ̇", "roll φ̇"], ["#2457d6", "#1f883d", "#d9822b"])):
        axD.plot(te, np.degrees(d["rates"][:, i]), color=c, label=nm)
    axD.plot(te[:-1], np.degrees(d["res"]["speed"]), color="#4a525c", ls=":", label="fastest joint")
    axD.set_ylabel("°/s"); axD.set_xlabel("time (s)")
    axD.set_title("a steady 30°/s turn through pitch ≈ 90°: Euler rates explode, joint rates don't")
    axD.legend(fontsize=7.5, ncol=4, loc="upper left"); axD.grid(alpha=0.3)

    Q = jc["Q"]
    frames_ = list(range(0, len(Q), 3))

    def update(i):
        k = frames_[i]
        P = arm_points(Q[k])
        arm.set_data(P[:, 0], P[:, 1]); arm.set_3d_properties(P[:, 2])
        tr = jc["P"][: k + 1]
        trail.set_data(tr[:, 0], tr[:, 1]); trail.set_3d_properties(tr[:, 2])
        info.set_text(f"t = {k * DT:4.2f} s\n" + " ".join(f"{v:5.0f}" for v in np.degrees(Q[k])))
        return []

    anim = FuncAnimation(fig, update, frames=len(frames_), interval=40, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=25))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", type=int, default=500, help="random configurations for part 1")
    p.add_argument("--joint-speed", type=float, default=120.0, help="peak joint speed of the move in part 3 (°/s)")
    p.add_argument("--limit", type=float, default=0.25, help="tool speed limit (m/s)")
    p.add_argument("--seed", type=int, default=4)
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
