"""Lesson 4.3 simulation: what the six-axis arm can hold, push, weigh and how much it bends.

Statics runs the Jacobian backwards: a wrench F at the tool needs joint torques τ = Jᵀ F. The
arm's own weight needs torques too, and both have to fit inside the motors' limits. This sim:

  1. checks τ = Jᵀ F and the gravity torques against the principle of virtual work (finite
     differences of work and of potential energy);
  2. stretches the arm out horizontally with the gripper pointing down and prints the holding
     torques, the payload it can still lift, and the downward push it can make, at each reach;
  3. weighs an unknown payload, and finds its centre of mass, from noisy joint torques at
     random poses, and shows why poses with one tool orientation can't do it;
  4. pushes the tool with 50 N and lets the arm sag under its own weight, with springy joints.

Usage
-----
    python static_load_sim.py
    python static_load_sim.py --payload 3.5
    python static_load_sim.py --noise 1.0
    python static_load_sim.py --save static_load.gif
    python static_load_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

D = np.deg2rad
G = np.array([0.0, 0.0, -9.81])
DH = np.array([
    [0, 0.089159, 0, np.pi / 2],
    [0, 0, -0.425, 0],
    [0, 0, -0.39225, 0],
    [0, 0.10915, 0, np.pi / 2],
    [0, 0.09465, 0, -np.pi / 2],
    [0, 0.0823, 0, 0],
])
# link masses (kg) and centres of mass in each link's own DH frame (m): a 5 kg-class arm
MASSES = np.array([3.7, 8.4, 2.3, 1.2, 1.2, 0.2])
COMS = np.array([[0, -0.02, 0], [0.21, 0, 0.12], [0.18, 0, 0.02], [0, 0.01, 0], [0, -0.01, 0], [0, 0, -0.02]])
TAU_MAX = np.array([150, 150, 150, 28, 28, 28.0])  # N·m, continuous joint torque limits
K_JOINT = np.array([3.0e4, 3.0e4, 2.0e4, 6.0e3, 6.0e3, 6.0e3])  # N·m/rad, joint (gearbox) stiffness
READY = D(np.array([0, -100, 110, -100, -90, 0.0]))  # gripper pointing straight down


# ----------------------------------------------------------------------------- kinematics
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def dh_A(th, d, a, al):
    ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


def frames(q):
    F = [np.eye(4)]
    for (th, d, a, al), qi in zip(DH, q):
        F.append(F[-1] @ dh_A(th + qi, d, a, al))
    return F


def point_jacobian(F, p, upto):
    """3 × 6 linear-velocity Jacobian of a point p carried by link `upto` (1-based)."""
    J = np.zeros((3, 6))
    for j in range(upto):
        J[:, j] = np.cross(F[j][:3, 2], p - F[j][:3, 3])
    return J


def jacobian(q):
    """6 × 6 geometric Jacobian (rows ω; v) at the flange."""
    F = frames(q)
    p = F[-1][:3, 3]
    return np.array([np.r_[F[i][:3, 2], np.cross(F[i][:3, 2], p - F[i][:3, 3])] for i in range(6)]).T


def gravity_torques(q):
    F = frames(q)
    tau = np.zeros(6)
    for i in range(6):
        c = (F[i + 1] @ np.r_[COMS[i], 1])[:3]
        tau += point_jacobian(F, c, i + 1).T @ (-MASSES[i] * G)
    return tau


def payload_torques(q, m, c):
    """Extra holding torques for a payload of mass m with centre of mass c (flange frame)."""
    F = frames(q)
    T = F[-1]
    p = (T @ np.r_[c, 1])[:3]
    return point_jacobian(F, p, 6).T @ (-m * G)


def potential(q):
    F = frames(q)
    return sum(-MASSES[i] * G @ (F[i + 1] @ np.r_[COMS[i], 1])[:3] for i in range(6))


def payload_capacity(q, c=np.zeros(3), which=False):
    """Largest payload mass (kg) the arm can hold at q without any joint over its limit
    (and, with which=True, the 1-based joint that sets it)."""
    a, b = gravity_torques(q), payload_torques(q, 1.0, c)
    best, joint = np.inf, 0
    for i, (ai, bi, L) in enumerate(zip(a, b, TAU_MAX)):
        if abs(ai) > L:
            return (0.0, i + 1) if which else 0.0
        if abs(bi) > 1e-12:
            m = max((L - ai) / bi, (-L - ai) / bi)
            if m < best:
                best, joint = m, i + 1
    return (best, joint) if which else best


def max_push(J, tau_free, direction):
    """Largest force along `direction` the tool can push with, given the torque already used."""
    t = J.T @ direction
    best = np.inf
    for ai, bi, L in zip(tau_free, t, TAU_MAX):
        if abs(bi) > 1e-12:
            best = min(best, max((L - ai) / bi, (-L - ai) / bi))
    return best


def rot_log(R):
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-12:
        return np.zeros(3)
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th)) * th


def ik(Td, q):
    for _ in range(60):
        T = frames(q)[-1]
        e = np.r_[rot_log(Td[:3, :3] @ T[:3, :3].T), Td[:3, 3] - T[:3, 3]]
        if np.linalg.norm(e) < 1e-12:
            break
        q = q + np.linalg.solve(jacobian(q), e)
    else:
        if np.linalg.norm(e) > 1e-9:
            raise ValueError("inverse kinematics did not converge: is the target out of reach?")
    return q


# ----------------------------------------------------------------------------


def run(args):
    rng = np.random.default_rng(args.seed)

    # 1. virtual work ---------------------------------------------------------------
    h, worst_f, worst_g = 1e-6, 0.0, 0.0
    for _ in range(50):
        q = rng.uniform(-np.pi, np.pi, 6)
        Fw = rng.normal(size=6) * [5, 5, 5, 50, 50, 50]
        J = jacobian(q)
        # the work a constant wrench does in a small joint motion δq is Fᵀ J δq; compare per joint
        num = np.zeros(6)
        for i in range(6):
            dq = np.zeros(6); dq[i] = h
            Tp, Tm = frames(q + dq)[-1], frames(q - dq)[-1]
            dth = rot_log(Tp[:3, :3] @ Tm[:3, :3].T)
            num[i] = (Fw[:3] @ dth + Fw[3:] @ (Tp[:3, 3] - Tm[:3, 3])) / (2 * h)
        worst_f = max(worst_f, np.abs(J.T @ Fw - num).max())
        gnum = np.array([(potential(q + h * e) - potential(q - h * e)) / (2 * h) for e in np.eye(6)])
        worst_g = max(worst_g, np.abs(gravity_torques(q) - gnum).max())
    print("1. virtual work, at 50 random configurations:")
    print(f"   τ = Jᵀ F against the work of the wrench: largest difference {worst_f:.1e} N·m")
    print(f"   gravity torques against ∂U/∂q:          largest difference {worst_g:.1e} N·m")

    # 2. reaching out -----------------------------------------------------------------
    T0 = frames(READY)[-1]
    reaches = np.r_[np.round(np.arange(0.30, 0.81, 0.05), 2), 0.83]      # with the gripper down the arm ends at 0.84 m
    rows, Q = [], []
    q = READY.copy()
    base_xy = T0[:3, 3].copy()
    direction = np.r_[base_xy[:2] / np.linalg.norm(base_xy[:2]), 0]
    for r in reaches:
        Td = T0.copy()
        Td[:3, 3] = np.r_[direction[:2] * r, T0[2, 3]]
        q = ik(Td, q)
        Q.append(q.copy())
        tau = gravity_torques(q)
        cap, lim_j = payload_capacity(q, which=True)
        tau_p = tau + payload_torques(q, args.payload, np.zeros(3))
        push = max_push(jacobian(q)[3:], tau_p, np.array([0, 0, -1.0]))
        rows.append((r, tau, cap, tau_p, push, lim_j))
    print(f"\n2. reaching out horizontally, gripper down (limits {TAU_MAX[0]:.0f} N·m for joints 1–3, {TAU_MAX[3]:.0f} N·m for 4–6):")
    print(f"   {'reach':>6s} {'τ2 arm':>8s} {'τ3 arm':>8s} {'payload it can hold':>20s} {'set by':>7s} {f'push down with {args.payload} kg':>22s}")
    for r, tau, cap, tau_p, push, lim_j in rows:
        print(f"   {r:5.2f} m {tau[1]:7.1f} {tau[2]:8.1f} {cap:17.1f} kg {'joint ' + str(lim_j):>8s} {push:17.0f} N")
    print("   (holding torques in N·m; close in the elbow sets the limit, from 0.5 m out the shoulder does)")

    # 3. weighing a payload -------------------------------------------------------------
    m_true, c_true = 2.3, np.array([0.01, -0.02, 0.06])

    def sample(qs):
        out = []
        for qq in qs:
            dtau = payload_torques(qq, m_true, c_true) + rng.normal(scale=args.noise, size=6)
            out.append((jacobian(qq), frames(qq)[-1][:3, :3], dtau))
        return out

    def identify(samples):
        rows_, rhs = [], []
        for J, R, dtau in samples:
            A = np.zeros((6, 4))
            A[:3, 1:] = skew(G) @ R
            A[3:, 0] = -G
            rows_.append(J.T @ A)
            rhs.append(dtau)
        M = np.vstack(rows_)
        th = np.linalg.lstsq(M, np.concatenate(rhs), rcond=None)[0]
        s = np.linalg.svd(M, compute_uv=False)
        return th[0], th[1:] / th[0], s[-1] / s[0]

    print(f"\n3. weighing a {m_true} kg payload, centre of mass ({c_true[0]}, {c_true[1]}, {c_true[2]}) m, joint torque noise {args.noise} N·m:")
    ident = {}
    for n in [2, 5, 20, 80]:
        qs = [READY + rng.uniform(-1, 1, 6) * D([60, 30, 30, 60, 60, 90]) for _ in range(n)]
        m_e, c_e, cond = identify(sample(qs))
        ident[n] = (m_e, c_e)
        print(f"   {n:3d} random poses: m = {m_e:5.3f} kg, c = ({c_e[0]:6.3f}, {c_e[1]:6.3f}, {c_e[2]:6.3f}) m, "
              f"c error {1000 * np.linalg.norm(c_e - c_true):5.1f} mm")
    # translations only: the tool keeps pointing down, so g is always along the tool's z axis
    qs = [ik(np.r_[np.c_[T0[:3, :3], T0[:3, 3] + rng.uniform(-0.12, 0.12, 3)], [[0, 0, 0, 1]]], READY) for _ in range(20)]
    m_t, c_t, cond_t = identify(sample(qs))
    print(f"   20 poses, gripper always pointing down: m = {m_t:5.3f} kg, c = ({c_t[0]:6.3f}, {c_t[1]:6.3f}, {c_t[2]:6.3f}) m, "
          f"but the matrix has 1/κ = {cond_t:.1e}:")
    print("   with gravity always along the tool's z axis, the weight's moment never depends on c_z")

    # 4. stiffness ----------------------------------------------------------------------
    print(f"\n4. springy joints (k = {K_JOINT[0]:.0e} … {K_JOINT[3]:.0e} N·m/rad):")
    stiff = {}
    for name, qq in [("ready", READY), ("reaching 0.80 m", Q[list(reaches).index(0.8)])]:
        J = jacobian(qq)
        C = J @ np.diag(1 / K_JOINT) @ J.T
        Cv = C[3:, 3:]
        defl = [1000 * np.linalg.norm(Cv @ (50 * e)) for e in np.eye(3)]
        # the springs carry the holding torques: the links lag the motors by τ/k, i.e. they droop
        sag = 1000 * (J @ (-gravity_torques(qq) / K_JOINT))[3:]
        ev, evec = np.linalg.eigh(Cv)
        stiff[name] = (defl, sag, ev)
        print(f"   {name:>16s}: a 50 N push along x, y, z moves the flange {defl[0]:.2f}, {defl[1]:.2f}, {defl[2]:.2f} mm; "
              f"its own weight sags it {abs(sag[2]):.2f} mm; stiffness from {1e-3 / ev[-1]:.0f} to {1e-3 / ev[0]:.0f} N/mm")

    if args.headless:
        assert worst_f < 1e-6 and worst_g < 1e-6
        caps = [row[2] for row in rows]
        assert caps[-1] < 0.5 * max(caps), "capacity falls far out"
        assert rows[0][5] == 3 and rows[-1][5] == 2, "elbow limits close in, shoulder far out"
        far = [row[2] for row in rows if row[0] >= 0.55]
        assert all(b < a for a, b in zip(far, far[1:]))
        assert abs(ident[80][0] - m_true) < 0.05 and np.linalg.norm(ident[80][1] - c_true) < 0.01
        assert np.linalg.norm(ident[80][1] - c_true) < np.linalg.norm(ident[2][1] - c_true) + 1e-9
        assert cond_t < 1e-6, "poses with one tool orientation can't identify c_z"
        assert stiff["reaching 0.80 m"][1][2] < stiff["ready"][1][2] < 0
        assert max(stiff["reaching 0.80 m"][0]) > max(stiff["ready"][0])
        return 0

    animate(dict(reaches=reaches, rows=rows, Q=Q, ident=ident, stiff=stiff), args)
    return 0


# ----------------------------------------------------------------------------


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.2, left=0.03, right=0.97, top=0.9, bottom=0.08, width_ratios=[1, 1.15])
    axA = fig.add_subplot(gs[:, 0], projection="3d")
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 1])
    fig.suptitle(f"Lesson 4.3: holding {args.payload} kg further and further out", fontsize=12, fontweight="bold")

    rows, reaches = d["rows"], d["reaches"]
    # a smooth sweep out and back through the computed poses
    s = np.r_[np.linspace(0, len(reaches) - 1, 90), np.linspace(len(reaches) - 1, 0, 60)]
    Qa = np.array(d["Q"])

    def interp(x):
        i = min(int(x), len(reaches) - 2)
        f = x - i
        return (1 - f) * Qa[i] + f * Qa[i + 1], (1 - f) * reaches[i] + f * reaches[i + 1]

    axA.set_xlim(-0.95, 0.35); axA.set_ylim(-0.65, 0.65); axA.set_zlim(-0.3, 1.0)
    axA.set_box_aspect((1.3, 1.3, 1.3))
    axA.view_init(elev=18, azim=-50)
    axA.set_title("the gripper reaches out, pointing down")
    arm, = axA.plot([], [], [], "-o", color="#4a525c", lw=4, ms=4, mfc="white")
    load, = axA.plot([], [], [], "s", color="#d9822b", ms=11)
    wt = axA.quiver(0, 0, 0, 0, 0, 0)
    info = axA.text2D(0.02, 0.86, "", transform=axA.transAxes, family="monospace", fontsize=9)

    names = [f"τ{i + 1}" for i in range(6)]
    bars = axB.bar(names, np.zeros(6), color="#2457d6")
    axB.axhline(1, color="#d1242f", ls="--", lw=1)
    axB.set_ylim(0, 1.3)
    axB.set_ylabel("|τ| / limit")
    axB.set_title(f"holding torques with {args.payload} kg, as a fraction of each joint's limit")
    axB.grid(alpha=0.3, axis="y")

    caps = [row[2] for row in rows]
    axC.plot(reaches, caps, "-o", color="#2457d6", ms=3, label="payload it can hold (kg)")
    axC.axhline(args.payload, color="#d9822b", ls="--", lw=1, label=f"this payload, {args.payload} kg")
    marker = axC.axvline(reaches[0], color="#4a525c", lw=0.8)
    axC.set_xlabel("horizontal reach of the flange (m)"); axC.set_ylabel("kg")
    axC.set_title("payload capacity falls as the arm reaches out")
    axC.legend(fontsize=8); axC.grid(alpha=0.3)

    def update(k):
        nonlocal wt
        q, r = interp(s[k])
        F = frames(q)
        P = np.array([f[:3, 3] for f in F])
        arm.set_data(P[:, 0], P[:, 1]); arm.set_3d_properties(P[:, 2])
        load.set_data([P[-1, 0]], [P[-1, 1]]); load.set_3d_properties([P[-1, 2] - 0.05])
        wt.remove()
        wt = axA.quiver(P[-1, 0], P[-1, 1], P[-1, 2] - 0.07, 0, 0, -0.04 * args.payload, color="#d9822b", lw=2)
        tau = gravity_torques(q) + payload_torques(q, args.payload, np.zeros(3))
        frac = np.abs(tau) / TAU_MAX
        for b, f in zip(bars, frac):
            b.set_height(min(f, 1.3))
            b.set_color("#d1242f" if f > 1 else "#2457d6")
        marker.set_xdata([r, r])
        info.set_text(f"reach {r:4.2f} m\nτ2 = {tau[1]:6.1f} N·m\ncapacity {payload_capacity(q):5.1f} kg")
        return []

    anim = FuncAnimation(fig, update, frames=len(s), interval=50, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=20))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--payload", type=float, default=5.0, help="payload at the flange (kg)")
    p.add_argument("--noise", type=float, default=0.3, help="joint torque measurement noise (N·m, standard deviation)")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
