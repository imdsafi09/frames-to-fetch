"""Lesson 3.3 simulation: a seven-joint arm near singularities and against its joint limits.

The arm is a generic shoulder–elbow–wrist ("S-R-S") arm with seven revolute joints: a
spherical shoulder (joints 1–3), an elbow (joint 4) and a spherical wrist (joints 5–7). Six
joints are enough to place a tool anywhere in its workspace; the seventh is spare. That spare
joint is the point: it lets the arm keep the tool still while it swings its elbow, and so dodge
joint limits that would stop a six-joint arm.

This sim:

  1. drives the tool along a path that runs past the edge of the workspace and back, with
     three controllers: the pseudo-inverse, damped least squares with a fixed λ, and adaptive
     damping. The pseudo-inverse demands huge joint speeds near the edge and thrashes once the
     target is out of reach; damping trades a little tracking error for bounded speeds;
  2. solves 300 random tool poses from a ready configuration, four ways: ignoring the joint
     limits, clamping, pushing away from the limits in the null space, and clamping plus
     locking the joints that hit a limit. How many succeed, and how close they end to a limit;
  3. holds the tool still and moves along the null space: the elbow swings round the
     shoulder–wrist line (the "swivel" or "arm angle") until a joint reaches its limit.

Usage
-----
    python seven_dof_limits_sim.py
    python seven_dof_limits_sim.py --poses 1000 --seed 5
    python seven_dof_limits_sim.py --save seven_dof.gif
    python seven_dof_limits_sim.py --headless
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

D = np.deg2rad
SHOULDER, ELBOW, WRIST, TOOL = 0.36, 0.78, 1.18, 1.306
REACH = TOOL - SHOULDER  # 0.946 m from the shoulder centre, fully stretched
LIMITS = D(np.array([170, 120, 170, 120, 170, 120, 175.0]))
LIM = np.c_[-LIMITS, LIMITS]
READY = D(np.array([0, 35, 0, -95, 0, 50, 0.0]))  # tool pointing straight down


# ----------------------------------------------------------------------------- the arm
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def screw(w, q):
    w = np.asarray(w, float)
    return np.concatenate([w, -np.cross(w, q)])


Z, Y = np.array([0, 0, 1.0]), np.array([0, 1.0, 0])
AXIS_POINTS = np.array([[0, 0, 0], [0, 0, SHOULDER], [0, 0, SHOULDER], [0, 0, ELBOW],
                        [0, 0, ELBOW], [0, 0, WRIST], [0, 0, WRIST]], float)
S = np.array([screw(w, p) for w, p in zip([Z, Y, Z, -Y, Z, Y, Z], AXIS_POINTS)])
M = np.eye(4)
M[2, 3] = TOOL


def exp_twist(Si, th):
    w, v = Si[:3], Si[3:]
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


def fk(q):
    T = np.eye(4)
    for Si, qi in zip(S, q):
        T = T @ exp_twist(Si, qi)
    return T @ M


def jac_space(q):
    T = np.eye(4)
    cols = []
    for Si, qi in zip(S, q):
        cols.append(adjoint(T) @ Si)
        T = T @ exp_twist(Si, qi)
    return np.array(cols).T


def rigid_inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def fk_jac_body(q):
    """The tool pose and the body Jacobian in one pass over the joints."""
    T = np.eye(4)
    cols = []
    for Si, qi in zip(S, q):
        cols.append(adjoint(T) @ Si)
        T = T @ exp_twist(Si, qi)
    T = T @ M
    return T, adjoint(rigid_inv(T)) @ np.array(cols).T


def jac_body(q):
    return fk_jac_body(q)[1]


def jac_position(q):
    """3 × 7: velocity of the tool point. ṗ = v + ω × p for a space twist (ω, v)."""
    Js = jac_space(q)
    return Js[3:] - skew(fk(q)[:3, 3]) @ Js[:3]


def points(q):
    """Base, shoulder, elbow, wrist centre, tool point: for drawing and for the swivel angle."""
    T = np.eye(4)
    P = [np.zeros(3)]
    for i, (Si, qi) in enumerate(zip(S, q)):
        if i in (1, 3, 5):
            P.append((T @ np.r_[AXIS_POINTS[i], 1])[:3])
        T = T @ exp_twist(Si, qi)
    P.append((T @ M)[:3, 3])
    return np.array(P)


def se3_log(T):
    R, p = T[:3, :3], T[:3, 3]
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.concatenate([np.zeros(3), p])
    if np.pi - th < 1e-6:
        k = int(np.argmax(np.diag(R)))
        w = (R[:, k] + np.eye(3)[k]) / np.sqrt(2 * (1 + R[k, k]))
    else:
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    K = skew(w)
    Ginv = np.eye(3) / th - K / 2 + (1 / th - 1 / (2 * np.tan(th / 2))) * K @ K
    return np.concatenate([w * th, (Ginv @ p) * th])


def swivel(q, ref=None):
    """Angle (rad) of the elbow around the shoulder–wrist line, measured from the plane that
    contains that line and the vertical (or `ref`, a fixed reference direction)."""
    _, s, e, w, _ = points(q)
    u = (w - s) / np.linalg.norm(w - s)
    ref = Z if ref is None else ref
    a = ref - (ref @ u) * u
    a /= np.linalg.norm(a)
    b = np.cross(u, a)
    d = e - s
    return np.arctan2(d @ b, d @ a)


# ----------------------------------------------------------------------------- the solvers
def dls(J, e, lam):
    return J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(J.shape[0]), e)


def adaptive_lambda(smin, eps=0.05, lam_max=0.1):
    return 0.0 if smin >= eps else lam_max * np.sqrt(1 - (smin / eps) ** 2)


def limit_grad(q):
    return q / (LIM[:, 1] - LIM[:, 0]) ** 2  # the ranges are centred on zero


def margin(q):
    """Smallest distance to a limit, as a fraction of that joint's range (0.5 = dead centre)."""
    return float(np.min(np.minimum(q - LIM[:, 0], LIM[:, 1] - q) / (LIM[:, 1] - LIM[:, 0])))


def within(q, tol=1e-9):
    return bool(np.all(q >= LIM[:, 0] - tol) and np.all(q <= LIM[:, 1] + tol))


def ik_pose(T_target, q0, method, lam=0.01, k=2.0, tol=1e-9, max_iter=400, w_max=0.2, v_max=0.05):
    """Pose IK on the body twist error V_b = log(T⁻¹ T_target), DLS steps, error clamped.
    method: 'ignore' (no limits), 'clamp' (clip after each step), 'null' (push away from the
    limits in the null space, no clipping), 'lock' (null-space push + clamp-and-lock)."""
    q = np.array(q0, float)
    for it in range(max_iter + 1):
        T, J = fk_jac_body(q)
        V = se3_log(rigid_inv(T) @ T_target)
        nw, nv = np.linalg.norm(V[:3]), np.linalg.norm(V[3:])
        if nw < tol and nv < tol:
            return q, True, it
        if it == max_iter:
            break
        V = V * min(1.0, w_max / max(nw, 1e-15), v_max / max(nv, 1e-15))
        if method in ("ignore", "clamp"):
            q = q + dls(J, V, lam)
            if method == "clamp":
                q = np.clip(q, LIM[:, 0], LIM[:, 1])
            continue
        z = -k * limit_grad(q)
        if method == "null":
            q = q + dls(J, V, lam) + (np.eye(7) - np.linalg.pinv(J) @ J) @ z
            continue
        fixed = np.zeros(7, bool)
        dq = np.zeros(7)
        for _ in range(7):
            free = ~fixed
            Jf = J[:, free]
            dq[free] = dls(Jf, V - J[:, fixed] @ dq[fixed], lam) + (np.eye(free.sum()) - np.linalg.pinv(Jf) @ Jf) @ z[free]
            over = free & ((q + dq > LIM[:, 1]) | (q + dq < LIM[:, 0]))
            if not over.any():
                break
            dq[over] = np.clip(q + dq, LIM[:, 0], LIM[:, 1])[over] - q[over]
            fixed |= over
        q = np.clip(q + dq, LIM[:, 0], LIM[:, 1])
    return q, False, max_iter


# ----------------------------------------------------------------------------- part 1
def edge_path(t, T):
    """The commanded tool point: out from 0.62 m to 0.99 m from the shoulder (past the 0.946 m
    reach) and back, while sweeping 80° round the base at 20° elevation."""
    s = t / T
    r = 0.62 + 0.37 * np.sin(np.pi * s) ** 2
    az, el = D(-40 + 80 * s), D(20)
    n = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return np.array([0, 0, SHOULDER]) + r * n


def track(method, q0, T=4.0, dt=0.002, kp=20.0, lam=0.04):
    """Resolved-rate control of the tool point: q̇ = J♯ (ṗ_d + kp e)."""
    q = q0.copy()
    n = int(round(T / dt))
    speed, err, best = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        t = i * dt
        pd, pd2 = edge_path(t, T), edge_path(t + dt, T)
        p = fk(q)[:3, 3]
        e = pd - p
        u = (pd2 - pd) / dt + kp * e
        J = jac_position(q)
        if method == "pinv":
            qd = np.linalg.pinv(J, rcond=1e-12) @ u
        else:
            smin = np.linalg.svd(J, compute_uv=False)[-1]
            qd = dls(J, u, lam if method == "dls" else adaptive_lambda(smin, 0.06, 0.08))
        speed[i] = np.max(np.abs(qd))
        err[i] = np.linalg.norm(e)
        best[i] = max(0.0, np.linalg.norm(pd - [0, 0, SHOULDER]) - REACH)
        q = q + qd * dt
    return dict(speed=speed, err=err, best=best, t=np.arange(n) * dt)


# ----------------------------------------------------------------------------- part 3
def self_motion(q0, direction, step=0.01, max_steps=2000):
    """Hold the tool pose of q0; walk along the 1-D null space until a joint reaches a limit."""
    q = q0.copy()
    T0 = fk(q0)
    path = [q.copy()]
    prev = None
    for _ in range(max_steps):
        J = jac_body(q)
        nvec = np.linalg.svd(J)[2][-1]  # the null space of a 6 × 7 Jacobian is one line
        if prev is None:
            nvec = nvec * direction * np.sign(nvec[2] if abs(nvec[2]) > 1e-6 else 1)
        elif nvec @ prev < 0:
            nvec = -nvec
        prev = nvec
        qn = q + step * nvec
        for _ in range(2):  # pull the tool back onto the pose
            qn = qn + np.linalg.pinv(jac_body(qn)) @ se3_log(np.linalg.inv(fk(qn)) @ T0)
        if not within(qn):
            break
        q = qn
        path.append(q.copy())
    return np.array(path)


# ----------------------------------------------------------------------------


def run(args):
    rng = np.random.default_rng(args.seed)
    T_ready = fk(READY)
    print(f"the arm: 7 joints, shoulder at {SHOULDER} m, reach {REACH:.3f} m from the shoulder; limits ±"
          + ", ±".join(f"{v:.0f}" for v in np.degrees(LIMITS)) + "°")
    print(f"ready configuration: tool at ({', '.join(f'{v:.3f}' for v in T_ready[:3, 3])}) m, "
          f"tool z-axis ({', '.join(f'{v:.2f}' for v in T_ready[:3, 2])})")

    # 1. past the edge of the workspace ---------------------------------------------
    q_start = READY.copy()
    p_start = edge_path(0, 4.0)
    for _ in range(50):  # put the tool on the start of the path (position only)
        q_start = q_start + np.linalg.pinv(jac_position(q_start)) @ (p_start - fk(q_start)[:3, 3])
    runs = {m: track(m, q_start) for m in ("pinv", "dls", "adaptive")}
    tt = runs["pinv"]["t"]
    r_cmd = np.array([np.linalg.norm(edge_path(t, 4.0) - [0, 0, SHOULDER]) for t in tt])
    mid = len(tt) // 2
    out_leg = (r_cmd < REACH - 0.02) & (np.arange(len(tt)) < mid)  # on the way out, 2 cm or more inside
    back_leg = (r_cmd < REACH - 0.02) & (np.arange(len(tt)) > mid)
    print("\n1. tool point driven 0.62 → 0.99 → 0.62 m from the shoulder (reach 0.946 m) in 4 s, resolved-rate control")
    print(f"   {'controller':>22s} {'peak joint speed':>17s} {'max error, way out':>19s} {'at the far end':>15s} {'max error, way back':>20s}")
    names = {"pinv": "pseudo-inverse", "dls": "DLS, λ = 0.04", "adaptive": "adaptive DLS"}
    for m, r in runs.items():
        print(f"   {names[m]:>22s} {np.degrees(r['speed'].max()):13.0f} °/s {1000 * r['err'][out_leg].max():16.2f} mm "
              f"{1000 * r['err'][mid]:12.1f} mm {1000 * r['err'][back_leg].max():17.2f} mm")
    print(f"   ('way out' and 'way back': while the target is 2 cm or more inside the reach)")
    print(f"   at the far end the target is {1000 * runs['pinv']['best'][mid]:.1f} mm out of reach: no controller can do better than that")

    # 2. random poses, joint limits -----------------------------------------------------
    qs = rng.uniform(LIM[:, 0], LIM[:, 1], (args.poses, 7))
    targets = [fk(q) for q in qs]
    methods = [("ignore", 0.0, "ignore the limits"), ("clamp", 0.0, "clamp after each step"),
               ("null", 2.0, "null-space push only"), ("lock", 0.0, "clamp and lock"),
               ("lock", 2.0, "lock + null-space push")]
    print(f"\n2. {args.poses} random tool poses (each reachable within the limits), solved from the ready configuration")
    print(f"   {'method':>24s} {'reached':>8s} {'and within limits':>18s} {'median steps':>13s} {'median margin':>14s}")
    table = {}
    for key, k, nm in methods:
        reached, ok_lim, steps, margins = 0, 0, [], []
        for T in targets:
            q, ok, it = ik_pose(T, READY, key, k=k)
            if ok:
                reached += 1
                if within(q):
                    ok_lim += 1
                    steps.append(it)
                    margins.append(margin(q))
        table[nm] = (reached / args.poses, ok_lim / args.poses, np.median(steps), np.median(margins))
        print(f"   {nm:>22s} {100 * reached / args.poses:7.1f}% {100 * ok_lim / args.poses:17.1f}% "
              f"{np.median(steps):13.0f} {np.median(margins):14.3f}")
    print("   (margin: distance from the nearest limit as a fraction of that joint's range; 0.5 is dead centre)")

    # 3. self-motion --------------------------------------------------------------------
    q_sm = READY.copy()
    legs = [self_motion(q_sm, d) for d in (1, -1)]
    path = np.vstack([legs[1][::-1], legs[0][1:]])
    sw = np.unwrap([swivel(q) for q in path])
    drift_p = max(np.linalg.norm(fk(q)[:3, 3] - T_ready[:3, 3]) for q in path)
    drift_r = max(np.linalg.norm(se3_log(np.linalg.inv(T_ready) @ fk(q))[:3]) for q in path)
    hit = [int(np.argmin(np.minimum(q - LIM[:, 0], LIM[:, 1] - q))) + 1 for q in (path[0], path[-1])]
    print(f"\n3. self-motion: the tool held at the ready pose while the joints move along the null space")
    print(f"   the elbow swivels through {np.degrees(np.ptp(sw)):.0f}° round the shoulder–wrist line "
          f"before joint {hit[0]} (one way) and joint {hit[1]} (the other) reach their limits")
    print(f"   tool drift over the whole sweep: {1000 * drift_p:.2e} mm, {np.degrees(drift_r):.1e}°")
    print(f"   joint travel during the sweep (°): " + ", ".join(f"{v:.0f}" for v in np.degrees(np.ptp(path, axis=0))))

    if args.headless:
        sp = {m: np.degrees(r["speed"].max()) for m, r in runs.items()}
        assert sp["pinv"] > 10 * sp["dls"], "the pseudo-inverse should demand far higher speeds"
        assert sp["adaptive"] < sp["pinv"] / 5
        e_out = {m: r["err"][out_leg].max() for m, r in runs.items()}
        assert e_out["adaptive"] < 1e-3, "adaptive damping should track well inside the workspace"
        assert e_out["dls"] > e_out["adaptive"], "fixed damping pays an error everywhere"
        for m in ("dls", "adaptive"):
            assert abs(runs[m]["err"][mid] - runs[m]["best"][mid]) < 0.01, "damped: settle at the closest point"
        ig, cl, nu, lk, lp = (table[nm] for _, _, nm in methods)
        assert ig[0] > 0.9 and ig[1] < ig[0] - 0.1, "ignoring limits reaches, but often outside them"
        assert lk[1] > cl[1] + 0.03 and lp[1] > cl[1] + 0.03, "locking joints at their limits should beat clamping"
        assert lp[3] > lk[3], "the null-space push keeps joints further from their limits"
        assert drift_p < 1e-9 and drift_r < 1e-8
        assert np.ptp(sw) > D(60)
        return 0

    animate(dict(runs=runs, table=table, path=path, sw=sw, T_ready=T_ready, methods=methods), args)
    return 0


# ----------------------------------------------------------------------------


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(3, 2, hspace=0.62, wspace=0.18, left=0.03, right=0.97, top=0.9, bottom=0.08, width_ratios=[1, 1.15])
    axA = fig.add_subplot(gs[:, 0], projection="3d")
    axB = fig.add_subplot(gs[0, 1])
    axB2 = fig.add_subplot(gs[1, 1], sharex=axB)
    axC = fig.add_subplot(gs[2, 1])
    fig.suptitle("Lesson 3.3: damping, redundancy and joint limits on a seven-joint arm", fontsize=12, fontweight="bold")

    # A: self-motion in 3D
    path, sw = d["path"], d["sw"]
    axA.set_title("self-motion: the tool stays put, the elbow swivels")
    axA.set_xlim(-0.3, 0.9); axA.set_ylim(-0.6, 0.6); axA.set_zlim(0, 1.2)
    axA.set_box_aspect((1.2, 1.2, 1.2))
    axA.set_xlabel("x"); axA.set_ylabel("y"); axA.set_zlabel("z")
    axA.view_init(elev=18, azim=-60)
    elbows = np.array([points(q)[2] for q in path])
    axA.plot(*elbows.T, color="#d9822b", lw=1, alpha=0.6)
    tool = d["T_ready"]
    axA.quiver(*tool[:3, 3], *(0.12 * tool[:3, 2]), color="#1f883d", lw=2)
    arm, = axA.plot([], [], [], "-o", color="#4a525c", lw=5, ms=6, mfc="white")
    elbow, = axA.plot([], [], [], "o", color="#d9822b", ms=9)
    info = axA.text2D(0.02, 0.95, "", transform=axA.transAxes, family="monospace", fontsize=8.5)

    # B: joint speeds, part 1
    colors = {"pinv": "#d1242f", "dls": "#2457d6", "adaptive": "#1f883d"}
    names = {"pinv": "pseudo-inverse", "dls": "DLS, λ = 0.04", "adaptive": "adaptive DLS"}
    for m, r in d["runs"].items():
        axB.semilogy(r["t"], np.degrees(np.maximum(r["speed"], 1e-3)), color=colors[m], lw=1, label=names[m])
    axB.set_ylabel("fastest joint (°/s)")
    axB.set_title("driving the tool past the edge of the workspace (out of reach from 1.5 to 2.5 s)")
    axB.legend(fontsize=7.5, loc="upper left", ncol=3); axB.grid(alpha=0.3, which="both")
    for m, r in d["runs"].items():
        axB2.plot(r["t"], 1000 * r["err"], color=colors[m], lw=1)
    axB2.plot(r["t"], 1000 * r["best"], "k:", lw=1, label="best possible")
    axB2.set_ylim(0, 80); axB2.set_ylabel("tool error (mm)"); axB2.set_xlabel("time (s)")
    axB2.legend(fontsize=7.5, loc="upper left"); axB2.grid(alpha=0.3)

    # C: part 2 bars
    labels = [nm.replace(" + ", " +\n").replace(" after", "\nafter").replace(" push only", "\npush only")
              for _, _, nm in d["methods"]]
    reached = [100 * d["table"][nm][0] for _, _, nm in d["methods"]]
    inlim = [100 * d["table"][nm][1] for _, _, nm in d["methods"]]
    x = np.arange(len(labels))
    axC.bar(x - 0.18, reached, 0.36, color="#a9c3f0", label="reached the pose")
    axC.bar(x + 0.18, inlim, 0.36, color="#2457d6", label="… within the joint limits")
    for xi, v in zip(x, inlim):
        axC.text(xi + 0.18, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
    axC.set_xticks(x, labels, fontsize=7.5)
    axC.set_ylim(0, 125); axC.set_ylabel("% of poses")
    axC.set_title("pose IK on random targets: five ways of handling joint limits")
    axC.legend(fontsize=7.5, loc="upper left", ncol=2); axC.grid(alpha=0.3, axis="y")

    frames = list(range(0, len(path), max(1, len(path) // 90)))
    frames = frames + frames[::-1]

    def update(i):
        k = frames[i]
        P = points(path[k])
        arm.set_data(P[:, 0], P[:, 1]); arm.set_3d_properties(P[:, 2])
        elbow.set_data([P[2, 0]], [P[2, 1]]); elbow.set_3d_properties([P[2, 2]])
        info.set_text(f"swivel {np.degrees(sw[k] - sw[0]):5.0f}°\n" + " ".join(f"{v:4.0f}" for v in np.degrees(path[k])))
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=60, blit=False, repeat=not args.save)
    if args.save:
        print(f"saving {args.save} ...")
        anim.save(args.save, writer=PillowWriter(fps=15))
        print("done")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--poses", type=int, default=300, help="random tool poses for part 2")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
