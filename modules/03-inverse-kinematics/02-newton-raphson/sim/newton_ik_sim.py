"""Lesson 3.2 simulation: Newton–Raphson inverse kinematics, and why the calibrated arm needs it.

Lesson 2.4 calibrated the six-axis arm: its product-of-exponentials model now matches the real
arm, tilted joint 3 and all. But the closed-form IK of this kind of arm relies on its datasheet
geometry: joints 2, 3 and 4 exactly parallel, the wrist axes exactly perpendicular. On the
calibrated model none of that is exact, so there is no formula. The controller solves
IK numerically, by Newton–Raphson on the pose error:

    V_b = log(T(q)⁻¹ T_target),    q ← q + J_b(q)⁺ V_b

This sim:

  1. solves 400 random target poses from starting guesses at increasing distances from a
     solution: how often Newton converges, how fast, and to WHICH solution;
  2. prints one run's error, iteration by iteration: the number of correct digits doubles;
  3. compensates the real arm's errors: joint angles from the datasheet model miss by
     millimetres, angles from the calibrated model hit, after two extra Newton steps;
  4. maps the basins of attraction of the 2R arm of Lesson 3.1: which starting angles lead
     to elbow down, which to elbow up, and which trap Newton in a cycle that never ends;
  5. compares Newton with the Jacobian transpose (gradient descent) on a 3R arm;
  6. starts near a singularity: the step size explodes like 1/sin θ2, the problem Lesson 3.3 fixes.

Usage
-----
    python newton_ik_sim.py
    python newton_ik_sim.py --targets 1000 --seed 4
    python newton_ik_sim.py --save newton.gif
    python newton_ik_sim.py --headless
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
L2 = np.array([0.35, 0.30])
L3 = np.array([0.4, 0.3, 0.2])


# ----------------------------------------------------------------------------- spatial tools
def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0.0]])


def rodrigues(k, t):
    K = skew(k / np.linalg.norm(k))
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def exp_twist(S, th):
    w, v = S[:3], S[3:]
    T = np.eye(4)
    K = skew(w)
    T[:3, :3] = np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
    T[:3, 3] = (np.eye(3) * th + (1 - np.cos(th)) * K + (th - np.sin(th)) * K @ K) @ v
    return T


def screw(w, q):
    w = w / np.linalg.norm(w)
    return np.concatenate([w, -np.cross(w, q)])


def dh_A(th, d, a, al):
    ct, st, ca, sa = np.cos(th), np.sin(th), np.cos(al), np.sin(al)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1.0]])


def dh_frames(q):
    F = [np.eye(4)]
    for (th, d, a, al), qi in zip(DH, q):
        F.append(F[-1] @ dh_A(th + qi, d, a, al))
    return F


def adjoint(T):
    R, p = T[:3, :3], T[:3, 3]
    A = np.zeros((6, 6))
    A[:3, :3] = R
    A[3:, 3:] = R
    A[3:, :3] = skew(p) @ R
    return A


def fk(q, S, M):
    T = np.eye(4)
    for Si, qi in zip(S, q):
        T = T @ exp_twist(Si, qi)
    return T @ M


def jac_space(q, S):
    T = np.eye(4)
    cols = []
    for Si, qi in zip(S, q):
        cols.append(adjoint(T) @ Si)
        T = T @ exp_twist(Si, qi)
    return np.array(cols).T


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


def ik_pose(T_target, q0, S, M, tol=1e-10, max_iter=50, history=None):
    q = np.array(q0, float)
    for k in range(max_iter + 1):
        T = fk(q, S, M)
        Vb = se3_log(np.linalg.inv(T) @ T_target)
        if history is not None:
            history.append((np.linalg.norm(Vb[:3]), np.linalg.norm(Vb[3:])))
        if np.linalg.norm(Vb[:3]) < tol and np.linalg.norm(Vb[3:]) < tol:
            return q, True, k
        if k == max_iter:
            break
        Jb = adjoint(np.linalg.inv(T)) @ jac_space(q, S)
        q = q + np.linalg.pinv(Jb, rcond=1e-10) @ Vb
    return q, False, max_iter


def nominal_arm():
    F = dh_frames(np.zeros(6))
    return np.array([screw(F[i][:3, 2], F[i][:3, 3]) for i in range(6)]), F[-1]


def true_arm():
    """The real arm of Lesson 2.4: the datasheet arm plus small manufacturing errors."""
    F = dh_frames(np.zeros(6))
    S, M = nominal_arm()
    S, M = S.copy(), M.copy()
    y1 = F[1][:3, 1]
    S[2] = screw(rodrigues(y1, D(0.1)) @ F[2][:3, 2], F[2][:3, 3])  # joint 3 tilted 0.1°
    S[1] = screw(rodrigues(F[1][:3, 0], D(-0.05)) @ F[1][:3, 2], F[1][:3, 3])  # joint 2 tilted 0.05°
    S[3] = screw(F[3][:3, 2], F[3][:3, 3] + 0.0004 * F[3][:3, 0])  # joint 4 axis 0.4 mm off
    M[:3, 3] += 0.0005 * M[:3, 2]  # flange 0.5 mm long
    offset = np.array([D(0.3), 0, 0, 0, 0, 0])  # joint 1's encoder zero
    return S, M, offset


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------- planar tools
def fk_planar(q, L):
    phi = np.cumsum(q, axis=-1)
    return np.stack([np.sum(L * np.cos(phi), axis=-1), np.sum(L * np.sin(phi), axis=-1)], axis=-1)


def jac_planar(q, L):
    phi = np.cumsum(q, axis=-1)
    tx, ty = L * np.cos(phi), L * np.sin(phi)
    rx = np.flip(np.cumsum(np.flip(tx, -1), -1), -1)
    ry = np.flip(np.cumsum(np.flip(ty, -1), -1), -1)
    return np.stack([-ry, rx], axis=-2)


def newton_planar(target, q0, L, tol=1e-10, max_iter=50, transpose=False, alpha=1.0):
    q = np.array(q0, float)
    errs, path = [], [q.copy()]
    for _ in range(max_iter + 1):
        e = target - fk_planar(q, L)
        errs.append(np.linalg.norm(e))
        if errs[-1] < tol or len(errs) > max_iter:
            break
        J = jac_planar(q, L)
        q = q + (alpha * J.T @ e if transpose else np.linalg.pinv(J, rcond=1e-10) @ e)
        path.append(q.copy())
    return q, errs[-1] < tol, errs, path


def basins(target, n, iters=60):
    """Newton from an n × n grid of starts in [−π, π)²: 0 = elbow down (θ2 > 0), 1 = elbow up,
    2 = trapped in a 2-cycle, 3 = anything else."""
    g = np.linspace(-np.pi, np.pi, n, endpoint=False) + np.pi / n
    Q = np.stack(np.meshgrid(g, g, indexing="xy"), -1).reshape(-1, 2)

    def step(Q):
        e = target - fk_planar(Q, L2)
        return Q + np.einsum("nij,nj->ni", np.linalg.pinv(jac_planar(Q, L2), rcond=1e-10), e)

    for _ in range(iters):
        Q = step(Q)
    ok = np.linalg.norm(target - fk_planar(Q, L2), axis=1) < 1e-9
    Q2 = step(step(Q))
    cyc = ~ok & (np.linalg.norm(Q2 - Q, axis=1) < 1e-9) & (np.linalg.norm(step(Q) - Q, axis=1) > 1e-3)
    lab = np.where(ok, np.where(wrap(Q[:, 1]) > 0, 0, 1), np.where(cyc, 2, 3))
    cycle = (np.degrees(wrap(Q[cyc][0])), np.degrees(wrap(step(Q[cyc][:1])[0]))) if cyc.any() else None
    return lab.reshape(n, n), g, cycle


def ik_2r_analytic(p, sign):
    c2 = (p @ p - L2 @ L2) / (2 * L2[0] * L2[1])
    s2 = sign * np.sqrt(1 - c2 * c2)
    return np.array([wrap(np.arctan2(p[1], p[0]) - np.arctan2(L2[1] * s2, L2[0] + L2[1] * c2)), np.arctan2(s2, c2)])


# ----------------------------------------------------------------------------


def run(args):
    rng = np.random.default_rng(args.seed)
    S0, M0 = nominal_arm()
    S1, M1, off = true_arm()

    # 1. random targets, guesses at growing distances ---------------------------
    sigmas = [0.05, 0.2, 0.5, 1.0, 2.0]
    q_true = rng.uniform(-np.pi, np.pi, (args.targets, 6))
    print(f"1. Newton on the six-axis arm: {args.targets} random target poses, starting guess = solution + N(0, σ²) per joint")
    print(f"   {'σ (rad)':>8s} {'converged':>10s} {'median steps':>13s} {'to a different solution':>24s}")
    stats = []
    for sg in sigmas:
        conv, steps, other = 0, [], 0
        for qt in q_true:
            q, ok, k = ik_pose(fk(qt, S0, M0), qt + rng.normal(0, sg, 6), S0, M0, max_iter=60)
            if ok:
                conv += 1
                steps.append(k)
                other += np.linalg.norm(wrap(q - qt)) > 1e-6
        stats.append((sg, conv / args.targets, np.median(steps), other / max(conv, 1)))
        print(f"   {sg:8.2f} {100 * conv / args.targets:9.1f}% {np.median(steps):13.0f} {100 * other / max(conv, 1):23.1f}%")

    # 2. one run in detail -------------------------------------------------------
    hist = []
    qt = np.array([0.4, -1.1, 1.6, -2.0, -1.5, 0.3])
    ik_pose(fk(qt, S0, M0), qt + np.array([0.3, -0.2, 0.25, 0.3, -0.2, 0.3]), S0, M0, tol=1e-14, history=hist)
    print("\n2. one run, step by step (|ω θ| in rad, |v θ| in m): the correct digits roughly double each step")
    for k, (ew, ev) in enumerate(hist):
        print(f"   step {k}:  {ew:9.2e}  {ev:9.2e}")
    ev_hist = np.array([h[1] + h[0] for h in hist])
    keep = ev_hist[ev_hist > 1e-13]
    order = np.log(keep[2:] / keep[1:-1]) / np.log(keep[1:-1] / keep[:-2]) if len(keep) > 3 else np.array([np.nan])
    print(f"   estimated order of convergence: {', '.join(f'{p:.2f}' for p in order)}")

    # 3. accuracy compensation ---------------------------------------------------
    # task poses: points over a table, tool pointing straight down, random heading
    tasks = []
    for _ in range(args.tasks):
        x, y = rng.uniform(-0.55, -0.25), rng.uniform(-0.3, 0.3)
        T = np.eye(4)
        T[:3, :3] = np.diag([1, -1, -1.0]) @ rodrigues(np.array([0, 0, 1.0]), rng.uniform(-np.pi, np.pi))
        T[:3, 3] = [x, y, rng.uniform(0.05, 0.25)]
        tasks.append(T)
    seed = np.array([0.0, -1.2, 1.5, -1.9, -1.57, 0.0])
    err_nom, err_cal, extra, fails = [], [], [], 0
    for T in tasks:
        qn, ok, _ = ik_pose(T, seed, S0, M0, max_iter=100)
        if not ok:
            fails += 1
            continue
        # the datasheet answer, sent to the real arm
        err_nom.append(np.linalg.norm(fk(qn + off, S1, M1)[:3, 3] - T[:3, 3]))
        # the calibrated model: solve for the angles the real arm sees, seeded with the datasheet answer
        qc, okc, k = ik_pose(T, qn + off, S1, M1)
        qc = qc - off  # back to the controller's encoder readings
        extra.append(k)
        err_cal.append(np.linalg.norm(fk(qc + off, S1, M1)[:3, 3] - T[:3, 3]))
    err_nom, err_cal = np.array(err_nom), np.array(err_cal)
    print(f"\n3. {len(err_nom)} task poses over the table (tool pointing down); {fails} had no solution from the seed")
    print(f"   angles from the datasheet model, sent to the real arm: mean error {1000 * err_nom.mean():.2f} mm, worst {1000 * err_nom.max():.2f} mm")
    print(f"   angles from the calibrated model (Newton, seeded with the datasheet answer): "
          f"worst error {err_cal.max():.1e} m after {np.mean(extra):.1f} extra steps on average")
    print("   (in practice the calibrated model itself is right to about the 0.02 mm of Lesson 2.4's tracker)")

    # 4. basins of attraction ----------------------------------------------------
    target = np.array([0.42, -0.18])
    lab, grid, cycle = basins(target, args.grid)
    frac = [np.mean(lab == i) for i in range(4)]
    sol = [ik_2r_analytic(target, s) for s in (1, -1)]
    qn, ok, _, _ = newton_planar(target, sol[0] + [0.2, -0.2], L2)
    print(f"\n4. basins of attraction, 2R arm of Lesson 3.1, target (0.42, −0.18), {args.grid}² starting angles:")
    print(f"   elbow down {100 * frac[0]:.1f} %, elbow up {100 * frac[1]:.1f} %, "
          f"trapped in a 2-cycle {100 * frac[2]:.1f} %, other failures {100 * frac[3]:.2f} %")
    if cycle:
        a, b = cycle
        err_c = np.linalg.norm(target - fk_planar(np.radians(a), L2))
        print(f"   a 2-cycle: ({a[0]:.1f}°, {a[1]:.1f}°) <-> ({b[0]:.1f}°, {b[1]:.1f}°), forever, {err_c:.3f} m from the target. "
              "Each step overshoots onto the other")
    print(f"   Newton agrees with Lesson 3.1's formula to {np.max(np.abs(wrap(qn - sol[0]))):.1e} rad")
    near = 0
    for i in range(len(grid)):
        for j in range(len(grid)):
            q0 = np.array([grid[j], grid[i]])
            d = [np.linalg.norm(wrap(q0 - s)) for s in sol]
            near += lab[i, j] == int(np.argmin(d))
    print(f"   from {100 * near / lab.size:.1f} % of the starts Newton reaches the solution NEAREST to the start; "
          "near the boundaries it can jump to the far one")

    # 5. transpose vs Newton -----------------------------------------------------
    qt3 = np.array([0.3, 1.1, -0.7])
    tgt3 = fk_planar(qt3, L3)
    q03 = qt3 + np.array([0.6, -0.5, 0.6])
    _, okN, errN, pathN = newton_planar(tgt3, q03, L3, tol=1e-6)
    _, okT, errT, _ = newton_planar(tgt3, q03, L3, tol=1e-6, max_iter=20000, transpose=True)
    print(f"\n5. 3R arm, error below 1 µm: Newton {len(errN) - 1} steps, Jacobian transpose (α = 1) {len(errT) - 1} steps")

    # 6. near a singularity --------------------------------------------------------
    print("\n6. 2R arm started almost straight (θ2 small), target (0.42, −0.18): the first Newton step")
    first = []
    for t2 in (0.5, 0.1, 1e-2, 1e-3, 1e-4):
        q0 = np.array([-0.4, t2])
        J = jac_planar(q0, L2)
        e = target - fk_planar(q0, L2)
        step = np.linalg.pinv(J, rcond=1e-10) @ e
        sv = np.linalg.svd(J, compute_uv=False)
        first.append(np.linalg.norm(step))
        print(f"   θ2 = {t2:7.0e}:  σ_min(J) = {sv[-1]:.1e},  |Δθ| = {np.linalg.norm(step):9.2f} rad")
    print("   the step grows like 1/σ_min: one bad step throws the arm anywhere (Lesson 3.3 damps it)")
    _, okF, errF, _ = newton_planar(np.array([0.8, 0.0]), np.array([0.3, 0.5]), L2, max_iter=30)
    print(f"   target out of reach (0.8, 0): converged {okF}; the error after 30 steps is {errF[-1]:.3f} m "
          f"(best possible 0.150 m) and wanders between {min(errF):.3f} and {max(errF[5:]):.3f}")

    if args.headless:
        assert stats[0][1] > 0.99, "close guesses must converge"
        assert stats[-1][1] < stats[0][1]
        assert stats[-1][3] > 0.05, "far guesses should find other solutions"
        assert np.nanmax(order) > 1.7, "Newton should converge quadratically"
        assert err_nom.mean() > 1e-3 and err_cal.max() < 1e-9
        assert np.mean(extra) <= 4
        assert min(frac[:2]) > 0.25 and frac[2] > 0.01 and frac[3] < 0.01, "two basins, and a 2-cycle"
        assert np.max(np.abs(wrap(qn - sol[0]))) < 1e-12
        assert okN and okT and len(errT) > 10 * len(errN)
        assert all(b > a for a, b in zip(first, first[1:]))
        assert not okF
        return 0

    animate(dict(lab=lab, grid=grid, sol=sol, target=target, errN=errN, errT=errT, tgt3=tgt3, pathN=pathN,
                 err_nom=err_nom, err_cal=err_cal), args)
    return 0


# ----------------------------------------------------------------------------


def animate(d, args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import ListedColormap

    plt.rcParams.update({"font.size": 9})
    fig = plt.figure(figsize=(13.5, 7.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.22, left=0.06, right=0.97, top=0.9, bottom=0.08)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    axC = fig.add_subplot(gs[1, 0])
    axD = fig.add_subplot(gs[1, 1])
    fig.suptitle("Lesson 3.2: Newton–Raphson inverse kinematics", fontsize=12, fontweight="bold")

    # A: the 3R arm stepping towards the target
    axA.set_aspect("equal")
    axA.set_xlim(-0.5, 1.0); axA.set_ylim(-0.3, 0.9)
    axA.plot(*d["tgt3"], "*", color="#1f883d", ms=14, zorder=5)
    axA.set_title("3R arm: each Newton step (ghosts) jumps most of the way")
    ghosts = [axA.plot([], [], "-o", color="#2457d6", lw=2, ms=3, alpha=0.25)[0] for _ in d["pathN"]]
    arm, = axA.plot([], [], "-o", color="#4a525c", lw=5, ms=6, mfc="white", solid_capstyle="round")
    info = axA.text(0.02, 0.96, "", transform=axA.transAxes, va="top", family="monospace", fontsize=8.5)

    def pts(q):
        phi = np.cumsum(q)
        return np.vstack([[0, 0], np.cumsum(np.c_[L3 * np.cos(phi), L3 * np.sin(phi)], axis=0)])

    # B: convergence
    axB.semilogy(d["errN"], "o-", color="#2457d6", label="Newton")
    axB.semilogy(d["errT"], color="#d9822b", label="Jacobian transpose (α = 1)")
    axB.set_xscale("symlog", linthresh=10)
    axB.axhline(1e-6, color="#9aa2ad", ls=":", lw=0.8)
    axB.set_xlabel("step"); axB.set_ylabel("tip error (m)")
    axB.set_title("convergence: quadratic vs linear")
    axB.legend(fontsize=8); axB.grid(alpha=0.3, which="both")

    # C: basins
    g = np.degrees(d["grid"])
    axC.imshow(d["lab"], origin="lower", extent=[g[0] - 0.9, g[-1] + 0.9, g[0] - 0.9, g[-1] + 0.9],
               cmap=ListedColormap(["#a9c3f0", "#f3c99b", "#e58a8f", "#1b1f24"]), vmin=0, vmax=3, interpolation="nearest")
    axC.text(0.01, 0.01, "red: trapped in a 2-cycle", transform=axC.transAxes, fontsize=7.5, color="#d1242f",
             bbox=dict(fc="white", ec="none", alpha=0.8))
    for s, c, nm in zip(d["sol"], ["#2457d6", "#d9822b"], ["elbow down", "elbow up"]):
        axC.plot(*np.degrees(s), "o", color=c, mec="white", ms=9)
        axC.annotate(nm, np.degrees(s), xytext=(8, 6), textcoords="offset points", fontsize=8, color=c, fontweight="bold")
    axC.set_xlabel("starting θ1 (°)"); axC.set_ylabel("starting θ2 (°)")
    axC.set_title("2R arm, target (0.42, −0.18): which solution does Newton reach?")

    # D: compensation
    bins = np.logspace(-15, -2, 40)
    axD.hist(np.maximum(d["err_cal"], 1e-15), bins=bins, color="#1f883d", alpha=0.8, label="IK on the calibrated model")
    axD.hist(d["err_nom"], bins=bins, color="#d1242f", alpha=0.8, label="IK on the datasheet model")
    axD.set_xscale("log")
    axD.set_xlabel("position error of the real arm (m)"); axD.set_ylabel("task poses")
    axD.set_title("accuracy compensation: solve IK on the model that matches the arm")
    axD.legend(fontsize=8); axD.grid(alpha=0.3)

    path = d["pathN"]
    hold = 8
    frames = [(k, j) for k in range(len(path)) for j in range(hold)]

    def update(i):
        k, _ = frames[i]
        for i, gh in enumerate(ghosts):
            P = pts(path[i])
            gh.set_data(*P.T) if i < k else gh.set_data([], [])
        P = pts(path[k])
        arm.set_data(*P.T)
        info.set_text(f"step {k}\nerror {d['errN'][k]:.1e} m")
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
    p.add_argument("--targets", type=int, default=400, help="random target poses for part 1")
    p.add_argument("--tasks", type=int, default=60, help="task poses for the accuracy compensation")
    p.add_argument("--grid", type=int, default=200, help="basin grid resolution")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--save", metavar="FILE.gif")
    p.add_argument("--headless", action="store_true")
    return run(p.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
