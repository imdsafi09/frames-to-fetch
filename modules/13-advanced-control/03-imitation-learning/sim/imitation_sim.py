"""Lesson 13.3 simulation: imitation learning.

A robot that learns to follow a winding road from an expert's demonstrations, the same robot passing an obstacle
that the expert passed sometimes on the left and sometimes on the right, and the cart-pole of Lesson 6.2. Five acts,
printed as tables, then an animation.

  1. Behaviour cloning: regression from the expert's states to its actions. A tiny training error, and the robot
     still leaves the road.
  2. Why: compounding errors. The learner drifts into states the expert never visited.
  3. Two fixes: noise in the demonstrations (DART), and the expert labelling the learner's own states (DAgger).
  4. Two ways round: averaging demonstrations that disagree drives straight into the obstacle.
  5. Inverse optimal control: learn the expert's cost instead of its actions, and it carries over to a new pole.

Run:
    python imitation_sim.py               # tables, then the animation
    python imitation_sim.py --headless    # tables and checks only
    python imitation_sim.py --save il.gif
    python imitation_sim.py --seed 2

This file is self-contained: it does not import solutions.py.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import numpy as np

# ==========================================================================
# The lesson's functions (the same as solutions.py)


def dlqr(A, B, Q, R, tol=1e-10, max_iter=100000):
    P = Q.copy()
    for _ in range(max_iter):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        Pn = Q + A.T @ P @ (A - B @ K)
        Pn = 0.5 * (Pn + Pn.T)
        done = np.max(np.abs(Pn - P)) < tol * max(1.0, np.max(np.abs(Pn)))
        P = Pn
        if done:
            break
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A), P


def lane_keeping(e, psi, kappa, v, k_e, k_psi, w_max):
    return np.clip(v * kappa - k_psi * psi - k_e * e, -w_max, w_max)


def scaled_inputs(columns, scales):
    return np.column_stack([np.asarray(c, float) / s for c, s in zip(columns, scales)])


def rbf_features(X, centers, width):
    d2 = (X ** 2).sum(1)[:, None] + (centers ** 2).sum(1)[None, :] - 2 * X @ centers.T
    return np.column_stack([np.exp(-np.maximum(d2, 0) / (2 * width ** 2)), np.ones(len(X))])


def ridge_fit(Phi, Y, lam):
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(Phi.shape[1]), Phi.T @ Y)


def mixed_action(u_expert, u_learner, beta, rng):
    return np.where(rng.random(np.shape(u_expert)) < beta, u_expert, u_learner)


def knn_policy(Xq, Xd, Ud, k=1):
    d2 = (Xq ** 2).sum(1)[:, None] + (Xd ** 2).sum(1)[None, :] - 2 * Xq @ Xd.T
    idx = np.argpartition(d2, k - 1, axis=1)[:, :k] if k > 1 else d2.argmin(1)[:, None]
    return Ud[idx].mean(axis=1)


def gain_mismatch(log_q, K_star, A, B, R):
    K, _ = dlqr(A, B, np.diag(np.exp(log_q)), R, tol=1e-9)
    return float(np.linalg.norm(K - K_star) / np.linalg.norm(K_star))


def fit_cost_weights(K_star, A, B, R, log_q0, step=1.0, min_step=1e-3, max_evals=4000):
    q = np.asarray(log_q0, float).copy()
    best = gain_mismatch(q, K_star, A, B, R)
    evals = 1
    while step >= min_step and evals < max_evals:
        improved = False
        for i in range(len(q)):
            for s in (step, -step):
                trial = q.copy()
                trial[i] += s
                m = gain_mismatch(trial, K_star, A, B, R)
                evals += 1
                if m < best:
                    q, best, improved = trial, m, True
                    break
        if not improved:
            step /= 2
    return q, best, evals


# ==========================================================================
# The road: y = 1.5 sin(2 pi x / 16), sampled every 2 cm

V, DT, WMAX, HALF = 2.0, 0.05, 2.0, 0.6
DS = 0.02
RX = np.arange(0, 50, DS)
RY = 1.5 * np.sin(2 * np.pi * RX / 16)
_dy = 1.5 * 2 * np.pi / 16 * np.cos(2 * np.pi * RX / 16)
_ddy = -1.5 * (2 * np.pi / 16) ** 2 * np.sin(2 * np.pi * RX / 16)
RH = np.arctan(_dy)
RK = _ddy / (1 + _dy ** 2) ** 1.5
KMAX = float(np.abs(RK).max())
K_E, K_PSI = 1.5, 3.0


def frenet_fast(p, h, rx=RX, ry=RY, rh=RH):
    """frenet_errors (exercise 1) for a road that is a function of x: only path points within 2 m in x of the robot
    can be the nearest, so search just those (the same answer, much faster)."""
    i0 = np.clip(np.rint(p[:, 0] / DS).astype(int), 0, len(rx) - 1)
    win = np.clip(i0[:, None] + np.arange(-100, 101)[None, :], 0, len(rx) - 1)
    d2 = (rx[win] - p[:, :1]) ** 2 + (ry[win] - p[:, 1:2]) ** 2
    i = win[np.arange(len(p)), d2.argmin(1)]
    hh = rh[i]
    e = (p[:, 0] - rx[i]) * -np.sin(hh) + (p[:, 1] - ry[i]) * np.cos(hh)
    psi = (h - hh + np.pi) % (2 * np.pi) - np.pi
    return e, psi, i


def road_expert(e, psi, kap):
    return lane_keeping(e, psi, kap, V, K_E, K_PSI, WMAX)


def road_inputs(e, psi, kap):
    return scaled_inputs([e, psi, kap], [0.5, 0.4, KMAX])


_g = np.meshgrid(np.linspace(-2, 2, 7), np.linspace(-2, 2, 7), np.linspace(-1, 1, 5), indexing="ij")
ROAD_C = np.column_stack([g.ravel() for g in _g])


class Cloned:
    """A learned policy: ridge regression on Gaussian RBF features of the scaled inputs."""

    def __init__(self, data, width=0.3, lam=1e-3):
        e, psi, kap = (np.concatenate([d[j] for d in data]) for j in range(3))
        self.width = width
        Phi = rbf_features(road_inputs(e, psi, kap), ROAD_C, width)
        U = road_expert(e, psi, kap)
        self.W = ridge_fit(Phi, U, lam)
        self.n = len(U)
        self.train_rmse = float(np.sqrt(np.mean((Phi @ self.W - U) ** 2)))

    def __call__(self, e, psi, kap):
        return rbf_features(road_inputs(e, psi, kap), ROAD_C, self.width) @ self.W


def drive(policy, n, rng, noise=0.3, record=False, beta=0.0, clean_start=False, trace=False):
    """Drive n robots down the road at once. Steering noise (rad/s, every 50 ms) stands for everything a real robot
    adds. A robot is out when it leaves the lane (|e| > 0.6 m). Returns (made it, distance before leaving, data)."""
    s0 = 0.0 if clean_start else 1.0
    p = np.column_stack([np.zeros(n), s0 * rng.uniform(-0.2, 0.2, n)])
    h = RH[0] + s0 * rng.uniform(-0.1, 0.1, n)
    alive = np.ones(n, bool)
    dist = np.zeros(n)
    data, tr = [], []
    for k in range(600):
        e, psi, i = frenet_fast(p, h)
        kap = RK[i]
        u = policy(e, psi, kap)
        if beta > 0:
            u = mixed_action(road_expert(e, psi, kap), u, beta, rng)
        if record:
            data.append((e[alive], psi[alive], kap[alive]))
        if trace:
            tr.append(p.copy())
        u = np.clip(u + noise * rng.normal(size=n), -WMAX, WMAX)
        p = p + DT * V * np.column_stack([np.cos(h), np.sin(h)])
        h = h + DT * u
        alive &= np.abs(e) < HALF
        dist = np.where(alive, p[:, 0], dist)
        if p[:, 0].min() > 46:
            break
    ok = alive & (p[:, 0] > 46)
    data = [(np.concatenate([d[0] for d in data]), np.concatenate([d[1] for d in data]), np.concatenate([d[2] for d in data]))] if record else None
    return ok, dist, data, (np.array(tr) if trace else None)


# ==========================================================================
# Two ways round: a straight road, an obstacle in the middle, a late swerve to one side

OX, OR, RR, HALF2 = 15.0, 0.5, 0.2, 1.8
SIG, AMP = 1.2, 1.1
SX = np.arange(0, 32, DS)
SY, SH = np.zeros_like(SX), np.zeros_like(SX)


def swerve(x, side):
    g = np.exp(-((x - OX) / SIG) ** 2)
    return side * AMP * g, side * AMP * g * (-2 * (x - OX) / SIG ** 2)


def obstacle_expert(e, psi, x, side):
    d, dd = swerve(x, side)
    return lane_keeping(e - d, psi - np.arctan(dd), 0.0, V, K_E, K_PSI, WMAX)


def obs_inputs(e, psi, x):
    return scaled_inputs([e, psi, np.clip(OX - x, -6, 10)], [0.5, 0.4, 3.0])


_g = np.meshgrid(np.linspace(-3, 3, 13), np.linspace(-2, 2, 7), np.linspace(-2, 3.4, 10), indexing="ij")
OBS_C = np.column_stack([g.ravel() for g in _g])
OBS_W = 1.2


def pass_obstacle(policy, n, rng, noise, sides=None, record=False, trace=False):
    p = np.column_stack([np.zeros(n), rng.uniform(-0.05, 0.05, n)])
    h = rng.uniform(-0.03, 0.03, n)
    hit, off = np.zeros(n, bool), np.zeros(n, bool)
    data, tr = [], []
    for k in range(int(30 / (V * DT))):
        e, psi, _ = frenet_fast(p, h, SX, SY, SH)
        u = obstacle_expert(e, psi, p[:, 0], sides) if sides is not None else policy(e, psi, p[:, 0])
        if record:
            data.append((e, psi, p[:, 0].copy(), u))
        if trace:
            tr.append(p.copy())
        h = h + DT * np.clip(u + noise * rng.normal(size=n), -WMAX, WMAX)
        p = p + DT * V * np.column_stack([np.cos(h), np.sin(h)])
        hit |= np.hypot(p[:, 0] - OX, p[:, 1]) < OR + RR
        off |= np.abs(p[:, 1]) > HALF2
    if record:
        data = tuple(np.concatenate([d[j] for d in data]) for j in range(4))
    return hit, off, data, (np.array(tr) if trace else None)


# ==========================================================================
# The cart-pole (Lesson 6.2)

MC, BF, G0, CDT = 1.0, 0.1, 9.81, 0.05
Q_TRUE = np.diag([1.0, 0.1, 10.0, 0.1])
R_CP = np.array([[0.1]])


def cp_f(X, u, m, l):
    x, xd, th, thd = X
    c, sn = math.cos(th), math.sin(th)
    a11, a12, a22 = MC + m, m * l * c, m * l * l
    r1 = u - BF * xd + m * l * thd ** 2 * sn
    r2 = m * G0 * l * sn
    det = a11 * a22 - a12 * a12
    return np.array([xd, (a22 * r1 - a12 * r2) / det, thd, (a11 * r2 - a12 * r1) / det])


def cp_model(m, l):
    eps = 1e-6
    Ac, Bc = np.zeros((4, 4)), np.zeros((4, 1))
    for j in range(4):
        d = np.zeros(4); d[j] = eps
        Ac[:, j] = (cp_f(d, 0.0, m, l) - cp_f(-d, 0.0, m, l)) / (2 * eps)
    Bc[:, 0] = (cp_f(np.zeros(4), eps, m, l) - cp_f(np.zeros(4), -eps, m, l)) / (2 * eps)
    M = np.zeros((5, 5))
    M[:4, :4], M[:4, 4:] = Ac * CDT, Bc * CDT
    E, term = np.eye(5), np.eye(5)
    for j in range(1, 20):
        term = term @ M / j
        E = E + term
    return E[:4, :4], E[:4, 4:]


def cp_step(X, u, m, l):
    h = CDT / 5
    for _ in range(5):
        k1 = cp_f(X, u, m, l)
        k2 = cp_f(X + h / 2 * k1, u, m, l)
        k3 = cp_f(X + h / 2 * k2, u, m, l)
        k4 = cp_f(X + h * k3, u, m, l)
        X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return X


def cp_cost(K, m, l, starts, T=200, umax=20.0, keep=False):
    """The true cost sum (x'Qx + R u^2) of the policy u = -K x on the nonlinear cart-pole; a fall is infinite."""
    J, traj = [], None
    for n_, x0 in enumerate(starts):
        X, c, tr = x0.copy(), 0.0, [x0.copy()]
        for _ in range(T):
            u = float(np.clip(-(K @ X)[0], -umax, umax))
            c += X @ Q_TRUE @ X + 0.1 * u * u
            X = cp_step(X, u, m, l)
            tr.append(X.copy())
            if abs(X[2]) > math.pi / 2:
                c = np.inf
                break
        J.append(c)
        if keep and n_ == 0:
            traj = np.array(tr)
    return np.array(J), traj


# ==========================================================================


def run_all(args):
    T0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    out = {}
    print("Lesson 13.3: imitation learning")
    test = lambda pol, noise=0.3: drive(pol, 100, np.random.default_rng(1000 + args.seed), noise=noise)

    # ---------------------------------------------------------------- act 1
    print(f"\n1. behaviour cloning: a robot at {V:g} m/s must stay in a 1.2 m lane on a winding road. The expert is a")
    print(f"   lane-keeping controller (omega = v kappa - {K_PSI:g} psi - {K_E:g} e). Demonstrations start on the centre line;")
    print("   the learner is ridge regression on 245 Gaussian bumps of (offset, heading error, curvature). Tested on 100")
    print("   drives with 0.3 rad/s of steering noise, starting up to 20 cm off")
    ok_e, dist_e, _, _ = test(road_expert)
    print(f"   expert: {100 * ok_e.mean():.0f} % stay in the lane")
    print("   demonstrator             demos   training samples   training error     stay in the lane   median distance")
    a1 = {}
    for nd in (1, 5, 20):
        _, _, data, _ = drive(road_expert, nd, rng, noise=0.0, record=True, clean_start=True)
        pol = Cloned(data)
        ok, dist, _, _ = test(pol)
        a1[nd] = (pol.n, pol.train_rmse, ok.mean(), float(np.median(np.where(ok, 46.0, dist))))
        print(f"   perfect                  {nd:3d}       {pol.n:6d}             {pol.train_rmse:8.1e} rad/s    {100 * ok.mean():5.0f} %"
              f"              {a1[nd][3]:5.1f} m")
        if nd == 5:
            out["bc_pol"] = pol
    wob = []
    for draw in range(4):
        _, _, data, _ = drive(road_expert, 1, rng, noise=0.02, record=True, clean_start=True)
        pol = Cloned(data)
        ok, dist, _, _ = test(pol)
        wob.append(ok.mean())
        print(f"   wobbly (0.02 rad/s), #{draw + 1}    1       {pol.n:6d}             {pol.train_rmse:8.1e} rad/s    {100 * ok.mean():5.0f} %"
              f"              {float(np.median(np.where(ok, 46.0, dist))):5.1f} m")
    a1["wobbly"] = wob
    _, _, data, _ = drive(road_expert, 5, rng, noise=0.0, record=True, clean_start=True)
    smooth = Cloned(data, width=0.6)
    ok_s, _, _, _ = test(smooth)
    a1["smooth"] = ok_s.mean()
    print("   the learner imitates the expert on its own data almost perfectly, and fails on the road. A perfect")
    print("   demonstrator drives the same line every time, so 20 demonstrations are 20 copies of one, and none of them")
    print(f"   shows a correction. A slightly wobbly one records a few corrections by chance, and the clone's success swings")
    print(f"   from {100 * min(wob):.0f} % to {100 * max(wob):.0f} % with the luck of the draw. (A smoother learner, bumps twice as wide,"
          f" happened to extrapolate and kept"
          f" {100 * ok_s.mean():.0f} %")
    print("   of the perfect-demonstrator drives in the lane: luck of the function class, not something to count on)")
    out["act1"] = a1

    # ---------------------------------------------------------------- act 2
    print("\n2. compounding errors: the lateral offset |e| along one batch of drives (cm), expert against the clone")
    pol = out["bc_pol"]
    ok, dist, _, trE = drive(road_expert, 100, np.random.default_rng(7), trace=True)
    okB, distB, _, trB = drive(pol, 100, np.random.default_rng(7), trace=True)

    def offsets(tr):
        P = tr.reshape(-1, 2)
        e, _, _ = frenet_fast(P, np.zeros(len(P)))
        return np.abs(e).reshape(tr.shape[0], tr.shape[1])

    oE, oB = offsets(trE), offsets(trB)
    # for the animation: one expert drive, and one clone drive cut where it left the lane
    jB = int(np.argmin(distB)) if not okB.all() else 0
    outB = np.nonzero(oB[:, jB] > HALF)[0]
    trace_clone = trB[: (outB[0] + 1 if len(outB) else len(trB)), jB]
    print("   after          1 s      3 s      5 s      10 s     (median over the drives still running)")
    a2 = {}
    for name, o, d in (("expert", oE, dist), ("clone", oB, distB)):
        row = []
        for t in (1, 3, 5, 10):
            k = int(t / DT)
            vals = o[min(k, len(o) - 1)][d > V * t] if np.any(d > V * t) else np.array([np.nan])
            row.append(float(np.median(vals)) * 100 if len(vals) else float("nan"))
        a2[name] = row
        print(f"   {name:10s}" + "".join(f"   {v:6.1f}" if np.isfinite(v) else "      out" for v in row))
    print("   the expert's demonstrations never left the centre line, so they never showed what to do 20 cm off it. The")
    print("   clone copies the curve-following part, and has nothing for the correction: small errors add up instead of")
    print("   being corrected, and the drift grows until it leaves the lane. With a per-step error rate e over T steps, a")
    print("   clone's mistakes can grow like e T^2, not e T (Ross and Bagnell)")
    out["act2"] = a2
    out["traces"] = (trE[:, 0], trace_clone)

    # ---------------------------------------------------------------- act 3
    print("\n3. two fixes. DART: demonstrate with steering noise, so the expert's corrections are in the data (the labels")
    print("   are the expert's clean commands). DAgger: drive with the learner, have the expert label the states it")
    print("   reaches, add them to the data, retrain")
    print("   method                                expert labels   stay in the lane")
    a3 = []
    for dn in (0.1, 0.3):
        _, _, data, _ = drive(road_expert, 5, rng, noise=dn, record=True, clean_start=True)
        p_ = Cloned(data)
        ok, _, _, _ = test(p_)
        a3.append((f"DART, 5 demonstrations, noise {dn:g}", p_.n, ok.mean()))
        print(f"   {a3[-1][0]:36s}  {p_.n:7d}         {100 * ok.mean():5.0f} %")
    _, _, data, _ = drive(road_expert, 1, rng, noise=0.0, record=True, clean_start=True)
    D = list(data)
    pol = Cloned(D)
    dag = []
    for it in range(1, 6):
        beta = 0.5 ** it
        _, _, new, _ = drive(pol, 1, rng, noise=0.3, record=True, beta=beta)
        D += new
        pol = Cloned(D)
        ok, _, _, _ = test(pol)
        dag.append((it, pol.n, ok.mean()))
        a3.append((f"DAgger, 1 demonstration + {it} round{'s' if it > 1 else ''}", pol.n, ok.mean()))
        print(f"   {a3[-1][0]:36s}  {pol.n:7d}         {100 * ok.mean():5.0f} %")
    out["dagger_pol"] = pol
    print("   both put the expert's corrections into the data, in the states where the learner needs them. DAgger asks")
    print("   for labels only where the learner actually goes, and needs an expert it can query (a person with a joystick,")
    print("   or a planner with privileged information); DART needs only noisy demonstrations")
    out["act3"] = (a3, dag)

    # ---------------------------------------------------------------- act 4
    print(f"\n4. two ways round: a straight road, an obstacle in the middle at {OX:g} m, and an expert that swerves late,")
    print("   left in half the demonstrations and right in the other half (60 demonstrations, made with 0.6 rad/s of")
    print("   steering noise so they cover the road). Collision rate over 50 tests")
    sides = np.where(np.arange(60) % 2 == 0, 1.0, -1.0)
    _, _, data_mix, trD = pass_obstacle(None, 60, rng, 0.6, sides=sides, record=True, trace=True)
    _, _, data_left, _ = pass_obstacle(None, 60, rng, 0.6, sides=np.ones(60), record=True)
    learners = {}
    for name, (e, psi, x, u) in (("regression, all demos left", data_left), ("regression, left and right", data_mix)):
        Xi = obs_inputs(e, psi, x)
        W = ridge_fit(rbf_features(Xi, OBS_C, OBS_W), u, 1e-3)
        learners[name] = (lambda e_, p_, x_, W=W: rbf_features(obs_inputs(e_, p_, x_), OBS_C, OBS_W) @ W)
    e, psi, x, u = data_mix
    Xd = obs_inputs(e, psi, x)
    learners["nearest demo, left and right"] = lambda e_, p_, x_: knn_policy(obs_inputs(e_, p_, x_), Xd, u, 1)
    print("   learner                          steering noise:   0         0.05       0.1")
    a4 = {}
    for name, pol in learners.items():
        row = []
        for tn in (0.0, 0.05, 0.1):
            hit, off, _, _ = pass_obstacle(pol, 50, np.random.default_rng(3000 + args.seed), tn)
            row.append(hit.mean())
        a4[name] = row
        print(f"   {name:32s}               " + "   ".join(f"{100 * v:5.0f} %" for v in row))
    # for the animation: a typical run of each at 0.05 rad/s, cut where the regression hits
    hitR, _, _, trR = pass_obstacle(learners["regression, left and right"], 50, np.random.default_rng(3000 + args.seed), 0.05, trace=True)
    hitN, _, _, trN = pass_obstacle(learners["nearest demo, left and right"], 50, np.random.default_rng(3000 + args.seed), 0.05, trace=True)
    jr = int(np.argmax(hitR)) if hitR.any() else 0
    dR = np.hypot(trR[:, jr, 0] - OX, trR[:, jr, 1])
    stop = np.nonzero(dR < OR + RR)[0]
    out["obst"] = (trD, trR[: (stop[0] + 1 if len(stop) else len(trR)), jr], trN[:, int(np.argmin(hitN))])
    print("   regression fits the average action. Where the demonstrations split, the average of 'swerve left' and 'swerve")
    print("   right' is 'go straight', into the obstacle. A learner that can represent both choices (here, copying the")
    print("   nearest demonstration; in practice mixture models, discretized actions or diffusion policies) commits to one")
    out["act4"] = a4

    # ---------------------------------------------------------------- act 5
    print("\n5. inverse optimal control: the expert is LQR for the 0.2 kg, 0.5 m cart-pole, with Q = diag(1, 0.1, 10, 0.1)")
    print("   and R = 0.1 that it doesn't tell us. Behaviour cloning recovers its gain exactly (it is linear); inverse")
    print("   optimal control looks for the Q whose LQR gain matches (exercise 9), so it can re-plan for a new pole")
    A, B = cp_model(0.2, 0.5)
    K_star, _ = dlqr(A, B, Q_TRUE, R_CP)
    # behaviour cloning of a linear gain: least squares from demonstrated states and actions
    Xs = rng.normal(size=(400, 4)) * [0.3, 0.3, 0.1, 0.3]
    Us = -(Xs @ K_star.T)
    K_bc = -np.linalg.lstsq(Xs, Us, rcond=None)[0].T
    t0 = time.perf_counter()
    lq, mis, evals = fit_cost_weights(K_star, A, B, R_CP, np.zeros(4))
    q_hat = np.exp(lq)
    print(f"   cloned gain: off by {np.linalg.norm(K_bc - K_star) / np.linalg.norm(K_star):.0e}. Recovered Q = diag({q_hat[0]:.2f}, {q_hat[1]:.2f},"
          f" {q_hat[2]:.2f}, {q_hat[3]:.3f}): its gain is {100 * mis:.2f} % off")
    print(f"   ({evals} LQR solves, {time.perf_counter() - t0:.1f} s). Then, on poles it has never seen, median cost and falls"
          " over 20 starts:")
    print("   pole               cloned gain                 LQR with the recovered Q    LQR with the true Q (the expert)")
    srng = np.random.default_rng(4000 + args.seed)
    starts = [np.array([srng.uniform(-0.5, 0.5), 0, srng.uniform(-0.2, 0.2), 0]) for _ in range(20)]
    a5 = {}
    for m, l in ((0.2, 0.5), (0.5, 0.5), (0.2, 1.0), (1.0, 1.0), (0.6, 1.5), (2.0, 1.0)):
        A2, B2 = cp_model(m, l)
        K_irl, _ = dlqr(A2, B2, np.diag(q_hat), R_CP)
        K_or, _ = dlqr(A2, B2, Q_TRUE, R_CP)
        row = []
        for K in (K_bc, K_irl, K_or):
            J, tr = cp_cost(K, m, l, starts, keep=(m, l) == (1.0, 1.0))
            fin = J[np.isfinite(J)]
            row.append((float(np.median(J)) if np.isfinite(np.median(J)) else float("inf"), float(np.mean(~np.isfinite(J))), tr))
        a5[(m, l)] = row
        cell = lambda r: (f"{r[0]:7.1f}" if np.isfinite(r[0]) else "    fell") + (f", {100 * r[1]:3.0f} % fall" if r[1] > 0 else "           ")
        print(f"   {m:.1f} kg, {l:.2f} m    {cell(row[0])}          {cell(row[1])}          {cell(row[2])}")
    out["cp"] = (a5[(1.0, 1.0)][0][2], a5[(1.0, 1.0)][1][2])
    print("   the cloned gain is the right answer for the pole it was learned on. The cost is the reason behind it: it")
    print("   carries over to a heavier or longer pole, where re-solving LQR gives the expert's own behaviour. The")
    print(f"   recovered Q isn't the true one (the weight on the angular rate hardly changes the gain, so the data can't")
    print("   pin it down), but it explains the expert just as well")
    out["act5"] = (q_hat, mis, a5)
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        a1 = out["act1"]
        assert ok_e.mean() > 0.97
        assert all(a1[nd][2] < 0.2 and a1[nd][1] < 0.05 for nd in (1, 5, 20))
        a2 = out["act2"]
        assert a2["clone"][1] > 2 * a2["expert"][1]
        a3, dag = out["act3"]
        assert a3[1][2] > 0.9 and max(r[2] for r in dag) > 0.9
        a4 = out["act4"]
        assert min(a4["regression, left and right"]) > 0.5 and max(a4["nearest demo, left and right"]) < 0.1
        assert max(a4["regression, all demos left"]) < 0.1
        q_hat, mis, a5 = out["act5"]
        assert mis < 0.01
        assert a5[(2.0, 1.0)][0][1] > 0.5 and a5[(2.0, 1.0)][1][1] == 0 and a5[(1.0, 1.0)][1][1] == 0
        for key, row in a5.items():
            assert row[1][0] < 1.02 * row[2][0]
        print("\nheadless checks passed")
    return out


def animate(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    trE, trB = out["traces"]
    trD, trR, trN = out["obst"]
    cp_bc, cp_irl = out["cp"]
    fig = plt.figure(figsize=(15, 5.6))
    fig.suptitle("Lesson 13.3: imitation learning", fontweight="bold")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1])
    ax_r = fig.add_subplot(gs[0, 0])
    ax_o = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[:, 1])

    for sgn in (-1, 1):
        ax_r.plot(RX, RY + sgn * HALF / np.cos(RH), color="#c9ced6", lw=1)
    ax_r.plot(RX, RY, color="#c9ced6", ls="--", lw=0.8)
    ax_r.set_xlim(0, 47)
    ax_r.set_ylim(-2.6, 2.6)
    ax_r.set_aspect("equal")
    ax_r.set_title("following the road: the expert (green) and its clone from clean demonstrations (red)", fontsize=9)
    lE, = ax_r.plot([], [], color="#2a9d6f", lw=2)
    lB, = ax_r.plot([], [], color="#d1242f", lw=2)

    for k in range(0, trD.shape[1], 3):
        ax_o.plot(trD[:, k, 0], trD[:, k, 1], color="#9aa2ad", lw=0.6, alpha=0.6)
    ax_o.add_patch(plt.Circle((OX, 0), OR, color="#59636e"))
    ax_o.set_xlim(0, 30)
    ax_o.set_ylim(-2, 2)
    ax_o.set_aspect("equal")
    ax_o.set_title("two ways round: demonstrations (grey), regression (red) and nearest demonstration (blue)", fontsize=9)
    lR, = ax_o.plot([], [], color="#d1242f", lw=2)
    lN, = ax_o.plot([], [], color="#2457d6", lw=2)

    ax_c.set_xlim(-4, 4)
    ax_c.set_ylim(-1.2, 2.8)
    ax_c.set_aspect("equal")
    ax_c.set_title("a 1 kg, 1 m pole: the cloned gain (red) against\nLQR re-solved with the recovered cost (blue)", fontsize=9)
    rods = []
    for col, y0 in (("#d1242f", 1.3), ("#2457d6", 0.0)):
        ax_c.axhline(y0 - 0.05, color="#c9ced6", lw=1)
        cart, = ax_c.plot([], [], color=col, lw=8, solid_capstyle="butt")
        pole, = ax_c.plot([], [], color=col, lw=3)
        rods.append((cart, pole, y0))

    fell_txt = ax_c.text(-3.8, 2.5, "", color="#d1242f", fontsize=9)
    nf = max(len(trE), len(trB), len(trR), len(cp_bc), len(cp_irl))

    def update(k):
        lE.set_data(trE[:k + 1, 0], trE[:k + 1, 1])
        lB.set_data(trB[:k + 1, 0], trB[:k + 1, 1])
        lR.set_data(trR[:k + 1, 0], trR[:k + 1, 1])
        lN.set_data(trN[:k + 1, 0], trN[:k + 1, 1])
        for (cart, pole, y0), tr in zip(rods, (cp_bc, cp_irl)):
            j = min(k, len(tr) - 1)
            x, th = tr[j, 0], tr[j, 2]
            cart.set_data([x - 0.25, x + 0.25], [y0, y0])
            pole.set_data([x, x + math.sin(th)], [y0, y0 + math.cos(th)])
        if k >= len(cp_bc) - 1 and abs(cp_bc[-1, 2]) > math.pi / 2:
            fell_txt.set_text(f"cloned gain: the pole fell after {(len(cp_bc) - 1) * CDT:.1f} s")
        return []

    anim = FuncAnimation(fig, update, frames=nf + 10, interval=50, blit=False, repeat=not args.save)
    fig.tight_layout()
    if args.save:
        anim.save(args.save, writer="pillow", fps=20)
        print(f"saved {args.save}")
    else:
        plt.show()
    return anim


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--headless", action="store_true", help="print the tables and run the checks; no animation")
    p.add_argument("--save", metavar="FILE", help="save the animation (e.g. il.gif)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        animate(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
