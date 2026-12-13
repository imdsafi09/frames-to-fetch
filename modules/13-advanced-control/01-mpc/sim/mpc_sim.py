"""Lesson 13.1 simulation: Model Predictive Control.

The cart-pole of Lesson 6.2 (now with a limited motor and a short track), and a wheeled robot among obstacles.
Seven acts, printed as tables, then an animation.

  1. Without constraints, MPC is LQR: the same gain with the right terminal cost, and a short horizon without it can
     be unstable.
  2. Solving the QP: projected gradient, its accelerated version and ADMM; horizon length; warm starts.
  3. A force limit: LQR with its output clipped against MPC that plans with the limit.
  4. A track limit: a state constraint that clipping can't express.
  5. Horizon length and the terminal cost, with constraints.
  6. Soft constraints: a shove that makes the hard-constrained problem infeasible.
  7. Nonlinear MPC for a unicycle: linearize along the last plan, and keep out of obstacles with half-planes.

Run:
    python mpc_sim.py               # tables, then the animation
    python mpc_sim.py --headless    # tables and checks only
    python mpc_sim.py --save mpc.gif
    python mpc_sim.py --seed 2     # the obstacles elsewhere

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


def block_diag(*mats):
    mats = [np.atleast_2d(np.asarray(M, float)) for M in mats]
    out = np.zeros((sum(M.shape[0] for M in mats), sum(M.shape[1] for M in mats)))
    r = c = 0
    for M in mats:
        out[r:r + M.shape[0], c:c + M.shape[1]] = M
        r, c = r + M.shape[0], c + M.shape[1]
    return out


def prediction_matrices(A, B, N):
    n, m = B.shape
    Phi = np.zeros((N * n, n))
    Gam = np.zeros((N * n, N * m))
    Ak = np.eye(n)
    powers = []
    for k in range(N):
        powers.append(Ak @ B)
        Ak = A @ Ak
        Phi[k * n:(k + 1) * n] = Ak
    for k in range(N):
        for j in range(k + 1):
            Gam[k * n:(k + 1) * n, j * m:(j + 1) * m] = powers[k - j]
    return Phi, Gam


def mpc_cost_matrices(A, B, Q, R, P, N):
    Phi, Gam = prediction_matrices(A, B, N)
    Qb = block_diag(*([Q] * (N - 1) + [P]))
    Rb = block_diag(*([R] * N))
    H = 2 * (Gam.T @ Qb @ Gam + Rb)
    return 0.5 * (H + H.T), 2 * Gam.T @ Qb @ Phi


def unconstrained_mpc_gain(A, B, Q, R, P, N):
    H, F = mpc_cost_matrices(A, B, Q, R, P, N)
    return np.linalg.solve(H, F)[:B.shape[1]]


def box_qp(H, f, lo, hi, z0=None, tol=1e-8, max_iter=5000, L=None, accelerate=True):
    if L is None:
        L = np.linalg.eigvalsh(H)[-1]
    z = np.clip(np.zeros_like(f) if z0 is None else z0, lo, hi)
    y, t = z.copy(), 1.0
    for it in range(1, max_iter + 1):
        zn = np.clip(y - (H @ y + f) / L, lo, hi)
        if accelerate:
            tn = (1 + math.sqrt(1 + 4 * t * t)) / 2
            y = zn + ((t - 1) / tn) * (zn - z)
            t = tn
        else:
            y = zn
        z = zn
        if np.max(np.abs(z - np.clip(z - (H @ z + f), lo, hi))) < tol:
            return z, it
    return z, max_iter


def exact_box_qp(H, f, lo, hi, z):
    """The exact minimizer by an active-set iteration (fix the bounds whose gradient pushes outward, solve for the rest
    exactly, repeat). Used only as the reference answer."""
    for _ in range(200):
        g = H @ z + f
        act_lo = (z <= lo + 1e-12) & (g > 0)
        act_hi = (z >= hi - 1e-12) & (g < 0)
        fr = ~(act_lo | act_hi)
        zn = np.where(act_lo, lo, np.where(act_hi, hi, z))
        if fr.any():
            zn[fr] = np.linalg.solve(H[np.ix_(fr, fr)], -(f[fr] + H[np.ix_(fr, ~fr)] @ zn[~fr]))
        zn = np.clip(zn, lo, hi)
        if np.max(np.abs(zn - z)) < 1e-14:
            break
        z = zn
    return z


class ADMM:
    """qp_admm with the matrix inverted once: only f and the bounds change from one MPC step to the next."""

    def __init__(self, H, G, rho=1.0, sigma=1e-6, alpha=1.6, adapt=True):
        self.H, self.G, self.sigma, self.alpha, self.adapt = H, G, sigma, alpha, adapt
        self.set_rho(rho)

    def set_rho(self, rho):
        self.rho = rho
        self.Kinv = np.linalg.inv(self.H + self.sigma * np.eye(len(self.H)) + rho * self.G.T @ self.G)

    def solve(self, f, lo, hi, z0=None, y0=None, eps=1e-5, max_iter=1500):
        """As qp_admm, plus OSQP's step-size rule: every 25 iterations, if the primal and dual residuals (each relative
        to its own scale) are far apart, rescale rho by the square root of their ratio and refactor."""
        H, G, sigma, a = self.H, self.G, self.sigma, self.alpha
        z = np.zeros(len(f)) if z0 is None else z0.copy()
        y = np.zeros(len(G)) if y0 is None else y0.copy()
        w = np.clip(G @ z, lo, hi)
        for it in range(1, max_iter + 1):
            rho = self.rho
            zt = self.Kinv @ (sigma * z - f + G.T @ (rho * w - y))
            wt = G @ zt
            z = a * zt + (1 - a) * z
            wr = a * wt + (1 - a) * w
            wn = np.clip(wr + y / rho, lo, hi)
            y = y + rho * (wr - wn)
            w = wn
            if it % 5 == 0:
                Gz = G @ z
                rp = np.max(np.abs(Gz - w))
                Hz, Gy = H @ z, G.T @ y
                rd = np.max(np.abs(Hz + f + Gy))
                if rp < eps and rd < eps:
                    return z, y, it, True
                if self.adapt and it % 25 == 0:
                    sp = rp / max(np.max(np.abs(Gz)), np.max(np.abs(w)), 1e-12)
                    sd = rd / max(np.max(np.abs(Hz)), np.max(np.abs(Gy)), np.max(np.abs(f)), 1e-12)
                    ratio = math.sqrt(sp / max(sd, 1e-15))
                    if ratio > 5 or ratio < 0.2:
                        self.set_rho(min(max(rho * ratio, 1e-6), 1e6))
        return z, y, max_iter, False


def qp_ipm(H, f, G, lo, hi, tol=1e-8, max_iter=50):
    """A dense primal-dual interior-point method (Mehrotra predictor-corrector) for the same QP,
    minimize 1/2 z'Hz + f'z subject to lo <= Gz <= hi. Each iteration is one Newton step on the optimality conditions
    with the complementarity products pushed towards zero; 10-20 steps whatever the conditioning. Returns
    (z, iterations, converged). A QP with no solution shows up as no convergence."""
    np.seterr(over="ignore", invalid="ignore", divide="ignore")
    keep_hi, keep_lo = np.isfinite(hi), np.isfinite(lo)
    A = np.vstack([G[keep_hi], -G[keep_lo]])
    b = np.concatenate([hi[keep_hi], -lo[keep_lo]])
    nz, nc = len(f), len(b)
    z = np.zeros(nz)
    s = np.maximum(b - A @ z, 1.0)
    lam = np.ones(nc)
    tol = tol * max(1.0, float(np.max(np.abs(f))), float(np.max(np.abs(b))) if nc else 1.0)   # relative to the scale
    for it in range(1, max_iter + 1):
        rd = H @ z + f + A.T @ lam
        rp = A @ z + s - b
        mu = s @ lam / nc
        if np.max(np.abs(rd)) < tol and np.max(np.abs(rp)) < tol and mu < tol:
            return z, it, True
        D = lam / s
        M = H + A.T @ (D[:, None] * A) + 1e-10 * np.eye(nz)

        def step(rc):
            dz = np.linalg.solve(M, -rd - A.T @ ((-rc + lam * rp) / s))
            ds = -rp - A @ dz
            return dz, ds, (-rc - lam * ds) / s

        def max_step(v, dv):
            neg = dv < 0
            return min(1.0, float(np.min(-v[neg] / dv[neg]))) if neg.any() else 1.0

        try:
            dz, ds, dl = step(s * lam)
        except np.linalg.LinAlgError:
            return z, it, False
        a_aff = min(max_step(s, ds), max_step(lam, dl))
        mu_aff = (s + a_aff * ds) @ (lam + a_aff * dl) / nc
        sig = (mu_aff / mu) ** 3
        try:
            dz, ds, dl = step(s * lam + ds * dl - sig * mu)
        except np.linalg.LinAlgError:
            return z, it, False
        a = 0.99 * min(max_step(s, ds), max_step(lam, dl))
        z, s, lam = z + a * dz, s + a * ds, lam + a * dl
    return z, max_iter, False


def state_constraints(Phi, Gam, x0, C, lo, hi):
    N = Phi.shape[0] // C.shape[1]
    Cb = block_diag(*([C] * N))
    free = Cb @ Phi @ x0
    return Cb @ Gam, np.tile(lo, N) - free, np.tile(hi, N) - free


def unicycle_step(s, u, dt):
    x, y, th = s
    v, w = u
    return np.array([x + dt * v * math.cos(th), y + dt * v * math.sin(th), th + dt * w])


def unicycle_jacobians(s, u, dt):
    th, v = s[2], u[0]
    A = np.array([[1, 0, -dt * v * math.sin(th)], [0, 1, dt * v * math.cos(th)], [0, 0, 1.0]])
    B = np.array([[dt * math.cos(th), 0], [dt * math.sin(th), 0], [0, dt]])
    return A, B, unicycle_step(s, u, dt) - A @ s - B @ u


def ltv_prediction(As, Bs, cs):
    N = len(As)
    n, m = Bs[0].shape
    Phi, Gam, w = np.zeros((N * n, n)), np.zeros((N * n, N * m)), np.zeros(N * n)
    pP, pG, pw = np.eye(n), np.zeros((n, N * m)), np.zeros(n)
    for k in range(N):
        Pk, Gk, wk = As[k] @ pP, As[k] @ pG, As[k] @ pw + cs[k]
        Gk[:, k * m:(k + 1) * m] += Bs[k]
        Phi[k * n:(k + 1) * n], Gam[k * n:(k + 1) * n], w[k * n:(k + 1) * n] = Pk, Gk, wk
        pP, pG, pw = Pk, Gk, wk
    return Phi, Gam, w


def obstacle_halfplane(p_bar, center, radius):
    d = p_bar - center
    r = np.linalg.norm(d)
    a = d / r if r > 1e-12 else np.array([1.0, 0.0])
    return a, float(a @ center + radius)


# ==========================================================================
# The cart-pole (Lesson 6.2): s = (x, xdot, theta, thetadot), theta from upright

MC, MP, LP, BF, G0 = 1.0, 0.2, 0.5, 0.1, 9.81
DT = 0.05


def cartpole_f(s, u):
    x, xd, th, thd = s
    c, sn = math.cos(th), math.sin(th)
    a11, a12, a22 = MC + MP, MP * LP * c, MP * LP * LP
    r1 = u - BF * xd + MP * LP * thd * thd * sn
    r2 = MP * G0 * LP * sn
    det = a11 * a22 - a12 * a12
    return np.array([xd, (a22 * r1 - a12 * r2) / det, thd, (a11 * r2 - a12 * r1) / det])


def cartpole_step(s, u, dt=DT, sub=5):
    h = dt / sub
    for _ in range(sub):
        k1 = cartpole_f(s, u)
        k2 = cartpole_f(s + h / 2 * k1, u)
        k3 = cartpole_f(s + h / 2 * k2, u)
        k4 = cartpole_f(s + h * k3, u)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


def cartpole_model():
    eps = 1e-6
    Ac, Bc = np.zeros((4, 4)), np.zeros((4, 1))
    for j in range(4):
        d = np.zeros(4); d[j] = eps
        Ac[:, j] = (cartpole_f(d, 0.0) - cartpole_f(-d, 0.0)) / (2 * eps)
    Bc[:, 0] = (cartpole_f(np.zeros(4), eps) - cartpole_f(np.zeros(4), -eps)) / (2 * eps)
    M = np.zeros((5, 5))
    M[:4, :4], M[:4, 4:] = Ac * DT, Bc * DT
    E, term = np.eye(5), np.eye(5)
    for j in range(1, 20):
        term = term @ M / j
        E = E + term
    return E[:4, :4], E[:4, 4:]


A_D, B_D = cartpole_model()
Q_CP = np.diag([1.0, 0.0, 10.0, 0.0])
R_CP = np.array([[0.1]])
K_LQR, P_LQR = dlqr(A_D, B_D, Q_CP, R_CP)


class ClippedLQR:
    name = "LQR, clipped"

    def __init__(self, umax, target=0.0, Q=None):
        self.umax, self.target = umax, target
        self.K = K_LQR if Q is None else dlqr(A_D, B_D, Q, R_CP)[0]

    def __call__(self, s):
        return float(np.clip(-(self.K @ (s - np.array([self.target, 0, 0, 0])))[0], -self.umax, self.umax))


def prestabilized(N, Q=None, P=None, K=None):
    """The MPC problem in the pre-stabilized form u_k = -K x_k + c_k, deciding C = (c_0 ... c_{N-1}).

    Returns a dict with the matrices that give, for the current state x0,
        all states  [x_0; x_1; ...; x_N] = Sx x0 + Sc C,    inputs  U = Mx x0 + Mc C,
        cost        1/2 C' H C + (F x0)' C + const.
    The predictions run on A - B K, which is stable, so H stays well conditioned at any horizon. With K and P from
    LQR for the same Q, H is diagonal and F is zero: the unconstrained answer is C = 0, plain LQR."""
    Q = Q_CP if Q is None else Q
    if K is None or P is None:
        K0, P0 = (K_LQR, P_LQR) if Q is Q_CP else dlqr(A_D, B_D, Q, R_CP)
        K = K0 if K is None else K
        P = P0 if P is None else P
    Acl = A_D - B_D @ K
    Phi, Gam = prediction_matrices(Acl, B_D, N)
    Sx = np.vstack([np.eye(4), Phi])
    Sc = np.vstack([np.zeros((4, N)), Gam])
    Kb = block_diag(*([K] * N))
    Mx = -Kb @ Sx[:4 * N]
    Mc = np.eye(N) - Kb @ Sc[:4 * N]
    Qall = block_diag(*([Q] * N + [P]))
    Rb = block_diag(*([R_CP] * N))
    H = 2 * (Sc.T @ Qall @ Sc + Mc.T @ Rb @ Mc)
    F = 2 * (Sc.T @ Qall @ Sx + Mc.T @ Rb @ Mx)
    return dict(Sx=Sx, Sc=Sc, Mx=Mx, Mc=Mc, H=0.5 * (H + H.T), F=F, N=N)


class MPC:
    """Linear MPC for the cart-pole: |u| <= umax, and optionally |cart position| <= xmax (hard, or soft with slack
    variables s_k >= 0 costing w1 s + w2 s^2, and xmax + s_k as the bound). Pre-stabilized form, solved by the
    interior-point method. If the QP has no solution, it follows the tail of its last plan."""

    def __init__(self, umax, N=30, P=None, Q=None, xmax=None, soft=False, w1=100.0, w2=1000.0, target=0.0):
        self.umax, self.N, self.xmax, self.soft, self.target = umax, N, xmax, soft, target
        self.d = d = prestabilized(N, Q, P)
        I = np.eye(N)
        self.Gx = d["Sc"][4:][0::4]                         # the cart positions of x_1 ... x_N
        if xmax is None:
            self.H, self.G = d["H"], d["Mc"]
        elif soft:
            self.H = block_diag(d["H"], 2 * w2 * I)
            self.G = np.vstack([np.hstack([d["Mc"], 0 * I]), np.hstack([self.Gx, -I]), np.hstack([self.Gx, I]),
                                np.hstack([0 * I, I])])
            self.fs = np.full(N, w1)
        else:
            self.H, self.G = d["H"], np.vstack([d["Mc"], self.Gx])
        self.fails, self.iters, self.times, self.plans = 0, [], [], []
        self.last_U = None
        self.name = ("MPC, soft track limit" if soft else "MPC, hard track limit") if xmax is not None else f"MPC, N = {N}"

    def __call__(self, s):
        t0 = time.perf_counter()
        d, N = self.d, self.N
        ref = np.array([self.target, 0, 0, 0])
        e = s - ref                                           # regulate to the target position
        f = d["F"] @ e
        ufree = d["Mx"] @ e
        lo, hi = [-self.umax - ufree], [self.umax - ufree]
        if self.xmax is not None:
            xfree = (d["Sx"] @ e)[4:][0::4]
            xlo, xhi = -self.xmax - self.target, self.xmax - self.target
            if self.soft:
                inf = np.full(N, np.inf)
                lo += [-inf, xlo - xfree, np.zeros(N)]
                hi += [xhi - xfree, inf, inf]
                f = np.concatenate([f, self.fs])
            else:
                lo.append(xlo - xfree)
                hi.append(xhi - xfree)
        z, it, ok = qp_ipm(self.H, f, self.G, np.concatenate(lo), np.concatenate(hi))
        self.fails += not ok
        self.iters.append(it)
        if not ok and self.last_U is not None:
            U = np.append(self.last_U[1:], 0.0)               # no feasible plan: follow the tail of the last one
            self.plans.append(self.plans[-1])
        else:
            C = z[:N]
            U = np.clip(d["Mx"] @ e + d["Mc"] @ C, -self.umax, self.umax)
            self.plans.append((d["Sx"] @ e + d["Sc"] @ C).reshape(N + 1, 4)[1:] + ref)
        self.last_U = U
        self.times.append(time.perf_counter() - t0)
        return float(U[0])

def run_cartpole(ctrl, s0, T=6.0, push=None):
    """Simulate the nonlinear cart-pole under ctrl. push = (time, delta state) adds a sudden change of state."""
    s = np.asarray(s0, float)
    S, Us = [s], []
    for k in range(int(round(T / DT))):
        if push is not None and abs(k * DT - push[0]) < DT / 2:
            s = s + push[1]
        u = ctrl(s)
        s = cartpole_step(s, u)
        S.append(s)
        Us.append(u)
        if abs(s[2]) > math.radians(90):
            break
    return np.array(S), np.array(Us)


def recovered(S, T=6.0):
    return len(S) == int(round(T / DT)) + 1 and np.all(np.abs(S[-20:, 2]) < math.radians(2)) and abs(S[-1, 1]) < 0.2


def largest_tilt(make, steps=7, hi=80.0):
    lo_ok, hi_bad = 0.0, hi
    for _ in range(steps):
        mid = (lo_ok + hi_bad) / 2
        S, _ = run_cartpole(make(), [0, 0, math.radians(mid), 0])
        if recovered(S):
            lo_ok = mid
        else:
            hi_bad = mid
    return lo_ok


# ==========================================================================
# The unicycle among obstacles

UDT, UN = 0.1, 20
V_REF = 1.0
OBST = [(np.array([4.0, 0.0]), 0.6), (np.array([8.0, -0.3]), 0.7)]
ROBOT_R = 0.25
V_MAX, W_MAX = 1.5, 1.2
QU = np.diag([3.0, 3.0, 0.3])
RU = np.diag([0.5, 0.3])
GOAL_X = 12.0
W1_OBS, W2_OBS = 300.0, 3000.0      # the price of a metre (and a square metre) inside an obstacle's half-plane


def reference(t0):
    """N reference states from time t0 + dt on: along the x axis at V_REF, heading 0 (stopping at GOAL_X)."""
    ts = t0 + UDT * np.arange(1, UN + 1)
    x = np.minimum(V_REF * ts, GOAL_X)
    return np.column_stack([x, np.zeros(UN), np.zeros(UN)])


def side_halfplane(p_bar, heading, center, radius):
    """Like obstacle_halfplane, but for a guess that runs through the circle: the tangent half-plane would face the
    robot head-on and the only plan left is to stop. Face it sideways instead, across the direction of travel, on the
    side the guess already leans to (left if exactly central)."""
    d = p_bar - center
    if np.linalg.norm(d) >= radius:
        return obstacle_halfplane(p_bar, center, radius)
    left = np.array([-math.sin(heading), math.cos(heading)])
    a = left if d @ left >= 0 else -left
    return a, float(a @ center + radius)


def unicycle_mpc_run(N=UN, obstacles=True, relinearize=True, T=14.0, sideways=True, soft=True):
    """Drive the unicycle along the x axis with linear time-varying MPC. Each step: linearize the model along a guessed
    trajectory (the last plan shifted one step, or the reference), predict with ltv_prediction, add a half-plane for
    every predicted position near an obstacle, and solve the QP."""
    s = np.array([0.0, 0.0, 0.0])
    m = 2
    U = np.tile([V_REF, 0.0], N)
    path, plans, times, fails = [s], [], [], 0
    lo_box, hi_box = np.tile([0.0, -W_MAX], N), np.tile([V_MAX, W_MAX], N)
    Qb, Rb = block_diag(*([QU] * N)), block_diag(*([RU] * N))
    uref = np.tile([V_REF, 0.0], N)
    for k in range(int(round(T / UDT))):
        t0 = time.perf_counter()
        ref = reference(k * UDT)[:N]
        if relinearize:
            Ug = np.append(U[m:], U[-m:]).reshape(N, m)
            xs = [s]
            for j in range(N - 1):
                xs.append(unicycle_step(xs[-1], Ug[j], UDT))
        else:
            Ug = np.tile([V_REF, 0.0], (N, 1))
            xs = [s] + list(ref[:N - 1])
        jac = [unicycle_jacobians(xs[j], Ug[j], UDT) for j in range(N)]
        Phi, Gam, w = ltv_prediction([J[0] for J in jac], [J[1] for J in jac], [J[2] for J in jac])
        free = Phi @ s + w
        H = 2 * (Gam.T @ Qb @ Gam + Rb)
        f = 2 * Gam.T @ Qb @ (free - ref.ravel()) - 2 * Rb @ uref
        hrows, hlo = [], []
        if obstacles:
            Xg = (free + Gam @ Ug.ravel()).reshape(N, 3)
            for c, r in OBST:
                for j in range(N):
                    if np.linalg.norm(Xg[j, :2] - c) > r + 2.0:
                        continue
                    R_inf = r + ROBOT_R + 0.05
                    if sideways:
                        a, b = side_halfplane(Xg[j, :2], Xg[j, 2], c, R_inf)
                    else:
                        a, b = obstacle_halfplane(Xg[j, :2], c, R_inf)
                    hrows.append(a @ Gam[3 * j:3 * j + 2])
                    hlo.append(b - a @ free[3 * j:3 * j + 2])
        # soft half-planes: a slack s_i >= 0 per row, costing W1 s + W2 s^2, so a plan always exists
        nh = len(hrows)
        Gh = np.array(hrows).reshape(nh, N * m)
        if not soft:
            G = np.vstack([np.eye(N * m), Gh])
            lo = np.concatenate([lo_box, np.array(hlo)])
            hi = np.concatenate([hi_box, np.full(nh, np.inf)])
            z, it, ok = qp_ipm(H, f, G, lo, hi)
            fails += not ok
            U = np.clip(z[:N * m], lo_box, hi_box) if ok else np.zeros(N * m)
            plans.append((Phi @ s + Gam @ U + w).reshape(N, 3))
            times.append(time.perf_counter() - t0)
            s = unicycle_step(s, U[:2], UDT)
            path.append(s)
            if s[0] >= GOAL_X - 0.05:
                break
            continue
        Ih = np.eye(nh)
        Hs = block_diag(H, 2 * W2_OBS * Ih) if nh else H
        fs = np.concatenate([f, np.full(nh, W1_OBS)])
        G = np.vstack([np.hstack([np.eye(N * m), np.zeros((N * m, nh))]), np.hstack([Gh, Ih]), np.hstack([np.zeros((nh, N * m)), Ih])])
        lo = np.concatenate([lo_box, np.array(hlo), np.zeros(nh)])
        hi = np.concatenate([hi_box, np.full(nh, np.inf), np.full(nh, np.inf)])
        z, it, ok = qp_ipm(Hs, fs, G, lo, hi)
        fails += not ok
        U = np.clip(z[:N * m], lo_box, hi_box) if ok else np.zeros(N * m)     # no answer: stop (the safe fallback)
        plans.append((Phi @ s + Gam @ U + w).reshape(N, 3))
        times.append(time.perf_counter() - t0)
        s = unicycle_step(s, U[:2], UDT)
        path.append(s)
        if s[0] >= GOAL_X - 0.05:
            break
    path = np.array(path)
    clear = min(np.min(np.linalg.norm(path[:, :2] - c, axis=1)) - r - ROBOT_R for c, r in OBST)
    return dict(path=path, plans=plans, times=times, fails=fails, clear=clear, max_y=float(np.max(np.abs(path[:, 1]))),
                steps=len(path) - 1, done=bool(path[-1, 0] >= GOAL_X - 0.05))


def static_tilt_limit(umax):
    """The tilt at which even full force no longer stops the pole from falling further (at rest): theta-ddot = 0."""
    lo, hi = 0.0, math.pi / 2 - 1e-6
    for _ in range(60):
        mid = (lo + hi) / 2
        if cartpole_f(np.array([0, 0, mid, 0.0]), umax)[3] < 0:
            lo = mid
        else:
            hi = mid
    return math.degrees(lo)


# ==========================================================================


def run_all(args):
    T0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    if args.seed:                      # another seed moves the two obstacles a little (seed 0: the lesson's layout)
        for i, (c, r) in enumerate(OBST):
            OBST[i] = (c + np.array([rng.uniform(-0.4, 0.4), rng.uniform(-0.3, 0.3)]), r + rng.uniform(-0.1, 0.1))
    out = {}
    print("Lesson 13.1: Model Predictive Control")
    print(f"the cart-pole of Lesson 6.2, sampled every {DT * 1000:.0f} ms; Q = diag(1, 0, 10, 0), R = 0.1")

    # ---------------------------------------------------------------- act 1
    print("\n1. no constraints: the MPC law u_0 = -K_mpc x_0 against the infinite-horizon LQR gain")
    print("   horizon     terminal cost P = LQR's          terminal cost P = Q (just the stage cost)")
    print("               |K_mpc - K_lqr| / |K_lqr|       |K_mpc - K_lqr| / |K_lqr|   closed loop |eig| max")
    a1 = []
    nK = np.linalg.norm(K_LQR)
    for N in (1, 3, 5, 10, 20, 40):
        Kp = unconstrained_mpc_gain(A_D, B_D, Q_CP, R_CP, P_LQR, N)
        Kq = unconstrained_mpc_gain(A_D, B_D, Q_CP, R_CP, Q_CP, N)
        rho = float(np.max(np.abs(np.linalg.eigvals(A_D - B_D @ Kq))))
        a1.append((N, np.linalg.norm(Kp - K_LQR) / nK, np.linalg.norm(Kq - K_LQR) / nK, rho))
        print(f"   N = {N:3d}       {a1[-1][1]:9.1e}                     {a1[-1][2]:9.3f}                 {rho:6.3f}"
              f"{'  unstable' if rho > 1 else ''}")
    print("   with LQR's P as the terminal cost, every horizon gives the LQR gain: the tail of the cost is already")
    print("   optimal. With only Q at the end, a short horizon can't see the pole falling after the horizon ends, and")
    print("   the loop is unstable until N is long enough")
    out["act1"] = a1

    # ---------------------------------------------------------------- act 2
    s_test = np.array([0.0, 0.0, math.radians(20), 0.0])
    umax = 5.0
    print(f"\n2. one QP: the pole 20 deg over, force limit +-{umax:g} N. Condensed (deciding U) or pre-stabilized")
    print("   (u = -K x + c, deciding c); iterations to 1e-6, and the largest force error against the exact answer")
    print("   horizon  cond(H): condensed  pre-stab   accelerated gradient        ADMM, condensed           interior point, pre-stab")
    a2 = {}
    for N in (10, 30, 60):
        H, F = mpc_cost_matrices(A_D, B_D, Q_CP, R_CP, P_LQR, N)
        f = F @ s_test
        ub = np.full(N, umax)
        d = prestabilized(N)
        t0 = time.perf_counter()
        zi, iti, oki = qp_ipm(d["H"], d["F"] @ s_test, d["Mc"], -ub - d["Mx"] @ s_test, ub - d["Mx"] @ s_test, tol=1e-10)
        ti = time.perf_counter() - t0
        Uref = d["Mx"] @ s_test + d["Mc"] @ zi
        t0 = time.perf_counter()
        zf, itf = box_qp(H, f, -ub, ub, tol=1e-6, max_iter=20000)
        tf = time.perf_counter() - t0
        t0 = time.perf_counter()
        za, _, ita, oka = ADMM(H, np.eye(N), rho=1.0, adapt=False).solve(f, -ub, ub, eps=1e-6, max_iter=20000)
        ta = time.perf_counter() - t0
        if N <= 30:
            assert np.max(np.abs(exact_box_qp(H, f, -ub, ub, zf) - Uref)) < 1e-6
        ef, ea = float(np.max(np.abs(zf - Uref))), float(np.max(np.abs(za - Uref)))
        a2[N] = dict(cond=float(np.linalg.cond(H)), cond_p=float(np.linalg.cond(d["H"])), fista=(itf, ef, tf),
                     admm=(ita, ea, ta), ipm=(iti, ti), nsat=int(np.sum(np.abs(Uref) > umax - 1e-6)))
        cap = lambda it, cap_: f"{it:5d}{'+' if it >= cap_ else ' '}"
        print(f"   N = {N:3d}   {a2[N]['cond']:9.1e}        {a2[N]['cond_p']:5.1f}     {cap(itf, 20000)} it, err {ef:7.1e} N"
              f"     {cap(ita, 20000)} it, err {ea:7.1e} N     {iti:3d} it, {1000 * ti:5.1f} ms")
    print(f"   ('+': gave up at 20 000.) The cart-pole is unstable: predictions grow like 1.27^k, so H's conditioning grows")
    print(f"   with the horizon and first-order methods stall. Predicting on A - B K instead keeps H = 2 (R + B'PB) I, and")
    print(f"   the unconstrained answer is c = 0: MPC becomes LQR plus the smallest correction the constraints need")
    out["act2"] = a2

    # ---------------------------------------------------------------- act 3
    print("\n3. a force limit, on the nonlinear cart-pole: the largest starting tilt each controller recovers from")
    print("   force limit     LQR, output clipped     MPC (N = 30)     where full force can't even stop the fall")
    a3 = {}
    for um in (5.0, 10.0, 20.0):
        tl = largest_tilt(lambda: ClippedLQR(um))
        tm = largest_tilt(lambda: MPC(um))
        a3[um] = (tl, tm, static_tilt_limit(um))
        print(f"   +-{um:4.0f} N          {tl:5.1f} deg               {tm:5.1f} deg          {a3[um][2]:5.1f} deg")
    print("   about the same: both get close to what the motor can physically do. For this system, a saturating LQR is")
    print("   already a decent answer to a force limit. Where MPC earns its keep is constraints on the state")
    out["act3"] = a3

    # ---------------------------------------------------------------- act 4
    XT, UM4 = 0.2, 10.0
    Q_fast = np.diag([30.0, 0.0, 10.0, 0.0])
    print(f"\n4. a short track, |x| <= {XT:g} m, and +-{UM4:g} N: a constraint on the state, which clipping can't express")
    print("   start      controller                       cart travel   peak force   recovers   ms per step")
    a4 = []
    for tilt in (6, 10, 12, 14):
        for make, label in ((lambda: ClippedLQR(UM4), "LQR, clipped"),
                            (lambda: ClippedLQR(UM4, Q=Q_fast), "LQR retuned, Q_x = 30, clipped"),
                            (lambda: MPC(UM4, xmax=XT), "MPC, track limit")):
            c = make()
            S, U = run_cartpole(c, [0, 0, math.radians(tilt), 0])
            ok = recovered(S)
            ms = 1000 * float(np.mean(c.times)) if hasattr(c, "times") else 0.0
            a4.append((tilt, label, float(np.max(np.abs(S[:, 0]))), float(np.max(np.abs(U))), ok, getattr(c, "fails", 0), ms))
            print(f"   {tilt:3d} deg    {label:32s}  {a4[-1][2]:5.3f} m      {a4[-1][3]:5.1f} N      {'yes' if ok else 'no ':3s}"
                  f"        {ms:5.2f}" + (f"   ({c.fails} steps with no feasible plan)" if getattr(c, "fails", 0) else ""))
            if tilt == 12:
                out["track_" + ("mpc" if label.startswith("MPC") else "lqr" if label == "LQR, clipped" else "fast")] = (S, U, getattr(c, "plans", None))
    print("   LQR trades force for travel the same way everywhere. MPC sees the end of the track coming and pushes harder")
    print("   only when it must. Retuning LQR to travel less makes it harsher at every tilt, and it still leaves the")
    print("   track. At 14 deg no plan stays on the track: the QP has no solution, and MPC, left following an old plan,")
    print("   drops the pole (LQR, ignoring the track, survives by running off it)")
    out["act4"] = a4

    # ---------------------------------------------------------------- act 5
    print(f"\n5. horizon and terminal cost: the 12 deg start on the {2 * XT:g} m track")
    print("   horizon            terminal P = LQR's                          terminal P = Q")
    print("                      travel   recovers   no plan   ms per step      travel   recovers   no plan")
    a5 = {}
    for N in (5, 10, 20, 40):
        row = []
        for P in (P_LQR, Q_CP):
            c = MPC(UM4, N=N, P=P, xmax=XT)
            S, U = run_cartpole(c, [0, 0, math.radians(12), 0])
            row.append((float(np.max(np.abs(S[:, 0]))), recovered(S), c.fails, 1000 * float(np.mean(c.times))))
        a5[N] = row
        print(f"   N = {N:3d} ({N * DT:4.2f} s)   {row[0][0]:5.3f} m   {'yes' if row[0][1] else 'no ':3s}       {row[0][2]:3d}"
              f"       {row[0][3]:5.2f}           {row[1][0]:5.3f} m   {'yes' if row[1][1] else 'no ':3s}       {row[1][2]:3d}")
    print("   with 0.25-0.5 s of lookahead every QP has a solution, yet the pole falls: the plan pins the cart at the end")
    print("   of the track and the fall happens after the horizon. Feasible now is not feasible forever; the horizon (and")
    print("   the terminal cost, which stands for everything after it) must cover the time needed to recover")
    out["act5"] = a5

    # ---------------------------------------------------------------- act 6
    print(f"\n6. soft constraints: balanced at x = 0.3 m on a 1 m track (|x| <= 0.5 m), +-{UM4:g} N; at t = 1 s a shove")
    print("   sets the cart moving towards the end")
    print("   shove        constraint   steps with no plan   worst |x|   past the end   recovers")
    a6 = []
    for dv in (2.0, 2.2, 2.4):
        push = (1.0, np.array([0.0, dv, 0.0, -dv / LP * 0.5]))
        for soft in (False, True):
            c = MPC(UM4, xmax=0.5, soft=soft)
            S, U = run_cartpole(c, [0.3, 0, 0, 0], T=6.0, push=push)
            ok = recovered(S)
            worst = float(np.max(np.abs(S[:, 0])))
            a6.append((dv, soft, c.fails, worst, max(0.0, worst - 0.5), ok))
            print(f"   {dv:.1f} m/s      {'soft' if soft else 'hard'}           {c.fails:3d}               {worst:5.3f} m"
                  f"     {1000 * max(0, worst - 0.5):4.0f} mm      {'yes' if ok else 'no'}")
            if dv == 2.2:
                out[f"soft{int(soft)}"] = (S, U)
    print("   after a big enough shove no plan keeps the cart on the track: the hard-constrained QP has no solution, and")
    print("   the controller, left following an old plan, loses the pole. The soft version pays for a few centimetres")
    print("   past the end and recovers. A constraint the world can push you across has to be soft")
    out["act6"] = a6

    # ---------------------------------------------------------------- act 7
    print(f"\n7. a unicycle follows the x axis at {V_REF:g} m/s past two round obstacles (robot radius {ROBOT_R:g} m), the first one")
    print(f"   {'right on its path' if abs(OBST[0][0][1]) < 0.05 else 'near its path'}. Linear MPC on the model linearized"
          f" along the last plan every step, N = {UN} ({UN * UDT:g} s),")
    print(f"   0 <= v <= {V_MAX:g} m/s, |omega| <= {W_MAX:g} rad/s; each predicted position near an obstacle gets a half-plane")
    print("   version                                         closest clearance   widest swerve   no plan   reached the end   ms per step")
    a7 = []
    for name, kw in (("tracking only (no obstacle constraints)", dict(obstacles=False)),
                     ("tangent half-planes, hard", dict(sideways=False, soft=False)),
                     ("sideways rule, hard", dict(sideways=True, soft=False)),
                     ("sideways rule, soft (the full controller)", dict())):
        r = unicycle_mpc_run(**kw)
        a7.append((name, r["clear"], r["max_y"], r["fails"], r["done"], 1000 * float(np.mean(r["times"]))))
        print(f"   {name:46s}  {1000 * r['clear']:+6.0f} mm          {r['max_y']:5.2f} m        {r['fails']:3d}      "
              f"{'yes' if r['done'] else 'no ':3s}               {a7[-1][5]:5.1f}")
        if not kw:
            out["uni"] = r
    print("   negative clearance is a collision. A half-plane is a linear stand-in for 'stay outside the circle', valid")
    print("   near the guess it was built from.")
    if not a7[1][4]:
        print("   The tangent half-plane of a guess that runs through the obstacle faces the robot head-on: the best plan")
        print("   inside it is to wait, so the robot stops in front of the obstacle and stays there.")
    if not a7[2][4]:
        print("   Facing the half-plane sideways points the way round, but with hard constraints one step with no plan is")
        print(f"   enough: the robot stops (the safe fallback), and from standstill the linearized model can't see a way out.")
    print("   Sideways and soft, a plan always exists, and the robot swings round both obstacles")
    out["act7"] = a7
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        a1 = out["act1"]
        assert all(r[1] < 1e-6 for r in a1)
        assert a1[0][3] > 1 and a1[-1][3] < 1 and a1[-1][2] < 0.05
        a2 = out["act2"]
        assert a2[60]["cond"] > 1e10 and a2[60]["cond_p"] < 1.01
        assert a2[10]["fista"][1] < 1e-4 and a2[10]["admm"][1] < 1e-4
        assert all(a2[N]["ipm"][0] < 30 for N in a2)
        assert a2[60]["fista"][0] >= 20000 or a2[60]["fista"][1] > 1e-3
        a3 = out["act3"]
        for um in a3:
            assert abs(a3[um][1] - a3[um][0]) < 3 and a3[um][1] <= a3[um][2] + 1
        a4 = {(r[0], r[1]): r for r in out["act4"]}
        for t in (10, 12):
            assert a4[(t, "LQR, clipped")][2] > XT + 0.05 and a4[(t, "MPC, track limit")][2] < XT + 0.01
            assert a4[(t, "MPC, track limit")][4]
        assert a4[(12, "LQR retuned, Q_x = 30, clipped")][2] > XT + 0.01
        assert not a4[(14, "MPC, track limit")][4]
        a5 = out["act5"]
        assert a5[40][0][1] and a5[20][0][1] and not (a5[5][1][1] and a5[5][1][0] < XT + 0.01)
        a6 = {(r[0], r[1]): r for r in out["act6"]}
        assert a6[(2.0, False)][5] and a6[(2.0, False)][2] == 0
        assert a6[(2.2, False)][2] > 0 and not a6[(2.2, False)][5]
        assert a6[(2.2, True)][5] and a6[(2.2, True)][2] == 0 and a6[(2.2, True)][4] < 0.05
        a7 = out["act7"]
        assert a7[0][1] < 0 and a7[3][1] > -0.02 and a7[3][4] and a7[3][3] == 0
        if args.seed == 0:
            assert not a7[1][4] and not a7[2][4] and a7[2][3] > 0
        print("\nheadless checks passed")
    return out

def animate(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    S, U, plans = out["track_mpc"]
    Sl, Ul, _ = out["track_lqr"]
    uni = out["uni"]
    fig = plt.figure(figsize=(15, 5.6))
    fig.suptitle("Lesson 13.1: Model Predictive Control", fontweight="bold")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.3, 1])
    ax_cp = fig.add_subplot(gs[0, :2])
    ax_u = fig.add_subplot(gs[1, :2])
    ax_uni = fig.add_subplot(gs[:, 2])
    XMAX = 0.2
    ax_cp.set_xlim(-1.1, 1.1)
    ax_cp.set_ylim(-0.12, 0.62)
    ax_cp.set_aspect("equal")
    for xw in (-XMAX - 0.12, XMAX + 0.12):
        ax_cp.axvline(xw, color="#59636e", lw=3)
    ax_cp.axhline(-0.04, color="#c9ced6", lw=1)
    ax_cp.set_title("from 12 deg on a 0.4 m track: MPC (blue; faint, its plan) and clipped LQR (grey), which runs off the end", fontsize=9)
    cart_m, = ax_cp.plot([], [], color="#2457d6", lw=8, solid_capstyle="butt")
    pole_m, = ax_cp.plot([], [], color="#2457d6", lw=3, marker="o", markevery=[1], ms=9)
    cart_l, = ax_cp.plot([], [], color="#9aa2ad", lw=8, solid_capstyle="butt", alpha=0.8)
    pole_l, = ax_cp.plot([], [], color="#9aa2ad", lw=3, alpha=0.8, marker="o", markevery=[1], ms=9)
    ghosts = [ax_cp.plot([], [], color="#2457d6", lw=1, alpha=0.25)[0] for _ in range(6)]
    t = DT * np.arange(len(U))
    ax_u.plot(t, U, color="#2457d6", lw=1.6, label="MPC force")
    ax_u.plot(DT * np.arange(len(Ul)), Ul, color="#9aa2ad", lw=1.2, label="clipped LQR force")
    ax_u.axhline(10, color="#d1242f", ls="--", lw=1)
    ax_u.axhline(-10, color="#d1242f", ls="--", lw=1)
    ax_u.set_xlim(0, t[-1])
    ax_u.set_ylabel("force (N)")
    ax_u.set_xlabel("time (s)")
    ax_u.legend(loc="upper right", fontsize=8)
    cur = ax_u.axvline(0, color="#1b1f24", lw=1)

    for c, r in OBST:
        ax_uni.add_patch(plt.Circle(c, r, color="#d1242f", alpha=0.25))
        ax_uni.add_patch(plt.Circle(c, r + ROBOT_R, color="#d1242f", fill=False, ls=":", lw=1))
    ax_uni.axhline(0, color="#c9ced6", lw=1, ls="--")
    P = uni["path"]
    ax_uni.set_xlim(-0.5, 12.5)
    ax_uni.set_ylim(-2.5, 2.5)
    ax_uni.set_aspect("equal")
    ax_uni.set_title("unicycle MPC past two obstacles\n(dotted: inflated by the robot's radius)", fontsize=9)
    trail, = ax_uni.plot([], [], color="#2a9d6f", lw=2)
    plan, = ax_uni.plot([], [], color="#d9822b", lw=1.5, marker=".", ms=3)
    robot = plt.Circle((0, 0), ROBOT_R, color="#2a9d6f", alpha=0.6)
    ax_uni.add_patch(robot)

    nf = max(len(U), len(P) - 1)

    def pose(s):
        x, th = s[0], s[2]
        return [x - 0.12, x + 0.12], [0, 0], [x, x + LP * math.sin(th)], [0, LP * math.cos(th)]

    def update(k):
        i = min(k, len(S) - 1)
        cx, cy, px, py = pose(S[i])
        cart_m.set_data(cx, cy)
        pole_m.set_data(px, py)
        j = min(k, len(Sl) - 1)
        cx, cy, px, py = pose(Sl[j])
        cart_l.set_data(cx, cy)
        pole_l.set_data(px, py)
        pl = plans[min(k, len(plans) - 1)]
        for g, h in zip(ghosts, range(4, 30, 5)):
            _, _, px, py = pose(pl[h])
            g.set_data(px, py)
        cur.set_xdata([min(k, len(U) - 1) * DT] * 2)
        q = min(k, len(P) - 1)
        trail.set_data(P[:q + 1, 0], P[:q + 1, 1])
        robot.center = (P[q, 0], P[q, 1])
        pq = uni["plans"][min(q, len(uni["plans"]) - 1)]
        plan.set_data(pq[:, 0], pq[:, 1])
        return []

    anim = FuncAnimation(fig, update, frames=nf + 10, interval=60, blit=False, repeat=not args.save)
    fig.tight_layout()
    if args.save:
        anim.save(args.save, writer="pillow", fps=16)
        print(f"saved {args.save}")
    else:
        plt.show()
    return anim


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--headless", action="store_true", help="print the tables and run the checks; no animation")
    p.add_argument("--save", metavar="FILE", help="save the animation (e.g. mpc.gif)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        animate(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
