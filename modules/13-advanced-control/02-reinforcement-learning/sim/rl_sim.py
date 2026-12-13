"""Lesson 13.2 simulation: reinforcement learning for robot control.

A torque-limited pendulum that must swing itself up, and the cart-pole of Lessons 6.2 and 13.1. Six acts, printed
as tables, then an animation.

  1. Value iteration: the optimal swing-up from a known model on a grid, at three resolutions.
  2. Q-learning: the same task with no model, only experience; where the episodes start and how the reward is
     shaped decide whether it learns at all.
  3. Policy search on the cart-pole: random search and REINFORCE learn a linear feedback, against LQR.
  4. Reward hacking: leave the cart's position out of the reward and see what the learner does with the freedom.
  5. Domain randomization: train on one pole, or on many, and test on poles it has never seen.
  6. What it cost: the experience each method used.

Run:
    python rl_sim.py               # tables, then the animation
    python rl_sim.py --headless    # tables and checks only
    python rl_sim.py --save rl.gif
    python rl_sim.py --seed 2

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


def interp_weights(x, lows, highs, counts):
    x = np.atleast_2d(np.asarray(x, float))
    M, d = x.shape
    step = (highs - lows) / (counts - 1)
    g = (np.clip(x, lows, highs) - lows) / step
    i0 = np.minimum(np.floor(g).astype(int), counts - 2)
    fr = g - i0
    idx = np.zeros((M, 2 ** d), int)
    w = np.ones((M, 2 ** d))
    strides = np.array([int(np.prod(counts[i + 1:])) for i in range(d)])
    for k in range(2 ** d):
        for i in range(d):
            up = (k >> i) & 1
            idx[:, k] += (i0[:, i] + up) * strides[i]
            w[:, k] *= fr[:, i] if up else 1 - fr[:, i]
    return idx, w


def grid_index(x, lows, highs, counts):
    x = np.atleast_2d(np.asarray(x, float))
    step = (highs - lows) / (counts - 1)
    i = np.clip(np.rint((np.clip(x, lows, highs) - lows) / step).astype(int), 0, counts - 1)
    strides = np.array([int(np.prod(counts[j + 1:])) for j in range(len(counts))])
    return i @ strides


def bellman_backup(next_idx, weights, R, V, gamma):
    return R + gamma * np.sum(weights * V[next_idx], axis=2)


def value_iteration(next_idx, weights, R, gamma, tol=1e-6, max_iter=10000):
    V = np.zeros(R.shape[0])
    for it in range(1, max_iter + 1):
        Vn = bellman_backup(next_idx, weights, R, V, gamma).max(axis=1)
        done = np.max(np.abs(Vn - V)) < tol
        V = Vn
        if done:
            break
    return V, bellman_backup(next_idx, weights, R, V, gamma).argmax(axis=1), it


def epsilon_greedy(Q_rows, eps, rng):
    M, A = Q_rows.shape
    return np.where(rng.random(M) < eps, rng.integers(0, A, M), Q_rows.argmax(axis=1))


def q_learning_update(Q, s, a, r, s2, done, alpha, gamma):
    target = r + gamma * np.where(done, 0.0, Q[s2].max(axis=1))
    td = target - Q[s, a]
    np.add.at(Q, (s, a), alpha * td)
    return td


def returns_to_go(rewards, gamma):
    G = np.zeros_like(rewards)
    acc = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        acc = rewards[t] + gamma * acc
        G[t] = acc
    return G


def gaussian_logprob_grad(theta, X, U, sigma):
    return ((U - X @ theta) / sigma ** 2)[:, None] * X


def reinforce_gradient(Xs, Us, Rs, theta, sigma, gamma, baseline=True):
    E, T, n = Xs.shape
    # returns-to-go for all episodes at once (the same recursion, vectorized over episodes)
    G = np.zeros_like(Rs)
    acc = np.zeros(E)
    for t in range(T - 1, -1, -1):
        acc = Rs[:, t] + gamma * acc
        G[:, t] = acc
    if baseline:
        G = G - G.mean(axis=0)
    score = ((Us - np.einsum("etn,n->et", Xs, theta)) / sigma ** 2)[:, :, None] * Xs
    return np.einsum("etn,et->n", score, G) / E


def ars_update(theta, deltas, r_plus, r_minus, alpha, top_b):
    keep = np.argsort(-np.maximum(r_plus, r_minus))[:top_b]
    sR = np.std(np.concatenate([r_plus[keep], r_minus[keep]]))
    if sR == 0:
        return theta.copy()
    return theta + alpha / (top_b * sR) * ((r_plus[keep] - r_minus[keep]) @ deltas[keep])


# ==========================================================================
# The pendulum: theta from upright (hanging is +-pi), torque limited below m g l, so it must swing

PG, PL, PM, PB = 9.81, 1.0, 1.0, 0.1
TAU_MAX, PDT, WMAX = 3.0, 0.05, 8.0
P_LOWS, P_HIGHS = np.array([-math.pi, -WMAX]), np.array([math.pi, WMAX])


def pend_step(th, w, u):
    h = PDT / 4

    def f(t, ww):
        return ww, (PG / PL) * np.sin(t) - PB * ww + u / (PM * PL * PL)

    for _ in range(4):
        k1 = f(th, w)
        k2 = f(th + h / 2 * k1[0], w + h / 2 * k1[1])
        k3 = f(th + h / 2 * k2[0], w + h / 2 * k2[1])
        k4 = f(th + h * k3[0], w + h * k3[1])
        th = th + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        w = w + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    return (th + math.pi) % (2 * math.pi) - math.pi, np.clip(w, -WMAX, WMAX)


def pend_reward(th, w, u, kind):
    if kind == "shaped":
        return -(th ** 2 + 0.1 * w ** 2 + 0.01 * u ** 2) * PDT
    return ((np.abs(th) < 0.25) & (np.abs(w) < 1.5)).astype(float)      # sparse: 1 near upright and slow, else 0


def pend_model(n, acts, kind):
    """The tabular model on an n x n grid: next_idx, weights, R (exercise 1 turns each step into grid weights)."""
    counts = np.array([n, n])
    g0, g1 = np.meshgrid(np.linspace(-math.pi, math.pi, n), np.linspace(-WMAX, WMAX, n), indexing="ij")
    th, w = g0.ravel(), g1.ravel()
    nxt = np.zeros((n * n, len(acts), 4), int)
    W = np.zeros((n * n, len(acts), 4))
    R = np.zeros((n * n, len(acts)))
    for a, u in enumerate(acts):
        t2, w2 = pend_step(th, w, u)
        nxt[:, a], W[:, a] = interp_weights(np.column_stack([t2, w2]), P_LOWS, P_HIGHS, counts)
        R[:, a] = pend_reward(th, w, u, kind)
    return nxt, W, R, counts


def swing(choose, T=10.0):
    """Run the true pendulum from hanging (slightly off) with action rule choose(th, w) -> torque.
    Returns (time it got upright and stayed, trajectory)."""
    th, w = np.array([math.pi - 0.01]), np.array([0.0])
    up, traj = None, [(th[0], w[0], 0.0)]
    for k in range(int(round(T / PDT))):
        u = choose(th, w)
        th, w = pend_step(th, w, u)
        traj.append((th[0], w[0], float(u)))
        if abs(th[0]) < 0.1 and abs(w[0]) < 0.5:
            up = (k + 1) * PDT if up is None else up
        elif abs(th[0]) > 0.3:
            up = None
    return up, np.array(traj)


def vi_chooser(V, counts, acts, gamma, kind):
    """Greedy one-step lookahead on the interpolated value: the action maximizing r + gamma V(next)."""
    def choose(th, w):
        best, bu = -np.inf, 0.0
        for u in acts:
            t2, w2 = pend_step(th, w, u)
            idx, ww = interp_weights(np.column_stack([t2, w2]), P_LOWS, P_HIGHS, counts)
            q = pend_reward(th, w, u, kind)[0] + gamma * float((ww * V[idx]).sum())
            if q > best:
                best, bu = q, u
        return bu
    return choose


def q_learn(kind, starts, rng, n=41, acts=(-3.0, 0.0, 3.0), E=128, batches=100, eps=0.1, alpha=0.2, gamma=0.99,
            eval_every=10):
    counts = np.array([n, n])
    Q = np.zeros((n * n, len(acts)))
    acts = np.array(acts)
    curve = []
    for b in range(batches):
        if starts == "hanging":
            th = (math.pi + rng.normal(0, 0.05, E) + math.pi) % (2 * math.pi) - math.pi
            w = rng.normal(0, 0.05, E)
        else:
            th, w = rng.uniform(-math.pi, math.pi, E), rng.uniform(-WMAX, WMAX, E)
        s = grid_index(np.column_stack([th, w]), P_LOWS, P_HIGHS, counts)
        for k in range(200):
            a = epsilon_greedy(Q[s], eps, rng)
            u = acts[a]
            r = pend_reward(th, w, u, kind)
            th, w = pend_step(th, w, u)
            s2 = grid_index(np.column_stack([th, w]), P_LOWS, P_HIGHS, counts)
            q_learning_update(Q, s, a, r, s2, np.zeros(E, bool), alpha, gamma)
            s = s2
        if (b + 1) % eval_every == 0:
            up, _ = swing(lambda t_, w_: acts[Q[grid_index(np.column_stack([t_, w_]), P_LOWS, P_HIGHS, counts)].argmax(1)][0])
            curve.append(((b + 1) * E, up))
    return Q, curve


# ==========================================================================
# The cart-pole (Lessons 6.2 and 13.1), vectorized over many rollouts at once

MC, BF, G0, CDT, UMAX = 1.0, 0.1, 9.81, 0.05, 20.0
Q_W = np.array([1.0, 0.0, 10.0, 0.0])
R_W = 0.1
T_EP = 100                                    # 5 s episodes


def cp_f(X, u, m, l):
    x, xd, th, thd = X.T
    c, sn = np.cos(th), np.sin(th)
    a11, a12, a22 = MC + m, m * l * c, m * l * l
    r1 = u - BF * xd + m * l * thd ** 2 * sn
    r2 = m * G0 * l * sn
    det = a11 * a22 - a12 * a12
    return np.column_stack([xd, (a22 * r1 - a12 * r2) / det, thd, (a11 * r2 - a12 * r1) / det])


def cp_step(X, u, m, l):
    h = CDT / 5
    for _ in range(5):
        k1 = cp_f(X, u, m, l)
        k2 = cp_f(X + h / 2 * k1, u, m, l)
        k3 = cp_f(X + h / 2 * k2, u, m, l)
        k4 = cp_f(X + h * k3, u, m, l)
        X = X + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return X


def rollouts(thetas, X0, m=0.2, l=0.5, sigma=0.0, rng=None, T=T_EP, qw=Q_W, record=False):
    """Run len(X0) episodes at once, each with its own linear policy u = theta . x (+ sigma noise), clipped to
    +-UMAX. Reward per step -(x'Qx + R u^2) dt; once the pole passes 45 deg or the cart 2.4 m, the episode is over
    and every remaining step pays -1. Returns the total rewards (and the states, actions, rewards if record)."""
    E = len(X0)
    X = X0.copy()
    m, l = np.broadcast_to(m, (E,)), np.broadcast_to(l, (E,))
    alive = np.ones(E, bool)
    tot = np.zeros(E)
    Xs, Us, Rs = [], [], []
    for k in range(T):
        u = np.sum(thetas * X, 1) + (sigma * rng.normal(size=E) if sigma > 0 else 0.0)
        uc = np.clip(u, -UMAX, UMAX)
        r = np.where(alive, -(X ** 2 @ qw + R_W * uc ** 2) * CDT, -1.0)
        if record:
            Xs.append(X.copy()); Us.append(u); Rs.append(r)
        tot += r
        X = np.where(alive[:, None], cp_step(X, uc, m, l), X)
        alive &= (np.abs(X[:, 2]) < math.pi / 4) & (np.abs(X[:, 0]) < 2.4)
    if record:
        return tot, np.stack(Xs, 1), np.stack(Us, 1), np.stack(Rs, 1)
    return tot


def cp_starts(E, rng):
    return np.column_stack([rng.uniform(-0.3, 0.3, E), np.zeros(E), rng.uniform(-0.17, 0.17, E), np.zeros(E)])


def lqr_theta(m=0.2, l=0.5, qw=Q_W):
    """LQR for the same cost on the linearized, sampled model: the policy theta = -K."""
    eps = 1e-6
    Ac, Bc = np.zeros((4, 4)), np.zeros((4, 1))
    z = np.zeros((1, 4))
    for j in range(4):
        d = z.copy(); d[0, j] = eps
        Ac[:, j] = (cp_f(d, 0.0, m, l)[0] - cp_f(-d, 0.0, m, l)[0]) / (2 * eps)
    Bc[:, 0] = (cp_f(z, eps, m, l)[0] - cp_f(z, -eps, m, l)[0]) / (2 * eps)
    M = np.zeros((5, 5))
    M[:4, :4], M[:4, 4:] = Ac * CDT, Bc * CDT
    E, term = np.eye(5), np.eye(5)
    for j in range(1, 20):
        term = term @ M / j
        E = E + term
    A, B = E[:4, :4], E[:4, 4:]
    Q, R = np.diag(qw * CDT), np.array([[R_W * CDT]])
    P = Q.copy()
    for _ in range(20000):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        Pn = Q + A.T @ P @ (A - B @ K)
        if np.max(np.abs(Pn - P)) < 1e-12:
            break
        P = Pn
    return -K[0]


def train_ars(rng, iters=100, N=8, top_b=4, nu=2.0, alpha=1.0, qw=Q_W, rand_dyn=False, evaluate=None, every=25):
    th = np.zeros(4)
    curve, used = [], 0
    for it in range(iters):
        d = rng.normal(size=(N, 4))
        X0 = cp_starts(N, rng)
        if rand_dyn:
            m, l = rng.uniform(0.1, 0.6, N), rng.uniform(0.3, 0.8, N)
        else:
            m, l = np.full(N, 0.2), np.full(N, 0.5)
        tot = rollouts(np.vstack([th + nu * d, th - nu * d]), np.vstack([X0, X0]), np.concatenate([m, m]),
                       np.concatenate([l, l]), qw=qw)
        used += 2 * N
        th = ars_update(th, d, tot[:N], tot[N:], alpha, top_b)
        if evaluate is not None and (it + 1) % every == 0:
            curve.append((used, evaluate(th)))
    return th, curve


def train_reinforce(rng, iters=150, E=16, sigma=4.0, lr=1.0, baseline=True, evaluate=None, every=25):
    th = np.zeros(4)
    m1, v1 = np.zeros(4), np.zeros(4)
    curve, used = [], 0
    for it in range(iters):
        _, Xs, Us, Rs = rollouts(np.tile(th, (E, 1)), cp_starts(E, rng), sigma=sigma, rng=rng, record=True)
        used += E
        g = reinforce_gradient(Xs, Us, Rs, th, sigma, 0.99, baseline)
        m1 = 0.9 * m1 + 0.1 * g                                    # Adam: a step size per parameter
        v1 = 0.999 * v1 + 0.001 * g * g
        th = th + lr * (m1 / (1 - 0.9 ** (it + 1))) / (np.sqrt(v1 / (1 - 0.999 ** (it + 1))) + 1e-8)
        if evaluate is not None and (it + 1) % every == 0:
            curve.append((used, evaluate(th)))
    return th, curve


def balance_run(theta, X0, T=20.0, m=0.2, l=0.5, push=0.0):
    """One long deterministic run (with an optional constant push, in N, like a slope): the trajectory."""
    X = np.atleast_2d(X0).astype(float)
    S = [X[0].copy()]
    for _ in range(int(round(T / CDT))):
        u = np.clip(np.sum(theta * X, 1), -UMAX, UMAX) + push
        X = cp_step(X, u, m, l)
        S.append(X[0].copy())
        if abs(X[0, 2]) > math.pi / 2:
            break
    return np.array(S)


# ==========================================================================


def run_all(args):
    T0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    out = {}
    print("Lesson 13.2: reinforcement learning for robot control")

    # ---------------------------------------------------------------- act 1
    print(f"\n1. value iteration: swing a pendulum up (1 kg, 1 m) with at most {TAU_MAX:g} N m, a third of what holding it")
    print(f"   out sideways takes ({PM * PG * PL:.1f} N m), so it has to pump. Known model on a grid, gamma = 0.99,"
          " 5 torques")
    print("   grid        reward   states    sweeps   time     swing-up from hanging (one-step lookahead on V)")
    acts5 = [-3.0, -1.5, 0.0, 1.5, 3.0]
    a1 = []
    for n, kind in ((21, "shaped"), (41, "shaped"), (81, "shaped"), (41, "sparse")):
        t0 = time.perf_counter()
        nxt, W, R, counts = pend_model(n, acts5, kind)
        V, pi, it = value_iteration(nxt, W, R, 0.99, tol=1e-5)
        dt = time.perf_counter() - t0
        up, traj = swing(vi_chooser(V, counts, acts5, 0.99, kind))
        a1.append((n, kind, n * n, it, dt, up, abs(traj[-1, 0])))
        print(f"   {n:3d} x {n:<3d}   {kind:6s}   {n * n:5d}    {it:5d}   {dt:4.1f} s    "
              + (f"upright after {up:.2f} s" if up is not None else f"never settles (ends {math.degrees(abs(traj[-1, 0])):.0f} deg off)"))
        if n == 81:
            out["vi"] = (V, counts, traj)
    print("   the shaped reward (minus the squared angle) and the sparse one (1 near the top, 0 elsewhere) give the same")
    print("   behaviour: with a model, value iteration propagates even a rare reward back to every state. The grid has to")
    print("   be fine enough to hold the pendulum near the top")
    out["act1"] = a1

    # ---------------------------------------------------------------- act 2
    print("\n2. Q-learning: no model, only experience. 41 x 41 grid (nearest node), 3 torques, 128 pendulums at a time,")
    print("   10 s episodes, epsilon = 0.1, alpha = 0.2. The greedy policy is tried from hanging every 1280 episodes")
    print("   reward    episodes start   first swing-up after   tests passed   last test       (12 800 episodes, 2.6 million steps)")
    a2 = {}
    for kind in ("shaped", "sparse"):
        for starts in ("hanging", "anywhere"):
            t0 = time.perf_counter()
            Q, curve = q_learn(kind, starts, rng)
            first = next((ep for ep, up in curve if up is not None), None)
            passed = sum(up is not None for _, up in curve)
            a2[(kind, starts)] = (first, curve[-1][1], curve, time.perf_counter() - t0, passed)
            print(f"   {kind:6s}    {'hanging down' if starts == 'hanging' else 'anywhere':12s}     "
                  f"{(str(first) + ' episodes') if first else 'never':18s}     {passed:2d} of {len(curve)}       "
                  + (f"upright at {curve[-1][1]:.1f} s" if curve[-1][1] is not None else "failed"))
            if kind == "shaped" and starts == "hanging":
                out["qcurve"] = curve
    print("   from hanging, a sparse reward is never seen: the random flailing of epsilon-greedy almost never reaches the")
    print("   top, so there is nothing to learn from. Shaping the reward gives a signal everywhere."
          + (" Starting episodes anywhere puts" if a2[("sparse", "anywhere")][0] else " Starting episodes anywhere puts"))
    print("   some next to the reward" + (", and the sparse version learns too." if a2[("sparse", "anywhere")][0]
                                        else ", but within this budget even that wasn't enough.")
          + " Learning is unsteady: a policy that")
    print("   passed one test can fail the next, because every update to one state's values changes the greedy choice")
    print("   along the whole swing")
    out["act2"] = a2

    # ---------------------------------------------------------------- act 3
    th_lqr = lqr_theta()
    Xe = cp_starts(200, np.random.default_rng(1000 + args.seed))
    evaluate = lambda th: float(rollouts(np.tile(th, (200, 1)), Xe).mean())
    J_lqr = evaluate(th_lqr)
    print("\n3. policy search on the cart-pole: learn u = theta . x from 5 s episodes starting up to 10 deg over;")
    print(f"   reward -(x'Qx + R u^2) dt with Lesson 6.2's Q and R, and -1 per step after a fall. LQR with the model scores"
          f" {J_lqr:.3f}")
    print("   method                         average return after:   400        800        1600       2400 episodes")
    a3 = {}
    for name, fn in (("random search (ARS)", lambda: train_ars(rng, iters=150, evaluate=evaluate)),
                     ("REINFORCE, with a baseline", lambda: train_reinforce(rng, baseline=True, evaluate=evaluate)),
                     ("REINFORCE, no baseline", lambda: train_reinforce(rng, baseline=False, evaluate=evaluate))):
        th, curve = fn()
        a3[name] = (th, curve)
        pts = {ep: J for ep, J in curve}
        print(f"   {name:30s}                      " + "   ".join(f"{pts.get(ep, float('nan')):8.3f}" for ep in (400, 800, 1600, 2400)))
    print(f"   {'LQR (from the model)':30s}                      {J_lqr:8.3f}   (no episodes)")
    print("   gains:            x        x-dot     theta    theta-dot")
    print(f"   LQR            {th_lqr[0]:7.2f}  {th_lqr[1]:7.2f}  {th_lqr[2]:7.2f}  {th_lqr[3]:7.2f}")
    for name, short in zip(a3, ("ARS", "REINFORCE, b", "REINFORCE")):
        t = a3[name][0]
        print(f"   {short:13s}  {t[0]:7.2f}  {t[1]:7.2f}  {t[2]:7.2f}  {t[3]:7.2f}" + ("   (no baseline: never learned)"
                                                                                       if "no baseline" in name and dict(a3[name][1])[2400] < 10 * J_lqr else ""))
    print("   both learners get close to LQR's score, with different gains: near the optimum the return is flat, and many")
    print("   gains balance about equally well. Subtracting a baseline from the returns cuts REINFORCE's noise")
    out["act3"] = (a3, J_lqr, th_lqr)

    # ---------------------------------------------------------------- act 4
    print("\n4. reward hacking: train the same way, but reward only the pole angle (Q = diag(0, 0, 10, 0))")
    th_hack, _ = train_ars(rng, iters=150, qw=np.array([0.0, 0.0, 10.0, 0.0]))
    th_full = a3["random search (ARS)"][0]
    print("   then run each policy for 20 s on a gentle slope (a constant 1 N push towards +x)")
    print("   reward              gains (x, x-dot, theta, theta-dot)        pole       cart ends at")
    a4 = {}
    for name, th in (("angle only", th_hack), ("angle and position", th_full)):
        S = balance_run(th, [0.0, 0.0, 0.0, 0.0], push=1.0)
        up = len(S) == int(round(20 / CDT)) + 1 and abs(S[-1, 2]) < math.radians(3)
        a4[name] = (th, float(S[-1, 0]), float(np.max(np.abs(S[:, 0]))), up, S)
        print(f"   {name:18s}  ({th[0]:6.2f}, {th[1]:6.2f}, {th[2]:6.2f}, {th[3]:6.2f})          "
              f"{'balanced' if up else 'fell':9s}  x = {S[-1, 0]:+.2f} m   "
              + (f"(-1 N / gain = {-1.0 / th[0]:+.2f} m)" if th[0] > 0 else "(negative gain: the cart runs away)"))
    print("   both keep the pole up. But rewarded only for the angle, the learner had no reason to care where the cart is:")
    print("   its gain on x is whatever the random search left behind, and on the slope the cart settles where that weak")
    print("   gain balances the push: to cancel 1 N the controller needs the cart displaced by 1 N / gain. The reward is the")
    print("   specification; what it leaves out, the learner is free to get wrong")
    out["act4"] = a4

    # ---------------------------------------------------------------- act 5
    print("\n5. domain randomization: train on the nominal pole (0.2 kg, 0.5 m), or on random poles (0.1-0.6 kg,")
    print("   0.3-0.8 m); test 200 starts on poles of other sizes. Share of episodes still balanced after 5 s")
    th_rand, _ = train_ars(rng, iters=150, rand_dyn=True)
    tests = [(0.2, 0.5), (0.6, 0.5), (1.0, 0.5), (0.2, 0.25), (0.2, 1.2), (1.0, 1.2)]
    print("   pole               " + "  ".join(f"{m:.1f} kg {l:.2f} m" for m, l in tests))
    a5 = {}
    Xt = cp_starts(200, np.random.default_rng(2000 + args.seed))
    for name, th in (("LQR (nominal)", th_lqr), ("ARS, nominal pole", th_full), ("ARS, randomized", th_rand)):
        row = []
        for m, l in tests:
            X = Xt.copy()
            tot, Xs, Us, Rs = rollouts(np.tile(th, (200, 1)), X, m, l, record=True)
            ok = np.all(Rs > -1.0 + 1e-12, axis=1)
            row.append(float(ok.mean()))
        a5[name] = (th, row)
        print(f"   {name:18s}" + "".join(f"     {100 * v:5.1f} %   " for v in row))
    print("   a learned policy is only as good as the worlds it was trained in: tuned to one pole, it fails on a shorter")
    print("   one. Training across many poles buys robustness to poles it never saw, the bet sim-to-real transfer makes")
    print("   on a real robot. (LQR, a gentle design from the model, happens to be robust to most of these too)")
    out["act5"] = (tests, a5)

    # ---------------------------------------------------------------- act 6
    print("\n6. what it cost (simulated experience)")
    first_q = a2[("shaped", "hanging")][0]
    ars_curve = a3["random search (ARS)"][1]
    near = next((ep for ep, J in ars_curve if J > 1.25 * J_lqr), None)
    rf_curve = a3["REINFORCE, with a baseline"][1]
    near_rf = next((ep for ep, J in rf_curve if J > 1.25 * J_lqr), None)
    print("   value iteration (swing-up)    a model; no experience")
    print(f"   Q-learning (swing-up)         {first_q} episodes before the first swing-up = {first_q * 10 / 3600:.1f} hours of swinging"
          if first_q else "   Q-learning (swing-up)         never, within 12 800 episodes")
    print("   LQR (balancing)               a model; no experience")
    for nm, ep in (("ARS", near), ("REINFORCE", near_rf)):
        print(f"   {nm + ' (balancing)':29s} " + (f"{ep} episodes to within 25 % of LQR = {ep * 5 / 3600:.1f} hours of balancing"
                                                  if ep else "not within 25 % of LQR in 2400 episodes"))
    print("   model-free learning pays for not knowing the model in experience: cheap in simulation, expensive on hardware")
    out["act6"] = (first_q, near, near_rf)
    print(f"\n(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        a1 = out["act1"]
        assert a1[0][5] is None and a1[1][5] is not None and a1[2][5] is not None and a1[3][5] is not None
        a2 = out["act2"]
        assert a2[("shaped", "hanging")][0] is not None and a2[("sparse", "hanging")][0] is None
        a3, J_lqr, _ = out["act3"]
        ars = dict(a3["random search (ARS)"][1])
        rb, rn = dict(a3["REINFORCE, with a baseline"][1]), dict(a3["REINFORCE, no baseline"][1])
        assert ars[2400] > 1.5 * J_lqr and rb[2400] > 1.5 * J_lqr and all(J <= J_lqr + 1e-9 for J in ars.values())
        assert rb[800] > rn[800]
        a4 = out["act4"]
        assert a4["angle only"][3] and a4["angle and position"][3]
        assert abs(a4["angle only"][1]) > 3 * abs(a4["angle and position"][1]) + 0.2
        tests, a5 = out["act5"]
        assert a5["ARS, randomized"][1][0] > 0.95 and sum(a5["ARS, randomized"][1]) >= sum(a5["ARS, nominal pole"][1])
        print("\nheadless checks passed")
    return out


def animate(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    V, counts, traj = out["vi"]
    a3, J_lqr, _ = out["act3"]
    S_hack, S_full = out["act4"]["angle only"][4], out["act4"]["angle and position"][4]
    fig = plt.figure(figsize=(15, 5.4))
    fig.suptitle("Lesson 13.2: reinforcement learning for robot control", fontweight="bold")
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1])
    ax_v = fig.add_subplot(gs[:, 0])
    ax_p = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_cp = fig.add_subplot(gs[:, 2])

    n = counts[0]
    ax_v.imshow(V.reshape(n, n).T, origin="lower", extent=[-180, 180, -WMAX, WMAX], aspect="auto", cmap="viridis")
    ax_v.set_xlabel("angle from upright (deg)")
    ax_v.set_ylabel("angular velocity (rad/s)")
    ax_v.set_title("value iteration: V(angle, speed), bright = good,\nand the swing-up it produces", fontsize=9)
    path_v, = ax_v.plot([], [], color="#ffffff", lw=1.2)
    dot_v, = ax_v.plot([], [], "o", color="#d1242f", ms=6)

    ax_p.set_xlim(-1.3, 1.3)
    ax_p.set_ylim(-1.3, 1.3)
    ax_p.set_aspect("equal")
    ax_p.set_xticks([]); ax_p.set_yticks([])
    ax_p.set_title("the pendulum (torque <= 3 N m)", fontsize=9)
    rod, = ax_p.plot([], [], color="#2457d6", lw=3, marker="o", markevery=[1], ms=10)

    for name, col in (("random search (ARS)", "#2457d6"), ("REINFORCE, with a baseline", "#2a9d6f"), ("REINFORCE, no baseline", "#9aa2ad")):
        c = a3[name][1]
        ax_c.plot([e for e, _ in c], [-J for _, J in c], marker="o", ms=3, color=col, label=name)
    ax_c.axhline(-J_lqr, color="#d1242f", ls="--", lw=1, label="LQR (knows the model)")
    ax_c.set_yscale("log")
    ax_c.set_xlabel("episodes")
    ax_c.set_ylabel("cost (minus return)")
    ax_c.legend(fontsize=7)
    ax_c.set_title("learning to balance the cart-pole", fontsize=9)

    ax_cp.set_xlim(-3, 3)
    ax_cp.set_ylim(-0.3, 1.6)
    ax_cp.set_aspect("equal")
    ax_cp.set_title("reward hacking, 20 s: pole angle only (red)\nagainst angle and cart position (blue)", fontsize=9)
    ax_cp.axhline(0.55, color="#c9ced6", lw=1)
    ax_cp.axhline(-0.05, color="#c9ced6", lw=1)
    carts = []
    for col, y0 in (("#d1242f", 0.6), ("#2457d6", 0.0)):
        cart, = ax_cp.plot([], [], color=col, lw=8, solid_capstyle="butt")
        pole, = ax_cp.plot([], [], color=col, lw=3)
        carts.append((cart, pole, y0))

    nf = max(len(traj), len(S_hack), len(S_full))

    def update(k):
        i = min(k, len(traj) - 1)
        a_deg, w_ = np.degrees(traj[:i + 1, 0]), traj[:i + 1, 1].copy()
        jumps = np.nonzero(np.abs(np.diff(a_deg)) > 180)[0] + 1          # break the line where the angle wraps round
        path_v.set_data(np.insert(a_deg, jumps, np.nan), np.insert(w_, jumps, np.nan))
        dot_v.set_data([math.degrees(traj[i, 0])], [traj[i, 1]])
        th = traj[i, 0]
        rod.set_data([0, math.sin(th)], [0, math.cos(th)])
        for (cart, pole, y0), S in zip(carts, (S_hack, S_full)):
            j = min(k, len(S) - 1)
            x, a = S[j, 0], S[j, 2]
            cart.set_data([x - 0.2, x + 0.2], [y0, y0])
            pole.set_data([x, x + 0.5 * math.sin(a)], [y0, y0 + 0.5 * math.cos(a)])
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
    p.add_argument("--save", metavar="FILE", help="save the animation (e.g. rl.gif)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        animate(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
