"""Lesson 13.2 reference solutions: reinforcement learning for robot control.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* A Markov decision process (MDP) with S states and A actions, discounted by gamma in [0, 1).
* A tabular model is given in "sparse" form: from state s with action a, the next state is next_idx[s, a, k] with
  probability weights[s, a, k] (k = 0 ... K-1, the weights summing to 1), and the reward is R[s, a].
  A continuous system on a grid gets this form from interpolation weights (exercise 1).
* Grids: dimension i has counts[i] nodes evenly spaced from lows[i] to highs[i]. Nodes are numbered in C order
  (the last dimension fastest): flat = ((i_0 * counts[1]) + i_1) * counts[2] + ...
* A Q table is an (S, A) array. Batched functions take arrays of states, actions, rewards ... of equal length.
* A linear Gaussian policy acts u = theta . x + sigma * noise, with theta a vector of length n and x the state.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# 1. From a continuous state to grid nodes
def interp_weights(x, lows, highs, counts):
    """Multilinear interpolation on a grid. x is (M, d). Returns (idx, w), both (M, 2^d): the flat indices of the
    2^d corners of the cell containing each point, and their weights (non-negative, summing to 1), so that a value
    stored on the nodes is interpolated as sum_k w[:, k] * V[idx[:, k]].

    Points outside the grid are first clipped into it. Corner k uses, in dimension i, the upper node if bit i of k
    (counting from dimension 0 as the lowest bit) is set, the lower node otherwise."""
    x = np.atleast_2d(np.asarray(x, float))
    lows, highs, counts = np.asarray(lows, float), np.asarray(highs, float), np.asarray(counts)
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


# --------------------------------------------------------------------------
# 2. The nearest grid node
def grid_index(x, lows, highs, counts):
    """The flat index (M,) of the grid node nearest to each point of x (M, d), after clipping into the grid."""
    x = np.atleast_2d(np.asarray(x, float))
    lows, highs, counts = np.asarray(lows, float), np.asarray(highs, float), np.asarray(counts)
    step = (highs - lows) / (counts - 1)
    i = np.clip(np.rint((np.clip(x, lows, highs) - lows) / step).astype(int), 0, counts - 1)
    strides = np.array([int(np.prod(counts[j + 1:])) for j in range(len(counts))])
    return i @ strides


# --------------------------------------------------------------------------
# 3. One Bellman backup
def bellman_backup(next_idx, weights, R, V, gamma):
    """Q (S, A) with Q[s, a] = R[s, a] + gamma * sum_k weights[s, a, k] * V[next_idx[s, a, k]]."""
    return R + gamma * np.sum(weights * V[next_idx], axis=2)


# --------------------------------------------------------------------------
# 4. Value iteration
def value_iteration(next_idx, weights, R, gamma, tol=1e-6, max_iter=10000):
    """Iterate V <- max_a Q(V) from V = 0 until max |V_new - V| < tol. Returns (V, policy, iterations), the policy
    being argmax_a Q for the final V."""
    V = np.zeros(R.shape[0])
    for it in range(1, max_iter + 1):
        Q = bellman_backup(next_idx, weights, R, V, gamma)
        Vn = Q.max(axis=1)
        done = np.max(np.abs(Vn - V)) < tol
        V = Vn
        if done:
            break
    return V, bellman_backup(next_idx, weights, R, V, gamma).argmax(axis=1), it


# --------------------------------------------------------------------------
# 5. Exploration
def epsilon_greedy(Q_rows, eps, rng):
    """Actions (M,) for the Q rows (M, A): with probability eps a uniformly random action, otherwise the greedy one
    (the first of any ties)."""
    Q_rows = np.atleast_2d(Q_rows)
    M, A = Q_rows.shape
    greedy = Q_rows.argmax(axis=1)
    explore = rng.random(M) < eps
    return np.where(explore, rng.integers(0, A, M), greedy)


# --------------------------------------------------------------------------
# 6. Learning from experience
def q_learning_update(Q, s, a, r, s2, done, alpha, gamma):
    """The Q-learning update for a batch of transitions (s, a, r, s2, done), in place:
        target = r + gamma * max_a' Q[s2, a']   (just r where done)
        Q[s, a] += alpha * (target - Q[s, a])
    All the temporal-difference errors are computed from Q before any update, and repeated (s, a) pairs add up.
    Returns the TD errors (target - Q[s, a])."""
    s, a, s2 = np.asarray(s), np.asarray(a), np.asarray(s2)
    target = np.asarray(r, float) + gamma * np.where(done, 0.0, Q[s2].max(axis=1))
    td = target - Q[s, a]
    np.add.at(Q, (s, a), alpha * td)
    return td


# --------------------------------------------------------------------------
# 7. Returns
def discounted_return(rewards, gamma):
    """sum_t gamma^t r_t."""
    r = np.asarray(rewards, float)
    return float(np.sum(r * gamma ** np.arange(len(r))))


# --------------------------------------------------------------------------
# 8. Returns from every step on
def returns_to_go(rewards, gamma):
    """G (T,) with G_t = sum_{k >= t} gamma^(k - t) r_k, computed backwards: G_t = r_t + gamma G_{t+1}."""
    r = np.asarray(rewards, float)
    G = np.zeros_like(r)
    acc = 0.0
    for t in range(len(r) - 1, -1, -1):
        acc = r[t] + gamma * acc
        G[t] = acc
    return G


# --------------------------------------------------------------------------
# 9. The score function of a Gaussian policy
def gaussian_logprob_grad(theta, X, U, sigma):
    """For the policy u ~ Normal(theta . x, sigma^2): the gradient of log pi(u | x) with respect to theta, for each
    row of X (T, n) and entry of U (T,):  (u - theta . x) / sigma^2 * x.  Returns (T, n)."""
    X = np.atleast_2d(np.asarray(X, float))
    U = np.asarray(U, float).reshape(-1)
    return ((U - X @ theta) / sigma ** 2)[:, None] * X


# --------------------------------------------------------------------------
# 10. REINFORCE
def reinforce_gradient(Xs, Us, Rs, theta, sigma, gamma, baseline=True):
    """The policy-gradient estimate from E episodes of equal length T: Xs (E, T, n) states, Us (E, T) actions,
    Rs (E, T) rewards.
        grad = mean over episodes of  sum_t  grad log pi(u_t | x_t) * (G_t - b_t)
    with G_t the returns-to-go and, if baseline, b_t the mean of G_t over the episodes (otherwise b_t = 0)."""
    Xs, Us, Rs = np.asarray(Xs, float), np.asarray(Us, float), np.asarray(Rs, float)
    E, T, n = Xs.shape
    G = np.array([returns_to_go(Rs[e], gamma) for e in range(E)])
    if baseline:
        G = G - G.mean(axis=0)
    grad = np.zeros(n)
    for e in range(E):
        grad += (gaussian_logprob_grad(theta, Xs[e], Us[e], sigma) * G[e][:, None]).sum(axis=0)
    return grad / E


# --------------------------------------------------------------------------
# 11. Augmented random search
def ars_update(theta, deltas, r_plus, r_minus, alpha, top_b):
    """One step of augmented random search (Mania, Guy and Recht, 2018). The returns r_plus[i], r_minus[i] were
    measured with the policies theta +- nu * deltas[i]. Keep the top_b directions with the largest
    max(r_plus, r_minus), scale by sigma_R, the standard deviation of their 2 top_b returns, and step:
        theta + alpha / (top_b * sigma_R) * sum_i (r_plus[i] - r_minus[i]) * deltas[i]
    (If sigma_R is zero, return theta unchanged.)"""
    deltas, rp, rm = np.asarray(deltas, float), np.asarray(r_plus, float), np.asarray(r_minus, float)
    keep = np.argsort(-np.maximum(rp, rm))[:top_b]
    sR = np.std(np.concatenate([rp[keep], rm[keep]]))
    if sR == 0:
        return np.asarray(theta, float).copy()
    return np.asarray(theta, float) + alpha / (top_b * sR) * ((rp[keep] - rm[keep]) @ deltas[keep])
