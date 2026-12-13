"""Lesson 13.2 exercises: reinforcement learning for robot control.

Fill in every function marked TODO, then run the tests:

    pytest modules/13-advanced-control/02-reinforcement-learning

4 uses 3; 8 uses 7's idea; 10 uses 8 and 9. The tests also use solutions.py to check results.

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
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. The nearest grid node
def grid_index(x, lows, highs, counts):
    """The flat index (M,) of the grid node nearest to each point of x (M, d), after clipping into the grid."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. One Bellman backup
def bellman_backup(next_idx, weights, R, V, gamma):
    """Q (S, A) with Q[s, a] = R[s, a] + gamma * sum_k weights[s, a, k] * V[next_idx[s, a, k]]."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Value iteration
def value_iteration(next_idx, weights, R, gamma, tol=1e-6, max_iter=10000):
    """Iterate V <- max_a Q(V) from V = 0 until max |V_new - V| < tol. Returns (V, policy, iterations), the policy
    being argmax_a Q for the final V."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Exploration
def epsilon_greedy(Q_rows, eps, rng):
    """Actions (M,) for the Q rows (M, A): with probability eps a uniformly random action, otherwise the greedy one
    (the first of any ties)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Learning from experience
def q_learning_update(Q, s, a, r, s2, done, alpha, gamma):
    """The Q-learning update for a batch of transitions (s, a, r, s2, done), in place:
        target = r + gamma * max_a' Q[s2, a']   (just r where done)
        Q[s, a] += alpha * (target - Q[s, a])
    All the temporal-difference errors are computed from Q before any update, and repeated (s, a) pairs add up.
    Returns the TD errors (target - Q[s, a])."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Returns
def discounted_return(rewards, gamma):
    """sum_t gamma^t r_t."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. Returns from every step on
def returns_to_go(rewards, gamma):
    """G (T,) with G_t = sum_{k >= t} gamma^(k - t) r_k, computed backwards: G_t = r_t + gamma G_{t+1}."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. The score function of a Gaussian policy
def gaussian_logprob_grad(theta, X, U, sigma):
    """For the policy u ~ Normal(theta . x, sigma^2): the gradient of log pi(u | x) with respect to theta, for each
    row of X (T, n) and entry of U (T,):  (u - theta . x) / sigma^2 * x.  Returns (T, n)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 10. REINFORCE
def reinforce_gradient(Xs, Us, Rs, theta, sigma, gamma, baseline=True):
    """The policy-gradient estimate from E episodes of equal length T: Xs (E, T, n) states, Us (E, T) actions,
    Rs (E, T) rewards.
        grad = mean over episodes of  sum_t  grad log pi(u_t | x_t) * (G_t - b_t)
    with G_t the returns-to-go and, if baseline, b_t the mean of G_t over the episodes (otherwise b_t = 0)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 11. Augmented random search
def ars_update(theta, deltas, r_plus, r_minus, alpha, top_b):
    """One step of augmented random search (Mania, Guy and Recht, 2018). The returns r_plus[i], r_minus[i] were
    measured with the policies theta +- nu * deltas[i]. Keep the top_b directions with the largest
    max(r_plus, r_minus), scale by sigma_R, the standard deviation of their 2 top_b returns, and step:
        theta + alpha / (top_b * sigma_R) * sum_i (r_plus[i] - r_minus[i]) * deltas[i]
    (If sigma_R is zero, return theta unchanged.)"""
    # TODO
    raise NotImplementedError
