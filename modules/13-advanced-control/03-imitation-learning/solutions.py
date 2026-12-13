"""Lesson 13.3 reference solutions: imitation learning.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* The road-following robot is a unicycle (Lesson 8.1) at constant speed v, steered by its turn rate omega. The
  road is a dense polyline; e is the robot's lateral offset from it (positive to the left) and psi its heading
  error.
* A demonstration is a list of (state, expert action) pairs. A learned policy maps features of the state to an
  action. Arrays of states are (N, d); of actions (N,) or (N, m).
* The cart-pole model and LQR come from Lessons 6.2 and 13.1: x_{k+1} = A x_k + B u_k, u = -K x.
"""

from __future__ import annotations

import numpy as np



# ==========================================================================
# Given helper
def dlqr(A, B, Q, R, tol=1e-11, max_iter=100000):
    """The discrete LQR gain K (u = -K x) and Riccati matrix P (Lesson 6.2)."""
    A, B = np.asarray(A, float), np.asarray(B, float).reshape(len(A), -1)
    Q, R = np.atleast_2d(np.asarray(Q, float)), np.atleast_2d(np.asarray(R, float))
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


# ==========================================================================
# 1. Where the robot is relative to the road
def frenet_errors(p, heading, path, path_heading):
    """For robots at positions p (N, 2) with headings (N,), and a road given as a dense polyline path (M, 2) with its
    tangent directions path_heading (M,): the index i of the nearest path point, the lateral offset
    e = (p - path[i]) . n_i with n_i = (-sin h_i, cos h_i) (positive to the left of the road), and the heading error
    psi = heading - h_i wrapped into [-pi, pi). Returns (e, psi, i)."""
    p = np.atleast_2d(np.asarray(p, float))
    path, ph = np.asarray(path, float), np.asarray(path_heading, float)
    d2 = ((p[:, None, :] - path[None, :, :]) ** 2).sum(-1)
    i = d2.argmin(axis=1)
    h = ph[i]
    e = (p[:, 0] - path[i, 0]) * -np.sin(h) + (p[:, 1] - path[i, 1]) * np.cos(h)
    psi = (np.atleast_1d(heading) - h + np.pi) % (2 * np.pi) - np.pi
    return e, psi, i


# --------------------------------------------------------------------------
# 2. The expert: a lane-keeping controller
def lane_keeping(e, psi, kappa, v, k_e, k_psi, w_max):
    """Turn rate for a unicycle at speed v: follow the road's curvature kappa (feed-forward v kappa) and correct the
    offset and heading errors:  omega = clip(v kappa - k_psi psi - k_e e, -w_max, w_max)."""
    return np.clip(v * np.asarray(kappa, float) - k_psi * np.asarray(psi, float) - k_e * np.asarray(e, float),
                   -w_max, w_max)


# --------------------------------------------------------------------------
# 3. Inputs for a learner
def scaled_inputs(columns, scales):
    """Stack the given 1D arrays as columns of an (N, d) array, each divided by its scale, so that every input has
    a similar range (one distance means the same in every direction of the feature space)."""
    return np.column_stack([np.asarray(c, float) / s for c, s in zip(columns, scales)])

# --------------------------------------------------------------------------
# 4. Features
def rbf_features(X, centers, width):
    """Gaussian radial basis functions, plus a constant: (N, M + 1) with column j < M equal to
    exp(-|x - c_j|^2 / (2 width^2)) and the last column 1."""
    X, C = np.atleast_2d(np.asarray(X, float)), np.asarray(centers, float)
    d2 = ((X[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    return np.column_stack([np.exp(-d2 / (2 * width ** 2)), np.ones(len(X))])


# --------------------------------------------------------------------------
# 5. Behaviour cloning is regression
def ridge_fit(Phi, Y, lam):
    """The weights W minimizing |Phi W - Y|^2 + lam |W|^2:  W = (Phi' Phi + lam I)^-1 Phi' Y."""
    Phi = np.asarray(Phi, float)
    return np.linalg.solve(Phi.T @ Phi + lam * np.eye(Phi.shape[1]), Phi.T @ np.asarray(Y, float))


# --------------------------------------------------------------------------
# 6. DAgger's roll-out policy
def mixed_action(u_expert, u_learner, beta, rng):
    """Per sample: the expert's action with probability beta, the learner's otherwise. DAgger rolls out this mixture
    (beta shrinking over the iterations) so that the states it visits come from the learner's own mistakes."""
    u_expert, u_learner = np.asarray(u_expert, float), np.asarray(u_learner, float)
    return np.where(rng.random(u_expert.shape) < beta, u_expert, u_learner)


# --------------------------------------------------------------------------
# 7. A policy that copies the nearest demonstration
def knn_policy(Xq, Xd, Ud, k=1):
    """For each query state (rows of Xq), the mean action of the k nearest demonstrated states (rows of Xd, actions
    Ud). With k = 1 it copies one demonstration and never averages two different ones."""
    Xq, Xd, Ud = np.atleast_2d(np.asarray(Xq, float)), np.asarray(Xd, float), np.asarray(Ud, float)
    d2 = ((Xq[:, None, :] - Xd[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d2, axis=1)[:, :k]
    return Ud[idx].mean(axis=1)


# --------------------------------------------------------------------------
# 8. Inverse optimal control: how far a cost is from explaining the expert
def gain_mismatch(log_q, K_star, A, B, R):
    """With Q = diag(exp(log_q)), the relative difference between the LQR gain for (A, B, Q, R) and the expert's:
    |K(Q) - K_star| / |K_star| (Frobenius norms)."""
    K, _ = dlqr(A, B, np.diag(np.exp(log_q)), R)
    return float(np.linalg.norm(K - K_star) / np.linalg.norm(K_star))


# --------------------------------------------------------------------------
# 9. Fitting the cost
def fit_cost_weights(K_star, A, B, R, log_q0, step=1.0, min_step=1e-3, max_evals=4000):
    """Find log_q minimizing gain_mismatch by coordinate search: try log_q[i] +- step for each i in turn and keep
    any change that lowers the mismatch; when a full pass over all i improves nothing, halve the step. Stop when the
    step falls below min_step (or after max_evals evaluations). R is fixed: the cost is only defined up to scale.
    Returns (log_q, mismatch)."""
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
    return q, best
