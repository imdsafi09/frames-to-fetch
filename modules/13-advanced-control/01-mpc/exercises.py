"""Lesson 13.1 exercises: Model Predictive Control.

Fill in every function marked TODO, then run the tests:

    pytest modules/13-advanced-control/01-mpc

The helpers above exercise 1 (dlqr from Lesson 6.2, block_diag, unicycle_step) are given; you don't need to change them.
2 uses 1; 3 uses 2; 8 uses 2, 5, 6 and 7; 10 is the time-varying version of 1. The tests also use solutions.py to build problems.

Conventions
-----------
* A discrete-time linear model x_{k+1} = A x_k + B u_k, with n states and m inputs. (Lesson 6.2 shows how to get
  A, B from a continuous model with discretize.)
* Over a horizon of N steps the inputs are stacked as U = (u_0, ..., u_{N-1}) (length N m) and the predicted states
  as X = (x_1, ..., x_N) (length N n). The current state x_0 is measured, not decided.
* The MPC cost is  sum_{k=0}^{N-1} (x_k' Q x_k + u_k' R u_k) + x_N' P x_N,  with P the terminal weight.
* A quadratic program (QP) here is  minimize 1/2 z' H z + f' z  subject to  lo <= G z <= hi  (rows with lo = -inf
  or hi = +inf are one-sided; lo = hi is an equality).
* The unicycle has state (x, y, theta) and input (v, omega): forward speed and turn rate.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# Given helpers
def dlqr(A, B, Q, R, tol=1e-10, max_iter=100000):
    """The infinite-horizon discrete LQR gain K (u = -K x) and the Riccati matrix P (Lesson 6.2, exercise 9)."""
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


def block_diag(*mats):
    """A block-diagonal matrix from the given 2D blocks."""
    mats = [np.atleast_2d(np.asarray(M, float)) for M in mats]
    out = np.zeros((sum(M.shape[0] for M in mats), sum(M.shape[1] for M in mats)))
    r = c = 0
    for M in mats:
        out[r:r + M.shape[0], c:c + M.shape[1]] = M
        r, c = r + M.shape[0], c + M.shape[1]
    return out


def unicycle_step(s, u, dt):
    """One Euler step of the unicycle: s = (x, y, theta), u = (v, omega)."""
    x, y, th = s
    v, w = u
    return np.array([x + dt * v * np.cos(th), y + dt * v * np.sin(th), th + dt * w])


# ==========================================================================
# 1. Predicting the horizon
def prediction_matrices(A, B, N):
    """(Phi, Gamma) with X = Phi x_0 + Gamma U.

    Phi is (N n, n): its k-th block row is A^(k+1). Gamma is (N n, N m), block lower triangular: block (k, j) is
    A^(k-j) B for j <= k and zero above the diagonal."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. The cost as a quadratic in U
def mpc_cost_matrices(A, B, Q, R, P, N):
    """(H, F) with the MPC cost = 1/2 U' H U + (F x_0)' U + (terms without U).

    With Qbar = blockdiag(Q, ..., Q, P) (N blocks, the last one P, weighting x_1 ... x_N) and Rbar = blockdiag(R, ...):
        H = 2 (Gamma' Qbar Gamma + Rbar),   F = 2 Gamma' Qbar Phi."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. With no constraints, MPC is a linear feedback
def unconstrained_mpc_gain(A, B, Q, R, P, N):
    """The gain K_mpc (m, n) with u_0 = -K_mpc x_0 when nothing is constrained: U* = -H^-1 F x_0, and u_0 is its
    first m entries."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. The same answer by dynamic programming
def riccati_gains(A, B, Q, R, P, N):
    """The finite-horizon optimal gains [K_0, ..., K_{N-1}] (u_k = -K_k x_k), by the Riccati recursion backwards from
    P_N = P:
        K_k = (R + B' P_{k+1} B)^-1 B' P_{k+1} A,    P_k = Q + A' P_{k+1} (A - B K_k)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Box-constrained QP: accelerated projected gradient
def box_qp(H, f, lo, hi, z0=None, tol=1e-8, max_iter=5000):
    """minimize 1/2 z' H z + f' z  subject to  lo <= z <= hi, by FISTA: projected gradient steps of size 1/L
    (L = the largest eigenvalue of H) from an extrapolated point,
        z_new = clip(y - (H y + f) / L, lo, hi),   t_new = (1 + sqrt(1 + 4 t^2)) / 2,
        y = z_new + ((t - 1) / t_new) (z_new - z).
    Start from z0 (clipped) or zero, with y = z, t = 1. Stop when the projected-gradient residual of z_new,
    max |z_new - clip(z_new - (H z_new + f), lo, hi)|, is below tol: it is zero exactly at the minimum (a small step
    alone is not enough, because on a badly conditioned problem every step is small). Returns (z, iterations)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. General QP: ADMM (the method of the OSQP solver)
def qp_admm(H, f, G, lo, hi, rho=1.0, sigma=1e-6, alpha=1.6, eps=1e-6, max_iter=4000, z0=None, y0=None):
    """minimize 1/2 z' H z + f' z  subject to  lo <= G z <= hi. Returns (z, y, iterations, converged).

    Keep z, the copy w = G z (projected into [lo, hi]) and the multipliers y. Factor (or invert) once
    K = H + sigma I + rho G'G, then repeat:
        zt = K^-1 (sigma z - f + G' (rho w - y))
        wt = G zt
        z  = alpha zt + (1 - alpha) z
        wn = clip(alpha wt + (1 - alpha) w + y / rho, lo, hi)
        y  = y + rho (alpha wt + (1 - alpha) w - wn)
        w  = wn
    Stop when the primal residual max |G z - w| and the dual residual max |H z + f + G' y| are both below eps.
    z0, y0 warm-start the iteration (then w starts at clip(G z0, lo, hi))."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. State constraints become constraints on U
def state_constraints(Phi, Gam, x0, C, lo, hi):
    """Rows (G, lo_U, hi_U) expressing  lo <= C x_k <= hi  for k = 1 ... N  as  lo_U <= G U <= hi_U.

    C is (p, n); lo, hi have length p. With Cbar = blockdiag(C, ..., C):  G = Cbar Gamma, and the bounds are shifted
    by the free response:  lo_U = tile(lo) - Cbar Phi x0,  hi_U = tile(hi) - Cbar Phi x0."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. A full linear MPC step
def mpc_step(A, B, Q, R, P, N, x0, u_max, C=None, x_lo=None, x_hi=None, warm=None):
    """Solve one MPC problem and return (u_0, U, X, info).

    The inputs satisfy |u_k| <= u_max (elementwise). If C is given, the predicted states also satisfy
    x_lo <= C x_k <= x_hi. With no state constraints use box_qp; with them use qp_admm, with the input bounds as
    identity rows of G above the state rows. warm is an optional previous (U, y) to start from: for the box QP only U
    is used. X is the predicted (x_1 ... x_N) as an (N, n) array. info is a dict with 'iters' and 'converged' (box QP:
    always True)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Linearizing a nonlinear model along a trajectory
def unicycle_jacobians(s, u, dt):
    """(A, B, c) with  unicycle_step(s', u', dt) ~ A s' + B u' + c  near (s, u): the Jacobians of the Euler step and
    the offset c = unicycle_step(s, u, dt) - A s - B u that makes the approximation exact at (s, u)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 10. Prediction with a time-varying model
def ltv_prediction(As, Bs, cs):
    """(Phi, Gamma, w) with X = Phi x_0 + Gamma U + w for  x_{k+1} = A_k x_k + B_k u_k + c_k, k = 0 ... N-1.

    Block row k (the state x_{k+1}): Phi_k = A_k ... A_0;  Gamma block (k, j) = A_k ... A_{j+1} B_j for j <= k;
    w_k = sum_{j<=k} A_k ... A_{j+1} c_j. Build them step by step: each block row is A_k times the previous one,
    plus the new B_k (in column k) and c_k."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 11. A round obstacle as a half-plane
def obstacle_halfplane(p_bar, center, radius):
    """(a, b) with the linear constraint  a . p >= b  that keeps a point p outside the circle (center, radius)
    near the guess p_bar: a is the unit vector from the centre towards p_bar, and b = a . center + radius (the
    tangent line at the circle's point closest to p_bar). If p_bar is at the centre, use a = (1, 0)."""
    # TODO
    raise NotImplementedError
