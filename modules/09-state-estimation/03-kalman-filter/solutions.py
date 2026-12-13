"""Lesson 9.3 reference solutions: the Kalman filter.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* The system is linear with Gaussian noise:
      x[k+1] = F x[k] + B u[k] + w,   w ~ N(0, Q)      (motion model)
      z[k]   = H x[k] + v,            v ~ N(0, R)      (measurement model)
* States are 1D arrays of length n, covariances are (n, n) arrays, measurements are 1D arrays of length m.
* The constant-velocity model's state is (position, velocity) for one axis.
"""

from __future__ import annotations

import math

import numpy as np


# ==========================================================================
# 1. Prediction
def kf_predict(x, P, F, Q, B=None, u=None):
    """x⁻ = F x + B u (B u left out if B is None), P⁻ = F P Fᵀ + Q. Return (x⁻, P⁻)."""
    x = F @ np.asarray(x, float)
    if B is not None:
        x = x + B @ np.atleast_1d(u)
    return x, F @ P @ F.T + Q


# --------------------------------------------------------------------------
# 2. Update
def kf_update(x, P, z, H, R):
    """The measurement update. Innovation y = z − H x, its covariance S = H P Hᵀ + R, gain K = P Hᵀ S⁻¹,
    x⁺ = x + K y, and the covariance in Joseph form P⁺ = (I − K H) P (I − K H)ᵀ + K R Kᵀ (it stays symmetric
    and positive). Return (x⁺, P⁺, y, S)."""
    z = np.atleast_1d(z)
    y = z - H @ x
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    I_KH = np.eye(len(x)) - K @ H
    return x + K @ y, I_KH @ P @ I_KH.T + K @ R @ K.T, y, S


# --------------------------------------------------------------------------
# 3. The constant-velocity model
def cv_model(dt, q):
    """One axis of a constant-velocity model, driven by white-noise acceleration of spectral density q
    (m²/s³). Return (F, Q) with F = [[1, dt], [0, 1]] and Q = q [[dt³/3, dt²/2], [dt²/2, dt]]."""
    F = np.array([[1.0, dt], [0.0, 1.0]])
    Q = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    return F, Q


# --------------------------------------------------------------------------
# 4. The whole filter
def run_kf(x0, P0, zs, F, Q, H, R):
    """Filter a sequence of measurements (no control input). For each z: predict, then update.
    Return (xs, Ps): arrays of shape (T, n) and (T, n, n), the estimates after each update."""
    x, P = np.asarray(x0, float), np.asarray(P0, float)
    xs, Ps = [], []
    for z in zs:
        x, P = kf_predict(x, P, F, Q)
        x, P, _, _ = kf_update(x, P, z, H, R)
        xs.append(x); Ps.append(P)
    return np.array(xs), np.array(Ps)


# --------------------------------------------------------------------------
# 5. Consistency: NEES
def nees(x_true, x_est, P):
    """The normalised estimation error squared, eᵀ P⁻¹ e with e = x_true − x_est. For a consistent filter it
    is χ²-distributed with n degrees of freedom: on average n."""
    e = np.asarray(x_true, float) - np.asarray(x_est, float)
    return float(e @ np.linalg.solve(P, e))


# --------------------------------------------------------------------------
# 6. Consistency: NIS
def nis(y, S):
    """The normalised innovation squared, yᵀ S⁻¹ y: computable without the truth. On average m."""
    y = np.atleast_1d(y)
    return float(y @ np.linalg.solve(np.atleast_2d(S), y))


# --------------------------------------------------------------------------
# 7. How far from average is too far?
def chi2_interval(dof, conf=0.95):
    """A two-sided confidence interval for a χ² variable with `dof` degrees of freedom, using the
    Wilson–Hilferty approximation χ²_p ≈ dof · (1 − 2/(9 dof) + z_p √(2/(9 dof)))³ with z = ±1.959964 for
    95 % (in general z_p is the standard normal quantile of (1 ± conf)/2). Return (low, high).
    To test the average NEES over N runs, use dof = N·n and divide both bounds by N."""
    zq = {0.95: 1.959964, 0.99: 2.575829, 0.9: 1.644854}[conf]
    c = 2 / (9 * dof)
    return dof * (1 - c - zq * math.sqrt(c)) ** 3, dof * (1 - c + zq * math.sqrt(c)) ** 3


# --------------------------------------------------------------------------
# 8. The steady state
def steady_state_gain(F, Q, H, R, iters=1000, tol=1e-12):
    """Iterate the Riccati recursion  P⁻ ← F P Fᵀ + Q,  K = P⁻Hᵀ(H P⁻Hᵀ + R)⁻¹,  P ← (I − K H) P⁻,
    starting from P = I, until P⁻ changes by less than tol (or iters run out). Return (K, P⁻): the gain and
    prediction covariance a time-invariant filter settles to."""
    n = F.shape[0]
    P, Pm_old = np.eye(n), None
    for _ in range(iters):
        Pm = F @ P @ F.T + Q
        K = Pm @ H.T @ np.linalg.inv(H @ Pm @ H.T + R)
        P = (np.eye(n) - K @ H) @ Pm
        if Pm_old is not None and np.max(np.abs(Pm - Pm_old)) < tol:
            break
        Pm_old = Pm
    return K, Pm


# --------------------------------------------------------------------------
# 9. Smoothing
def rts_smoother(xs, Ps, F, Q):
    """The Rauch–Tung–Striebel smoother: given the filtered estimates xs[k], Ps[k] (k = 0..T−1, from
    run_kf with the same F and Q), run backwards from the last one:
        P⁻ = F Ps[k] Fᵀ + Q,   C = Ps[k] Fᵀ (P⁻)⁻¹,
        xs_s[k] = xs[k] + C (xs_s[k+1] − F xs[k]),   Ps_s[k] = Ps[k] + C (Ps_s[k+1] − P⁻) Cᵀ.
    Return (xs_s, Ps_s). Each smoothed estimate uses ALL the measurements, before and after."""
    xs, Ps = np.array(xs, float), np.array(Ps, float)
    xs_s, Ps_s = xs.copy(), Ps.copy()
    for k in range(len(xs) - 2, -1, -1):
        Pm = F @ Ps[k] @ F.T + Q
        C = Ps[k] @ F.T @ np.linalg.inv(Pm)
        xs_s[k] = xs[k] + C @ (xs_s[k + 1] - F @ xs[k])
        Ps_s[k] = Ps[k] + C @ (Ps_s[k + 1] - Pm) @ C.T
    return xs_s, Ps_s
