"""Lesson 9.3 exercises: the Kalman filter.

Fill in every function marked TODO, then run the tests:

    pytest modules/09-state-estimation/03-kalman-filter

Exercise 4 uses 1 and 2; 8 and 9 use the same two steps.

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
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Update
def kf_update(x, P, z, H, R):
    """The measurement update. Innovation y = z − H x, its covariance S = H P Hᵀ + R, gain K = P Hᵀ S⁻¹,
    x⁺ = x + K y, and the covariance in Joseph form P⁺ = (I − K H) P (I − K H)ᵀ + K R Kᵀ (it stays symmetric
    and positive). Return (x⁺, P⁺, y, S)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. The constant-velocity model
def cv_model(dt, q):
    """One axis of a constant-velocity model, driven by white-noise acceleration of spectral density q
    (m²/s³). Return (F, Q) with F = [[1, dt], [0, 1]] and Q = q [[dt³/3, dt²/2], [dt²/2, dt]]."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. The whole filter
def run_kf(x0, P0, zs, F, Q, H, R):
    """Filter a sequence of measurements (no control input). For each z: predict, then update.
    Return (xs, Ps): arrays of shape (T, n) and (T, n, n), the estimates after each update."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Consistency: NEES
def nees(x_true, x_est, P):
    """The normalised estimation error squared, eᵀ P⁻¹ e with e = x_true − x_est. For a consistent filter it
    is χ²-distributed with n degrees of freedom: on average n."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Consistency: NIS
def nis(y, S):
    """The normalised innovation squared, yᵀ S⁻¹ y: computable without the truth. On average m."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. How far from average is too far?
def chi2_interval(dof, conf=0.95):
    """A two-sided confidence interval for a χ² variable with `dof` degrees of freedom, using the
    Wilson–Hilferty approximation χ²_p ≈ dof · (1 − 2/(9 dof) + z_p √(2/(9 dof)))³ with z = ±1.959964 for
    95 % (in general z_p is the standard normal quantile of (1 ± conf)/2). Return (low, high).
    To test the average NEES over N runs, use dof = N·n and divide both bounds by N."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. The steady state
def steady_state_gain(F, Q, H, R, iters=1000, tol=1e-12):
    """Iterate the Riccati recursion  P⁻ ← F P Fᵀ + Q,  K = P⁻Hᵀ(H P⁻Hᵀ + R)⁻¹,  P ← (I − K H) P⁻,
    starting from P = I, until P⁻ changes by less than tol (or iters run out). Return (K, P⁻): the gain and
    prediction covariance a time-invariant filter settles to."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Smoothing
def rts_smoother(xs, Ps, F, Q):
    """The Rauch–Tung–Striebel smoother: given the filtered estimates xs[k], Ps[k] (k = 0..T−1, from
    run_kf with the same F and Q), run backwards from the last one:
        P⁻ = F Ps[k] Fᵀ + Q,   C = Ps[k] Fᵀ (P⁻)⁻¹,
        xs_s[k] = xs[k] + C (xs_s[k+1] − F xs[k]),   Ps_s[k] = Ps[k] + C (Ps_s[k+1] − P⁻) Cᵀ.
    Return (xs_s, Ps_s). Each smoothed estimate uses ALL the measurements, before and after."""
    # TODO
    raise NotImplementedError
