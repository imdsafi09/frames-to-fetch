"""Lesson 9.4 exercises: the extended and unscented Kalman filters.

Fill in every function marked TODO, then run the tests:

    pytest modules/09-state-estimation/04-ekf-ukf

wrap, motion and measure are given. Exercise 4 uses 1; 5 uses 2; 7 uses 6; 8 uses 6 and 7.

Conventions
-----------
* The robot's state is x = (x, y, θ): Lesson 8.1's unicycle. The control is u = (v, ω).
* Motion (one step of dt):   x' = x + v dt cos θ,   y' = y + v dt sin θ,   θ' = θ + ω dt.
  The control is noisy: the real (v, ω) is the commanded one plus noise with covariance M (2×2).
* A landmark at (lx, ly) is measured as z = (range, bearing): range = √(dx² + dy²), bearing =
  atan2(dy, dx) − θ, with dx = lx − x, dy = ly − y, and noise covariance R (2×2).
* Angles (θ and bearings) are always wrapped to (−π, π] after any arithmetic on them.
"""

from __future__ import annotations

import math

import numpy as np


def wrap(a):
    """Wrap an angle (or array of angles) to (−π, π]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def motion(x, u, dt):
    """The unicycle step above (no noise)."""
    X, Y, th = x
    v, w = u
    return np.array([X + v * dt * math.cos(th), Y + v * dt * math.sin(th), float(wrap(th + w * dt))])


def measure(x, lm):
    """The range and bearing of landmark lm from state x (no noise)."""
    dx, dy = lm[0] - x[0], lm[1] - x[1]
    return np.array([math.hypot(dx, dy), float(wrap(math.atan2(dy, dx) - x[2]))])


# ==========================================================================
# 1. Motion Jacobians
def motion_jacobians(x, u, dt):
    """The Jacobians of the motion step: Fx = ∂f/∂x (3×3) and Fu = ∂f/∂u (3×2), at (x, u).
    Fx = [[1, 0, −v dt sin θ], [0, 1, v dt cos θ], [0, 0, 1]],  Fu = [[dt cos θ, 0], [dt sin θ, 0], [0, dt]]."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Measurement Jacobian
def measurement_jacobian(x, lm):
    """H = ∂h/∂x (2×3) for the range-bearing measurement, with q = dx² + dy², r = √q:
    H = [[−dx/r, −dy/r, 0], [dy/q, −dx/q, −1]]."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Checking Jacobians numerically
def numerical_jacobian(fn, x, eps=1e-6, angle_out=()):
    """Central differences: column j is (fn(x + eps e_j) − fn(x − eps e_j)) / (2 eps). Output components
    listed in angle_out are angles: wrap their differences before dividing."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. EKF prediction
def ekf_predict(x, P, u, dt, M):
    """x⁻ = f(x, u); P⁻ = Fx P Fxᵀ + Fu M Fuᵀ (the control noise mapped into the state). Return (x⁻, P⁻)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. EKF update
def ekf_update(x, P, z, lm, R):
    """The EKF update with one range-bearing measurement z of landmark lm: innovation y = z − h(x⁻) with
    its BEARING WRAPPED, S = H P Hᵀ + R, K = P Hᵀ S⁻¹, x⁺ = x + K y (θ wrapped), Joseph-form P⁺.
    Return (x⁺, P⁺, y, S)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Sigma points
def sigma_points(x, P, alpha=1.0, beta=2.0, kappa=0.0):
    """The scaled unscented transform's 2n+1 sigma points: λ = α²(n + κ) − n, L = cholesky((n + λ) P) (lower),
    X[0] = x, X[1..n] = x + L[:, i], X[n+1..2n] = x − L[:, i]. Weights: Wm[0] = λ/(n + λ),
    Wc[0] = Wm[0] + 1 − α² + β, all others 1/(2(n + λ)). Return (X of shape (2n+1, n), Wm, Wc)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. The unscented transform
def unscented_transform(X, Wm, Wc, fn, angles=()):
    """Push every sigma point through fn and recover the mean and covariance of the result:
    Y_i = fn(X_i); mean = Σ Wm_i Y_i, except for components listed in `angles`, whose mean is
    atan2(Σ Wm_i sin, Σ Wm_i cos); residuals d_i = Y_i − mean (angle components wrapped); cov = Σ Wc_i d_i d_iᵀ.
    Return (mean, cov, Y)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. UKF update
def ukf_update(x, P, z, lm, R, alpha=1.0, beta=2.0, kappa=0.0):
    """The UKF update: sigma points of (x, P); predicted measurements Z_i = h(X_i) and their unscented
    mean ẑ and covariance S (+ R), bearing as an angle; cross-covariance Pxz = Σ Wc_i (X_i − x)(Z_i − ẑ)ᵀ
    (θ and bearing residuals wrapped); K = Pxz S⁻¹; y = z − ẑ (bearing wrapped); x⁺ = x + K y (θ wrapped);
    P⁺ = P − K S Kᵀ. Return (x⁺, P⁺, y, S)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. The exact answer, for comparison
def polar_moments(r0, b0, sr, sb):
    """The exact mean and covariance of (r cos b, r sin b) when r ~ N(r0, sr²) and b ~ N(b0, sb²) are
    independent. Use E[cos b] = cos b0 e^{−sb²/2}, E[sin b] = sin b0 e^{−sb²/2}, E[r²] = r0² + sr²,
    E[cos² b] = ½(1 + cos 2b0 e^{−2sb²}), E[sin² b] = ½(1 − cos 2b0 e^{−2sb²}), E[sin b cos b] = ½ sin 2b0 e^{−2sb²}.
    Return (mean of length 2, 2×2 covariance)."""
    # TODO
    raise NotImplementedError
