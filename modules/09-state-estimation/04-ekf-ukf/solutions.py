"""Lesson 9.4 reference solutions: the extended and unscented Kalman filters.

Try exercises.py yourself first. These are here so you can check your work.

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
    th = x[2]
    v = u[0]
    Fx = np.array([[1, 0, -v * dt * math.sin(th)], [0, 1, v * dt * math.cos(th)], [0, 0, 1.0]])
    Fu = np.array([[dt * math.cos(th), 0], [dt * math.sin(th), 0], [0, dt]])
    return Fx, Fu


# --------------------------------------------------------------------------
# 2. Measurement Jacobian
def measurement_jacobian(x, lm):
    """H = ∂h/∂x (2×3) for the range-bearing measurement, with q = dx² + dy², r = √q:
    H = [[−dx/r, −dy/r, 0], [dy/q, −dx/q, −1]]."""
    dx, dy = lm[0] - x[0], lm[1] - x[1]
    q = dx * dx + dy * dy
    r = math.sqrt(q)
    return np.array([[-dx / r, -dy / r, 0.0], [dy / q, -dx / q, -1.0]])


# --------------------------------------------------------------------------
# 3. Checking Jacobians numerically
def numerical_jacobian(fn, x, eps=1e-6, angle_out=()):
    """Central differences: column j is (fn(x + eps e_j) − fn(x − eps e_j)) / (2 eps). Output components
    listed in angle_out are angles: wrap their differences before dividing."""
    x = np.asarray(x, float)
    cols = []
    for j in range(len(x)):
        d = np.zeros_like(x); d[j] = eps
        diff = np.asarray(fn(x + d), float) - np.asarray(fn(x - d), float)
        for k in angle_out:
            diff[k] = wrap(diff[k])
        cols.append(diff / (2 * eps))
    return np.array(cols).T


# --------------------------------------------------------------------------
# 4. EKF prediction
def ekf_predict(x, P, u, dt, M):
    """x⁻ = f(x, u); P⁻ = Fx P Fxᵀ + Fu M Fuᵀ (the control noise mapped into the state). Return (x⁻, P⁻)."""
    Fx, Fu = motion_jacobians(x, u, dt)
    return motion(x, u, dt), Fx @ P @ Fx.T + Fu @ M @ Fu.T


# --------------------------------------------------------------------------
# 5. EKF update
def ekf_update(x, P, z, lm, R):
    """The EKF update with one range-bearing measurement z of landmark lm: innovation y = z − h(x⁻) with
    its BEARING WRAPPED, S = H P Hᵀ + R, K = P Hᵀ S⁻¹, x⁺ = x + K y (θ wrapped), Joseph-form P⁺.
    Return (x⁺, P⁺, y, S)."""
    H = measurement_jacobian(x, lm)
    y = np.asarray(z, float) - measure(x, lm)
    y[1] = wrap(y[1])
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    xn = x + K @ y
    xn[2] = wrap(xn[2])
    IKH = np.eye(3) - K @ H
    return xn, IKH @ P @ IKH.T + K @ R @ K.T, y, S


# --------------------------------------------------------------------------
# 6. Sigma points
def sigma_points(x, P, alpha=1.0, beta=2.0, kappa=0.0):
    """The scaled unscented transform's 2n+1 sigma points: λ = α²(n + κ) − n, L = cholesky((n + λ) P) (lower),
    X[0] = x, X[1..n] = x + L[:, i], X[n+1..2n] = x − L[:, i]. Weights: Wm[0] = λ/(n + λ),
    Wc[0] = Wm[0] + 1 − α² + β, all others 1/(2(n + λ)). Return (X of shape (2n+1, n), Wm, Wc)."""
    x = np.asarray(x, float)
    n = len(x)
    lam = alpha**2 * (n + kappa) - n
    L = np.linalg.cholesky((n + lam) * np.asarray(P, float))
    X = np.vstack([x, x + L.T, x - L.T])
    Wm = np.full(2 * n + 1, 1 / (2 * (n + lam)))
    Wc = Wm.copy()
    Wm[0] = lam / (n + lam)
    Wc[0] = Wm[0] + 1 - alpha**2 + beta
    return X, Wm, Wc


# --------------------------------------------------------------------------
# 7. The unscented transform
def unscented_transform(X, Wm, Wc, fn, angles=()):
    """Push every sigma point through fn and recover the mean and covariance of the result:
    Y_i = fn(X_i); mean = Σ Wm_i Y_i, except for components listed in `angles`, whose mean is
    atan2(Σ Wm_i sin, Σ Wm_i cos); residuals d_i = Y_i − mean (angle components wrapped); cov = Σ Wc_i d_i d_iᵀ.
    Return (mean, cov, Y)."""
    Y = np.array([np.atleast_1d(fn(xi)) for xi in X], float)
    mean = Wm @ Y
    for k in angles:
        mean[k] = math.atan2(Wm @ np.sin(Y[:, k]), Wm @ np.cos(Y[:, k]))
    D = Y - mean
    for k in angles:
        D[:, k] = wrap(D[:, k])
    return mean, (Wc[:, None] * D).T @ D, Y


# --------------------------------------------------------------------------
# 8. UKF update
def ukf_update(x, P, z, lm, R, alpha=1.0, beta=2.0, kappa=0.0):
    """The UKF update: sigma points of (x, P); predicted measurements Z_i = h(X_i) and their unscented
    mean ẑ and covariance S (+ R), bearing as an angle; cross-covariance Pxz = Σ Wc_i (X_i − x)(Z_i − ẑ)ᵀ
    (θ and bearing residuals wrapped); K = Pxz S⁻¹; y = z − ẑ (bearing wrapped); x⁺ = x + K y (θ wrapped);
    P⁺ = P − K S Kᵀ. Return (x⁺, P⁺, y, S)."""
    X, Wm, Wc = sigma_points(x, P, alpha, beta, kappa)
    zhat, Szz, Z = unscented_transform(X, Wm, Wc, lambda s: measure(s, lm), angles=(1,))
    S = Szz + R
    DX = X - x
    DX[:, 2] = wrap(DX[:, 2])
    DZ = Z - zhat
    DZ[:, 1] = wrap(DZ[:, 1])
    Pxz = (Wc[:, None] * DX).T @ DZ
    K = Pxz @ np.linalg.inv(S)
    y = np.asarray(z, float) - zhat
    y[1] = wrap(y[1])
    xn = np.asarray(x, float) + K @ y
    xn[2] = wrap(xn[2])
    return xn, P - K @ S @ K.T, y, S


# --------------------------------------------------------------------------
# 9. The exact answer, for comparison
def polar_moments(r0, b0, sr, sb):
    """The exact mean and covariance of (r cos b, r sin b) when r ~ N(r0, sr²) and b ~ N(b0, sb²) are
    independent. Use E[cos b] = cos b0 e^{−sb²/2}, E[sin b] = sin b0 e^{−sb²/2}, E[r²] = r0² + sr²,
    E[cos² b] = ½(1 + cos 2b0 e^{−2sb²}), E[sin² b] = ½(1 − cos 2b0 e^{−2sb²}), E[sin b cos b] = ½ sin 2b0 e^{−2sb²}.
    Return (mean of length 2, 2×2 covariance)."""
    e1, e2 = math.exp(-sb**2 / 2), math.exp(-2 * sb**2)
    m = np.array([r0 * math.cos(b0) * e1, r0 * math.sin(b0) * e1])
    r2 = r0**2 + sr**2
    cxx = r2 * 0.5 * (1 + math.cos(2 * b0) * e2) - m[0] ** 2
    cyy = r2 * 0.5 * (1 - math.cos(2 * b0) * e2) - m[1] ** 2
    cxy = r2 * 0.5 * math.sin(2 * b0) * e2 - m[0] * m[1]
    return m, np.array([[cxx, cxy], [cxy, cyy]])
