"""Lesson 10.3 reference solutions: EKF-SLAM.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* The state is mu = [x, y, θ, l1x, l1y, l2x, l2y, ...]: the robot's pose, then every landmark seen so far,
  in the order they were first seen. Sigma is its (3 + 2n) × (3 + 2n) covariance.
* Controls are u = (v, ω) held for dt seconds; their noise covariance is M (2 × 2).
* A measurement of a landmark is z = (range, bearing), the bearing relative to the robot's heading and
  wrapped to (−π, π]; its noise covariance is Q (2 × 2).
"""

from __future__ import annotations

import math

import numpy as np


def wrap(a):
    """Wrap an angle (or array of angles) to (−π, π]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ==========================================================================
# 1. The motion model
def motion_model(pose, u, dt):
    """Unicycle, Euler step: x + v dt cos θ, y + v dt sin θ, θ + ω dt (wrapped). Return a length-3 array."""
    x, y, th = pose
    v, w = u
    return np.array([x + v * dt * math.cos(th), y + v * dt * math.sin(th), float(wrap(th + w * dt))])


# --------------------------------------------------------------------------
# 2. Its Jacobians
def motion_jacobians(pose, u, dt):
    """G = ∂f/∂pose (3 × 3) and V = ∂f/∂u (3 × 2) of motion_model, at pose and u."""
    th = pose[2]
    v = u[0]
    G = np.array([[1.0, 0.0, -v * dt * math.sin(th)], [0.0, 1.0, v * dt * math.cos(th)], [0.0, 0.0, 1.0]])
    V = np.array([[dt * math.cos(th), 0.0], [dt * math.sin(th), 0.0], [0.0, dt]])
    return G, V


# --------------------------------------------------------------------------
# 3. Prediction: only the robot moves
def predict(mu, Sigma, u, dt, M):
    """EKF-SLAM prediction. The landmarks don't move, so only the robot's 3 × 3 block and the robot rows and
    columns of Sigma change: Σrr → G Σrr Gᵀ + V M Vᵀ, Σrm → G Σrm, Σmr → Σrm ᵀ, Σmm unchanged.
    Return (mu, Sigma) as new arrays."""
    mu, Sigma = np.array(mu, float), np.array(Sigma, float)
    G, V = motion_jacobians(mu[:3], u, dt)
    mu[:3] = motion_model(mu[:3], u, dt)
    Sigma[:3, :] = G @ Sigma[:3, :]
    Sigma[:, :3] = Sigma[:, :3] @ G.T
    Sigma[:3, :3] += V @ M @ V.T
    return mu, Sigma


# --------------------------------------------------------------------------
# 4. The measurement model
def observe(mu, j):
    """Expected (range, bearing) of landmark j (0-based) from the robot's pose in mu."""
    x, y, th = mu[:3]
    lx, ly = mu[3 + 2 * j], mu[4 + 2 * j]
    dx, dy = lx - x, ly - y
    return np.array([math.hypot(dx, dy), float(wrap(math.atan2(dy, dx) - th))])


# --------------------------------------------------------------------------
# 5. Its Jacobian
def observation_jacobian(mu, j):
    """H = ∂h/∂mu for landmark j: 2 × len(mu), zero except the robot's 3 columns and landmark j's 2.
    With d = l − (x, y) and q = |d|²:
        range   row: [−dx/√q, −dy/√q, 0,  dx/√q, dy/√q]
        bearing row: [ dy/q,  −dx/q, −1, −dy/q,  dx/q ]"""
    x, y, _ = mu[:3]
    dx, dy = mu[3 + 2 * j] - x, mu[4 + 2 * j] - y
    q = dx * dx + dy * dy
    s = math.sqrt(q)
    H = np.zeros((2, len(mu)))
    H[:, :3] = [[-dx / s, -dy / s, 0.0], [dy / q, -dx / q, -1.0]]
    H[:, 3 + 2 * j:5 + 2 * j] = [[dx / s, dy / s], [-dy / q, dx / q]]
    return H


# --------------------------------------------------------------------------
# 6. The update
def update(mu, Sigma, z, j, Q):
    """EKF update with measurement z of landmark j: innovation ν = z − h(mu) with its bearing wrapped,
    S = H Σ Hᵀ + Q, K = Σ Hᵀ S⁻¹, mu + K ν (wrap the heading), and the Joseph form
    (I − K H) Σ (I − K H)ᵀ + K Q Kᵀ for the covariance. Return (mu, Sigma)."""
    mu, Sigma = np.array(mu, float), np.array(Sigma, float)
    H = observation_jacobian(mu, j)
    nu = np.asarray(z, float) - observe(mu, j)
    nu[1] = wrap(nu[1])
    S = H @ Sigma @ H.T + Q
    K = Sigma @ H.T @ np.linalg.inv(S)
    mu = mu + K @ nu
    mu[2] = wrap(mu[2])
    A = np.eye(len(mu)) - K @ H
    Sigma = A @ Sigma @ A.T + K @ Q @ K.T
    return mu, 0.5 * (Sigma + Sigma.T)


# --------------------------------------------------------------------------
# 7. A new landmark
def add_landmark(mu, Sigma, z, Q):
    """Append a landmark first seen as z. Its position is the inverse measurement model
    l = (x + r cos(θ + φ), y + r sin(θ + φ)). With Gr = ∂l/∂pose (2 × 3) and Gz = ∂l/∂z (2 × 2):
    Σll = Gr Σrr Grᵀ + Gz Q Gzᵀ, and its cross-covariance with the whole old state is Gr Σ[robot rows].
    Return (mu, Sigma), two entries and two rows/columns longer."""
    mu, Sigma = np.asarray(mu, float), np.asarray(Sigma, float)
    x, y, th = mu[:3]
    r, ph = z
    a = th + ph
    c, s = math.cos(a), math.sin(a)
    l = np.array([x + r * c, y + r * s])
    Gr = np.array([[1.0, 0.0, -r * s], [0.0, 1.0, r * c]])
    Gz = np.array([[c, -r * s], [s, r * c]])
    n = len(mu)
    out = np.zeros((n + 2, n + 2))
    out[:n, :n] = Sigma
    cross = Gr @ Sigma[:3, :]
    out[n:, :n] = cross
    out[:n, n:] = cross.T
    out[n:, n:] = Gr @ Sigma[:3, :3] @ Gr.T + Gz @ Q @ Gz.T
    return np.r_[mu, l], out


# --------------------------------------------------------------------------
# 8. Data association
def associate(mu, Sigma, z, Q, gate=9.21):
    """Nearest neighbour in Mahalanobis distance: for every landmark j compute the innovation ν (bearing
    wrapped) and S, and d² = νᵀ S⁻¹ ν. Return (j, d²) of the smallest, or (−1, smallest d²) if it is above the
    gate (9.21 is the 99 % point of χ² with 2 degrees of freedom) or there are no landmarks (then d² = inf)."""
    n = (len(mu) - 3) // 2
    best, bd = -1, math.inf
    for j in range(n):
        H = observation_jacobian(mu, j)
        nu = np.asarray(z, float) - observe(mu, j)
        nu[1] = wrap(nu[1])
        S = H @ Sigma @ H.T + Q
        d2 = float(nu @ np.linalg.solve(S, nu))
        if d2 < bd:
            best, bd = j, d2
    return (best, bd) if bd <= gate else (-1, bd)


# --------------------------------------------------------------------------
# 9. Consistency
def nees(err, P):
    """Normalised estimation error squared, eᵀ P⁻¹ e. For a consistent filter its average over many runs is
    the dimension of e."""
    e = np.asarray(err, float)
    return float(e @ np.linalg.solve(P, e))


# --------------------------------------------------------------------------
# 10. What the map knows about itself
def landmark_difference_cov(Sigma, i, j):
    """Covariance of l_i − l_j: Σii + Σjj − Σij − Σji (each a 2 × 2 block). It shrinks towards zero as the
    landmarks become correlated, even while each landmark's own Σii stays as large as the robot's start error."""
    a, b = 3 + 2 * i, 3 + 2 * j
    Sii, Sjj, Sij = Sigma[a:a + 2, a:a + 2], Sigma[b:b + 2, b:b + 2], Sigma[a:a + 2, b:b + 2]
    return Sii + Sjj - Sij - Sij.T
