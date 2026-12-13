"""Lesson 10.3 exercises: EKF-SLAM.

Fill in every function marked TODO, then run the tests:

    pytest modules/10-mapping-slam/03-ekf-slam

wrap is given. Exercise 3 uses 1 and 2; 6 uses 4 and 5; 8 uses 4 and 5 too.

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
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Its Jacobians
def motion_jacobians(pose, u, dt):
    """G = ∂f/∂pose (3 × 3) and V = ∂f/∂u (3 × 2) of motion_model, at pose and u."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Prediction: only the robot moves
def predict(mu, Sigma, u, dt, M):
    """EKF-SLAM prediction. The landmarks don't move, so only the robot's 3 × 3 block and the robot rows and
    columns of Sigma change: Σrr → G Σrr Gᵀ + V M Vᵀ, Σrm → G Σrm, Σmr → Σrm ᵀ, Σmm unchanged.
    Return (mu, Sigma) as new arrays."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. The measurement model
def observe(mu, j):
    """Expected (range, bearing) of landmark j (0-based) from the robot's pose in mu."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Its Jacobian
def observation_jacobian(mu, j):
    """H = ∂h/∂mu for landmark j: 2 × len(mu), zero except the robot's 3 columns and landmark j's 2.
    With d = l − (x, y) and q = |d|²:
        range   row: [−dx/√q, −dy/√q, 0,  dx/√q, dy/√q]
        bearing row: [ dy/q,  −dx/q, −1, −dy/q,  dx/q ]"""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. The update
def update(mu, Sigma, z, j, Q):
    """EKF update with measurement z of landmark j: innovation ν = z − h(mu) with its bearing wrapped,
    S = H Σ Hᵀ + Q, K = Σ Hᵀ S⁻¹, mu + K ν (wrap the heading), and the Joseph form
    (I − K H) Σ (I − K H)ᵀ + K Q Kᵀ for the covariance. Return (mu, Sigma)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. A new landmark
def add_landmark(mu, Sigma, z, Q):
    """Append a landmark first seen as z. Its position is the inverse measurement model
    l = (x + r cos(θ + φ), y + r sin(θ + φ)). With Gr = ∂l/∂pose (2 × 3) and Gz = ∂l/∂z (2 × 2):
    Σll = Gr Σrr Grᵀ + Gz Q Gzᵀ, and its cross-covariance with the whole old state is Gr Σ[robot rows].
    Return (mu, Sigma), two entries and two rows/columns longer."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. Data association
def associate(mu, Sigma, z, Q, gate=9.21):
    """Nearest neighbour in Mahalanobis distance: for every landmark j compute the innovation ν (bearing
    wrapped) and S, and d² = νᵀ S⁻¹ ν. Return (j, d²) of the smallest, or (−1, smallest d²) if it is above the
    gate (9.21 is the 99 % point of χ² with 2 degrees of freedom) or there are no landmarks (then d² = inf)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Consistency
def nees(err, P):
    """Normalised estimation error squared, eᵀ P⁻¹ e. For a consistent filter its average over many runs is
    the dimension of e."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 10. What the map knows about itself
def landmark_difference_cov(Sigma, i, j):
    """Covariance of l_i − l_j: Σii + Σjj − Σij − Σji (each a 2 × 2 block). It shrinks towards zero as the
    landmarks become correlated, even while each landmark's own Σii stays as large as the robot's start error."""
    # TODO
    raise NotImplementedError
