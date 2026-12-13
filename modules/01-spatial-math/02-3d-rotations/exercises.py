"""Lesson 1.2 exercises: rotations in 3D, SO(3), Rodrigues and gyro integration.

Implement each function, then run:

    pytest modules/01-spatial-math/02-3d-rotations

Conventions:
  * Angles in radians. Right-handed frames.
  * R_A_B (written ᴬR_B in the lesson) has the axes of {B}, expressed in {A}, as its columns.
  * Vectors are NumPy arrays of shape (3,).

Use only NumPy.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# 1. Elementary rotations
def rotx(theta: float) -> np.ndarray:
    """Rotation by theta about the x axis (3x3)."""
    raise NotImplementedError


def roty(theta: float) -> np.ndarray:
    """Rotation by theta about the y axis (3x3). Mind the sign pattern: roty(pi/2) @ z must be +x."""
    raise NotImplementedError


def rotz(theta: float) -> np.ndarray:
    """Rotation by theta about the z axis (3x3)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Membership in SO(3)
def is_rotation(R: np.ndarray, tol: float = 1e-6) -> bool:
    """True if R is a 3x3 rotation matrix: R^T R = I and det(R) = +1, both within `tol`.

    Return False (don't raise) for wrong shapes, reflections and scaled matrices.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. The cross-product matrix
def skew(w: np.ndarray) -> np.ndarray:
    """Return [w]x, the 3x3 skew-symmetric matrix with  skew(w) @ v == np.cross(w, v)."""
    raise NotImplementedError


def unskew(S: np.ndarray) -> np.ndarray:
    """Inverse of skew: recover w (shape (3,)) from a skew-symmetric matrix."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Rodrigues' formula
def axis_angle_to_R(axis: np.ndarray, theta: float) -> np.ndarray:
    """Rotation by `theta` about `axis` (which need NOT be unit length: normalise it).

        R = I + sin(θ) K + (1 − cos(θ)) K²,   K = skew(k̂)
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. ... and back
def R_to_axis_angle(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (unit axis, theta) with theta in [0, pi] such that axis_angle_to_R(axis, theta) == R.

    * theta = arccos((trace(R) − 1) / 2)   (clip the argument to [−1, 1]!)
    * axis from (R − Rᵀ) / (2 sin θ)
    * theta ≈ 0: any unit axis is acceptable.
    * theta ≈ pi: sin θ ≈ 0, so use  R + I = 2 k kᵀ  and take its largest column, normalised.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Orientation error
def angle_between(R1: np.ndarray, R2: np.ndarray) -> float:
    """Angle (radians, in [0, pi]) of the rotation that takes orientation R1 to R2."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Back onto SO(3)
def orthonormalize(M: np.ndarray) -> np.ndarray:
    """Return the rotation matrix closest to M (in the Frobenius norm).

    Use the SVD:  M = U Σ Vᵀ  →  R = U Vᵀ, but if det(U Vᵀ) < 0 flip the sign of
    U's last column first, so the result is a rotation and not a reflection.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. Integrating a gyroscope
def integrate_gyro(R0: np.ndarray, omegas_body: np.ndarray, dt: float) -> np.ndarray:
    """Integrate body-frame angular velocity samples into orientation.

    R0          : initial orientation, 3x3.
    omegas_body : (N, 3) gyro readings ω_b (rad/s), each held constant for `dt` seconds.
    Return an (N + 1, 3, 3) array: R0 followed by the orientation after each sample.

    Use the exact (exponential) update for constant ω over a step:
        R_{k+1} = R_k @ exp([ω_k]x dt)
    Hint: exp([ω]x dt) is a rotation by |ω|·dt about ω/|ω|. Handle ω = 0.
    """
    raise NotImplementedError
