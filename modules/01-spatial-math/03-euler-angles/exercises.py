"""Lesson 1.3 exercises: Euler angles, gimbal lock and axis-angle.

Implement each function, then run:

    pytest modules/01-spatial-math/03-euler-angles

Conventions:
  * Angles in radians.
  * Yaw-pitch-roll = intrinsic ZYX:  R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
  * A sequence is a 3-letter string such as "ZYX", "XYZ" or "ZXZ".
    Intrinsic:  R = R_a1(q1) @ R_a2(q2) @ R_a3(q3)   (rotate about the moving axes)
    Extrinsic:  R = R_a3(q3) @ R_a2(q2) @ R_a1(q1)   (rotate about the fixed axes, a1 first)

Use only NumPy.
"""

from __future__ import annotations

import numpy as np


def _rot(axis: str, t: float) -> np.ndarray:
    """Elementary rotation about 'x', 'y' or 'z' (given, from Lesson 1.2)."""
    c, s = np.cos(t), np.sin(t)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis.lower()]


# --------------------------------------------------------------------------
# 1. Yaw-pitch-roll → matrix
def ypr_to_R(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Matrix → yaw-pitch-roll
def R_to_ypr(R: np.ndarray, eps: float = 1e-9) -> tuple[float, float, float]:
    """Return (yaw, pitch, roll) with pitch in [-pi/2, pi/2] and yaw, roll in (-pi, pi].

        pitch = atan2(-r31, sqrt(r11² + r21²))
        yaw   = atan2(r21, r11)
        roll  = atan2(r32, r33)

    Gimbal lock (|cos(pitch)| < eps): yaw and roll are not separately defined.
    Set roll = 0 and return the yaw that reproduces R (hint: look at r12 and r22).
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Any sequence, intrinsic or extrinsic
def euler_to_R(seq: str, angles, intrinsic: bool = True) -> np.ndarray:
    """Rotation matrix for a 3-letter sequence and three angles (q1, q2, q3).

    Use `_rot` above. Raise ValueError if two consecutive axes are equal.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Angle rates → body angular velocity
def euler_rate_matrix(seq: str, angles) -> np.ndarray:
    """Return J (3x3) with  ω_body = J @ q_dot  for the INTRINSIC sequence `seq`.

    Each angle rate turns the body about its own axis, seen from the body frame:
        column 1 = R_a3(q3)ᵀ R_a2(q2)ᵀ e_a1
        column 2 = R_a3(q3)ᵀ e_a2
        column 3 = e_a3
    where e_x = (1,0,0), e_y = (0,1,0), e_z = (0,0,1).
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Detecting the singularity
def is_gimbal_locked(seq: str, angles, tol: float = 1e-6) -> bool:
    """True when the Euler-rate matrix J is singular: |det J| < tol."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Gyro → angle rates
def euler_rates(seq: str, angles, omega_body) -> np.ndarray:
    """Solve  ω_body = J q_dot  for q_dot.

    Raise ValueError if the sequence is gimbal-locked at these angles.
    (Use np.linalg.solve, not an explicit inverse.)
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. The rotation vector
def log_so3(R: np.ndarray) -> np.ndarray:
    """Rotation vector φ = θ k̂ (shape (3,), |φ| = θ in [0, pi]) with exp_so3(φ) == R.

    Reuse the ideas of Lesson 1.2's R_to_axis_angle (including θ ≈ 0 and θ ≈ pi).
    """
    raise NotImplementedError


def exp_so3(phi: np.ndarray) -> np.ndarray:
    """Rotation by |φ| about φ/|φ| (Rodrigues). exp_so3(0) = I."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. Geodesic interpolation
def interpolate(R0: np.ndarray, R1: np.ndarray, s: float) -> np.ndarray:
    """Orientation a fraction s ∈ [0, 1] of the way from R0 to R1 along the shortest path:

        R(s) = R0 @ exp(s · log(R0ᵀ R1))
    """
    raise NotImplementedError
