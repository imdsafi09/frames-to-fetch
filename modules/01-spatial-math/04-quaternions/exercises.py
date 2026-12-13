"""Lesson 1.4 exercises: quaternions.

Implement each function, then run:

    pytest modules/01-spatial-math/04-quaternions

Conventions:
  * A quaternion is a NumPy array [w, x, y, z]: scalar part FIRST (Hamilton convention).
    (ROS messages, Eigen's coeffs() and SciPy store [x, y, z, w]. Always check!)
  * A unit quaternion q = [cos(θ/2), sin(θ/2) k] rotates by θ about the unit axis k.
  * q and -q are the same rotation.
  * R = q_to_R(q) has the same meaning as in Lesson 1.2:  v_A = R v_B  ⇔  v_A = q ⊗ v_B ⊗ q*.

Use only NumPy.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# 1. The Hamilton product
def q_mul(p, q) -> np.ndarray:
    """p ⊗ q.  In scalar-vector form, with p = (a, u) and q = (b, v):

        p ⊗ q = (a b − u·v,  a v + b u + u × v)
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Conjugate (= inverse for a unit quaternion)
def q_conj(q) -> np.ndarray:
    """(w, x, y, z) → (w, −x, −y, −z)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Axis–angle → quaternion
def q_from_axis_angle(axis, angle: float) -> np.ndarray:
    """Unit quaternion for a rotation by `angle` (rad) about `axis` (normalise it first)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Rotating a vector
def q_rotate(q, v) -> np.ndarray:
    """Rotate the 3-vector v by the unit quaternion q:  v' = vector part of q ⊗ (0, v) ⊗ q*."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Quaternion → rotation matrix
def q_to_R(q) -> np.ndarray:
    """3×3 rotation matrix of the unit quaternion q = (w, x, y, z).

    Hint: the first column is R e_x = q_rotate(q, e_x); write it out, or use the
    formula from the lesson.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Rotation matrix → quaternion
def R_to_q(R) -> np.ndarray:
    """Unit quaternion with q_to_R(q) == R, returned with w ≥ 0.

    Use Shepperd's method: of 1 + tr R, 1 + r11 − r22 − r33, 1 − r11 + r22 − r33 and
    1 − r11 − r22 + r33 (which are 4w², 4x², 4y², 4z²), take the LARGEST, compute that
    component from it, and the other three from off-diagonal sums or differences.
    That never divides by a small number, even for a 180° rotation.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Distance between orientations
def q_angle_between(q1, q2) -> float:
    """Angle (rad, in [0, π]) of the rotation taking q1 to q2.  Mind the double cover."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. SLERP
def slerp(q0, q1, s: float) -> np.ndarray:
    """Spherical linear interpolation, s ∈ [0, 1], along the SHORTEST path.

        cos Ω = q0 · q1          (if it is negative, use −q1 instead)
        slerp = (sin((1−s)Ω) q0 + sin(sΩ) q1) / sin Ω

    When q0 · q1 > 0.9995, sin Ω ≈ 0: return the normalised linear interpolation instead.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Integrating a gyro
def q_integrate(q, omega_body, dt: float) -> np.ndarray:
    """One exact step of  q̇ = ½ q ⊗ (0, ω_body)  with ω constant over dt:

        q_next = q ⊗ (cos(|ω|dt/2), sin(|ω|dt/2) ω/|ω|),   then normalise.

    Handle ω = 0.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 10. Fixing the sign of a sequence
def make_continuous(qs) -> np.ndarray:
    """Return a copy of the (N, 4) array qs with signs flipped so that consecutive
    quaternions have a non-negative dot product (each flip keeps the same rotation)."""
    raise NotImplementedError
