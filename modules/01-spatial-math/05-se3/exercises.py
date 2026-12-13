"""Lesson 1.5 exercises: rigid transforms in 3D, SE(3), and transform trees.

Implement each function, then run:

    pytest modules/01-spatial-math/05-se3

Conventions (as in Lesson 1.1, now in 3D):
  * T_A_B (written ᴬT_B in the notes) is the 4×4 pose of frame {B} in frame {A}:
        T_A_B = [[R_A_B, t_A_B],
                 [0 0 0,     1]]
    It maps B-coordinates to A-coordinates:  p_A = R_A_B p_B + t_A_B.
  * Chains cancel inner frames:  T_A_C = T_A_B @ T_B_C.
  * Arrays of points or vectors have shape (N, 3), one per row.

Use only NumPy (no general matrix inverse for T_inverse).
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# 1. Building a transform
def make_T(R, t) -> np.ndarray:
    """4×4 homogeneous transform from a 3×3 rotation R and a translation t (3,)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Inverting it
def T_inverse(T) -> np.ndarray:
    """Inverse of a rigid transform:  [[Rᵀ, −Rᵀ t], [0, 1]].  Don't call np.linalg.inv."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Points: rotated AND translated
def transform_points(T, P) -> np.ndarray:
    """Apply T to each row of P (N, 3):  p' = R p + t."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Directions: rotated only
def transform_vectors(T, V) -> np.ndarray:
    """Apply T to direction vectors V (N, 3), e.g. surface normals or velocities:  v' = R v.

    (In homogeneous coordinates a direction has w = 0, so the translation drops out.)
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Relative pose
def relative_transform(T_W_A, T_W_B) -> np.ndarray:
    """T_A_B from the two poses in a common frame W."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. How far apart are two poses?
def pose_error(T_a, T_b) -> tuple[float, float]:
    """(translation distance, rotation angle in rad ∈ [0, π]) between two poses."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. A transform tree (what ROS's tf does)
def lookup(tree: dict, target: str, source: str) -> np.ndarray:
    """Return T_target_source.

    `tree` maps each child frame to (parent frame, T_parent_child). The root frame
    (e.g. "world") has no entry. For example:

        tree = {"base": ("world", T_world_base),
                "camera": ("base", T_base_camera),
                "tag": ("camera", T_camera_tag)}
        lookup(tree, "world", "tag")   # = T_world_base @ T_base_camera @ T_camera_tag
        lookup(tree, "tag", "base")    # = inverse of T_base_camera @ T_camera_tag

    Hint: walk from each frame up to the root, accumulating T_root_frame; then
    T_target_source = inverse(T_root_target) @ T_root_source.
    Raise ValueError for an unknown frame or for frames with different roots.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. Camera optical frame
def T_body_optical() -> np.ndarray:
    """Pose of a camera's OPTICAL frame in its BODY frame (no translation).

    Body frame (robotics, REP 103):   x forward, y left, z up.
    Optical frame (OpenCV, images):   z forward (along the lens), x right, y down.
    The columns of the rotation are the optical axes written in body coordinates.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Interpolating a pose
def interpolate_pose(T0, T1, s: float) -> np.ndarray:
    """Pose a fraction s ∈ [0, 1] of the way from T0 to T1:
    rotation along the geodesic  R0 exp(s log(R0ᵀ R1))  (Lessons 1.3/1.4),
    translation along the straight line  (1 − s) t0 + s t1.
    """
    raise NotImplementedError
