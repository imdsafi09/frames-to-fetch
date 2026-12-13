"""Lesson 1.1 exercises: coordinate frames and 2D rigid transforms.

Implement each function below, then run:

    pytest modules/01-spatial-math/01-2d-transforms

Conventions (used throughout the course):
  * Angles are in radians, counter-clockwise positive.
  * `T_A_B` is the pose of frame {B} expressed in frame {A}. It maps
    B-coordinates to A-coordinates:  p_A = T_A_B @ p_B  (homogeneous).
  * Points are rows: an array of N points has shape (N, 2).

Use only NumPy. In particular, do NOT use np.linalg.inv for se2_inverse.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# 1. The 2D rotation matrix
def rot2(theta: float) -> np.ndarray:
    """Return the 2x2 rotation matrix for angle `theta` (radians).

    Its columns are the rotated frame's x and y axes:
        [[cos θ, -sin θ],
         [sin θ,  cos θ]]
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Building a homogeneous transform
def se2(theta: float, x: float, y: float) -> np.ndarray:
    """Return the 3x3 homogeneous transform with rotation `theta` and translation (x, y).

        [[cos θ, -sin θ, x],
         [sin θ,  cos θ, y],
         [  0  ,    0  , 1]]
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Applying a transform to points
def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply the 3x3 transform `T` to 2D points.

    `points` is either a single point with shape (2,) or an array with shape (N, 2).
    Return an array of the same shape.

    Hint: you can either build homogeneous coordinates (append a column of ones),
    or compute R @ p + t directly. Make it work for N points without a Python loop.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Inverting a transform
def se2_inverse(T: np.ndarray) -> np.ndarray:
    """Return the inverse of an SE(2) transform using the structure of T:

        inv([[R, t], [0, 1]]) = [[R^T, -R^T t], [0, 1]]

    Do not call np.linalg.inv.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Chaining transforms
def compose(*transforms: np.ndarray) -> np.ndarray:
    """Return the product of the transforms, left to right.

        compose(T_W_R, T_R_S)      == T_W_R @ T_R_S        == T_W_S
        compose(T_A_B, T_B_C, T_C_D) == T_A_D
        compose()                  == 3x3 identity
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Recovering the pose from a matrix
def se2_to_pose(T: np.ndarray) -> tuple[float, float, float]:
    """Return (theta, x, y) for the transform `T`.

    theta must be in the range (-pi, pi]. Use np.arctan2, not np.arctan.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Relative pose
def relative_pose(T_W_A: np.ndarray, T_W_B: np.ndarray) -> np.ndarray:
    """Given the world poses of frames {A} and {B}, return T_A_B: the pose of {B} as seen from {A}.

    Example: T_W_A is the robot, T_W_B is the charging dock. The result tells
    the robot where the dock is relative to itself.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. The full lidar pipeline
def scan_to_world(
    ranges: np.ndarray,
    angles: np.ndarray,
    T_W_R: np.ndarray,
    T_R_S: np.ndarray,
) -> np.ndarray:
    """Convert a lidar scan to world coordinates.

    ranges : (N,) distances measured by the lidar (metres). A beam that hit nothing
             is reported as np.inf (or np.nan). Drop those beams.
    angles : (N,) beam angles in the SENSOR frame (radians, 0 = sensor's +x axis).
    T_W_R  : robot pose in the world.
    T_R_S  : sensor mounting pose on the robot.

    Return an (M, 2) array of world points, M <= N, in the same order as the valid beams.
    """
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Moving in the robot's own frame
def move_in_body_frame(T_W_R: np.ndarray, forward: float, left: float, dtheta: float) -> np.ndarray:
    """Return the robot's new pose after a motion expressed in its OWN frame.

    The motion is: translate by (forward, left) in the robot's current frame,
    then rotate by dtheta about the robot's new position.

    Hint: which side do you multiply on? (Lesson section 8.)
    """
    raise NotImplementedError
