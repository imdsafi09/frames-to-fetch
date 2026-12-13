"""Lesson 2.2 exercises: forward kinematics of planar serial arms.

Implement each function, then run:

    pytest modules/02-forward-kinematics/02-planar-arms

Conventions (the same as the lesson):
  * Angles in radians. Joint angles are RELATIVE: θ_i is measured from link i−1.
  * Poses are 3×3 homogeneous SE(2) matrices (Lesson 1.1).
  * One link of the chain is   T_{i−1,i} = Rot(α_i) · J_i(q_i) · Trans(l_i, 0)
        α_i      fixed mounting angle (usually 0)
        J_i(q)   Rot(q) for a revolute joint "R", Trans(q, 0) for a prismatic joint "P"
        l_i      link length, along the link's own x axis
  * Frame i sits at the END of link i, so frame 0 is the base and frame n the arm's tip.

Use only NumPy.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# 1. The two-link arm, by geometry
def fk_2r(theta1, theta2, l1, l2):
    """Return (x, y, φ) of the tip of a 2R arm: φ is the tip's orientation, θ1 + θ2."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. One link as a transform
def link_transform(kind, q, length, alpha=0.0):
    """3×3 transform Rot(α) · J(q) · Trans(length, 0), where J is Rot(q) for "R"
    and Trans(q, 0) for "P". Raise ValueError for any other kind."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. The whole chain
def fk_chain(q, kinds, lengths, alphas=None, T_tool=None):
    """Pose of the tip (3×3) in the base frame: the product of the link transforms,
    in order, times T_tool if given. kinds is a string such as "RRR" or "RP";
    alphas defaults to all zeros."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Where every joint is
def joint_origins(q, kinds, lengths, alphas=None):
    """(n + 1, 2) array: the origin of frame 0 (the base), then of frames 1 … n."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Relative to absolute angles
def absolute_angles(thetas):
    """For an all-revolute arm, the angle of each link measured from the base x axis:
    φ_i = θ_1 + … + θ_i."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. The reachable workspace of an all-revolute arm (no joint limits)
def workspace_radii(lengths):
    """(r_min, r_max): the tip can reach every point with r_min ≤ |p| ≤ r_max.
    r_max is the sum of the lengths; r_min is how far the longest link sticks out
    past all the others folded back, or 0 if they can fold it right back to the base."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. The dexterous workspace of a 3R arm (no joint limits)
def dexterous_radii(l1, l2, l3):
    """(inner, outer) radii of the annulus where the tip can be placed with ANY orientation,
    or None if there is no such point. Hint: the wrist (joint 3) must stay inside the
    2R workspace while it circles the tip at radius l3."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. How far can small joint errors move the tip?
def tool_error_bound(thetas, lengths, dtheta):
    """First-order bound on the tip's position error of an all-revolute arm when joint i
    is off by at most |dtheta_i| (a scalar applies to every joint):

        |Δp| ≤ Σ_i |p_tip − o_i| · |Δθ_i|

    where o_i is where joint i sits (the origin of frame i − 1)."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Straight in joint space is not straight in the world
def joint_path_deviation(q0, q1, lengths, n=200):
    """An all-revolute arm moves with q(s) = q0 + s (q1 − q0), s ∈ [0, 1]. Return the largest
    distance between the tip and the straight segment joining its start and end points,
    sampling n values of s."""
    raise NotImplementedError
