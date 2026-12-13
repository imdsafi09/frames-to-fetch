"""Lesson 2.4 exercises: the product of exponentials.

Implement each function, then run:

    pytest modules/02-forward-kinematics/04-product-of-exponentials

Conventions (the same as the lesson, and as Lynch & Park's Modern Robotics):
  * A screw axis, or twist, is a 6-vector S = (ω, v): angular part FIRST.
      revolute joint:   ω = unit vector along the axis, v = −ω × q  (q: any point on the axis)
      prismatic joint:  ω = 0, v = unit vector along the direction of travel
  * [S] is the 4×4 matrix [[ [ω], v ], [0, 0]], where [ω] is the 3×3 skew matrix (Lesson 1.2).
  * The arm's home pose is M = T(0). Space-form FK:   T(θ) = e^{[S1]θ1} ⋯ e^{[Sn]θn} M,
    with every S_i written in the space (base) frame, with the arm at home.
  * Poses are 4×4 homogeneous matrices (Lesson 1.5); angles are in radians.

Use only NumPy.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# 1. A joint's screw axis
def screw_axis(kind, direction, point=None, pitch=0.0):
    """6-vector S = (ω, v) of a joint.
    "R": ω = direction normalised, v = −ω × q + pitch · ω, where q = point (required).
    "P": ω = 0, v = direction normalised (point and pitch are ignored).
    Raise ValueError for any other kind, or for "R" without a point."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. The 4×4 matrix of a twist
def twist_matrix(S):
    """[S] = [[ [ω], v ], [0, 0]], a 4×4 matrix."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. The exponential
def exp_twist(S, theta):
    """e^{[S] θ}, in closed form:
      ω = 0:      [[I, v θ], [0, 1]]
      |ω| = 1:    R = I + sin θ [ω] + (1 − cos θ) [ω]²
                  p = (I θ + (1 − cos θ) [ω] + (θ − sin θ) [ω]²) v
    If ω is nonzero but not a unit vector, divide S by |ω| and multiply θ by |ω| first."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Forward kinematics, space form
def fk_space(M, Slist, thetas):
    """T(θ) = e^{[S1]θ1} e^{[S2]θ2} ⋯ e^{[Sn]θn} M. Slist is (n, 6), one screw axis per row."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. The adjoint
def adjoint(T):
    """The 6×6 matrix [Ad_T] = [[R, 0], [[p] R, R]] for T = (R, p). It re-expresses a twist:
    if S is written in frame {b} and T = T_ab, then [Ad_T] S is the same twist written in {a}."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Space axes → body axes
def space_to_body(M, Slist):
    """(n, 6) array of B_i = [Ad_{M⁻¹}] S_i: each joint's screw axis written in the tool frame
    {b}, with the arm at home."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Forward kinematics, body form
def fk_body(M, Blist, thetas):
    """T(θ) = M e^{[B1]θ1} e^{[B2]θ2} ⋯ e^{[Bn]θn}."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. From a DH table to PoE
def poe_from_dh(dh, kinds=None):
    """(M, Slist) for the arm that a STANDARD DH table describes (Lesson 2.3: rows (θ, d, a, α),
    A_i = Rot_z(θ) Trans_z(d) Trans_x(a) Rot_x(α), joint variables added to θ for "R" and to d
    for "P"; kinds defaults to all "R"). Home is q = 0. Hint: joint i's axis is z_{i−1}, through
    o_{i−1}, in the DH frames at q = 0; and M is the last DH frame at q = 0."""
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Where the axes are now
def space_axes(Slist, thetas):
    """(n, 6): every screw axis at configuration θ, in the space frame. Joint i's axis has been
    carried along by joints 1 … i−1 only:
        S_i(θ) = [Ad_{T_{i−1}}] S_i,   T_{i−1} = e^{[S1]θ1} ⋯ e^{[S_{i−1}]θ_{i−1}}  (T_0 = I)."""
    raise NotImplementedError
