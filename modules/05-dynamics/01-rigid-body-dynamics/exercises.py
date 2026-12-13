"""Lesson 5.1 exercises: rigid-body dynamics, mass, inertia and Newton–Euler.

Fill in every function marked TODO, then run the tests:

    pytest modules/05-dynamics/01-rigid-body-dynamics

Later exercises may call earlier ones (exercise 6 uses 1, 3 and 4).

Conventions
-----------
* SI units: kg, m, s, N, N·m. Inertia tensors are 3 × 3, in kg·m².
* "I_c" is an inertia tensor about the body's centre of mass, in the coordinates named in each
  function. ω and α are angular velocity and acceleration (rad/s, rad/s²).
* Gravity is g = (0, 0, −9.81) m/s² in 3D; planar arms move in the vertical x–y plane with
  gravity along −y.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# 1. Where is the centre of mass?
def composite_com(masses, coms):
    """(m, c): total mass and centre of mass of several parts, c = Σ m_i c_i / Σ m_i."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. The inertia of a box
def box_inertia(m, size):
    """Inertia tensor about the centre of a solid box of mass m and side lengths
    size = (a, b, c) along its own x, y, z axes:
        diag(m (b² + c²) / 12, m (a² + c²) / 12, m (a² + b²) / 12)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Moving the reference point: the parallel-axis theorem
def parallel_axis(I_c, m, d):
    """Inertia about a point displaced by d from the centre of mass (same axes):
        I_A = I_c + m (|d|² 1 − d dᵀ).
    The extra term is the inertia of a point mass m at d; it is never negative."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Turning the axes
def rotate_inertia(I, R):
    """The same inertia tensor in another frame: I' = R I Rᵀ, where R turns the old axes into
    the new frame's coordinates (columns of R = the body axes seen in the new frame)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Principal axes
def principal_axes(I):
    """(moments, R): the principal moments in ascending order and a proper rotation R
    (det R = +1) whose columns are the principal axes, so that I = R diag(moments) Rᵀ."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Bolting parts together
def composite_inertia(parts):
    """(m, c, I): total mass, centre of mass, and inertia about that centre of mass (all in one
    common frame) of rigid parts given as (m_i, c_i, I_i, R_i): mass, centre of mass, inertia
    about its own centre of mass in its own axes, and the rotation R_i of its axes in the common
    frame. Turn each I_i into the common frame, then move it to the combined centre of mass."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Euler's equations
def euler_equations(I, omega, tau):
    """Angular acceleration of a rigid body from Euler's equations in BODY coordinates, with I
    the (constant) body-frame inertia about the centre of mass and τ the applied moment:
        I ω̇ + ω × (I ω) = τ   ⟹   ω̇ = I⁻¹ (τ − ω × I ω).
    The ω × I ω term is why a spinning body can accelerate with no torque at all."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. The wrench a motion needs
def newton_euler_wrench(m, I, omega, alpha, a_c, g=(0.0, 0.0, -9.81)):
    """(f, n): the force and the moment about the centre of mass that must act on a body (besides
    its weight) for it to move with linear acceleration a_c of its centre of mass and angular
    velocity/acceleration ω, α. All vectors and I (about the centre of mass) in one frame:
        f = m (a_c − g)        n = I α + ω × (I ω)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Inverse dynamics of a planar arm, the recursive Newton–Euler way
def rne_planar(q, qd, qdd, L, m, lc, Ic, g=9.81):
    """Joint torques of a planar serial arm with revolute joints moving in the vertical x–y plane
    (gravity along −y). Link i has length L[i], mass m[i], its centre of mass lc[i] along the
    link from joint i, and inertia Ic[i] about its centre of mass (about z).

    Outward pass, base to tip: for every link, the angular velocity and acceleration (sums of
    the joint rates), the acceleration of its joint and of its centre of mass:
        a_c = a_joint + α × r_c + ω × (ω × r_c)     (in 2D: α ẑ × r − ω² r)
    Inward pass, tip to base: the force and the moment each link's joint must transmit,
        f_i = m_i (a_c − g) + f_{i+1}
        n_i = Ic_i α_i + r_c × m_i (a_c − g) + n_{i+1} + r_next × f_{i+1}
    with moments about joint i, and τ_i = n_i (the z component)."""
    # TODO
    raise NotImplementedError
