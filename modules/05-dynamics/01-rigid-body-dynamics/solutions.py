"""Lesson 5.1 reference solutions: rigid-body dynamics, mass, inertia and Newton–Euler.

Try exercises.py yourself first. These are here so you can check your work.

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
    m = np.asarray(masses, float)
    C = np.asarray(coms, float)
    M = float(m.sum())
    return M, (m[:, None] * C).sum(axis=0) / M


# --------------------------------------------------------------------------
# 2. The inertia of a box
def box_inertia(m, size):
    """Inertia tensor about the centre of a solid box of mass m and side lengths
    size = (a, b, c) along its own x, y, z axes:
        diag(m (b² + c²) / 12, m (a² + c²) / 12, m (a² + b²) / 12)."""
    a, b, c = np.asarray(size, float)
    return np.diag([m * (b * b + c * c), m * (a * a + c * c), m * (a * a + b * b)]) / 12.0


# --------------------------------------------------------------------------
# 3. Moving the reference point: the parallel-axis theorem
def parallel_axis(I_c, m, d):
    """Inertia about a point displaced by d from the centre of mass (same axes):
        I_A = I_c + m (|d|² 1 − d dᵀ).
    The extra term is the inertia of a point mass m at d; it is never negative."""
    d = np.asarray(d, float)
    return np.asarray(I_c, float) + m * (d @ d * np.eye(3) - np.outer(d, d))


# --------------------------------------------------------------------------
# 4. Turning the axes
def rotate_inertia(I, R):
    """The same inertia tensor in another frame: I' = R I Rᵀ, where R turns the old axes into
    the new frame's coordinates (columns of R = the body axes seen in the new frame)."""
    R = np.asarray(R, float)
    return R @ np.asarray(I, float) @ R.T


# --------------------------------------------------------------------------
# 5. Principal axes
def principal_axes(I):
    """(moments, R): the principal moments in ascending order and a proper rotation R
    (det R = +1) whose columns are the principal axes, so that I = R diag(moments) Rᵀ."""
    w, V = np.linalg.eigh(np.asarray(I, float))
    if np.linalg.det(V) < 0:
        V[:, 2] = -V[:, 2]
    return w, V


# --------------------------------------------------------------------------
# 6. Bolting parts together
def composite_inertia(parts):
    """(m, c, I): total mass, centre of mass, and inertia about that centre of mass (all in one
    common frame) of rigid parts given as (m_i, c_i, I_i, R_i): mass, centre of mass, inertia
    about its own centre of mass in its own axes, and the rotation R_i of its axes in the common
    frame. Turn each I_i into the common frame, then move it to the combined centre of mass."""
    m, c = composite_com([p[0] for p in parts], [p[1] for p in parts])
    I = np.zeros((3, 3))
    for mi, ci, Ii, Ri in parts:
        I += parallel_axis(rotate_inertia(Ii, Ri), mi, np.asarray(ci, float) - c)
    return m, c, I


# --------------------------------------------------------------------------
# 7. Euler's equations
def euler_equations(I, omega, tau):
    """Angular acceleration of a rigid body from Euler's equations in BODY coordinates, with I
    the (constant) body-frame inertia about the centre of mass and τ the applied moment:
        I ω̇ + ω × (I ω) = τ   ⟹   ω̇ = I⁻¹ (τ − ω × I ω).
    The ω × I ω term is why a spinning body can accelerate with no torque at all."""
    I = np.asarray(I, float)
    w = np.asarray(omega, float)
    return np.linalg.solve(I, np.asarray(tau, float) - np.cross(w, I @ w))


# --------------------------------------------------------------------------
# 8. The wrench a motion needs
def newton_euler_wrench(m, I, omega, alpha, a_c, g=(0.0, 0.0, -9.81)):
    """(f, n): the force and the moment about the centre of mass that must act on a body (besides
    its weight) for it to move with linear acceleration a_c of its centre of mass and angular
    velocity/acceleration ω, α. All vectors and I (about the centre of mass) in one frame:
        f = m (a_c − g)        n = I α + ω × (I ω)."""
    I = np.asarray(I, float)
    w = np.asarray(omega, float)
    f = m * (np.asarray(a_c, float) - np.asarray(g, float))
    n = I @ np.asarray(alpha, float) + np.cross(w, I @ w)
    return f, n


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
    n = len(q)
    th = np.cumsum(q)
    w = np.cumsum(qd)
    al = np.cumsum(qdd)
    gv = np.array([0.0, -g])
    cross = lambda a, b: a[0] * b[1] - a[1] * b[0]  # z component of a × b
    zx = lambda s, r: s * np.array([-r[1], r[0]])  # (s ẑ) × r
    a_joint = np.zeros(2)
    ac, rc, rn = [], [], []
    for i in range(n):
        u = np.array([np.cos(th[i]), np.sin(th[i])])
        r_c, r_n = lc[i] * u, L[i] * u
        ac.append(a_joint + zx(al[i], r_c) - w[i] ** 2 * r_c)
        rc.append(r_c)
        rn.append(r_n)
        a_joint = a_joint + zx(al[i], r_n) - w[i] ** 2 * r_n
    tau = np.zeros(n)
    f_next, n_next = np.zeros(2), 0.0
    for i in reversed(range(n)):
        F = m[i] * (ac[i] - gv)
        n_i = Ic[i] * al[i] + cross(rc[i], F) + n_next + cross(rn[i], f_next)
        f_next, n_next = F + f_next, n_i
        tau[i] = n_i
    return tau
