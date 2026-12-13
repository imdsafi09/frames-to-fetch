"""Lesson 5.2 reference solutions: Lagrangian dynamics of a pendulum and a two-link arm.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* SI units: kg, m, s, N·m. Angles in radians.
* The single pendulum's angle θ is measured from straight down, counter-clockwise positive.
* The two-link arm moves in the vertical x–y plane with gravity along −y, as in Lesson 5.1:
  q1 is the angle of link 1 from the x axis, q2 the angle of link 2 relative to link 1. Hanging
  straight down is q = (−π/2, 0). Link i has length L[i], mass m[i], centre of mass lc[i] along
  the link from its joint, and inertia Ic[i] about its centre of mass.
* Potential energy is measured from the height of the base joint (V = 0 there).
* The equations of motion are written  M(q) q̈ + C(q, q̇) q̇ + g(q) = τ.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# 1. The pendulum's energies
def pendulum_energy(theta, thetad, m, lc, I_c, g=9.81):
    """(T, V): kinetic and potential energy of a rigid pendulum (mass m, centre of mass lc from
    the pivot, inertia I_c about its centre of mass) at angle θ from straight down:
        T = ½ (I_c + m lc²) θ̇²        V = −m g lc cos θ."""
    I_p = I_c + m * lc * lc
    return 0.5 * I_p * thetad**2, -m * g * lc * np.cos(theta)


# --------------------------------------------------------------------------
# 2. Lagrange's equation for the pendulum
def pendulum_accel(theta, thetad, tau, m, lc, I_c, b=0.0, g=9.81):
    """θ̈ from Lagrange's equation d/dt(∂ℒ/∂θ̇) − ∂ℒ/∂θ = τ − b θ̇ with ℒ = T − V:
        (I_c + m lc²) θ̈ + m g lc sin θ = τ − b θ̇."""
    I_p = I_c + m * lc * lc
    return (tau - b * thetad - m * g * lc * np.sin(theta)) / I_p


# --------------------------------------------------------------------------
# 3. The two-link arm's mass matrix
def mass_matrix_2r(q, L, m, lc, Ic):
    """M(q), 2 × 2, symmetric and positive definite, from T = ½ q̇ᵀ M q̇:
        M11 = Ic1 + Ic2 + m1 lc1² + m2 (L1² + lc2² + 2 L1 lc2 cos q2)
        M12 = M21 = Ic2 + m2 (lc2² + L1 lc2 cos q2)
        M22 = Ic2 + m2 lc2²
    It depends on the elbow angle q2 only."""
    c2 = np.cos(q[1])
    m22 = Ic[1] + m[1] * lc[1] ** 2
    m12 = m22 + m[1] * L[0] * lc[1] * c2
    m11 = Ic[0] + m[0] * lc[0] ** 2 + Ic[1] + m[1] * (L[0] ** 2 + lc[1] ** 2 + 2 * L[0] * lc[1] * c2)
    return np.array([[m11, m12], [m12, m22]])


# --------------------------------------------------------------------------
# 4. Coriolis and centripetal terms
def coriolis_2r(q, qd, L, m, lc, Ic):
    """C(q, q̇), 2 × 2, with h = −m2 L1 lc2 sin q2 = ½ ∂M11/∂q2:
        C = [[h q̇2,  h (q̇1 + q̇2)],
             [−h q̇1, 0          ]]
    This is the Christoffel-symbol choice, for which Ṁ − 2C is skew-symmetric."""
    h = -m[1] * L[0] * lc[1] * np.sin(q[1])
    return np.array([[h * qd[1], h * (qd[0] + qd[1])], [-h * qd[0], 0.0]])


# --------------------------------------------------------------------------
# 5. Gravity terms
def gravity_2r(q, L, m, lc, g=9.81):
    """g(q) = ∂V/∂q, with V = g (m1 y_c1 + m2 y_c2):
        g1 = (m1 lc1 + m2 L1) g cos q1 + m2 lc2 g cos(q1 + q2)
        g2 = m2 lc2 g cos(q1 + q2)."""
    c1, c12 = np.cos(q[0]), np.cos(q[0] + q[1])
    g2 = m[1] * lc[1] * g * c12
    return np.array([(m[0] * lc[0] + m[1] * L[0]) * g * c1 + g2, g2])


# --------------------------------------------------------------------------
# 6. The arm's energies, straight from the links
def energy_2r(q, qd, L, m, lc, Ic, g=9.81):
    """(T, V) of the two-link arm, computed from each link's motion, not from M:
        T = Σ ½ m_i |v_ci|² + ½ Ic_i ω_i²,   ω1 = q̇1, ω2 = q̇1 + q̇2
        V = Σ m_i g y_ci."""
    t1, t12 = q[0], q[0] + q[1]
    w1, w2 = qd[0], qd[0] + qd[1]
    u1, u12 = np.array([np.cos(t1), np.sin(t1)]), np.array([np.cos(t12), np.sin(t12)])
    perp = lambda u: np.array([-u[1], u[0]])
    pc1, pc2 = lc[0] * u1, L[0] * u1 + lc[1] * u12
    vc1 = w1 * lc[0] * perp(u1)
    vc2 = w1 * L[0] * perp(u1) + w2 * lc[1] * perp(u12)
    T = 0.5 * (m[0] * vc1 @ vc1 + m[1] * vc2 @ vc2 + Ic[0] * w1**2 + Ic[1] * w2**2)
    V = g * (m[0] * pc1[1] + m[1] * pc2[1])
    return T, V


# --------------------------------------------------------------------------
# 7. Coriolis terms for any arm, from its mass matrix
def christoffel_C(mass_matrix, q, qd, eps=1e-6):
    """C(q, q̇) for ANY mechanism, given a function mass_matrix(q) → n × n, from the Christoffel
    symbols of the first kind:
        c_ijk = ½ (∂M_ij/∂q_k + ∂M_ik/∂q_j − ∂M_jk/∂q_i),     C_ij = Σ_k c_ijk q̇_k.
    Use central differences of step eps for the derivatives ∂M/∂q_k."""
    q = np.asarray(q, float)
    qd = np.asarray(qd, float)
    n = len(q)
    dM = np.empty((n, n, n))  # dM[k] = ∂M/∂q_k
    for k in range(n):
        e = np.zeros(n)
        e[k] = eps
        dM[k] = (np.asarray(mass_matrix(q + e)) - np.asarray(mass_matrix(q - e))) / (2 * eps)
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            for k in range(n):
                C[i, j] += 0.5 * (dM[k][i, j] + dM[j][i, k] - dM[i][j, k]) * qd[k]
    return C


# --------------------------------------------------------------------------
# 8. Forward dynamics
def forward_dynamics_2r(q, qd, tau, L, m, lc, Ic, g=9.81):
    """q̈ = M(q)⁻¹ (τ − C(q, q̇) q̇ − g(q)): the accelerations the torques τ produce."""
    M = mass_matrix_2r(q, L, m, lc, Ic)
    rhs = np.asarray(tau, float) - coriolis_2r(q, qd, L, m, lc, Ic) @ np.asarray(qd, float) - gravity_2r(q, L, m, lc, g)
    return np.linalg.solve(M, rhs)


# --------------------------------------------------------------------------
# 9. Simulating the arm (or a double pendulum)
def simulate_2r(q0, qd0, t_end, dt, L, m, lc, Ic, g=9.81, tau=None):
    """(t, Q, QD): integrate the arm from (q0, q̇0) to t_end with fixed steps dt using the classic
    fourth-order Runge–Kutta method on the state x = (q, q̇), ẋ = f(t, x) = (q̇, q̈):
        k1 = f(t, x), k2 = f(t + dt/2, x + dt/2 k1), k3 = f(t + dt/2, x + dt/2 k2),
        k4 = f(t + dt, x + dt k3),     x ← x + dt/6 (k1 + 2 k2 + 2 k3 + k4).
    tau is None (a passive double pendulum) or a function tau(t, q, qd) → 2 joint torques.
    t has N + 1 entries (N = round(t_end / dt)); Q and QD are (N + 1) × 2, starting with q0, q̇0."""
    N = int(round(t_end / dt))

    def f(t, x):
        q, qd = x[:2], x[2:]
        u = np.zeros(2) if tau is None else np.asarray(tau(t, q, qd), float)
        return np.concatenate([qd, forward_dynamics_2r(q, qd, u, L, m, lc, Ic, g)])

    X = np.empty((N + 1, 4))
    X[0] = np.concatenate([np.asarray(q0, float), np.asarray(qd0, float)])
    t = np.arange(N + 1) * dt
    for i in range(N):
        x, ti = X[i], t[i]
        k1 = f(ti, x)
        k2 = f(ti + dt / 2, x + dt / 2 * k1)
        k3 = f(ti + dt / 2, x + dt / 2 * k2)
        k4 = f(ti + dt, x + dt * k3)
        X[i + 1] = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, X[:, :2], X[:, 2:]
