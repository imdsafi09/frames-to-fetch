"""Lesson 6.3 reference solutions: joint-space control of a two-link arm.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* SI units: kg, m, s, N·m. Angles in radians.
* The arm is Lesson 5.2's: it moves in the vertical x–y plane with gravity along −y; q1 is the angle
  of link 1 from the x axis, q2 the angle of link 2 relative to link 1; hanging straight down is
  q = (−π/2, 0). An arm is a dict with lists L, m, lc, Ic (lengths, masses, centre-of-mass distances
  from each joint, inertias about each centre of mass).
* The equations of motion are  M(q) q̈ + C(q, q̇) q̇ + g(q) = τ.
* Gains Kp, Kd may be scalars or length-2 arrays (one gain per joint).
* A reference trajectory gives q_ref, q̇_ref, q̈_ref; the tracking error is e = q_ref − q.
"""

from __future__ import annotations

import numpy as np

ARM = dict(L=[0.4, 0.3], m=[3.0, 2.0], lc=[0.18, 0.14], Ic=[0.05, 0.02])


# ==========================================================================
# Given: the arm's dynamics (Lesson 5.2) and a smooth reference
def mass_matrix(q, arm):
    """M(q), 2 × 2, symmetric positive definite."""
    L, m, lc, Ic = arm["L"], arm["m"], arm["lc"], arm["Ic"]
    c2 = np.cos(q[1])
    m22 = Ic[1] + m[1] * lc[1] ** 2
    m12 = m22 + m[1] * L[0] * lc[1] * c2
    m11 = Ic[0] + m[0] * lc[0] ** 2 + Ic[1] + m[1] * (L[0] ** 2 + lc[1] ** 2 + 2 * L[0] * lc[1] * c2)
    return np.array([[m11, m12], [m12, m22]])


def coriolis(q, qd, arm):
    """C(q, q̇), the Christoffel-symbol choice (Ṁ − 2C skew-symmetric)."""
    L, m, lc = arm["L"], arm["m"], arm["lc"]
    h = -m[1] * L[0] * lc[1] * np.sin(q[1])
    return np.array([[h * qd[1], h * (qd[0] + qd[1])], [-h * qd[0], 0.0]])


def gravity(q, arm, g=9.81):
    """g(q) = ∂V/∂q."""
    L, m, lc = arm["L"], arm["m"], arm["lc"]
    c1, c12 = np.cos(q[0]), np.cos(q[0] + q[1])
    g2 = m[1] * lc[1] * g * c12
    return np.array([(m[0] * lc[0] + m[1] * L[0]) * g * c1 + g2, g2])


def forward_dynamics(q, qd, tau, arm):
    """q̈ = M⁻¹ (τ − C q̇ − g)."""
    rhs = np.asarray(tau, float) - coriolis(q, qd, arm) @ np.asarray(qd, float) - gravity(q, arm)
    return np.linalg.solve(mass_matrix(q, arm), rhs)


def quintic_ref(q_start, q_goal, T, t):
    """(q_ref, q̇_ref, q̈_ref) at time t of a rest-to-rest quintic move from q_start to q_goal in T
    seconds (s = t/T, blend 10s³ − 15s⁴ + 6s⁵), held at q_goal after T. Lesson 7.1 derives it."""
    q_start, q_goal = np.asarray(q_start, float), np.asarray(q_goal, float)
    s = min(max(t / T, 0.0), 1.0)
    d = q_goal - q_start
    b = 10 * s**3 - 15 * s**4 + 6 * s**5
    bd = (30 * s**2 - 60 * s**3 + 30 * s**4) / T
    bdd = (60 * s - 180 * s**2 + 120 * s**3) / T**2
    return q_start + b * d, bd * d, bdd * d


# ==========================================================================
# 1. Independent-joint PD
def pd_torque(q, qd, q_des, Kp, Kd):
    """τ = Kp (q_des − q) − Kd q̇: a spring to the target and a damper on the joint speed."""
    q, qd = np.asarray(q, float), np.asarray(qd, float)
    return np.asarray(Kp) * (np.asarray(q_des, float) - q) - np.asarray(Kd) * qd


# --------------------------------------------------------------------------
# 2. Where PD alone comes to rest
def pd_droop(q_des, Kp, arm, tol=1e-12, max_iter=100):
    """The equilibrium q* of the arm under PD alone: at rest the spring holds gravity,
        Kp (q_des − q*) = g(q*).
    Solve it with Newton's method from q = q_des, using the Jacobian of
    F(q) = Kp (q_des − q) − g(q), i.e. −diag(Kp) − ∂g/∂q (central differences, step 1e-7)."""
    q_des = np.asarray(q_des, float)
    Kp = np.broadcast_to(np.asarray(Kp, float), (2,))
    F = lambda q: Kp * (q_des - q) - gravity(q, arm)
    q = q_des.copy()
    for _ in range(max_iter):
        Fq = F(q)
        J = np.empty((2, 2))
        for k in range(2):
            e = np.zeros(2)
            e[k] = 1e-7
            J[:, k] = (F(q + e) - F(q - e)) / 2e-7
        step = np.linalg.solve(J, -Fq)
        q = q + step
        if np.max(np.abs(step)) < tol:
            break
    return q


# --------------------------------------------------------------------------
# 3. PD with gravity compensation
def pd_gravity_torque(q, qd, q_des, Kp, Kd, arm):
    """τ = Kp (q_des − q) − Kd q̇ + g(q): the model cancels gravity and the PD only has to move
    the arm. Uses the arm's gravity model (which may be wrong: pass the model you believe in)."""
    return pd_torque(q, qd, q_des, Kp, Kd) + gravity(q, arm)


# --------------------------------------------------------------------------
# 4. The Lyapunov function that proves it
def lyapunov_V(q, qd, q_des, Kp, arm):
    """V = ½ q̇ᵀ M(q) q̇ + ½ eᵀ Kp e, e = q_des − q: the kinetic energy plus the energy in the
    PD 'springs'. Under PD + gravity compensation  V̇ = −q̇ᵀ Kd q̇ ≤ 0."""
    q, qd = np.asarray(q, float), np.asarray(qd, float)
    e = np.asarray(q_des, float) - q
    return 0.5 * qd @ mass_matrix(q, arm) @ qd + 0.5 * e @ (np.asarray(Kp) * e)


# --------------------------------------------------------------------------
# 5. Gains for a chosen error response
def ct_gains(omega_n, zeta):
    """(Kp, Kd) that make  ë + Kd ė + Kp e = 0  a second-order system with natural frequency ωn
    and damping ratio ζ:  Kp = ωn²,  Kd = 2 ζ ωn  (units 1/s² and 1/s: acceleration gains)."""
    return omega_n**2, 2 * zeta * omega_n


# --------------------------------------------------------------------------
# 6. Computed torque (inverse-dynamics control)
def computed_torque(q, qd, q_ref, qd_ref, qdd_ref, Kp, Kd, arm):
    """τ = M(q) v + C(q, q̇) q̇ + g(q),   v = q̈_ref + Kd (q̇_ref − q̇) + Kp (q_ref − q).
    If the model `arm` is exact, the closed loop is q̈ = v, so each joint's error obeys
    ë + Kd ė + Kp e = 0, the same in every configuration."""
    q, qd = np.asarray(q, float), np.asarray(qd, float)
    v = (np.asarray(qdd_ref, float) + np.asarray(Kd) * (np.asarray(qd_ref, float) - qd)
         + np.asarray(Kp) * (np.asarray(q_ref, float) - q))
    return mass_matrix(q, arm) @ v + coriolis(q, qd, arm) @ qd + gravity(q, arm)


# --------------------------------------------------------------------------
# 7. PD plus feed-forward along the reference
def feedforward_torque(q, qd, q_ref, qd_ref, qdd_ref, Kp, Kd, arm):
    """τ = M(q_ref) q̈_ref + C(q_ref, q̇_ref) q̇_ref + g(q_ref) + Kp (q_ref − q) + Kd (q̇_ref − q̇).
    The model is evaluated on the REFERENCE, so it can be computed ahead of time; only the PD
    (torque gains here) reacts to the measured state."""
    q_ref, qd_ref = np.asarray(q_ref, float), np.asarray(qd_ref, float)
    tau_ff = mass_matrix(q_ref, arm) @ np.asarray(qdd_ref, float) + coriolis(q_ref, qd_ref, arm) @ qd_ref + gravity(q_ref, arm)
    return tau_ff + np.asarray(Kp) * (q_ref - np.asarray(q, float)) + np.asarray(Kd) * (qd_ref - np.asarray(qd, float))


# --------------------------------------------------------------------------
# 8. An unknown payload
def add_payload(arm, mp):
    """A copy of `arm` carrying a point mass mp at the tip of link 2. Link 2's mass, centre of mass
    and inertia about its centre of mass change:
        m2' = m2 + mp,   lc2' = (m2 lc2 + mp L2) / m2',
        Ic2' = Ic2 + m2 (lc2 − lc2')² + mp (L2 − lc2')²      (parallel-axis theorem)."""
    L, m, lc, Ic = arm["L"], arm["m"], arm["lc"], arm["Ic"]
    m2 = m[1] + mp
    lc2 = (m[1] * lc[1] + mp * L[1]) / m2
    Ic2 = Ic[1] + m[1] * (lc[1] - lc2) ** 2 + mp * (L[1] - lc2) ** 2
    return dict(L=list(L), m=[m[0], m2], lc=[lc[0], lc2], Ic=[Ic[0], Ic2])


# --------------------------------------------------------------------------
# 9. Simulating a controlled arm
def simulate_control(controller, q0, qd0, t_end, dt, arm, tau_max=np.inf):
    """(t, Q, QD, TAU): run `controller(t, q, qd) → τ` as a digital controller on the true `arm`.
    Every step: compute τ from the state at the start of the step, clip each joint to ±tau_max,
    hold it for the step and integrate the arm with one classic RK4 step of size dt.
    t has N + 1 = round(t_end / dt) + 1 entries; Q, QD, TAU are (N + 1) × 2, and the last TAU is
    the torque the controller asks for at the final state."""
    N = int(round(t_end / dt))
    t = np.arange(N + 1) * dt
    Q, QD, TAU = np.empty((N + 1, 2)), np.empty((N + 1, 2)), np.empty((N + 1, 2))
    x = np.concatenate([np.asarray(q0, float), np.asarray(qd0, float)])
    for i in range(N + 1):
        q, qd = x[:2], x[2:]
        tau = np.clip(np.asarray(controller(t[i], q, qd), float), -tau_max, tau_max)
        Q[i], QD[i], TAU[i] = q, qd, tau
        if i == N:
            break
        f = lambda x: np.concatenate([x[2:], forward_dynamics(x[:2], x[2:], tau, arm)])
        k1 = f(x)
        k2 = f(x + dt / 2 * k1)
        k3 = f(x + dt / 2 * k2)
        k4 = f(x + dt * k3)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, Q, QD, TAU
