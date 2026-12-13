"""Lesson 6.4 reference solutions: task-space control, impedance and admittance.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* SI units: kg, m, s, N, N·m. Angles in radians.
* The arm is Lessons 5.2 and 6.3's two-link arm in the vertical x–y plane, gravity along −y, joint
  angles q = (q1, q2) as before. An arm is a dict with lists L, m, lc, Ic.
* The task space is the hand position x = (x, y) in the base frame. J(q) is the 2 × 2 Jacobian,
  ẋ = J q̇. A force f on the hand produces joint torques Jᵀ f (Lesson 4.3).
* The equations of motion with a force f_ext on the hand:  M q̈ + C q̇ + g = τ + Jᵀ f_ext.
* Gains may be scalars or 2 × 2 matrices; a scalar k means k·I.
* A wall is a tuple (x_wall, k_wall, b_wall): a vertical surface at x = x_wall, solid for x ≥ x_wall.
"""

from __future__ import annotations

import numpy as np

ARM = dict(L=[0.4, 0.3], m=[3.0, 2.0], lc=[0.18, 0.14], Ic=[0.05, 0.02])


def _mat(K):
    """A scalar gain as k·I, a matrix as itself."""
    K = np.asarray(K, float)
    return K * np.eye(2) if K.ndim == 0 else K


# ==========================================================================
# Given: the arm's dynamics (Lesson 5.2) and kinematics (Lessons 2–4)
def mass_matrix(q, arm):
    L, m, lc, Ic = arm["L"], arm["m"], arm["lc"], arm["Ic"]
    c2 = np.cos(q[1])
    m22 = Ic[1] + m[1] * lc[1] ** 2
    m12 = m22 + m[1] * L[0] * lc[1] * c2
    m11 = Ic[0] + m[0] * lc[0] ** 2 + Ic[1] + m[1] * (L[0] ** 2 + lc[1] ** 2 + 2 * L[0] * lc[1] * c2)
    return np.array([[m11, m12], [m12, m22]])


def coriolis(q, qd, arm):
    h = -arm["m"][1] * arm["L"][0] * arm["lc"][1] * np.sin(q[1])
    return np.array([[h * qd[1], h * (qd[0] + qd[1])], [-h * qd[0], 0.0]])


def gravity(q, arm, g=9.81):
    L, m, lc = arm["L"], arm["m"], arm["lc"]
    g2 = m[1] * lc[1] * g * np.cos(q[0] + q[1])
    return np.array([(m[0] * lc[0] + m[1] * L[0]) * g * np.cos(q[0]) + g2, g2])


def fk(q, arm):
    """Hand position (x, y)."""
    L = arm["L"]
    return np.array([L[0] * np.cos(q[0]) + L[1] * np.cos(q[0] + q[1]),
                     L[0] * np.sin(q[0]) + L[1] * np.sin(q[0] + q[1])])


def jacobian(q, arm):
    """J(q), 2 × 2, with ẋ = J q̇."""
    L = arm["L"]
    s1, c1, s12, c12 = np.sin(q[0]), np.cos(q[0]), np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    return np.array([[-L[0] * s1 - L[1] * s12, -L[1] * s12], [L[0] * c1 + L[1] * c12, L[1] * c12]])


def ik(x, arm, elbow=1):
    """Joint angles that put the hand at x; elbow = +1 or −1 picks the branch (sign of q2)."""
    L1, L2 = arm["L"]
    c2 = np.clip((x[0] ** 2 + x[1] ** 2 - L1**2 - L2**2) / (2 * L1 * L2), -1.0, 1.0)
    q2 = elbow * np.arccos(c2)
    q1 = np.arctan2(x[1], x[0]) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    return np.array([q1, q2])


# ==========================================================================
# 1. The hand's acceleration from joint speeds alone
def jdot_qdot(q, qd, arm):
    """J̇ q̇: the hand acceleration when q̈ = 0, so that ẍ = J q̈ + J̇ q̇. For the 2R arm, with
    ω1 = q̇1 and ω12 = q̇1 + q̇2:
        J̇ q̇ = −L1 ω1² (cos q1, sin q1) − L2 ω12² (cos(q1+q2), sin(q1+q2))   (centripetal)."""
    L = arm["L"]
    w1, w12 = qd[0], qd[0] + qd[1]
    t1, t12 = q[0], q[0] + q[1]
    return -L[0] * w1**2 * np.array([np.cos(t1), np.sin(t1)]) - L[1] * w12**2 * np.array([np.cos(t12), np.sin(t12)])


# --------------------------------------------------------------------------
# 2. Jacobian-transpose control: a spring and damper at the hand
def jt_control(q, qd, x_des, Kx, Dx, arm):
    """τ = Jᵀ (Kx (x_des − x) − Dx ẋ) + g(q), with x = fk(q) and ẋ = J q̇.
    The hand is pulled to x_des by a virtual spring Kx (N/m) and damped by Dx (N·s/m); gravity is
    compensated in joint space. No inverse of J or M is needed."""
    J = jacobian(q, arm)
    x, xd = fk(q, arm), J @ np.asarray(qd, float)
    f = _mat(Kx) @ (np.asarray(x_des, float) - x) - _mat(Dx) @ xd
    return J.T @ f + gravity(q, arm)


# --------------------------------------------------------------------------
# 3. How heavy the hand feels
def task_space_mass(q, arm):
    """Λ(q) = (J M⁻¹ Jᵀ)⁻¹, the operational-space mass matrix: the force f = Λ ẍ needed to
    accelerate the hand (from rest, gravity aside). It depends on the pose and the direction."""
    J = jacobian(q, arm)
    return np.linalg.inv(J @ np.linalg.solve(mass_matrix(q, arm), J.T))


# --------------------------------------------------------------------------
# 4. Operational-space (task-space inverse-dynamics) control
def operational_space_torque(q, qd, x_ref, xd_ref, xdd_ref, Kp, Kd, arm):
    """Choose a hand acceleration a = ẍ_ref + Kd (ẋ_ref − ẋ) + Kp (x_ref − x) and produce it:
    q̈ = J⁻¹ (a − J̇ q̇), so  τ = M(q) q̈ + C(q, q̇) q̇ + g(q).
    Then the hand error obeys ë + Kd ė + Kp e = 0 in task space (Kp, Kd in 1/s², 1/s)."""
    q, qd = np.asarray(q, float), np.asarray(qd, float)
    J = jacobian(q, arm)
    x, xd = fk(q, arm), J @ qd
    a = (np.asarray(xdd_ref, float) + _mat(Kd) @ (np.asarray(xd_ref, float) - xd)
         + _mat(Kp) @ (np.asarray(x_ref, float) - x))
    qdd = np.linalg.solve(J, a - jdot_qdot(q, qd, arm))
    return mass_matrix(q, arm) @ qdd + coriolis(q, qd, arm) @ qd + gravity(q, arm)


# --------------------------------------------------------------------------
# 5. A wall
def wall_force(x, xd, wall):
    """Force (fx, fy) a wall (x_wall, k_wall, b_wall) exerts on the hand at x with velocity ẋ.
    With penetration δ = x[0] − x_wall > 0 the wall pushes back along −x with a spring and damper,
    fx = −(k δ + b ẋ_x), but it can only push, never pull: fx = −max(0, k δ + b ẋ_x).
    Out of contact (δ ≤ 0), or with wall None, the force is zero."""
    if wall is None:
        return np.zeros(2)
    xw, k, b = wall
    delta = x[0] - xw
    if delta <= 0:
        return np.zeros(2)
    return np.array([-max(0.0, k * delta + b * xd[0]), 0.0])


# --------------------------------------------------------------------------
# 6. Pressing on a wall: two springs in series
def contact_equilibrium(K, k_wall, d):
    """(force, penetration) at rest when an impedance controller with stiffness K (N/m) aims its
    set-point d metres beyond a wall of stiffness k_wall. The controller's spring and the wall's
    act in series:  force = K k_wall / (K + k_wall) · d,   penetration = force / k_wall.
    For d ≤ 0 (set-point in free space) both are zero."""
    if d <= 0:
        return 0.0, 0.0
    f = K * k_wall / (K + k_wall) * d
    return f, f / k_wall


# --------------------------------------------------------------------------
# 7. Impedance control with a force sensor
def impedance_torque(q, qd, x0, Md, Dd, Kd, f_ext, arm):
    """Make the hand behave like a mass–spring–damper about x0 when pushed by the measured force:
        Md ẍ + Dd ẋ + Kd (x − x0) = f_ext.
    Solve for the hand acceleration a = Md⁻¹ (f_ext − Dd ẋ − Kd (x − x0)), find q̈ = J⁻¹(a − J̇ q̇),
    and remember that the real force also acts on the arm, M q̈ + C q̇ + g = τ + Jᵀ f_ext:
        τ = M q̈ + C q̇ + g − Jᵀ f_ext."""
    q, qd = np.asarray(q, float), np.asarray(qd, float)
    J = jacobian(q, arm)
    x, xd = fk(q, arm), J @ qd
    f_ext = np.asarray(f_ext, float)
    a = np.linalg.solve(_mat(Md), f_ext - _mat(Dd) @ xd - _mat(Kd) @ (x - np.asarray(x0, float)))
    qdd = np.linalg.solve(J, a - jdot_qdot(q, qd, arm))
    return mass_matrix(q, arm) @ qdd + coriolis(q, qd, arm) @ qd + gravity(q, arm) - J.T @ f_ext


# --------------------------------------------------------------------------
# 8. Admittance control: force in, motion out
def admittance_step(state, f_ext, dt, Ma, Da, Ka, x0):
    """One step of the admittance model  Ma v̇ + Da v + Ka (xc − x0) = f_ext, which turns a measured
    force into a commanded hand motion (xc, v) for a stiff position controller to follow.
    state = (xc, v), each a length-2 array. Semi-implicit Euler:
        v ← v + dt · Ma⁻¹ (f_ext − Da v − Ka (xc − x0)),   xc ← xc + dt · v   (with the new v).
    Returns the new (xc, v)."""
    xc, v = np.asarray(state[0], float), np.asarray(state[1], float)
    acc = np.linalg.solve(_mat(Ma), np.asarray(f_ext, float) - _mat(Da) @ v - _mat(Ka) @ (xc - np.asarray(x0, float)))
    v = v + dt * acc
    return xc + dt * v, v


# --------------------------------------------------------------------------
# 9. Simulating the arm in contact
def simulate_task(controller, q0, qd0, t_end, dt, arm, wall=None, f_push=None):
    """(t, Q, QD, TAU, F): run `controller(t, q, qd, f_meas) → τ` on the arm at a fixed period dt.
    The external force on the hand is the wall's force (exercise 5) plus f_push(t) if given (a person
    pushing). Each step:
      * f_meas = the external force at the start of the step (what a wrist force sensor reads);
      * τ = controller(t, q, qd, f_meas), held for the step;
      * one RK4 step of  M q̈ + C q̇ + g = τ + Jᵀ f_ext, with f_ext re-evaluated at every RK4 stage
        (the wall is physics, not the controller).
    t has N + 1 = round(t_end / dt) + 1 entries; Q, QD, TAU, F are (N + 1) × 2, with F the measured
    force at each sample and the last TAU the controller's output at the final state."""
    N = int(round(t_end / dt))
    t = np.arange(N + 1) * dt
    Q, QD, TAU, F = (np.empty((N + 1, 2)) for _ in range(4))

    def f_ext(ti, q, qd):
        f = wall_force(fk(q, arm), jacobian(q, arm) @ qd, wall)
        return f + (np.asarray(f_push(ti), float) if f_push is not None else 0.0)

    def deriv(ti, x, tau):
        q, qd = x[:2], x[2:]
        rhs = tau + jacobian(q, arm).T @ f_ext(ti, q, qd) - coriolis(q, qd, arm) @ qd - gravity(q, arm)
        return np.concatenate([qd, np.linalg.solve(mass_matrix(q, arm), rhs)])

    x = np.concatenate([np.asarray(q0, float), np.asarray(qd0, float)])
    for i in range(N + 1):
        q, qd = x[:2], x[2:]
        fm = f_ext(t[i], q, qd)
        tau = np.asarray(controller(t[i], q, qd, fm), float)
        Q[i], QD[i], TAU[i], F[i] = q, qd, tau, fm
        if i == N:
            break
        k1 = deriv(t[i], x, tau)
        k2 = deriv(t[i] + dt / 2, x + dt / 2 * k1, tau)
        k3 = deriv(t[i] + dt / 2, x + dt / 2 * k2, tau)
        k4 = deriv(t[i] + dt, x + dt * k3, tau)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, Q, QD, TAU, F
