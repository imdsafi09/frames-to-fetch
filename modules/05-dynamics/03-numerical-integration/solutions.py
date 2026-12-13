"""Lesson 5.3 reference solutions: numerical integration, from Euler to RK4, and energy drift.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* A first-order system is ẋ = f(t, x), with x a numpy array; one step advances (t, x) by h.
* A mechanical system is written with positions q and velocities v, q̇ = v, v̇ = a(t, q, v);
  `accel` is the function a. Velocity Verlet needs accelerations that depend on q only.
* The test oscillator is q̈ = −ω² q, with state x = (q, v).
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# 1. Explicit (forward) Euler
def euler_step(f, t, x, h):
    """x_{k+1} = x_k + h f(t_k, x_k): follow the slope at the start of the step. First order."""
    return np.asarray(x, float) + h * np.asarray(f(t, x), float)


# --------------------------------------------------------------------------
# 2. Semi-implicit (symplectic) Euler
def semi_implicit_euler_step(accel, t, q, v, h):
    """(q, v) after one step, updating the velocity first and moving with the NEW velocity:
        v_{k+1} = v_k + h a(t_k, q_k, v_k)
        q_{k+1} = q_k + h v_{k+1}
    Same cost as explicit Euler, but its energy error stays bounded on oscillators."""
    q, v = np.asarray(q, float), np.asarray(v, float)
    v_new = v + h * np.asarray(accel(t, q, v), float)
    return q + h * v_new, v_new


# --------------------------------------------------------------------------
# 3. The midpoint method (second-order Runge–Kutta)
def midpoint_step(f, t, x, h):
    """Take a half Euler step to the middle, then use the slope there for the whole step:
        k1 = f(t, x),  k2 = f(t + h/2, x + h/2 k1),  x_{k+1} = x + h k2."""
    x = np.asarray(x, float)
    k1 = np.asarray(f(t, x), float)
    return x + h * np.asarray(f(t + h / 2, x + h / 2 * k1), float)


# --------------------------------------------------------------------------
# 4. Classic fourth-order Runge–Kutta
def rk4_step(f, t, x, h):
    """k1 = f(t, x), k2 = f(t + h/2, x + h/2 k1), k3 = f(t + h/2, x + h/2 k2), k4 = f(t + h, x + h k3),
    x_{k+1} = x + h/6 (k1 + 2 k2 + 2 k3 + k4). Fourth order, four evaluations of f per step."""
    x = np.asarray(x, float)
    k1 = np.asarray(f(t, x), float)
    k2 = np.asarray(f(t + h / 2, x + h / 2 * k1), float)
    k3 = np.asarray(f(t + h / 2, x + h / 2 * k2), float)
    k4 = np.asarray(f(t + h, x + h * k3), float)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# --------------------------------------------------------------------------
# 5. Velocity Verlet
def velocity_verlet_step(accel, q, v, h, a=None):
    """(q, v, a) after one step, for accelerations a(q) that depend on position only:
        q_{k+1} = q_k + h v_k + ½ h² a_k
        v_{k+1} = v_k + ½ h (a_k + a_{k+1}),   a_{k+1} = a(q_{k+1})
    Second order, symplectic, and only ONE new evaluation of a per step: pass the returned a
    back in as `a` next time (if a is None, compute a(q) first)."""
    q, v = np.asarray(q, float), np.asarray(v, float)
    a = np.asarray(accel(q), float) if a is None else np.asarray(a, float)
    q_new = q + h * v + 0.5 * h * h * a
    a_new = np.asarray(accel(q_new), float)
    return q_new, v + 0.5 * h * (a + a_new), a_new


# --------------------------------------------------------------------------
# 6. Measuring the order of a method
def convergence_order(hs, errors):
    """The order p in error ≈ C h^p: the slope of the least-squares line through
    (log h, log error)."""
    return float(np.polyfit(np.log(np.asarray(hs, float)), np.log(np.asarray(errors, float)), 1)[0])


# --------------------------------------------------------------------------
# 7. What one step does to an oscillator
def oscillator_step_matrix(step, h, omega):
    """The 2 × 2 matrix A with x_{k+1} = A x_k for the oscillator q̈ = −ω² q, x = (q, v), where
    step(f, t, x, h) is a one-step method for ẋ = f(t, x) (any linear one-step method). Every
    such method maps x linearly, so the columns of A are the images of the unit vectors:
        A[:, j] = step(f, 0, e_j, h),   f(t, x) = (v, −ω² q).
    |eigenvalues of A| > 1: the method adds energy every step; < 1: it removes it."""
    f = lambda t, x: np.array([x[1], -omega**2 * x[0]])
    return np.column_stack([np.asarray(step(f, 0.0, e, h), float) for e in np.eye(2)])


# --------------------------------------------------------------------------
# 8. Adaptive step size by step doubling
def rk4_adaptive_step(f, t, x, h, tol):
    """One attempt at an adaptive RK4 step. Take one step of h (x1) and two steps of h/2 (x2);
    the difference estimates the error of x2:  err = max|x2 − x1| / 15.
    If err ≤ tol the step is accepted: return (x2 + (x2 − x1)/15, t + h, h_next, True) (the
    correction makes it fifth order); otherwise return (x, t, h_next, False). Either way
        h_next = h · min(4, max(0.1, 0.9 (tol / err)^(1/5)))     (h_next = 4 h if err = 0)."""
    x = np.asarray(x, float)
    x1 = rk4_step(f, t, x, h)
    xm = rk4_step(f, t, x, h / 2)
    x2 = rk4_step(f, t + h / 2, xm, h / 2)
    err = float(np.max(np.abs(x2 - x1))) / 15.0
    h_next = h * (4.0 if err == 0 else min(4.0, max(0.1, 0.9 * (tol / err) ** 0.2)))
    if err <= tol:
        return x2 + (x2 - x1) / 15.0, t + h, h_next, True
    return x, t, h_next, False


# --------------------------------------------------------------------------
# 9. Implicit (backward) Euler for stiff systems
def implicit_euler_step(f, jac, t, x, h, iters=20, tol=1e-12):
    """Solve x_{k+1} = x_k + h f(t + h, x_{k+1}) for x_{k+1} with Newton's method, starting from
    x_k: with r(y) = y − x_k − h f(t + h, y), repeat  y ← y − (1 − h J(t + h, y))⁻¹ r(y)  until
    the update is smaller than tol (at most iters times). jac(t, x) is the Jacobian ∂f/∂x.
    Stable for any step on a decaying or oscillating linear system, but it damps oscillations."""
    x = np.asarray(x, float)
    y = x.copy()
    I = np.eye(len(x))
    for _ in range(iters):
        r = y - x - h * np.asarray(f(t + h, y), float)
        dy = np.linalg.solve(I - h * np.asarray(jac(t + h, y), float), r)
        y = y - dy
        if np.max(np.abs(dy)) < tol:
            break
    return y
