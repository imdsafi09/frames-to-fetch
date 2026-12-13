"""Lesson 6.1 reference solutions: feedback and PID control of a robot joint.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* The plant is a robot joint driven by a torque-controlled motor:
      J θ̈ + b θ̇ = τ + τ_load,
  with J the inertia seen by the joint (link plus reflected motor inertia, kg·m²), b the viscous
  friction (N·m·s/rad), τ the commanded torque and τ_load any other torque (gravity, a payload).
  Its transfer function from torque to angle is  Θ(s)/T(s) = 1 / (s (J s + b)).
* The controller sees the setpoint r and the measured angle y = θ, and the error is e = r − y.
* PID:  τ = Kp e + Ki ∫e dt + Kd de/dt. With the derivative taken on the measurement (−dy/dt
  instead of de/dt) a step in r doesn't produce a torque spike ("derivative kick").
* Discrete controllers run every dt seconds and hold their output until the next sample.
"""

from __future__ import annotations

import numpy as np


# ==========================================================================
# 1. Choosing PD gains by placing the poles
def pd_gains(omega_n, zeta, J, b):
    """(Kp, Kd) that give the PD-controlled joint the closed-loop characteristic polynomial
        J s² + (b + Kd) s + Kp  =  J (s² + 2 ζ ωn s + ωn²),
    so  Kp = J ωn²  and  Kd = 2 ζ ωn J − b."""
    return J * omega_n**2, 2 * zeta * omega_n * J - b


# --------------------------------------------------------------------------
# 2. What ζ and ωn mean for a step response
def second_order_specs(zeta, omega_n):
    """(overshoot, t_peak, t_settle) of the step response of  ωn² / (s² + 2ζωn s + ωn²):
        overshoot = exp(−ζπ / sqrt(1 − ζ²))      (a fraction: 0.05 means 5%)
        t_peak    = π / (ωn sqrt(1 − ζ²))
        t_settle  ≈ 4 / (ζ ωn)                   (2% band, from the decay envelope)
    For ζ ≥ 1 there is no overshoot and no peak: return (0.0, inf, 4 / (ζ ωn))."""
    if zeta >= 1:
        return 0.0, np.inf, 4.0 / (zeta * omega_n)
    wd = omega_n * np.sqrt(1 - zeta**2)
    return float(np.exp(-zeta * np.pi / np.sqrt(1 - zeta**2))), float(np.pi / wd), 4.0 / (zeta * omega_n)


# --------------------------------------------------------------------------
# 3. The closed-loop poles of the PID-controlled joint
def closed_loop_poles(kp, ki, kd, J, b):
    """The roots of the closed-loop characteristic polynomial of the joint under PID:
        J s³ + (b + Kd) s² + Kp s + Ki = 0.
    With Ki = 0 (PD) the polynomial is the quadratic J s² + (b + Kd) s + Kp: return its 2 roots.
    Return them as a complex numpy array (np.roots)."""
    if ki == 0:
        return np.roots([J, b + kd, kp]).astype(complex)
    return np.roots([J, b + kd, kp, ki]).astype(complex)


# --------------------------------------------------------------------------
# 4. Stability without computing roots: Routh–Hurwitz
def is_stable(kp, ki, kd, J, b):
    """True if every closed-loop pole is in the open left half-plane, from the Routh–Hurwitz
    conditions instead of the roots:
      * PD (Ki = 0), a₂ s² + a₁ s + a₀:  all coefficients > 0;
      * PID, a₃ s³ + a₂ s² + a₁ s + a₀:  all coefficients > 0 and a₂ a₁ > a₃ a₀,
        here (b + Kd) Kp > J Ki: too much integral gain destabilises the loop."""
    a3, a2, a1, a0 = J, b + kd, kp, ki
    if ki == 0:
        return bool(a3 > 0 and a2 > 0 and a1 > 0)
    return bool(a3 > 0 and a2 > 0 and a1 > 0 and a0 > 0 and a2 * a1 > a3 * a0)


# --------------------------------------------------------------------------
# 5. Measuring a step response
def step_metrics(t, y, target, y0=0.0):
    """Performance numbers of a step response y(t) from y0 towards target (either direction):
        "overshoot":     how far y goes past the target, as a fraction of the step |target − y0|
                         (0 if it never passes it)
        "rise_time":     time from first reaching 10% of the step to first reaching 90%
                         (inf if it never reaches 90%)
        "settling_time": the first time after which y stays within 2% of the step from the target
                         (inf if it is still outside the band at the last sample)
        "ss_error":      target − y at the last sample
    Use the sample times themselves (no interpolation)."""
    t, y = np.asarray(t, float), np.asarray(y, float)
    step = target - y0
    frac = (y - y0) / step  # 0 at the start, 1 at the target
    overshoot = max(0.0, float(np.max(frac) - 1.0))
    i10 = np.argmax(frac >= 0.1) if np.any(frac >= 0.1) else None
    i90 = np.argmax(frac >= 0.9) if np.any(frac >= 0.9) else None
    rise = float(t[i90] - t[i10]) if i90 is not None and i10 is not None else np.inf
    outside = np.abs(y - target) > 0.02 * abs(step)
    if outside[-1]:
        settle = np.inf
    elif not outside.any():
        settle = float(t[0])
    else:
        settle = float(t[np.nonzero(outside)[0][-1] + 1])
    return {"overshoot": overshoot, "rise_time": rise, "settling_time": settle, "ss_error": float(target - y[-1])}


# --------------------------------------------------------------------------
# 6. One step of a discrete PID controller
def pid_step(state, r, y, dt, kp, ki, kd):
    """One sample of a discrete PID controller with the derivative on the measurement.
    state = (integral, y_prev); y_prev is None on the very first call (then the derivative is 0).
        e = r − y
        integral ← integral + e dt                    (integrate first, then use it)
        dy = (y − y_prev) / dt
        u = Kp e + Ki integral − Kd dy
    Return (u, new_state) with new_state = (integral, y)."""
    integral, y_prev = state
    e = r - y
    integral = integral + e * dt
    dy = 0.0 if y_prev is None else (y - y_prev) / dt
    return kp * e + ki * integral - kd * dy, (integral, y)


# --------------------------------------------------------------------------
# 7. A filtered derivative
def filtered_derivative(d_prev, y, y_prev, dt, tau):
    """The derivative of y passed through a first-order low-pass filter with time constant tau,
    τ ḋ + d = ẏ, discretised with backward Euler:
        d = (τ d_prev + (y − y_prev)) / (τ + dt).
    With τ = 0 this is the raw finite difference (y − y_prev) / dt. A measurement that jumps by
    one encoder count makes the raw derivative spike; the filter spreads it over about τ seconds."""
    return (tau * d_prev + (y - y_prev)) / (tau + dt)


# --------------------------------------------------------------------------
# 8. Saturation and anti-windup
def pid_step_antiwindup(state, r, y, dt, kp, ki, kd, u_max, tau_f=0.0, antiwindup=True):
    """One sample of a PID controller whose output is limited to |u| ≤ u_max (the motor's torque
    limit), with a filtered derivative on the measurement (exercise 7) and conditional
    integration as anti-windup.
    state = (integral, y_prev, d_filt); y_prev is None on the first call (derivative 0).
        e = r − y;  d = filtered_derivative(d_filt, y, y_prev, dt, tau_f)   (0 on the first call)
        trial integral I' = integral + e dt;  u = Kp e + Ki I' − Kd d
        anti-windup: if |u| > u_max and u has the same sign as e, the integral would only push
        further into the limit: keep the old integral (and recompute u with it);
        finally clip u to [−u_max, u_max].
    With antiwindup=False the integral always integrates (and winds up).
    Return (u, new_state) with new_state = (integral, y, d)."""
    integral, y_prev, d_filt = state
    e = r - y
    d = 0.0 if y_prev is None else filtered_derivative(d_filt, y, y_prev, dt, tau_f)
    trial = integral + e * dt
    u = kp * e + ki * trial - kd * d
    if antiwindup and abs(u) > u_max and np.sign(u) == np.sign(e):
        u = kp * e + ki * integral - kd * d
    else:
        integral = trial
    return float(np.clip(u, -u_max, u_max)), (integral, y, d)


# --------------------------------------------------------------------------
# 9. The closed loop
def simulate_joint(gains, r, T, dt, J, b, tau_load=0.0, u_max=np.inf, antiwindup=True, theta0=0.0):
    """Simulate the joint under PID control from rest at theta0 for T seconds, controller and
    plant both stepping at dt. gains = (Kp, Ki, Kd); r is the setpoint (a constant); tau_load is a
    constant torque or a function tau_load(theta).
    Each step k: the controller reads θ_k and computes u_k with pid_step_antiwindup (exercise 8,
    no derivative filter), then the plant takes one semi-implicit Euler step with u_k held:
        θ̈ = (u_k + τ_load(θ_k) − b θ̇_k) / J;   θ̇ ← θ̇ + dt θ̈;   θ ← θ + dt θ̇.
    Return (t, theta, u): arrays of n + 1 values for n = round(T / dt) steps, t_k = k dt, where
    u[k] is the torque computed at t_k (u[n] is computed too, though it isn't applied)."""
    kp, ki, kd = gains
    load = tau_load if callable(tau_load) else (lambda th, c=float(tau_load): c)
    n = int(round(T / dt))
    t = np.arange(n + 1) * dt
    theta, u = np.zeros(n + 1), np.zeros(n + 1)
    th, om = float(theta0), 0.0
    state = (0.0, None, 0.0)
    for k in range(n + 1):
        theta[k] = th
        u[k], state = pid_step_antiwindup(state, r, th, dt, kp, ki, kd, u_max, 0.0, antiwindup)
        if k < n:
            acc = (u[k] + load(th) - b * om) / J
            om += dt * acc
            th += dt * om
    return t, theta, u
