"""Lesson 8.1 reference solutions: the differential-drive robot and the unicycle model.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* A pose is (x, y, theta): position in metres in the world frame, heading in radians (0 along +x,
  counter-clockwise positive).
* The body velocity is (v, omega): forward speed (m/s) and turn rate (rad/s, counter-clockwise positive).
* Wheel speeds (w_l, w_r) are in rad/s; r is the wheel radius and b the track width (distance between
  the two wheels' contact points), both in metres.
"""

from __future__ import annotations

import numpy as np


def wrap(a):
    """Wrap an angle (or array of angles) to (−π, π]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ==========================================================================
# 1. Wheels to body
def wheels_to_body(w_l, w_r, r, b):
    """(v, omega) from the wheel speeds. Each wheel's rim moves at r·w; the robot's centre moves at
    their average and turns at their difference over the track width:
        v = r (w_r + w_l) / 2,     omega = r (w_r − w_l) / b."""
    return r * (w_r + w_l) / 2, r * (w_r - w_l) / b


# --------------------------------------------------------------------------
# 2. Body to wheels
def body_to_wheels(v, omega, r, b):
    """(w_l, w_r) that produce (v, omega): the inverse of exercise 1,
        w_l = (v − omega b / 2) / r,   w_r = (v + omega b / 2) / r."""
    return (v - omega * b / 2) / r, (v + omega * b / 2) / r


# --------------------------------------------------------------------------
# 3. The instantaneous centre of curvature
def icc(pose, v, omega, eps=1e-9):
    """(cx, cy, R): the point the robot is turning about, and the signed turning radius R = v / omega
    (positive: centre on the left). The centre lies on the wheel axle's line, R to the left:
        cx = x − R sin θ,   cy = y + R cos θ.
    Driving straight (|omega| < eps) there is no centre: return (nan, nan, inf).
    Spinning in place (v = 0) the centre is the robot itself, R = 0."""
    x, y, th = pose
    if abs(omega) < eps:
        return np.nan, np.nan, np.inf
    R = v / omega
    return x - R * np.sin(th), y + R * np.cos(th), R


# --------------------------------------------------------------------------
# 4. Exact integration over a step
def step_exact(pose, v, omega, dt, eps=1e-9):
    """The pose after dt with constant (v, omega): an exact arc about the ICC,
        x' = x + (v/ω)(sin(θ + ω dt) − sin θ),   y' = y − (v/ω)(cos(θ + ω dt) − cos θ),   θ' = θ + ω dt,
    or a straight line when |omega| < eps. Return a float array (x', y', θ') with θ' wrapped."""
    x, y, th = pose
    if abs(omega) < eps:
        return np.array([x + v * dt * np.cos(th), y + v * dt * np.sin(th), float(wrap(th))])
    th2 = th + omega * dt
    R = v / omega
    return np.array([x + R * (np.sin(th2) - np.sin(th)), y - R * (np.cos(th2) - np.cos(th)), float(wrap(th2))])


# --------------------------------------------------------------------------
# 5. Euler integration over a step
def step_euler(pose, v, omega, dt):
    """The forward-Euler step of the unicycle model  ẋ = v cos θ, ẏ = v sin θ, θ̇ = ω:
        x' = x + v cos θ dt,  y' = y + v sin θ dt,  θ' = θ + ω dt   (θ' wrapped).
    It moves along the old heading for the whole step, so it drifts outward on every turn."""
    x, y, th = pose
    return np.array([x + v * np.cos(th) * dt, y + v * np.sin(th) * dt, float(wrap(th + omega * dt))])


# --------------------------------------------------------------------------
# 6. Wheel-speed limits
def saturate(v, omega, r, b, w_max):
    """Scale (v, omega) down by one common factor so neither wheel exceeds |w| ≤ w_max. Scaling both by
    the same factor keeps the curvature omega / v, so the robot follows the same arc, only slower.
    (Clipping each wheel separately would change the arc.) Return the scaled (v, omega)."""
    w_l, w_r = body_to_wheels(v, omega, r, b)
    k = max(abs(w_l), abs(w_r)) / w_max
    if k <= 1:
        return v, omega
    return v / k, omega / k


# --------------------------------------------------------------------------
# 7. The no-sideways constraint
def sideways_speed(theta, xdot, ydot):
    """The world velocity (xdot, ydot) split along the robot's axes: the component to its left,
        −xdot sin θ + ydot cos θ.
    For a wheeled robot that doesn't slip this is always zero: the nonholonomic constraint."""
    return -xdot * np.sin(theta) + ydot * np.cos(theta)


# --------------------------------------------------------------------------
# 8. Running a command sequence
def run_commands(pose0, commands, dt=0.01):
    """Drive from pose0 through a list of (v, omega, duration) commands with exact steps of dt
    (exercise 4); the last step of each command is shortened so durations are honoured exactly.
    Return an array of poses (N, 3), starting with pose0 and ending at the final pose."""
    poses = [np.asarray(pose0, float)]
    for v, om, T in commands:
        n = int(np.floor(T / dt + 1e-9))
        for _ in range(n):
            poses.append(step_exact(poses[-1], v, om, dt))
        rem = T - n * dt
        if rem > 1e-12:
            poses.append(step_exact(poses[-1], v, om, rem))
    return np.array(poses)


# --------------------------------------------------------------------------
# 9. Going to a point
def go_to_point(pose, goal, k_rho=0.8, k_alpha=2.5, v_max=0.5):
    """A simple controller that drives the unicycle to a point (x_g, y_g). With the distance and
    the bearing of the goal relative to the heading,
        ρ = |goal − position|,   α = wrap(atan2(y_g − y, x_g − x) − θ),
    command  v = min(k_rho ρ, v_max) · cos α   (slow down while facing away; never reverse:
    clip v at 0) and  omega = k_alpha α. Return (v, omega)."""
    x, y, th = pose
    dx, dy = goal[0] - x, goal[1] - y
    rho = np.hypot(dx, dy)
    alpha = float(wrap(np.arctan2(dy, dx) - th))
    v = max(0.0, min(k_rho * rho, v_max) * np.cos(alpha))
    return v, k_alpha * alpha
