"""Lesson 8.4 exercises: path following with pure pursuit and the Stanley controller.

Fill in every function marked TODO, then run the tests:

    pytest modules/08-mobile-kinematics/04-path-following

wrap and bicycle_step (Lesson 8.2's exact step) are given. Exercises 3, 5, 6 and 9 build on 2;
5 also on 4; 8 uses 7.

Conventions
-----------
* A path is a polyline: an (N, 2) array of points P, driven from P[0] to P[-1]. s_cum is its cumulative
  arc length (exercise 1): s_cum[0] = 0, s_cum[i] = length from P[0] to P[i].
* The vehicle is Lesson 8.2's kinematic bicycle: pose (x, y, theta) of the REAR-axle midpoint, wheelbase L,
  steering angle delta (positive steers left).
* The cross-track error e is the signed distance from the path: positive when the vehicle is to the LEFT
  of the path (looking along the path's direction).
"""

from __future__ import annotations

import numpy as np


def wrap(a):
    """Wrap an angle (or array of angles) to (−π, π]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def bicycle_step(pose, v, delta, L, dt):
    """Lesson 8.2's exact bicycle step: an arc of curvature tan(delta) / L, or a straight line."""
    x, y, th = pose
    om = v * np.tan(delta) / L
    if abs(om) < 1e-12:
        return np.array([x + v * dt * np.cos(th), y + v * dt * np.sin(th), float(wrap(th))])
    th2 = th + om * dt
    R = v / om
    return np.array([x + R * (np.sin(th2) - np.sin(th)), y - R * (np.cos(th2) - np.cos(th)), float(wrap(th2))])


# ==========================================================================
# 1. Arc length
def path_arclength(P):
    """The cumulative arc length along the polyline P: an array s with s[0] = 0 and
    s[i] = s[i−1] + |P[i] − P[i−1]|."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. The nearest point on the path
def nearest_on_path(P, s_cum, q):
    """Project the point q onto the polyline. For each segment P[i] → P[i+1], the closest point is at
    the fraction t = clip(((q − P[i]) · d) / |d|², 0, 1) along it, d = P[i+1] − P[i]. Pick the segment
    whose closest point is nearest q. Return (s, foot, i): the arc length of that closest point
    (s_cum[i] + t |d|), the point itself (a length-2 array), and the segment index i."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Path errors
def path_errors(P, s_cum, q, theta):
    """(e, heading_error, s) for a vehicle point q with heading theta. With the nearest point (exercise 2)
    on segment i, whose direction is the path heading ψ = atan2(dy, dx) of that segment:
        e = signed distance to the foot, positive when q is to the LEFT of the path:
            e = −(q_x − f_x) sin ψ + (q_y − f_y) cos ψ
        heading_error = wrap(theta − ψ)   (positive: the vehicle points to the left of the path)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. The point at an arc length
def point_at(P, s_cum, s):
    """The point at arc length s along the path, interpolated linearly within its segment.
    Clamp s to [0, s_cum[-1]]: before the start return P[0], past the end P[-1]."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Pure pursuit
def pure_pursuit(pose, P, s_cum, Ld, L):
    """The pure-pursuit steering angle. Find the rear axle's nearest arc length s (exercise 2) and the goal
    point g = point_at(s + Ld) a lookahead distance ahead along the path. The arc that leaves the rear
    axle along its heading and passes through g has curvature
        κ = 2 sin α / d,   α = wrap(atan2(g_y − y, g_x − x) − θ),  d = |g − (x, y)|,
    and the bicycle drives it with  delta = atan(L κ)  — compute it as atan2(2 L sin α, d).
    Return (delta, g)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. The Stanley controller
def stanley(pose, P, s_cum, v, L, k, k_soft=1.0):
    """The Stanley steering angle, computed at the FRONT axle, (x + L cos θ, y + L sin θ). With the
    front axle's cross-track error e and heading error h (exercise 3):
        delta = −h − atan2(k e, k_soft + v).
    The first term lines the wheels up with the path; the second steers back toward it, at an angle that
    shrinks as speed grows (k_soft keeps it sensible at low speed). Return delta (not clipped)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. A real steering actuator
def steering_step(delta, delta_cmd, tau, rate_max, delta_max, dt):
    """One step of a steering actuator. The target is the command clipped to ±delta_max. The actuator is a
    first-order lag with time constant tau: it moves by (target − delta) · dt / tau, or all the way to the
    target if that is less (tau ≤ dt, including tau = 0). Either way the move is clipped to
    ±rate_max · dt. Return the new delta."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. Closing the loop
def follow(pose0, v, controller, L, delta_max, tau, rate_max, dt, T):
    """Drive the bicycle at speed v for T seconds (round(T / dt) steps) under `controller`, a function
    pose -> delta_cmd. Each step: ask the controller, move the steering (exercise 7, starting from 0),
    then take bicycle_step with the new angle. Return (poses, deltas): arrays (n+1, 3) and (n+1,),
    starting with pose0 and 0."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Measuring the tracking
def tracking_metrics(P, s_cum, poses, offset=0.0):
    """(max |e|, RMS e) of the cross-track error (exercise 3) over a run, measured at the point `offset`
    metres ahead of the rear axle along the heading (0: the rear axle; L: the front axle)."""
    # TODO
    raise NotImplementedError
