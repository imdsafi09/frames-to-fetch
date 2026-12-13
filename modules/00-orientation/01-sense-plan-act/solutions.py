"""Lesson 0.1 reference solutions: what a robot is, the sense-plan-act loop.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* A pose is (x, y, theta): position in metres, heading in radians from the +x axis, counter-clockwise positive.
* A command is (v, omega): forward speed in m/s and turning rate in rad/s (the unicycle model, Lesson 8.1).
"""

from __future__ import annotations

import math

import numpy as np


# ==========================================================================
# 1. Angles that go round
def wrap_angle(a):
    """The same angle in (-pi, pi]."""
    a = math.fmod(a + math.pi, 2 * math.pi)
    if a <= 0:
        a += 2 * math.pi
    return a - math.pi


# --------------------------------------------------------------------------
# 2. Act: one step of motion
def unicycle_step(pose, v, omega, dt):
    """The pose after driving at (v, omega) for dt seconds, by one Euler step: move along the current heading, then
    turn."""
    x, y, th = pose
    return (x + v * dt * math.cos(th), y + v * dt * math.sin(th), th + omega * dt)


# --------------------------------------------------------------------------
# 3. Sense: a noisy measurement of the pose
def sense(pose, sigma, rng):
    """The pose plus independent Gaussian noise: sigma = (sigma_x, sigma_y, sigma_theta), drawn from rng in that order
    with rng.normal(0, sigma_i). Returns a tuple."""
    return tuple(p + rng.normal(0.0, s) for p, s in zip(pose, sigma))


# --------------------------------------------------------------------------
# 4. Plan, the simplest kind: head for the goal
def go_to_goal(pose, goal, k_v, k_w, v_max):
    """A proportional controller: turn towards the goal at k_w times the heading error (wrapped), and drive at k_v
    times the distance, capped at v_max, and scaled by cos(heading error) so the robot doesn't drive away while it
    turns (never negative: no reversing)."""
    x, y, th = pose
    dx, dy = goal[0] - x, goal[1] - y
    err = wrap_angle(math.atan2(dy, dx) - th)
    v = min(v_max, k_v * math.hypot(dx, dy)) * max(0.0, math.cos(err))
    return v, k_w * err


# --------------------------------------------------------------------------
# 5. Arrived?
def reached(pose, goal, tol):
    """True when the robot is within tol metres of the goal."""
    return math.hypot(goal[0] - pose[0], goal[1] - pose[1]) <= tol


# --------------------------------------------------------------------------
# 6. The loop itself
def run_loop(pose0, goal, dt, max_steps, sense_fn, control_fn, act_fn, tol):
    """Sense, plan, act until the true pose is within tol of the goal or max_steps have run. Each step:
    z = sense_fn(true_pose); (v, w) = control_fn(z, goal); true_pose = act_fn(true_pose, v, w, dt).
    Returns the list of true poses, starting with pose0 (so its length is the number of steps + 1)."""
    poses = [tuple(pose0)]
    p = tuple(pose0)
    for _ in range(max_steps):
        if reached(p, goal, tol):
            break
        z = sense_fn(p)
        v, w = control_fn(z, goal)
        p = act_fn(p, v, w, dt)
        poses.append(p)
    return poses


# --------------------------------------------------------------------------
# 7. The alternative: decide everything in advance
def open_loop_plan(pose0, goal, v, omega, dt):
    """A list of commands that would take a perfect robot from pose0 to goal: first turn on the spot at +-omega (the
    shorter way) until it faces the goal, then drive straight at v. Each command lasts dt; round the number of turning
    steps and of driving steps to the nearest integer."""
    x, y, th = pose0
    err = wrap_angle(math.atan2(goal[1] - y, goal[0] - x) - th)
    n_turn = int(round(abs(err) / (omega * dt)))
    n_drive = int(round(math.hypot(goal[0] - x, goal[1] - y) / (v * dt)))
    return [(0.0, math.copysign(omega, err))] * n_turn + [(v, 0.0)] * n_drive
