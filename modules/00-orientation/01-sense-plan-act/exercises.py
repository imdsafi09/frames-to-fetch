"""Lesson 0.1 exercises: what a robot is, the sense-plan-act loop.

Fill in every function marked TODO, then run the tests:

    pytest modules/00-orientation/01-sense-plan-act

4 uses 1; 6 uses 5; 7 uses 1. The tests also use solutions.py to check results.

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
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Act: one step of motion
def unicycle_step(pose, v, omega, dt):
    """The pose after driving at (v, omega) for dt seconds, by one Euler step: move along the current heading, then
    turn."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Sense: a noisy measurement of the pose
def sense(pose, sigma, rng):
    """The pose plus independent Gaussian noise: sigma = (sigma_x, sigma_y, sigma_theta), drawn from rng in that order
    with rng.normal(0, sigma_i). Returns a tuple."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Plan, the simplest kind: head for the goal
def go_to_goal(pose, goal, k_v, k_w, v_max):
    """A proportional controller: turn towards the goal at k_w times the heading error (wrapped), and drive at k_v
    times the distance, capped at v_max, and scaled by cos(heading error) so the robot doesn't drive away while it
    turns (never negative: no reversing)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Arrived?
def reached(pose, goal, tol):
    """True when the robot is within tol metres of the goal."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. The loop itself
def run_loop(pose0, goal, dt, max_steps, sense_fn, control_fn, act_fn, tol):
    """Sense, plan, act until the true pose is within tol of the goal or max_steps have run. Each step:
    z = sense_fn(true_pose); (v, w) = control_fn(z, goal); true_pose = act_fn(true_pose, v, w, dt).
    Returns the list of true poses, starting with pose0 (so its length is the number of steps + 1)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. The alternative: decide everything in advance
def open_loop_plan(pose0, goal, v, omega, dt):
    """A list of commands that would take a perfect robot from pose0 to goal: first turn on the spot at +-omega (the
    shorter way) until it faces the goal, then drive straight at v. Each command lasts dt; round the number of turning
    steps and of driving steps to the nearest integer."""
    # TODO
    raise NotImplementedError
