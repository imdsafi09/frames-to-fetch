"""Lesson 11.5 exercises: local planning with the Dynamic Window Approach.

Fill in every function marked TODO, then run the tests:

    pytest modules/11-motion-planning/05-dynamic-window

2 uses 1; 8 uses 2, 3, 5, 6 and 7; 9 uses 1, 4 and 8.

Conventions
-----------
* The robot is a differential-drive (unicycle) robot, a disc of radius `radius`. Its pose is
  (x, y, theta); its velocity command is (v, w): forward speed (m/s) and turn rate (rad/s).
* Obstacles are an (m, 3) array of discs (cx, cy, r). A laser point cloud is the same thing with r = 0.
* limits is a dict: v_max, w_max (|w| <= w_max), a_v, a_w (the largest accelerations, m/s^2 and rad/s^2).
  Speeds run from 0 to v_max: this robot does not reverse.
* A rollout is the (n+1, 3) array of poses obtained by holding (v, w) for n steps of dt.
"""

from __future__ import annotations

import math

import numpy as np


# ==========================================================================
# 1. One step of the unicycle
def motion_step(pose, v, w, dt):
    """Exact integration of a constant (v, w) for dt (Lesson 8.1): a circular arc, or a straight line if w = 0."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Predicting a trajectory
def rollout(pose, v, w, T, dt):
    """Hold (v, w) for round(T / dt) steps from pose. Returns the (n+1, 3) poses, starting with pose."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. The dynamic window
def dynamic_window(v, w, limits, dt):
    """The velocities reachable within one control period dt from the current (v, w), inside the limits.

    Returns (v_lo, v_hi, w_lo, w_hi).
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Clearance
def clearance(traj, obstacles, radius):
    """The smallest gap between the robot's disc and any obstacle disc, over every pose of the trajectory.

    gap = |p - c| - r - radius. Negative means overlap. np.inf if there are no obstacles.
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Distance to collision along the trajectory
def distance_to_collision(traj, obstacles, radius):
    """How far the robot can safely drive along the trajectory: the arc length from its start to the last
    collision-free pose before the first pose that overlaps an obstacle. np.inf if no pose collides.

    (Measuring only to the last free pose keeps the answer on the safe side: contact happens somewhere between it
    and the first colliding pose.)
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Heading
def heading_score(pose, goal):
    """pi minus the angle between the robot's heading and the direction from the robot to the goal.

    pi when the robot points straight at the goal, 0 when it points directly away.
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Admissible velocities
def admissible(v, dist, a_v, dt=0.0):
    """Can the robot still stop before the obstacle? Always True if dist is inf.

    Braking at a_v from v takes v^2 / (2 a_v). The command is held for one control period dt before the next one
    can start braking, which adds v * dt. Admissible if v * dt + v^2 / (2 a_v) <= dist.
    (With dt = 0 this is Fox's v <= sqrt(2 dist a_v).)
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. One DWA decision
def dwa_control(pose, v, w, goal, obstacles, limits, radius, dt=0.1, T=2.0, nv=7, nw=15,
                alpha=0.5, beta=2.0, gamma=1.0, d_cap=2.0):
    """Choose the next (v, w) by the Dynamic Window Approach (Fox, Burgard and Thrun, 1997).

    Sample an nv x nw grid of velocities over the dynamic window (np.linspace over each range). For each, roll out
    for T, find dist = distance_to_collision, and skip it unless admissible(v, dist, a_v, dt). Score the rest:

        G = alpha * heading_score(end pose, goal) / pi
          + beta  * min(dist, d_cap) / d_cap          (dist = inf counts as d_cap)
          + gamma * v / v_max

    The middle term is Fox's "dist": how far the robot could drive along this arc before hitting something.

    Returns (v_best, w_best, best_rollout), or (None, None, None) if no velocity is admissible.
    """
    v_lo, v_hi, w_lo, w_hi = dynamic_window(v, w, limits, dt)
    best, best_G = (None, None, None), -math.inf
    for vc in np.linspace(v_lo, v_hi, nv):
        for wc in np.linspace(w_lo, w_hi, nw):
            traj = rollout(pose, vc, wc, T, dt)
            dist = distance_to_collision(traj, obstacles, radius)
            if not admissible(vc, dist, limits["a_v"], dt):
                continue
            G = alpha * heading_score(traj[-1], goal) / math.pi + beta * min(dist, d_cap) / d_cap + gamma * vc / limits["v_max"]
            if G > best_G:
                best, best_G = (float(vc), float(wc), traj), G
    return best


# --------------------------------------------------------------------------
# 9. Driving to the goal
def run_dwa(start, goal, obstacles, limits, radius, dt=0.1, goal_tol=0.3, max_steps=600, **dwa_kw):
    """Repeat dwa_control and execute each chosen (v, w) for dt, from rest at pose `start`.

    If no velocity is admissible, brake: v drops by a_v * dt (not below 0) and w is set to 0.
    Returns (poses, status): status is "goal" once within goal_tol of the goal, "collision" if the robot's disc
    overlaps an obstacle, else "timeout" after max_steps.
    """
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 10. Following a global path
def lookahead_goal(path, position, lookahead):
    """A carrot on a global path (Lesson 8.4): project `position` onto the nearest segment of the path (the first
    one, on a tie), then walk `lookahead` metres further along the path and return that point. Return the last
    waypoint if the path ends first.

    path is an (n, 2) array of waypoints; position may be (x, y) or a pose (x, y, theta).
    """
    # TODO
    raise NotImplementedError
