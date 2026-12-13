"""Lesson 11.5 reference solutions: local planning with the Dynamic Window Approach.

Try exercises.py yourself first. These are here so you can check your work.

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
    x, y, th = pose
    if abs(w) < 1e-9:
        return np.array([x + v * dt * math.cos(th), y + v * dt * math.sin(th), th])
    R = v / w
    th2 = th + w * dt
    return np.array([x + R * (math.sin(th2) - math.sin(th)), y - R * (math.cos(th2) - math.cos(th)), th2])


# --------------------------------------------------------------------------
# 2. Predicting a trajectory
def rollout(pose, v, w, T, dt):
    """Hold (v, w) for round(T / dt) steps from pose. Returns the (n+1, 3) poses, starting with pose."""
    n = int(round(T / dt))
    P = [np.asarray(pose, float)]
    for _ in range(n):
        P.append(motion_step(P[-1], v, w, dt))
    return np.array(P)


# --------------------------------------------------------------------------
# 3. The dynamic window
def dynamic_window(v, w, limits, dt):
    """The velocities reachable within one control period dt from the current (v, w), inside the limits.

    Returns (v_lo, v_hi, w_lo, w_hi).
    """
    return (max(0.0, v - limits["a_v"] * dt), min(limits["v_max"], v + limits["a_v"] * dt),
            max(-limits["w_max"], w - limits["a_w"] * dt), min(limits["w_max"], w + limits["a_w"] * dt))


# --------------------------------------------------------------------------
# 4. Clearance
def clearance(traj, obstacles, radius):
    """The smallest gap between the robot's disc and any obstacle disc, over every pose of the trajectory.

    gap = |p - c| - r - radius. Negative means overlap. np.inf if there are no obstacles.
    """
    obs = np.asarray(obstacles, float).reshape(-1, 3)
    if len(obs) == 0:
        return math.inf
    d = np.linalg.norm(traj[:, None, :2] - obs[None, :, :2], axis=2) - obs[None, :, 2] - radius
    return float(d.min())


# --------------------------------------------------------------------------
# 5. Distance to collision along the trajectory
def distance_to_collision(traj, obstacles, radius):
    """How far the robot can safely drive along the trajectory: the arc length from its start to the last
    collision-free pose before the first pose that overlaps an obstacle. np.inf if no pose collides.

    (Measuring only to the last free pose keeps the answer on the safe side: contact happens somewhere between it
    and the first colliding pose.)
    """
    obs = np.asarray(obstacles, float).reshape(-1, 3)
    if len(obs) == 0:
        return math.inf
    d = np.linalg.norm(traj[:, None, :2] - obs[None, :, :2], axis=2) - obs[None, :, 2] - radius
    hit = np.where((d < 0).any(axis=1))[0]
    if len(hit) == 0:
        return math.inf
    seg = np.linalg.norm(np.diff(traj[:, :2], axis=0), axis=1)
    return float(seg[: max(hit[0] - 1, 0)].sum())


# --------------------------------------------------------------------------
# 6. Heading
def heading_score(pose, goal):
    """pi minus the angle between the robot's heading and the direction from the robot to the goal.

    pi when the robot points straight at the goal, 0 when it points directly away.
    """
    x, y, th = pose
    bearing = math.atan2(goal[1] - y, goal[0] - x)
    e = (bearing - th + math.pi) % (2 * math.pi) - math.pi
    return math.pi - abs(e)


# --------------------------------------------------------------------------
# 7. Admissible velocities
def admissible(v, dist, a_v, dt=0.0):
    """Can the robot still stop before the obstacle? Always True if dist is inf.

    Braking at a_v from v takes v^2 / (2 a_v). The command is held for one control period dt before the next one
    can start braking, which adds v * dt. Admissible if v * dt + v^2 / (2 a_v) <= dist.
    (With dt = 0 this is Fox's v <= sqrt(2 dist a_v).)
    """
    return dist == math.inf or v * dt + v * v / (2.0 * a_v) <= dist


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
    pose = np.asarray(start, float)
    v = w = 0.0
    poses = [pose]
    for _ in range(max_steps):
        if math.hypot(goal[0] - pose[0], goal[1] - pose[1]) < goal_tol:
            return np.array(poses), "goal"
        vb, wb, _ = dwa_control(pose, v, w, goal, obstacles, limits, radius, dt=dt, **dwa_kw)
        if vb is None:
            v, w = max(0.0, v - limits["a_v"] * dt), 0.0
        else:
            v, w = vb, wb
        pose = motion_step(pose, v, w, dt)
        poses.append(pose)
        if clearance(pose[None], obstacles, radius) < 0:
            return np.array(poses), "collision"
    status = "goal" if math.hypot(goal[0] - pose[0], goal[1] - pose[1]) < goal_tol else "timeout"
    return np.array(poses), status


# --------------------------------------------------------------------------
# 10. Following a global path
def lookahead_goal(path, position, lookahead):
    """A carrot on a global path (Lesson 8.4): project `position` onto the nearest segment of the path (the first
    one, on a tie), then walk `lookahead` metres further along the path and return that point. Return the last
    waypoint if the path ends first.

    path is an (n, 2) array of waypoints; position may be (x, y) or a pose (x, y, theta).
    """
    P = np.asarray(path, float)
    q = np.asarray(position[:2], float)
    best, bj, bt = math.inf, 0, 0.0
    for j in range(len(P) - 1):
        d = P[j + 1] - P[j]
        L2 = float(d @ d)
        t = 0.0 if L2 == 0 else min(1.0, max(0.0, float((q - P[j]) @ d) / L2))
        dist = float(np.linalg.norm(P[j] + t * d - q))
        if dist < best:
            best, bj, bt = dist, j, t
    left = lookahead
    for j in range(bj, len(P) - 1):
        a = P[j] + (bt if j == bj else 0.0) * (P[j + 1] - P[j])
        seg = float(np.linalg.norm(P[j + 1] - a))
        if seg >= left:
            return a + (P[j + 1] - a) * (left / seg)
        left -= seg
    return P[-1].copy()
