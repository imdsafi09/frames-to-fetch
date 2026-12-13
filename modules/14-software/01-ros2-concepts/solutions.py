"""Lesson 14.1 reference solutions: the ideas behind ROS 2 (nodes, topics, executors, services, TF).

Try exercises.py yourself first. These are here so you can check your work.

ROS 2 is not needed: these functions are the small pieces that ROS 2's middleware and its tf2 library are built
from, written in plain Python so that they can be tested and taken apart.

Conventions
-----------
* Poses and transforms are in the plane: (x, y, theta), or 3 x 3 homogeneous matrices (Lesson 1.1).
* T_a_b is the transform of frame b expressed in frame a: it maps a point's coordinates in b to its coordinates in
  a,  p_a = T_a_b p_b. This is what tf2's lookup_transform(target_frame=a, source_frame=b, time) returns.
* A transform tree is a dict parents[child] = parent, and a dict of transforms[child] = T_parent_child.
* Times are in seconds.
"""

from __future__ import annotations

import math

import numpy as np


# ==========================================================================
# Given helpers (Lesson 1.1)
def se2(x, y, theta):
    """The 3 x 3 homogeneous matrix of the pose (x, y, theta)."""
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]])


def se2_inverse(T):
    """The inverse of a rigid transform: [R' , -R' t]."""
    R, t = T[:2, :2], T[:2, 2]
    out = np.eye(3)
    out[:2, :2] = R.T
    out[:2, 2] = -R.T @ t
    return out


def xyt(T):
    """(x, y, theta) of a homogeneous matrix."""
    return float(T[0, 2]), float(T[1, 2]), math.atan2(T[1, 0], T[0, 0])


# ==========================================================================
# 1. The path between two frames in a tree
def frame_path(parents, source, target):
    """The frames from source up to the closest common ancestor and down to target: (up, down) with up the list
    [source, ..., ancestor] and down the list [ancestor, ..., target]. Raises LookupError if the two frames are not
    connected (they belong to different trees)."""
    chain = [source]
    while chain[-1] in parents:
        chain.append(parents[chain[-1]])
    up_index = {f: i for i, f in enumerate(chain)}
    down = [target]
    while down[-1] not in up_index:
        if down[-1] not in parents:
            raise LookupError(f"{source} and {target} are not connected")
        down.append(parents[down[-1]])
    anc = down[-1]
    return chain[: up_index[anc] + 1], down[::-1]


# --------------------------------------------------------------------------
# 2. Looking up a transform
def lookup_transform(parents, transforms, target, source):
    """T_target_source, composed along the tree: up from source to the common ancestor (multiplying the stored
    T_parent_child), then down to target (with inverses). Maps points in the source frame into the target frame."""
    up, down = frame_path(parents, source, target)
    T_anc_source = np.eye(3)
    for child in up[:-1]:                                  # source -> ... -> ancestor
        T_anc_source = transforms[child] @ T_anc_source
    T_anc_target = np.eye(3)
    for child in down[:0:-1]:                              # target -> ... -> ancestor
        T_anc_target = transforms[child] @ T_anc_target
    return se2_inverse(T_anc_target) @ T_anc_source


# --------------------------------------------------------------------------
# 3. Between two stamped poses
def interpolate_se2(p0, p1, s):
    """The pose a fraction s (0..1) of the way from p0 = (x, y, theta) to p1: linear in position, and along the
    shorter way round in angle. Returns (x, y, theta) with theta in [-pi, pi)."""
    x = p0[0] + s * (p1[0] - p0[0])
    y = p0[1] + s * (p1[1] - p0[1])
    d = (p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi
    th = (p0[2] + s * d + math.pi) % (2 * math.pi) - math.pi
    return x, y, th


# --------------------------------------------------------------------------
# 4. A transform buffer
def buffer_lookup(stamps, poses, t, tolerance=1e-9):
    """The pose at time t from a history of stamped poses (stamps increasing), interpolating between the two that
    bracket t. Asking for a time before the first stamp or after the last (by more than tolerance) raises
    LookupError: tf2 calls this extrapolation, and refuses rather than guessing."""
    stamps = np.asarray(stamps, float)
    if t < stamps[0] - tolerance or t > stamps[-1] + tolerance:
        raise LookupError(f"extrapolation: {t:.3f} is outside [{stamps[0]:.3f}, {stamps[-1]:.3f}]")
    t = min(max(t, stamps[0]), stamps[-1])
    i = int(np.searchsorted(stamps, t, side="right")) - 1
    if i >= len(stamps) - 1:
        return tuple(poses[-1])
    s = (t - stamps[i]) / (stamps[i + 1] - stamps[i])
    return interpolate_se2(poses[i], poses[i + 1], s)


# --------------------------------------------------------------------------
# 5. Using a transform
def transform_points(T, pts):
    """Apply T (3 x 3) to points (N, 2)."""
    pts = np.atleast_2d(np.asarray(pts, float))
    return pts @ T[:2, :2].T + T[:2, 2]


# --------------------------------------------------------------------------
# 6. A keep-last queue
def keep_last_push(queue, msg, depth):
    """Append msg to the list queue, keeping at most depth messages: if it is full, the oldest is dropped first.
    Returns the dropped message (or None). This is the KEEP_LAST history policy of ROS 2's quality of service."""
    dropped = None
    if len(queue) >= depth:
        dropped = queue.pop(0)
    queue.append(msg)
    return dropped


# --------------------------------------------------------------------------
# 7. A single-threaded executor
def executor_timeline(timers, horizon):
    """Run periodic callbacks on one thread. timers is a list of (name, period, duration): a callback becomes ready
    at every multiple of its period (0, period, 2 period, ... < horizon) and takes duration to run. One callback runs
    at a time, to completion; when the thread is free it starts the ready callback that became ready first (ties:
    the order of timers). Returns a list of (name, ready, start, finish), in the order they ran."""
    jobs = []
    for order, (name, period, dur) in enumerate(timers):
        k = 0
        while k * period < horizon - 1e-12:
            jobs.append((k * period, order, name, dur))
            k += 1
    jobs.sort()
    t, out = 0.0, []
    for ready, _, name, dur in jobs:
        start = max(t, ready)
        t = start + dur
        out.append((name, ready, start, t))
    return out


# --------------------------------------------------------------------------
# 8. How late
def lateness(timeline, name):
    """The delays start - ready (s) of every run of the callback called name, in order."""
    return np.array([start - ready for n, ready, start, _ in timeline if n == name])
