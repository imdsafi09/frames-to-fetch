"""Lesson 14.1 exercises: the ideas behind ROS 2 (nodes, topics, executors, services, TF).

Fill in every function marked TODO, then run the tests:

    pytest modules/14-software/01-ros2-concepts

The helpers above exercise 1 (se2, se2_inverse, xyt from Lesson 1.1) are given; you don't need to change them.
2 uses 1; 4 uses 3; 8 uses 7. The tests also use solutions.py to build cases.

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
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Looking up a transform
def lookup_transform(parents, transforms, target, source):
    """T_target_source, composed along the tree: up from source to the common ancestor (multiplying the stored
    T_parent_child), then down to target (with inverses). Maps points in the source frame into the target frame."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Between two stamped poses
def interpolate_se2(p0, p1, s):
    """The pose a fraction s (0..1) of the way from p0 = (x, y, theta) to p1: linear in position, and along the
    shorter way round in angle. Returns (x, y, theta) with theta in [-pi, pi)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. A transform buffer
def buffer_lookup(stamps, poses, t, tolerance=1e-9):
    """The pose at time t from a history of stamped poses (stamps increasing), interpolating between the two that
    bracket t. Asking for a time before the first stamp or after the last (by more than tolerance) raises
    LookupError: tf2 calls this extrapolation, and refuses rather than guessing."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Using a transform
def transform_points(T, pts):
    """Apply T (3 x 3) to points (N, 2)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. A keep-last queue
def keep_last_push(queue, msg, depth):
    """Append msg to the list queue, keeping at most depth messages: if it is full, the oldest is dropped first.
    Returns the dropped message (or None). This is the KEEP_LAST history policy of ROS 2's quality of service."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. A single-threaded executor
def executor_timeline(timers, horizon):
    """Run periodic callbacks on one thread. timers is a list of (name, period, duration): a callback becomes ready
    at every multiple of its period (0, period, 2 period, ... < horizon) and takes duration to run. One callback runs
    at a time, to completion; when the thread is free it starts the ready callback that became ready first (ties:
    the order of timers). Returns a list of (name, ready, start, finish), in the order they ran."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. How late
def lateness(timeline, name):
    """The delays start - ready (s) of every run of the callback called name, in order."""
    # TODO
    raise NotImplementedError
