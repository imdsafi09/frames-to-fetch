"""Lesson 8.3 exercises: odometry and dead reckoning, and why it drifts.

Fill in every function marked TODO, then run the tests:

    pytest modules/08-mobile-kinematics/03-odometry

wrap is given. Exercise 4 builds on exercises 1-3, exercises 6 and 8 on 2 and 3, and 9 on 2 and 3.

Conventions
-----------
* A pose is (x, y, theta) in metres and radians, for a differential-drive robot as in Lesson 8.1.
* Encoders count ticks: N ticks per wheel revolution. Tick counts are cumulative integers.
* r_l, r_r are the (possibly different) wheel radii and b the track width, in metres.
* s_l, s_r are distances rolled by the left and right wheels over one step, in metres.
* A covariance P is a 3×3 matrix over (x, y, theta). Wheel noise is modelled as independent errors on
  s_l and s_r with variance k·|s| (k in metres: variance per metre rolled).
"""

from __future__ import annotations

import numpy as np


def wrap(a):
    """Wrap an angle (or array of angles) to (−π, π]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ==========================================================================
# 1. Ticks to distance
def ticks_to_distance(ticks, N, r):
    """The distance a wheel of radius r rolls while its encoder counts `ticks` (N per revolution):
        s = 2π r · ticks / N.
    Works on arrays too."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Wheel distances to a motion increment
def wheel_increments(s_l, s_r, b):
    """(ds, dtheta) of the robot from the distances its wheels rolled in one step:
        ds = (s_r + s_l) / 2,    dtheta = (s_r − s_l) / b."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. The odometry update
def odometry_update(pose, ds, dth):
    """The pose after moving ds along an arc that turns by dth, using the heading halfway through:
        x' = x + ds cos(θ + dθ/2),   y' = y + ds sin(θ + dθ/2),   θ' = θ + dθ   (θ' wrapped).
    (Lesson 8.1's midpoint step: second order, and it needs no special case for dθ = 0.)
    Return a float array."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Dead reckoning from encoder counts
def dead_reckon(pose0, ticks_l, ticks_r, N, r_l, r_r, b):
    """Integrate cumulative encoder counts (two equal-length integer arrays, one reading per step) into
    a pose history. For each pair of consecutive readings, turn the tick differences into wheel distances
    (exercise 1, each wheel with its own radius), then into (ds, dθ) (exercise 2), then update (exercise 3).
    Return an array (len(ticks_l), 3) whose first row is pose0."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Calibration
def calibrate(straight, spin, D, dth_straight, turns, N):
    """Find (r_l, r_r, b) from two tests measured from the outside (tape measure, floor marks):

      * a straight run: the encoders counted straight = (ticks_l, ticks_r); the robot ended D metres
        from where it started (a straight-line distance) with its heading changed by dth_straight;
      * a spin in place: spin = (ticks_l, ticks_r) while the robot turned `turns` full turns
        counter-clockwise (so the true heading change was 2π · turns).

    With wheel angles φ = 2π ticks / N, the unknowns appear linearly:
        r_l φ_l + r_r φ_r = 2 S          (the run's arc length S: D corrected for the slight curve,
                                          S = D · (dθ/2) / sin(dθ/2), or D when dθ = 0)
        r_r φ_r − r_l φ_l − b dth_straight = 0
        r_r ψ_r − r_l ψ_l − b · 2π turns = 0     (ψ: the spin's wheel angles)
    Solve the 3×3 linear system and return (r_l, r_r, b)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Propagating the uncertainty
def propagate_cov(pose, P, s_l, s_r, b, k):
    """One step of odometry with its uncertainty. The wheel distances have independent errors with
    variances k|s_l| and k|s_r|. Linearise exercise 3 about the step (a = θ + dθ/2, ds, dθ from
    exercise 2):
        F_p = [[1, 0, −ds sin a], [0, 1, ds cos a], [0, 0, 1]]                  (∂pose'/∂pose)
        F_s = [[½cos a + ds sin a/(2b),  ½cos a − ds sin a/(2b)],             (∂pose'/∂(s_l, s_r))
               [½sin a − ds cos a/(2b),  ½sin a + ds cos a/(2b)],
               [−1/b,                     1/b                  ]]
        P' = F_p P F_pᵀ + F_s Q F_sᵀ,   Q = diag(k|s_l|, k|s_r|).
    Return (pose', P')."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. The error ellipse
def error_ellipse(P, n_sigma=2.0):
    """The n-sigma ellipse of the position part of covariance P (its top-left 2×2 block):
    (a, b, angle) with a ≥ b the semi-axes, n_sigma times the square roots of the block's eigenvalues,
    and angle the direction of the major axis in (−π/2, π/2]."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. Monte Carlo
def mc_endpoints(pose0, s_l, s_r, b, k, n, seed=0):
    """Where the robot really ends up, n times over. Each run takes the per-step wheel distances
    s_l, s_r (arrays), adds independent noise N(0, k|s|) to every one of them, and integrates with
    exercises 2 and 3. Use np.random.default_rng(seed) and vectorise over the runs.
    Return an (n, 3) array of final poses."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. Gyro-aided odometry
def gyrodometry_step(pose, s_l, s_r, b, dth_gyro, threshold):
    """One step of "gyrodometry": trust the wheels, unless they disagree with the gyro. Take ds and the
    wheels' dθ from exercise 2; if |dth_gyro − dθ_wheels| > threshold, a wheel has probably slipped, so
    use dth_gyro instead. Then update with exercise 3 and return the new pose."""
    # TODO
    raise NotImplementedError
