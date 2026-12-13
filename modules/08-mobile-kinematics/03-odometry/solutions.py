"""Lesson 8.3 reference solutions: odometry and dead reckoning, and why it drifts.

Try exercises.py yourself first. These are here so you can check your work.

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
    return 2 * np.pi * r * np.asarray(ticks) / N


# --------------------------------------------------------------------------
# 2. Wheel distances to a motion increment
def wheel_increments(s_l, s_r, b):
    """(ds, dtheta) of the robot from the distances its wheels rolled in one step:
        ds = (s_r + s_l) / 2,    dtheta = (s_r − s_l) / b."""
    return (s_r + s_l) / 2, (s_r - s_l) / b


# --------------------------------------------------------------------------
# 3. The odometry update
def odometry_update(pose, ds, dth):
    """The pose after moving ds along an arc that turns by dth, using the heading halfway through:
        x' = x + ds cos(θ + dθ/2),   y' = y + ds sin(θ + dθ/2),   θ' = θ + dθ   (θ' wrapped).
    (Lesson 8.1's midpoint step: second order, and it needs no special case for dθ = 0.)
    Return a float array."""
    x, y, th = pose
    a = th + dth / 2
    return np.array([x + ds * np.cos(a), y + ds * np.sin(a), float(wrap(th + dth))])


# --------------------------------------------------------------------------
# 4. Dead reckoning from encoder counts
def dead_reckon(pose0, ticks_l, ticks_r, N, r_l, r_r, b):
    """Integrate cumulative encoder counts (two equal-length integer arrays, one reading per step) into
    a pose history. For each pair of consecutive readings, turn the tick differences into wheel distances
    (exercise 1, each wheel with its own radius), then into (ds, dθ) (exercise 2), then update (exercise 3).
    Return an array (len(ticks_l), 3) whose first row is pose0."""
    P = [np.asarray(pose0, float)]
    dl = ticks_to_distance(np.diff(ticks_l), N, r_l)
    dr = ticks_to_distance(np.diff(ticks_r), N, r_r)
    for s_l, s_r in zip(dl, dr):
        P.append(odometry_update(P[-1], *wheel_increments(s_l, s_r, b)))
    return np.array(P)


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
    pl, pr = 2 * np.pi * np.asarray(straight, float) / N
    ql, qr = 2 * np.pi * np.asarray(spin, float) / N
    h = dth_straight / 2
    S = D if abs(h) < 1e-12 else D * h / np.sin(h)
    A = np.array([[pl, pr, 0.0], [-pl, pr, -dth_straight], [-ql, qr, -2 * np.pi * turns]])
    r_l, r_r, b = np.linalg.solve(A, [2 * S, 0.0, 0.0])
    return float(r_l), float(r_r), float(b)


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
    ds, dth = wheel_increments(s_l, s_r, b)
    a = pose[2] + dth / 2
    c, s = np.cos(a), np.sin(a)
    Fp = np.array([[1, 0, -ds * s], [0, 1, ds * c], [0, 0, 1.0]])
    Fs = np.array([[c / 2 + ds * s / (2 * b), c / 2 - ds * s / (2 * b)],
                   [s / 2 - ds * c / (2 * b), s / 2 + ds * c / (2 * b)],
                   [-1 / b, 1 / b]])
    Q = np.diag([k * abs(s_l), k * abs(s_r)])
    return odometry_update(pose, ds, dth), Fp @ P @ Fp.T + Fs @ Q @ Fs.T


# --------------------------------------------------------------------------
# 7. The error ellipse
def error_ellipse(P, n_sigma=2.0):
    """The n-sigma ellipse of the position part of covariance P (its top-left 2×2 block):
    (a, b, angle) with a ≥ b the semi-axes, n_sigma times the square roots of the block's eigenvalues,
    and angle the direction of the major axis in (−π/2, π/2]."""
    w, V = np.linalg.eigh(np.asarray(P, float)[:2, :2])
    w = np.clip(w, 0, None)
    ang = np.arctan2(V[1, 1], V[0, 1])
    if ang <= -np.pi / 2:
        ang += np.pi
    elif ang > np.pi / 2:
        ang -= np.pi
    return n_sigma * np.sqrt(w[1]), n_sigma * np.sqrt(w[0]), float(ang)


# --------------------------------------------------------------------------
# 8. Monte Carlo
def mc_endpoints(pose0, s_l, s_r, b, k, n, seed=0):
    """Where the robot really ends up, n times over. Each run takes the per-step wheel distances
    s_l, s_r (arrays), adds independent noise N(0, k|s|) to every one of them, and integrates with
    exercises 2 and 3. Use np.random.default_rng(seed) and vectorise over the runs.
    Return an (n, 3) array of final poses."""
    rng = np.random.default_rng(seed)
    s_l, s_r = np.asarray(s_l, float), np.asarray(s_r, float)
    X = np.tile(np.asarray(pose0, float), (n, 1))
    for a, c in zip(s_l, s_r):
        el = a + rng.normal(0, np.sqrt(k * abs(a)), n)
        er = c + rng.normal(0, np.sqrt(k * abs(c)), n)
        ds, dth = wheel_increments(el, er, b)
        h = X[:, 2] + dth / 2
        X = np.c_[X[:, 0] + ds * np.cos(h), X[:, 1] + ds * np.sin(h), wrap(X[:, 2] + dth)]
    return X


# --------------------------------------------------------------------------
# 9. Gyro-aided odometry
def gyrodometry_step(pose, s_l, s_r, b, dth_gyro, threshold):
    """One step of "gyrodometry": trust the wheels, unless they disagree with the gyro. Take ds and the
    wheels' dθ from exercise 2; if |dth_gyro − dθ_wheels| > threshold, a wheel has probably slipped, so
    use dth_gyro instead. Then update with exercise 3 and return the new pose."""
    ds, dth = wheel_increments(s_l, s_r, b)
    if abs(dth_gyro - dth) > threshold:
        dth = dth_gyro
    return odometry_update(pose, ds, dth)
