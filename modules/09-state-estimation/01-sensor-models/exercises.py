"""Lesson 9.1 exercises: sensor models and noise.

Fill in every function marked TODO, then run the tests:

    pytest modules/09-state-estimation/01-sensor-models

normal_pdf and normal_cdf are given. Exercise 3 checks what exercise 2 shows; 5 reads the curve from 4;
7 uses an angle like 6's; 9 builds on 8.

Conventions
-----------
* Angles in radians and rates in rad/s unless a name says otherwise.
* rng is a numpy Generator (np.random.default_rng(seed)).
* A sensor reading is modelled as   z = h(x) + bias + noise:  h is what an ideal sensor would report,
  the bias is constant or slowly changing, the noise is random from sample to sample.
"""

from __future__ import annotations

import math

import numpy as np


def normal_pdf(x, mu, sigma):
    """The Gaussian density N(x; mu, sigma²), elementwise."""
    x = np.asarray(x, float)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def normal_cdf(x):
    """The standard normal cumulative distribution Φ(x), elementwise."""
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2)))


# ==========================================================================
# 1. Encoders: velocity from quantised counts
def encoder_velocity(angles, cpr, dt):
    """An encoder with cpr counts per revolution reports count = floor(angle · cpr / 2π) at each sample
    (angles sampled every dt seconds). Return the velocity estimate from successive counts:
    (count[k+1] − count[k]) · 2π / (cpr · dt), an array one shorter than angles."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Correlated noise: the first-order Gauss-Markov process
def gauss_markov(n, sigma, tau_c, dt, rng):
    """n samples, dt apart, of a stationary first-order Gauss-Markov process with standard deviation sigma
    and correlation time tau_c:  x[k+1] = φ x[k] + σ √(1 − φ²) w[k],  φ = exp(−dt / tau_c),  w ~ N(0, 1).
    Start from x[0] = σ · (a standard normal draw), so the process is stationary from the first sample."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Averaging correlated noise
def mean_std_correlated(sigma, phi, n):
    """The standard deviation of the mean of n consecutive samples of a stationary process with standard
    deviation sigma and correlation φ^|i−j| between samples i and j (exercise 2's process):
    (σ / n) · sqrt( n + 2 Σ_{k=1}^{n−1} (n − k) φ^k ).  φ = 0 gives σ/√n; φ = 1 gives σ."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. The Allan deviation
def allan_deviation(rate, dt, ms):
    """The (non-overlapping) Allan deviation of a rate signal sampled every dt. For each cluster size m in
    ms: split the signal into K = len // m consecutive blocks of m samples (drop the rest), average each
    block, and take σ²(τ) = ½ · mean( (avg[k+1] − avg[k])² ). Return (taus, adev): τ = m · dt and
    σ(τ) as arrays."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Reading the Allan plot
def allan_params(taus, adev):
    """Read the three classic gyro numbers off an Allan deviation curve (log-spaced taus):
    * slopes = np.gradient(log adev, log tau): the log-log slope at each point;
    * N (angle random walk): at the point whose slope is nearest −½, extend the line of slope −½ to τ = 1:
      N = adev · √τ there;
    * K (rate random walk): at the point whose slope is nearest +½, extend the line of slope +½ to τ = 3:
      K = adev · √(3 / τ) there;
    * B (bias instability): the minimum of the curve divided by 0.664.
    Return (N, B, K)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Tilt from an accelerometer
def accel_tilt(a):
    """A still accelerometer measures gravity's reaction: (0, 0, +g) when level. Return (roll, pitch) from a
    reading a = (ax, ay, az):  roll = atan2(ay, az),  pitch = atan2(−ax, √(ay² + az²))."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. The complementary filter
def complementary_step(angle, rate, accel_angle, dt, alpha):
    """One step of a complementary filter: trust the gyro over short times and the accelerometer over long
    times.  angle ← α (angle + rate · dt) + (1 − α) accel_angle."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. The lidar beam model
def beam_model(z, z_exp, z_max, w, sigma_hit, lam_short):
    """p(z | z_exp): the likelihood of a range reading z when the map predicts z_exp, as a mixture with
    weights w = (w_hit, w_short, w_max, w_rand):
    * hit:   a Gaussian N(z; z_exp, σ_hit²) on [0, z_max], renormalised: divided by
             Φ((z_max − z_exp)/σ) − Φ(−z_exp/σ); 0 outside [0, z_max];
    * short: an unexpected obstacle: λ e^{−λz} / (1 − e^{−λ z_exp}) for 0 ≤ z ≤ z_exp, else 0;
    * max:   a missed return reads exactly z_max: 1 if z ≥ z_max, else 0;
    * rand:  1 / z_max for 0 ≤ z < z_max, else 0.
    z may be a scalar or an array (z_exp a scalar or the same shape). Return the weighted sum."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. A whole scan
def scan_log_likelihood(zs, z_exps, z_max, w, sigma_hit, lam_short):
    """The log-likelihood of a scan, treating its beams as independent: Σ log p(z_i | z_exp_i)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 10. Stereo depth noise
def stereo_depth_sigma(Z, f, b, sigma_d):
    """A stereo camera with focal length f (pixels) and baseline b (m) finds depth Z = f b / d from the
    disparity d (pixels). For a small disparity error σ_d, return the depth's standard deviation
    |dZ/dd| σ_d = Z² σ_d / (f b)."""
    # TODO
    raise NotImplementedError
