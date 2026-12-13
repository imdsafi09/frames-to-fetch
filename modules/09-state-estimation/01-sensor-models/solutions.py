"""Lesson 9.1 reference solutions: sensor models and noise.

Try exercises.py yourself first. These are here so you can check your work.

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
    counts = np.floor(np.asarray(angles, float) * cpr / (2 * np.pi))
    return np.diff(counts) * 2 * np.pi / (cpr * dt)


# --------------------------------------------------------------------------
# 2. Correlated noise: the first-order Gauss-Markov process
def gauss_markov(n, sigma, tau_c, dt, rng):
    """n samples, dt apart, of a stationary first-order Gauss-Markov process with standard deviation sigma
    and correlation time tau_c:  x[k+1] = φ x[k] + σ √(1 − φ²) w[k],  φ = exp(−dt / tau_c),  w ~ N(0, 1).
    Start from x[0] = σ · (a standard normal draw), so the process is stationary from the first sample."""
    phi = math.exp(-dt / tau_c)
    q = sigma * math.sqrt(1 - phi**2)
    w = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = sigma * w[0]
    for k in range(1, n):
        x[k] = phi * x[k - 1] + q * w[k]
    return x


# --------------------------------------------------------------------------
# 3. Averaging correlated noise
def mean_std_correlated(sigma, phi, n):
    """The standard deviation of the mean of n consecutive samples of a stationary process with standard
    deviation sigma and correlation φ^|i−j| between samples i and j (exercise 2's process):
    (σ / n) · sqrt( n + 2 Σ_{k=1}^{n−1} (n − k) φ^k ).  φ = 0 gives σ/√n; φ = 1 gives σ."""
    k = np.arange(1, n)
    return sigma / n * math.sqrt(n + 2 * np.sum((n - k) * phi ** k))


# --------------------------------------------------------------------------
# 4. The Allan deviation
def allan_deviation(rate, dt, ms):
    """The (non-overlapping) Allan deviation of a rate signal sampled every dt. For each cluster size m in
    ms: split the signal into K = len // m consecutive blocks of m samples (drop the rest), average each
    block, and take σ²(τ) = ½ · mean( (avg[k+1] − avg[k])² ). Return (taus, adev): τ = m · dt and
    σ(τ) as arrays."""
    rate = np.asarray(rate, float)
    taus, adev = [], []
    for m in ms:
        K = len(rate) // m
        avg = rate[: K * m].reshape(K, m).mean(axis=1)
        taus.append(m * dt)
        adev.append(math.sqrt(0.5 * np.mean(np.diff(avg) ** 2)))
    return np.array(taus), np.array(adev)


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
    taus, adev = np.asarray(taus, float), np.asarray(adev, float)
    slopes = np.gradient(np.log(adev), np.log(taus))
    i = int(np.argmin(np.abs(slopes + 0.5)))
    j = int(np.argmin(np.abs(slopes - 0.5)))
    return adev[i] * math.sqrt(taus[i]), adev.min() / 0.664, adev[j] * math.sqrt(3 / taus[j])


# --------------------------------------------------------------------------
# 6. Tilt from an accelerometer
def accel_tilt(a):
    """A still accelerometer measures gravity's reaction: (0, 0, +g) when level. Return (roll, pitch) from a
    reading a = (ax, ay, az):  roll = atan2(ay, az),  pitch = atan2(−ax, √(ay² + az²))."""
    ax, ay, az = a
    return math.atan2(ay, az), math.atan2(-ax, math.hypot(ay, az))


# --------------------------------------------------------------------------
# 7. The complementary filter
def complementary_step(angle, rate, accel_angle, dt, alpha):
    """One step of a complementary filter: trust the gyro over short times and the accelerometer over long
    times.  angle ← α (angle + rate · dt) + (1 − α) accel_angle."""
    return alpha * (angle + rate * dt) + (1 - alpha) * accel_angle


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
    z = np.asarray(z, float)
    z_exp = np.asarray(z_exp, float)
    inside = (z >= 0) & (z <= z_max)
    eta = normal_cdf((z_max - z_exp) / sigma_hit) - normal_cdf(-z_exp / sigma_hit)
    p_hit = np.where(inside, normal_pdf(z, z_exp, sigma_hit) / eta, 0.0)
    p_short = np.where((z >= 0) & (z <= z_exp), lam_short * np.exp(-lam_short * z) / (1 - np.exp(-lam_short * z_exp)), 0.0)
    p_max = np.where(z >= z_max, 1.0, 0.0)
    p_rand = np.where((z >= 0) & (z < z_max), 1.0 / z_max, 0.0)
    return w[0] * p_hit + w[1] * p_short + w[2] * p_max + w[3] * p_rand


# --------------------------------------------------------------------------
# 9. A whole scan
def scan_log_likelihood(zs, z_exps, z_max, w, sigma_hit, lam_short):
    """The log-likelihood of a scan, treating its beams as independent: Σ log p(z_i | z_exp_i)."""
    return float(np.sum(np.log(beam_model(zs, z_exps, z_max, w, sigma_hit, lam_short))))


# --------------------------------------------------------------------------
# 10. Stereo depth noise
def stereo_depth_sigma(Z, f, b, sigma_d):
    """A stereo camera with focal length f (pixels) and baseline b (m) finds depth Z = f b / d from the
    disparity d (pixels). For a small disparity error σ_d, return the depth's standard deviation
    |dZ/dd| σ_d = Z² σ_d / (f b)."""
    return np.asarray(Z, float) ** 2 * sigma_d / (f * b)
