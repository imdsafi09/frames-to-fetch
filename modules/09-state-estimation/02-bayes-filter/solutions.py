"""Lesson 9.2 reference solutions: probability review and the Bayes filter.

Try exercises.py yourself first. These are here so you can check your work.

Conventions
-----------
* A discrete distribution ("belief") is a 1D numpy array of non-negative numbers summing to 1.
* The corridor is CIRCULAR with n cells: moving right from cell n−1 lands in cell 0 (np.roll does this).
* A motion kernel is an odd-length array k of probabilities: k[j] is the probability that the robot moves
  u + (j − m) cells when commanded u, where m = len(k) // 2 is the centre index.
"""

from __future__ import annotations

import math

import numpy as np


def normalize(p):
    """Scale a non-negative array to sum to 1."""
    p = np.asarray(p, float)
    return p / p.sum()


# ==========================================================================
# 1. Bayes' rule
def bayes_posterior(prior, likelihood):
    """p(x | z) = η p(z | x) p(x): multiply prior and likelihood elementwise and normalise.
    Raise ValueError if the product is zero everywhere (the measurement is impossible under the prior)."""
    post = np.asarray(prior, float) * np.asarray(likelihood, float)
    s = post.sum()
    if s <= 0:
        raise ValueError("the measurement has zero probability under the prior")
    return post / s


# --------------------------------------------------------------------------
# 2. Marginals and conditionals
def marginal_and_conditional(joint):
    """joint[i, j] = p(x = i, z = j). Return (p_x, p_z, p_x_given_z) where p_x_given_z[i, j] = p(x = i | z = j).
    (Every column of p_x_given_z sums to 1.)"""
    joint = np.asarray(joint, float)
    p_x, p_z = joint.sum(axis=1), joint.sum(axis=0)
    return p_x, p_z, joint / p_z[None, :]


# --------------------------------------------------------------------------
# 3. Bayes with Gaussians
def gaussian_product(m1, v1, m2, v2):
    """The (normalised) product of N(x; m1, v1) and N(x; m2, v2) is Gaussian, with
    v = 1 / (1/v1 + 1/v2) and m = v (m1/v1 + m2/v2). Return (m, v). (Variances, not standard deviations.)"""
    v = 1.0 / (1.0 / v1 + 1.0 / v2)
    return v * (m1 / v1 + m2 / v2), v


# --------------------------------------------------------------------------
# 4. A binary state in log-odds
def logodds_update(l, p_z_true, p_z_false):
    """A binary state (door open or not) stored as log-odds l = log(p / (1 − p)). A measurement whose
    likelihood is p_z_true if the state is true and p_z_false if false adds log(p_z_true / p_z_false).
    Return (new l, the probability 1 / (1 + e^{−l}))."""
    l = l + math.log(p_z_true / p_z_false)
    return l, 1.0 / (1.0 + math.exp(-l))


# --------------------------------------------------------------------------
# 5. Prediction: the motion model
def predict(belief, u, kernel):
    """The prediction step on a circular corridor: bel⁻(x) = Σ_x' p(x | u, x') bel(x').
    With the kernel convention above, bel⁻ = Σ_j kernel[j] · roll(belief, u + j − m)."""
    belief = np.asarray(belief, float)
    m = len(kernel) // 2
    out = np.zeros_like(belief)
    for j, k in enumerate(kernel):
        out += k * np.roll(belief, u + j - m)
    return out


# --------------------------------------------------------------------------
# 6. The measurement model
def door_likelihood(z, doors, p_hit, p_false):
    """A door sensor: z = 1 means "I see a door". doors is a boolean array over the cells. Return the array
    p(z | x) over cells: for z = 1, p_hit at doors and p_false elsewhere; for z = 0, 1 − those."""
    doors = np.asarray(doors, bool)
    p1 = np.where(doors, p_hit, p_false)
    return p1 if z else 1.0 - p1


# --------------------------------------------------------------------------
# 7. The histogram filter
def histogram_filter(belief0, controls, measurements, doors, kernel, p_hit, p_false):
    """Run the Bayes filter: for each (u, z) in zip(controls, measurements), predict with u, then update
    with door_likelihood(z, ...). Return an array of shape (T, n): the belief after each update."""
    bel = np.asarray(belief0, float)
    out = []
    for u, z in zip(controls, measurements):
        bel = bayes_posterior(predict(bel, u, kernel), door_likelihood(z, doors, p_hit, p_false))
        out.append(bel)
    return np.array(out)


# --------------------------------------------------------------------------
# 8. How uncertain?
def entropy_bits(belief):
    """The entropy H = −Σ p log2 p in bits (terms with p = 0 count as 0). A uniform belief over n cells has
    log2 n bits; certainty has 0."""
    p = np.asarray(belief, float)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


# --------------------------------------------------------------------------
# 9. How sure about the best guess?
def credible_mass(belief, center, w):
    """The probability mass within ±w cells of cell `center` on the circular corridor (2w + 1 cells, wrapping)."""
    n = len(belief)
    idx = (center + np.arange(-w, w + 1)) % n
    return float(np.sum(np.asarray(belief)[idx]))
