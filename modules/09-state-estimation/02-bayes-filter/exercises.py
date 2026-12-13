"""Lesson 9.2 exercises: probability review and the Bayes filter.

Fill in every function marked TODO, then run the tests:

    pytest modules/09-state-estimation/02-bayes-filter

normalize is given. Exercise 7 uses 1, 5 and 6.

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
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Marginals and conditionals
def marginal_and_conditional(joint):
    """joint[i, j] = p(x = i, z = j). Return (p_x, p_z, p_x_given_z) where p_x_given_z[i, j] = p(x = i | z = j).
    (Every column of p_x_given_z sums to 1.)"""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Bayes with Gaussians
def gaussian_product(m1, v1, m2, v2):
    """The (normalised) product of N(x; m1, v1) and N(x; m2, v2) is Gaussian, with
    v = 1 / (1/v1 + 1/v2) and m = v (m1/v1 + m2/v2). Return (m, v). (Variances, not standard deviations.)"""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. A binary state in log-odds
def logodds_update(l, p_z_true, p_z_false):
    """A binary state (door open or not) stored as log-odds l = log(p / (1 − p)). A measurement whose
    likelihood is p_z_true if the state is true and p_z_false if false adds log(p_z_true / p_z_false).
    Return (new l, the probability 1 / (1 + e^{−l}))."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. Prediction: the motion model
def predict(belief, u, kernel):
    """The prediction step on a circular corridor: bel⁻(x) = Σ_x' p(x | u, x') bel(x').
    With the kernel convention above, bel⁻ = Σ_j kernel[j] · roll(belief, u + j − m)."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. The measurement model
def door_likelihood(z, doors, p_hit, p_false):
    """A door sensor: z = 1 means "I see a door". doors is a boolean array over the cells. Return the array
    p(z | x) over cells: for z = 1, p_hit at doors and p_false elsewhere; for z = 0, 1 − those."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. The histogram filter
def histogram_filter(belief0, controls, measurements, doors, kernel, p_hit, p_false):
    """Run the Bayes filter: for each (u, z) in zip(controls, measurements), predict with u, then update
    with door_likelihood(z, ...). Return an array of shape (T, n): the belief after each update."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 8. How uncertain?
def entropy_bits(belief):
    """The entropy H = −Σ p log2 p in bits (terms with p = 0 count as 0). A uniform belief over n cells has
    log2 n bits; certainty has 0."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 9. How sure about the best guess?
def credible_mass(belief, center, w):
    """The probability mass within ±w cells of cell `center` on the circular corridor (2w + 1 cells, wrapping)."""
    # TODO
    raise NotImplementedError
