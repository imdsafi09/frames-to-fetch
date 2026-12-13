"""Lesson 0.2 exercises: the toolchain.

Fill in every function marked TODO, then run the tests:

    pytest modules/00-orientation/02-toolchain

3 uses 2. The tests also use solutions.py to check results.

The functions here are small versions of what the tools you install do for you: pip reading requirements.txt and
comparing versions, pytest comparing numbers with a tolerance and summing up a run, and NumPy making random numbers
you can reproduce.
"""

from __future__ import annotations

import re

import numpy as np


# ==========================================================================
# 1. Reading a requirements file
def parse_requirement(line):
    """One line of requirements.txt as (name, operator, version), e.g. "numpy>=1.24" -> ("numpy", ">=", "1.24").
    A bare name ("pytest") gives (name, None, None). Blank lines and comments ("# ...") give None; a comment after a
    requirement is ignored. Names are lower-cased; spaces around the parts are ignored. Operators: >=, <=, ==, !=, >, <."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 2. Versions as numbers
def version_tuple(version):
    """A version string as a tuple of integers, for comparing: "1.24.3" -> (1, 24, 3). Each dot-separated part counts
    by its leading digits ("0rc1" -> 0, "4+cpu" -> 4); a part with no leading digits counts as 0."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 3. Is this version good enough?
def satisfies(installed, op, required):
    """Whether the installed version satisfies `op required`. op None means any version will do. Versions of different
    lengths compare as if padded with zeros: "2.0" == "2" and "1.24" < "1.24.1"."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 4. Equal, for floating point
def isclose(a, b, rel_tol=1e-9, abs_tol=0.0):
    """True when |a - b| <= max(rel_tol * max(|a|, |b|), abs_tol): the rule math.isclose uses. (numpy.isclose is
    slightly different: |a - b| <= atol + rtol * |b|.)"""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 5. How fine floating point is
def machine_epsilon():
    """The smallest power of two eps for which 1.0 + eps is still different from 1.0 in Python floats. Find it by
    halving, starting from 1.0."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 6. Random numbers you can reproduce
def reproducible_noise(seed, n, sigma):
    """n samples of zero-mean Gaussian noise with standard deviation sigma from NumPy's default generator seeded with
    seed: the same seed must always give the same numbers."""
    # TODO
    raise NotImplementedError


# --------------------------------------------------------------------------
# 7. Summing up a test run
def summarize(outcomes):
    """A pytest-style summary of a list of outcomes ("passed", "failed", "skipped", "error"), e.g. "2 failed, 5 passed".
    Order: failed, error(s), passed, skipped; leave out counts of zero; "1 error" but "2 errors". An empty list gives
    "no tests ran"."""
    # TODO
    raise NotImplementedError
