"""Lesson 0.2 reference solutions: the toolchain.

Try exercises.py yourself first. These are here so you can check your work.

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
    line = line.split("#", 1)[0].strip()
    if not line:
        return None
    m = re.fullmatch(r"([A-Za-z0-9_.\-]+)\s*(>=|<=|==|!=|>|<)?\s*([0-9A-Za-z.\-+]*)", line)
    if not m:
        raise ValueError(f"can't read requirement: {line!r}")
    name, op, ver = m.group(1).lower(), m.group(2), m.group(3) or None
    return (name, op, ver if op else None)


# --------------------------------------------------------------------------
# 2. Versions as numbers
def version_tuple(version):
    """A version string as a tuple of integers, for comparing: "1.24.3" -> (1, 24, 3). Each dot-separated part counts
    by its leading digits ("0rc1" -> 0, "4+cpu" -> 4); a part with no leading digits counts as 0."""
    out = []
    for part in version.split("."):
        m = re.match(r"\d+", part)
        out.append(int(m.group()) if m else 0)
    return tuple(out)


# --------------------------------------------------------------------------
# 3. Is this version good enough?
def satisfies(installed, op, required):
    """Whether the installed version satisfies `op required`. op None means any version will do. Versions of different
    lengths compare as if padded with zeros: "2.0" == "2" and "1.24" < "1.24.1"."""
    if op is None:
        return True
    a, b = version_tuple(installed), version_tuple(required)
    n = max(len(a), len(b))
    a, b = a + (0,) * (n - len(a)), b + (0,) * (n - len(b))
    return {">=": a >= b, "<=": a <= b, "==": a == b, "!=": a != b, ">": a > b, "<": a < b}[op]


# --------------------------------------------------------------------------
# 4. Equal, for floating point
def isclose(a, b, rel_tol=1e-9, abs_tol=0.0):
    """True when |a - b| <= max(rel_tol * max(|a|, |b|), abs_tol): the rule math.isclose uses. (numpy.isclose is
    slightly different: |a - b| <= atol + rtol * |b|.)"""
    return abs(a - b) <= max(rel_tol * max(abs(a), abs(b)), abs_tol)


# --------------------------------------------------------------------------
# 5. How fine floating point is
def machine_epsilon():
    """The smallest power of two eps for which 1.0 + eps is still different from 1.0 in Python floats. Find it by
    halving, starting from 1.0."""
    eps = 1.0
    while 1.0 + eps / 2 != 1.0:
        eps /= 2
    return eps


# --------------------------------------------------------------------------
# 6. Random numbers you can reproduce
def reproducible_noise(seed, n, sigma):
    """n samples of zero-mean Gaussian noise with standard deviation sigma from NumPy's default generator seeded with
    seed: the same seed must always give the same numbers."""
    return np.random.default_rng(seed).normal(0.0, sigma, n)


# --------------------------------------------------------------------------
# 7. Summing up a test run
def summarize(outcomes):
    """A pytest-style summary of a list of outcomes ("passed", "failed", "skipped", "error"), e.g. "2 failed, 5 passed".
    Order: failed, error(s), passed, skipped; leave out counts of zero; "1 error" but "2 errors". An empty list gives
    "no tests ran"."""
    if not outcomes:
        return "no tests ran"
    parts = []
    for key in ("failed", "error", "passed", "skipped"):
        n = sum(1 for o in outcomes if o == key)
        if n:
            parts.append(f"{n} {key}s" if key == "error" and n > 1 else f"{n} {key}")
    return ", ".join(parts)
