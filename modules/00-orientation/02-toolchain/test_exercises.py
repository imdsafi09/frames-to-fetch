"""Tests for Lesson 0.2. Run:  pytest modules/00-orientation/02-toolchain

By default these check YOUR exercises.py. Set ROBOCOURSE_CHECK_SOLUTIONS=1 to
check solutions.py instead (that's what CI does).
"""

import importlib.util
import math
import os
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
TARGET = "solutions" if os.environ.get("ROBOCOURSE_CHECK_SOLUTIONS") else "exercises"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"lesson_0_2_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ex = _load(TARGET)
sol = _load("solutions")


def call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.fail(f"{fn.__name__}() is not implemented yet. Open {TARGET}.py and fill it in.", pytrace=False)


def test_parse_requirement():
    assert call(ex.parse_requirement, "numpy>=1.24") == ("numpy", ">=", "1.24")
    assert call(ex.parse_requirement, "  matplotlib >= 3.7  ") == ("matplotlib", ">=", "3.7")
    assert call(ex.parse_requirement, "pytest") == ("pytest", None, None)
    assert call(ex.parse_requirement, "MuJoCo==3.1.0   # physics") == ("mujoco", "==", "3.1.0")
    assert call(ex.parse_requirement, "# Module 5 (Lesson 5.4)") is None
    assert call(ex.parse_requirement, "   ") is None
    assert call(ex.parse_requirement, "scipy<2") == ("scipy", "<", "2")
    # the course's own requirements file reads cleanly
    req = (HERE.parents[2] / "requirements.txt").read_text().splitlines()
    parsed = [call(ex.parse_requirement, line) for line in req]
    names = {p[0] for p in parsed if p}
    assert {"numpy", "matplotlib", "pytest"} <= names


def test_version_tuple():
    assert call(ex.version_tuple, "1.24.3") == (1, 24, 3)
    assert call(ex.version_tuple, "3.0") == (3, 0)
    assert call(ex.version_tuple, "2.1.0rc1") == (2, 1, 0)
    assert call(ex.version_tuple, "2.4+cpu") == (2, 4)
    assert call(ex.version_tuple, "1.dev") == (1, 0)


def test_satisfies():
    assert call(ex.satisfies, "1.26.4", ">=", "1.24")
    assert not call(ex.satisfies, "1.23.5", ">=", "1.24")
    assert call(ex.satisfies, "1.10", ">", "1.9")                              # numbers, not strings: 10 > 9
    assert call(ex.satisfies, "2.0", "==", "2")                                # padded with zeros
    assert call(ex.satisfies, "1.24", "<", "1.24.1")
    assert call(ex.satisfies, "3.1", "!=", "3.0") and not call(ex.satisfies, "3.0.0", "!=", "3")
    assert call(ex.satisfies, "0.1", None, None)
    assert call(ex.satisfies, "4.1.0", "<=", "4.1") and not call(ex.satisfies, "4.1.1", "<=", "4.1")


def test_isclose():
    assert not (0.1 + 0.2 == 0.3)
    assert call(ex.isclose, 0.1 + 0.2, 0.3)
    assert not call(ex.isclose, 1.0, 1.001)
    assert call(ex.isclose, 1.0, 1.001, rel_tol=1e-2)
    assert not call(ex.isclose, 1e-20, 0.0)                                    # relative tolerance alone: nothing is close to 0
    assert call(ex.isclose, 1e-20, 0.0, abs_tol=1e-12)
    for a, b in ((1e10, 1e10 + 1), (3.0, 3.0000001), (-2.0, -2.0 + 1e-10)):
        for rt, at in ((1e-9, 0.0), (1e-6, 0.0), (0.0, 1e-3)):
            assert call(ex.isclose, a, b, rel_tol=rt, abs_tol=at) == math.isclose(a, b, rel_tol=rt, abs_tol=at)


def test_machine_epsilon():
    e = call(ex.machine_epsilon)
    assert e == 2.0 ** -52 == np.finfo(float).eps
    assert 1.0 + e != 1.0 and 1.0 + e / 2 == 1.0


def test_reproducible_noise():
    a = call(ex.reproducible_noise, 7, 5, 0.1)
    b = call(ex.reproducible_noise, 7, 5, 0.1)
    c = call(ex.reproducible_noise, 8, 5, 0.1)
    assert np.array_equal(a, b) and not np.array_equal(a, c) and a.shape == (5,)
    assert np.allclose(a, np.random.default_rng(7).normal(0.0, 0.1, 5))
    big = call(ex.reproducible_noise, 1, 20000, 2.0)
    assert abs(big.mean()) < 0.05 and abs(big.std() - 2.0) < 0.05


def test_summarize():
    assert call(ex.summarize, ["passed"] * 5 + ["failed"] * 2) == "2 failed, 5 passed"
    assert call(ex.summarize, ["passed", "skipped", "passed"]) == "2 passed, 1 skipped"
    assert call(ex.summarize, ["error"]) == "1 error"
    assert call(ex.summarize, ["error", "failed", "error"]) == "1 failed, 2 errors"
    assert call(ex.summarize, []) == "no tests ran"
