"""Lesson 0.2 simulation: check your setup.

Run this once after installing, and again whenever something seems wrong. It checks the things every other lesson
relies on and shows why the course's tests are written the way they are. Six checks, printed as tables, then a plot:

  1. Python and the packages in requirements.txt: installed, and new enough?
  2. Which Python is this: the course's virtual environment, or another one?
  3. Plotting: can Matplotlib draw, show and save?
  4. Floating point: why the tests compare numbers with a tolerance.
  5. Random numbers: why every simulation takes --seed.
  6. Speed, and the tests themselves: one lesson's tests run against the reference solutions.

Run:
    python setup_sim.py               # the checks, then a test plot in a window
    python setup_sim.py --headless    # the checks only (what CI runs)
    python setup_sim.py --save check.png

This file is self-contained: it does not import solutions.py.
"""

from __future__ import annotations

import argparse
import importlib
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
REQ = ROOT / "requirements.txt"
MIN_PYTHON = (3, 10)
OPTIONAL = {"mujoco": "from Lesson 5.4 (physics engines)"}


# ==========================================================================
# The lesson's functions (the same as solutions.py)


def parse_requirement(line):
    line = line.split("#", 1)[0].strip()
    if not line:
        return None
    m = re.fullmatch(r"([A-Za-z0-9_.\-]+)\s*(>=|<=|==|!=|>|<)?\s*([0-9A-Za-z.\-+]*)", line)
    if not m:
        raise ValueError(f"can't read requirement: {line!r}")
    name, op, ver = m.group(1).lower(), m.group(2), m.group(3) or None
    return (name, op, ver if op else None)


def version_tuple(version):
    out = []
    for part in version.split("."):
        m = re.match(r"\d+", part)
        out.append(int(m.group()) if m else 0)
    return tuple(out)


def satisfies(installed, op, required):
    if op is None:
        return True
    a, b = version_tuple(installed), version_tuple(required)
    n = max(len(a), len(b))
    a, b = a + (0,) * (n - len(a)), b + (0,) * (n - len(b))
    return {">=": a >= b, "<=": a <= b, "==": a == b, "!=": a != b, ">": a > b, "<": a < b}[op]


def machine_epsilon():
    eps = 1.0
    while 1.0 + eps / 2 != 1.0:
        eps /= 2
    return eps


# ==========================================================================


def installed_version(name):
    try:
        mod = importlib.import_module(name)
    except Exception as e:                                       # noqa: BLE001 - report anything that stops an import
        return None, f"{type(e).__name__}: {e}"
    return getattr(mod, "__version__", "?"), None


def run_all(args):
    T0 = time.perf_counter()
    out = {"problems": []}
    print("Lesson 0.2: checking your setup")
    print(f"   the course folder is {ROOT}")

    # ---------------------------------------------------------------- 1
    print("\n1. Python and the packages in requirements.txt")
    py = sys.version_info[:3]
    ok_py = py >= MIN_PYTHON
    print(f"   Python {'.'.join(map(str, py))} on {platform.system()} {platform.machine()}: "
          + ("OK" if ok_py else f"TOO OLD, the course needs {'.'.join(map(str, MIN_PYTHON))} or newer"))
    if not ok_py:
        out["problems"].append("Python is too old")
    print("   package        required      installed     status")
    reqs = [r for r in (parse_requirement(l) for l in REQ.read_text().splitlines()) if r]
    pkgs = {}
    for name, op, ver in reqs:
        inst, err = installed_version(name)
        opt = name in OPTIONAL
        if inst is None:
            status = f"optional, needed {OPTIONAL[name]}" if opt else "MISSING: pip install -r requirements.txt"
            if not opt:
                out["problems"].append(f"{name} is missing")
        elif inst == "?" or satisfies(inst, op, ver):
            status = "OK"
        else:
            status = "TOO OLD: pip install -U " + name
            out["problems"].append(f"{name} is too old")
        pkgs[name] = (inst, status)
        print(f"   {name:13s}  {(op or '') + (ver or 'any'):12s}  {inst or '-':12s}  {status}")
    out["pkgs"] = pkgs

    # ---------------------------------------------------------------- 2
    print("\n2. which Python is running this")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    course_venv = in_venv and Path(sys.prefix).resolve() == (ROOT / ".venv").resolve()
    print(f"   executable: {sys.executable}")
    print(f"   inside a virtual environment: {'yes' if in_venv else 'no'}"
          + (" (the course's own .venv)" if course_venv else f" ({sys.prefix})" if in_venv else ""))
    if not in_venv:
        print("   that works if the packages above are all OK, but a virtual environment keeps the course's versions")
        print("   apart from everything else on your machine. Lesson 0.2 section 3 shows how to make one")
    out["venv"] = (in_venv, course_venv)

    # ---------------------------------------------------------------- 3
    print("\n3. plotting")
    import matplotlib
    if args.headless or args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    backend = matplotlib.get_backend()
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(np.linspace(0, 1, 50), np.linspace(0, 1, 50) ** 2)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "check.png"
        fig.savefig(f, dpi=60)
        size = f.stat().st_size
    plt.close(fig)
    interactive = backend.lower() not in ("agg", "pdf", "svg", "ps", "cairo", "template")
    print(f"   Matplotlib backend: {backend}; a test figure saved to a file: {size} bytes, OK")
    print("   windows: " + ("can open (animations will show)" if interactive else
                            "none with this backend; use --save file.gif to write animations to files instead"))
    out["plot"] = size > 0

    # ---------------------------------------------------------------- 4
    print("\n4. floating point: why the tests use tolerances")
    eps = machine_epsilon()
    s = 0.0
    for _ in range(10):
        s += 0.1                                   # a plain loop (Python 3.12's sum() compensates for rounding)
    th = math.radians(1.0)
    c, sn = math.cos(th), math.sin(th)
    x, y = 1.0, 0.0
    for _ in range(360 * 1000):
        x, y = c * x - sn * y, sn * x + c * y
    drift = math.hypot(x - 1.0, y)
    print(f"   0.1 + 0.2 == 0.3: {0.1 + 0.2 == 0.3} (it is {0.1 + 0.2!r})")
    print(f"   0.1 added ten times in a loop: {s!r}, {abs(s - 1.0):.1e} from 1"
          f" (sum([0.1] * 10) gives {sum([0.1] * 10)!r}: since Python 3.12 sum() compensates)")
    print(f"   a unit vector rotated by 1 degree 360 000 times (1000 full turns): {drift:.1e} from where it started")
    print(f"   machine epsilon: {eps!r} = 2^{int(round(math.log2(eps)))}, the gap between 1.0 and the next float")
    print("   so the tests never ask for x == y. They use numpy.isclose or allclose: equal to within a tolerance")
    out["eps"], out["drift"] = eps, drift

    # ---------------------------------------------------------------- 5
    print("\n5. random numbers: why every simulation takes --seed")
    a = np.random.default_rng(42).normal(size=3)
    b = np.random.default_rng(42).normal(size=3)
    c2 = np.random.default_rng(43).normal(size=3)
    print(f"   seed 42: {np.round(a, 4)}")
    print(f"   seed 42: {np.round(b, 4)}  (the same: {np.array_equal(a, b)})")
    print(f"   seed 43: {np.round(c2, 4)}  (different)")
    print("   a simulation with noise prints the same numbers every time you run it with the same seed, so you can")
    print("   compare your runs with the lesson's tables, and try --seed 2 to see which conclusions survive new noise")
    out["seed"] = np.array_equal(a, b) and not np.array_equal(a, c2)

    # ---------------------------------------------------------------- 6
    print("\n6. speed, and the tests themselves")
    n = 1_000_000
    v = np.random.default_rng(0).normal(size=n)
    t = time.perf_counter()
    tot = 0.0
    for e in v.tolist():
        tot += e * e
    t_loop = time.perf_counter() - t
    t = time.perf_counter()
    tot2 = float(v @ v)
    t_np = time.perf_counter() - t
    print(f"   sum of squares of a million numbers: a Python loop {1000 * t_loop:6.1f} ms, NumPy {1000 * t_np:5.2f} ms"
          f" ({t_loop / max(t_np, 1e-9):.0f} times faster); they agree to {abs(tot - tot2) / tot2:.0e}")
    print("   (Lesson 0.3 is about writing code the fast way)")
    lesson = ROOT / "modules" / "01-spatial-math" / "01-2d-transforms"
    env = dict(os.environ, ROBOCOURSE_CHECK_SOLUTIONS="1", MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", str(lesson)],
                       capture_output=True, text=True, env=env, cwd=ROOT)
    lines = [l for l in r.stdout.strip().splitlines() if l.strip()]
    last = next((l for l in reversed(lines) if re.search(r"passed|failed|error", l)), lines[-1] if lines else r.stderr.strip()[-200:])
    m = re.search(r"(\d+) passed", r.stdout)
    print(f"   pytest on Lesson 1.1, against the reference solutions: {last.strip()}")
    print("   that is what CI runs for every lesson. On your own work, leave out ROBOCOURSE_CHECK_SOLUTIONS and the")
    print("   same tests check your exercises.py instead")
    out["tests"] = (r.returncode, int(m.group(1)) if m else 0)
    if r.returncode != 0:
        out["problems"].append("the Lesson 1.1 tests did not pass")

    print("\n" + ("everything is ready" if not out["problems"] else "problems: " + "; ".join(out["problems"])))
    print(f"(total {time.perf_counter() - T0:.1f} s)")

    if args.headless:
        assert ok_py and not out["problems"], out["problems"]
        assert out["plot"] and out["seed"] and out["eps"] == 2.0 ** -52 and out["drift"] < 1e-9
        assert out["tests"][0] == 0 and out["tests"][1] > 0
        print("\nheadless checks passed")
    return out


def show(out, args):
    import matplotlib
    if args.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle("Lesson 0.2: your setup works", fontweight="bold")
    th = np.linspace(0, 2 * np.pi, 200)
    ax1.plot(np.cos(th), np.sin(th), "k-", lw=1)
    ax1.plot([0, np.cos(1.0)], [0, np.sin(1.0)], "o-", color="#2457d6", lw=3)
    ax1.set_aspect("equal")
    ax1.set_title("NumPy and Matplotlib: a unit vector", fontsize=10)
    n = np.arange(1, 41)
    vals, s = [], 0.0
    for k in n:
        s += 0.1
        vals.append(abs(s - 0.1 * k))
    ax2.semilogy(n, np.maximum(vals, 1e-18), "o-", color="#d9822b")
    ax2.axhline(2.0 ** -52, color="k", ls="--", lw=1)
    ax2.text(2, 2.0 ** -52 * 1.3, "machine epsilon", fontsize=9)
    ax2.set_xlabel("how many times 0.1 is added")
    ax2.set_ylabel("|sum - 0.1 k|  (0 shown as 1e-18)")
    ax2.set_title("floating point: adding 0.1 in a loop", fontsize=10)
    fig.tight_layout()
    if args.save:
        fig.savefig(args.save, dpi=90)
        print(f"saved {args.save}")
    else:
        plt.show()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--headless", action="store_true", help="the checks only; no window")
    p.add_argument("--save", metavar="FILE", help="save the test plot (e.g. check.png)")
    p.add_argument("--seed", type=int, default=0, help="unused here; every simulation in the course takes it")
    args = p.parse_args(argv)
    out = run_all(args)
    if not args.headless:
        show(out, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
