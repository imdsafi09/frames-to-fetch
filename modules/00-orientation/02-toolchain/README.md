# 0.2 Toolchain setup

The theory and interactive tools of this course run in your browser with nothing to install. The simulations and exercises run on your own machine, in Python. This lesson sets that up once, checks it, and explains how the pieces fit together, so that when something goes wrong later you know where to look.

> **Learning objectives.** By the end of this lesson you can:
> - install Python and the course's packages in a virtual environment, on Windows, macOS or Linux
> - run a lesson's simulation, with and without its animation
> - fill in exercises and check them with `pytest`, and read what `pytest` tells you
> - explain why the course's tests compare numbers with a tolerance and why its simulations take a seed
> - find and fix the common setup problems

---

## 1. What you need

| Tool | Why | Where |
|---|---|---|
| Python 3.10 or newer | Runs the simulations and exercises | python.org (Windows, macOS), or your Linux package manager |
| A terminal | Where you type the commands below | Windows: PowerShell or Windows Terminal; macOS: Terminal; Linux: any |
| Git (optional) | Gets the course and its updates | git-scm.com, or download the course as a ZIP instead |
| An editor | Writing your exercises | Any; VS Code with its Python extension is a good free choice |

On Windows, tick **"Add python.exe to PATH"** in the installer. You can also use the `py` launcher that comes with it, as in `py -3.12` below.

---

## 2. Get the course

```bash
git clone https://github.com/imdsafi09/frames-to-fetch.git
cd frames-to-fetch
```

Without Git, download the repository as a ZIP from its GitHub page, unzip it, and open a terminal in the unzipped folder. Every command in the course is run from this folder, the one that contains `requirements.txt`.

---

## 3. A virtual environment

A **virtual environment** is a private copy of Python with its own packages, in a folder called `.venv` inside the course. Different projects need different package versions, and installing everything into one global Python eventually breaks something. With a virtual environment, nothing the course installs affects anything else on your machine, and deleting `.venv` removes all of it.

Create it once:

```bash
python -m venv .venv            # Windows with the launcher: py -3.12 -m venv .venv
```

Then **activate** it in every new terminal before working on the course:

| Shell | Command |
|---|---|
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS / Linux (bash, zsh) | `source .venv/bin/activate` |

When it is active, the prompt starts with `(.venv)`, and `python` means the environment's Python. `deactivate` leaves it.

On Windows, PowerShell may refuse to run `Activate.ps1` with "running scripts is disabled on this system". Allow scripts for your own user once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Alternatively, skip activating altogether and call the environment's Python by its path: `.venv\Scripts\python.exe` on Windows, `.venv/bin/python` elsewhere.

---

## 4. Install the packages

With the environment active:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` lists what the course needs, with the oldest version that works:

| Package | What for |
|---|---|
| `numpy` | Arrays and linear algebra: every lesson |
| `matplotlib` | Plots and animations: every simulation |
| `pytest` | Checking your exercises |
| `mujoco` | The physics engine, from Lesson 5.4 on |

A line like `numpy>=1.24` means "1.24 or newer". Versions compare part by part *as numbers*, so 1.10 is newer than 1.9, though as text it would sort before it. Exercises 1–3 below implement that rule.

---

## 5. Check it

```bash
python modules/00-orientation/02-toolchain/sim/setup_sim.py
```

This lesson's "simulation" checks your setup and explains what it finds. On the machine this course was written on, it says:

```
1. Python and the packages in requirements.txt
   Python 3.12.10 on Windows AMD64: OK
   package        required      installed     status
   numpy          >=1.24        2.5.5         OK
   matplotlib     >=3.7         3.11.2        OK
   pytest         >=7.4         9.2.0         OK
   mujoco         >=3.0         4.1.0         OK
2. which Python is running this
   inside a virtual environment: yes (the course's own .venv)
...
6. speed, and the tests themselves
   pytest on Lesson 1.1, against the reference solutions: 37 passed in 0.34s
everything is ready
```

It ends with a window showing a test plot. If any line says MISSING, TOO OLD or a problem, the troubleshooting table at the end of this lesson has the fix.

---

## 6. Running a simulation

Every lesson has a simulation in its `sim/` folder:

```bash
python modules/00-orientation/01-sense-plan-act/sim/loop_sim.py
```

It runs the lesson's experiments, prints tables (the same numbers the lesson quotes), and then opens a window with an animation. Close the window to finish. Every simulation takes the same options:

| Option | What it does |
|---|---|
| `--headless` | Print the tables and run the self-checks; no window. Fast, and works anywhere (CI runs every simulation this way) |
| `--save file.gif` | Write the animation to a file instead of showing it (`.png` for still figures) |
| `--seed N` | Different random numbers: noise, starting points, obstacles |

**Seeds.** Simulations with noise draw their random numbers from a generator started from a **seed**. The same seed gives the same numbers every time: your tables match the lesson's, and a bug you find stays put while you fix it. A different seed shows whether a conclusion is real or a lucky draw. When the lesson says "with seed 0", run `--seed 2` and see whether the story still holds.

---

## 7. Exercises and pytest

Each lesson has three Python files:
- `exercises.py`: functions with a docstring that says exactly what to do, and a body that raises `NotImplementedError`. This file is yours to fill in.
- `test_exercises.py`: the checks;
- `solutions.py`: reference answers, for after you have tried.

Fill in a function, then run the lesson's tests:

```bash
pytest modules/00-orientation/01-sense-plan-act
```

Each test prints `.` for passed and `F` for failed, then a summary such as `5 failed, 2 passed`. For each failure you get the test's name, the line that failed and the values involved. A function you haven't started says so: `wrap_angle() is not implemented yet. Open exercises.py and fill it in.` Useful options:

| Command | What it does |
|---|---|
| `pytest <lesson> -x` | Stop at the first failure |
| `pytest <lesson> -k wrap` | Only tests whose names contain "wrap" |
| `pytest <lesson> --lf` | Only the tests that failed last time |
| `pytest` | Every lesson's tests |

The tests check *your* `exercises.py`. To check the reference solutions instead (which is what the course's automatic tests do), set the environment variable `ROBOCOURSE_CHECK_SOLUTIONS`:

| Shell | Command |
|---|---|
| PowerShell | `$env:ROBOCOURSE_CHECK_SOLUTIONS = "1"; pytest <lesson>` |
| bash, zsh | `ROBOCOURSE_CHECK_SOLUTIONS=1 pytest <lesson>` |

---

## 8. Why the tests look the way they do

**Tolerances.** A computer stores real numbers in binary with 53 significant bits. Most decimals, 0.1 among them, can't be stored exactly, and every operation rounds:

| Computation | Result |
|---|---|
| `0.1 + 0.2 == 0.3` | `False`: it is `0.30000000000000004` |
| 0.1 added ten times in a loop | `0.9999999999999999` |
| A unit vector rotated by 1° 360 000 times | ends $1.1 \times 10^{-11}$ from where it started |
| Machine epsilon | $2^{-52} \approx 2.2 \times 10^{-16}$: the gap between 1.0 and the next number a float can hold |

(Since Python 3.12, `sum([0.1] * 10)` gives exactly 1.0, because `sum` now compensates for rounding. A loop doesn't.)

So the tests never ask whether two floats are equal. They ask whether they are equal to within a tolerance, with `numpy.isclose` and `numpy.allclose`:

$$|a - b| \le \max\big(r \max(|a|, |b|),\; t_\text{abs}\big)$$

(this is `math.isclose`'s rule; NumPy's is $|a - b| \le t_\text{abs} + r|b|$). The relative part $r$ scales with the size of the numbers. The absolute part $t_\text{abs}$ matters near zero, where nothing is *relatively* close to 0. The same applies to your own code: write `if abs(err) < 1e-9`, not `if err == 0`.

**Speed.** A loop over a million numbers in plain Python took 53 ms; the same sum in NumPy took 1.4 ms, about 40 times faster. Lesson 0.3 is about writing robotics code the NumPy way.

---

## 9. The website on your machine

The lesson pages load their text with JavaScript, so they need a web server; opening the files by double-clicking won't work. Python has one built in:

```bash
python -m http.server 8000
```

Then open `http://localhost:8000` in a browser. Stop the server with Ctrl+C.

---

## 10. An editor

In VS Code:
1. Open the course folder (File → Open Folder).
2. Pick the environment's Python with "Python: Select Interpreter" from the command palette (Ctrl+Shift+P), choosing the one in `.venv`.
3. Its Testing panel (the flask icon) then finds every lesson's tests. You can run one test at a time, and click a failure to jump to it.

Any editor works, though. All the course needs is a terminal.

---

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Setup Lab](tool.html) (works on the course website). **Commands**: pick your system and shell and get the exact commands, with what each one does and what to do when it fails. **Tests**: run a test file against five versions of one function, four of them with a typical bug, and read what pytest would say. **Floats & seeds**: watch rounding errors build up, see which comparisons a tolerance lets through, and check that a seed gives the same random numbers every time.

---

## Troubleshooting

| Problem | Symptom | Fix |
|---|---|---|
| Python not found | `python: command not found`, or Windows opens the Microsoft Store | Install from python.org with "Add to PATH" ticked; or use `py` on Windows, `python3` on macOS/Linux |
| PowerShell won't activate | "running scripts is disabled on this system" | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, or call `.venv\Scripts\python.exe` directly |
| Packages installed but "No module named numpy" | A different Python is running | Activate `.venv`; `python -c "import sys; print(sys.executable)"` shows which Python you have |
| `pip` installs into the wrong place | Same as above | Use `python -m pip install ...`, which always uses the Python you named |
| No window appears for the animation | Matplotlib's backend can't open windows (a server, WSL, SSH) | Use `--save anim.gif`, or install a GUI backend (`pip install pyqt5`) |
| `mujoco` won't install | Old Python or an unusual platform | Only needed from Lesson 5.4; everything before works without it |
| Lesson pages are blank when opened from disk | They need a web server | `python -m http.server 8000` |
| `pytest` collects nothing or errors on import | Run from the wrong folder | Run from the course folder, where `pytest.ini` is |

---

## Check your understanding

<details>
<summary>1. Why install the packages into a virtual environment rather than the system's Python?</summary>

So that the course gets the versions it needs without changing anything else on your machine, and so that other projects can't change the course's packages either. The environment is also disposable: if it gets into a mess, delete `.venv` and create it again in a minute. It also makes "which Python is this?" answerable: the one in `.venv`.

</details>

<details>
<summary>2. requirements.txt says numpy>=1.24 and you have 1.9. Is that newer or older, and how would you tell, as code?</summary>

Older. Compare versions part by part as numbers: (1, 9) against (1, 24), and 9 < 24. Compared as strings, "1.9" > "1.24" because the character '9' comes after '2', which is the classic bug. That is what `version_tuple` and `satisfies` do in the exercises.

</details>

<details>
<summary>3. A test does assert x == 0.3 where x = 0.1 + 0.2. It fails. Is the code wrong?</summary>

No, the test is. The computation is as accurate as floating point allows: the result differs from 0.3 by one rounding step, $5.6 \times 10^{-17}$. Compare with a tolerance: `assert math.isclose(x, 0.3)` or `np.isclose(x, 0.3)`. The tolerance should be much smaller than any error that matters for the robot and much larger than rounding, so somewhere around $10^{-9}$ relative for most of this course's calculations.

</details>

<details>
<summary>4. You run a simulation twice and get different numbers. What would you check?</summary>

Whether it uses a seed. All of this course's simulations take `--seed` and default to 0, so two runs with the same seed must print the same numbers. If yours differ, something uses randomness without the seeded generator: `np.random.rand` instead of `rng = np.random.default_rng(seed)`, Python's `random` module, or timing (wall-clock time, how fast your machine is).

</details>

<details>
<summary>5. pytest reports "3 failed, 4 passed" after you filled in only one function. Did you break something?</summary>

Probably not. Each test checks one function, and the ones you haven't filled in yet fail with "not implemented yet". Read the failures: a "not implemented" message is a function still to do, and an assertion with values is a real mistake to fix. Some tests also use earlier functions, which the exercise file points out at its top.

</details>

---

## Your turn

### 1. Run the check
```bash
python modules/00-orientation/02-toolchain/sim/setup_sim.py
```

It runs six checks (a few seconds), prints what it found, and shows a test plot. `--headless` skips the plot; `--save check.png` writes it to a file.

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/00-orientation/02-toolchain
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `parse_requirement` | Reading requirements.txt |
| 2 | `version_tuple` | Versions as numbers |
| 3 | `satisfies` | Is this version new enough? |
| 4 | `isclose` | Equal, for floating point |
| 5 | `machine_epsilon` | How fine floats are |
| 6 | `reproducible_noise` | Random numbers you can reproduce |
| 7 | `summarize` | Reading a test run |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- The Python tutorial, docs.python.org/3/tutorial, chapters 12 ("Virtual environments and packages") and 15 ("Floating-point arithmetic: issues and limitations").
- The pytest documentation, docs.pytest.org: "Get started" and "How to use assertions".
- D. Goldberg, "What every computer scientist should know about floating-point arithmetic", *ACM Computing Surveys*, 23(1), 1991.
- NumPy's guide to random number generation, numpy.org/doc/stable/reference/random: why `default_rng` replaced the old global functions.

**Previous:** [0.1 What a robot is: sense, plan, act](../01-sense-plan-act/) · **Next:** [0.3 Numerical Python for robotics](../03-numerical-python/)
