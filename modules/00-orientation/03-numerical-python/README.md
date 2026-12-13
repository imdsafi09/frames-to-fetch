# 0.3 Numerical Python for robotics

Robots run on arrays: a lidar scan is 360 ranges, a point cloud is a hundred thousand points, a trajectory is a thousand poses, a map is a grid of cells, a rotation is a 3 × 3 matrix. This course writes all of them with **NumPy**, Python's array library, and draws them with **Matplotlib**.

This lesson covers what the rest of the course assumes:
- arrays and their shapes;
- doing a whole array's work in one operation instead of a loop;
- broadcasting;
- masks;
- the pitfalls that cause most NumPy bugs;
- random numbers;
- plots and animations.

Everything is shown on one robot: a lidar scan travelling from raw ranges to map cells.

> **Learning objectives.** By the end of this lesson you can:
> - store points, poses, scans and maps as arrays with the course's shape conventions, and read an array's shape and dtype
> - replace loops over points and time steps with array operations, and say why that is faster
> - predict when two shapes broadcast and what they broadcast to
> - select with boolean masks, and count into grids with `np.add.at`
> - avoid the five pitfalls: views, integer arrays, (N,) against (N, 1), float32, and `==`
> - make reproducible random arrays, and plot and animate results with Matplotlib

---

## 1. Arrays and shapes

An array is a block of numbers of one type, with a **shape**:

```python
import numpy as np

ranges = np.array([2.0, 2.1, np.inf, 1.8])     # shape (4,): one range per beam
pts = np.zeros((360, 2))                        # shape (360, 2): 360 points, one per row
R = np.eye(3)                                   # shape (3, 3): a matrix
ranges.shape, pts.dtype                         # (4,) float64
```

The course uses the same conventions throughout:

| Thing | Shape | Example |
|---|---|---|
| A set of N points | (N, 2) or (N, 3) | a scan's end points, a point cloud |
| A pose | (3,) | (x, y, θ) |
| A trajectory of N poses | (N, 3) | a robot's path |
| A rotation, a transform | (2, 2), (3, 3), (4, 4) | Lessons 1.1 and 1.5 |
| A grid map | (rows, cols) | indexed `grid[j, i]`: row (y) first |

Rows are things and columns are coordinates, so `pts[:, 0]` is every x and `pts[5]` is the sixth point. `axis=0` works down the rows: `pts.mean(axis=0)` is the centroid, shape (2,). `@` is matrix multiplication, and `*` multiplies element by element.

---

## 2. A scan's journey through arrays

A lidar on a robot at (1.0, 3.0), facing 30°, takes a scan of 360 beams, and some beams return nothing. Five array operations take it from ranges to map cells. Each is an exercise:

```python
# drop inf, nan and too-close readings
valid = valid_mask(ranges, 0.15, 5.0)
# polar to Cartesian, in the sensor's frame (zeros where invalid, then keep the valid rows)
pts = ranges_to_points(np.where(valid, ranges, 0.0), a0, da)[valid]
# rotate and shift into the room's frame
world = transform_points(pose, pts)
# which 10 cm cell each point is in
i, j, inside = grid_cells(world, (0.0, 0.0), 0.1, (40, 60))
```

| Step | Shape | dtype |
|---|---|---|
| `ranges` | (360,) | float64 |
| `valid` | (360,) | bool: 321 beams kept |
| `pts` | (321, 2) | float64 |
| `world` | (321, 2) | float64 |
| `i, j, inside` | (321,) each | int64, int64, bool |

The whole scan is transformed by one line, `pts @ R.T + t`: a (321, 2) array times a (2, 2) matrix, plus a (2,) shift. Every transformed point lies on a wall of the room, 5 mm off in the median, which is the lidar's noise. Being able to check a result like this, with a line or two of NumPy, is half of debugging robotics code.

---

## 3. Whole arrays, not loops

A Python loop handles one number at a time and checks its type at every step. A NumPy operation runs one compiled loop over the whole array. The same four jobs both ways (times vary from machine to machine):

| Task | Python loop | NumPy | Faster | Largest difference |
|---|---|---|---|---|
| Transform 100 000 points | 76 ms | 2.4 ms | about 30× | $9 \times 10^{-16}$ |
| 400 × 400 distance matrix | 24 ms | 6.6 ms | about 4× | $9 \times 10^{-16}$ |
| Integrate 100 000 time steps | 58 ms | 8.5 ms | about 7× | 0 |
| Moving average over 25 samples | 90 ms | 2 ms | about 50× | $3 \times 10^{-16}$ |

The answers agree to rounding. The distance matrix gains least: NumPy first builds a (400, 400, 2) array of differences, and moving that much memory costs time too.

Some patterns come up again and again:
- **Element by element:** `np.cos(angles)`, `r * np.cos(a)`. Every function and operator works on whole arrays.
- **Reductions:** `.sum(axis=...)`, `.min()`, `np.argmin(D, axis=1)` (the nearest neighbour of every point at once).
- **Running sums:** a trajectory from commands. The heading is a running sum of turns, and each position step uses the heading before it, so

  $$\theta_k = \theta_0 + \sum_{i<k} \omega_i \Delta t, \qquad x_k = x_0 + \sum_{i<k} v_i \Delta t \cos\theta_i,$$

  which is `np.cumsum` twice. It gives exactly the poses of Lesson 0.1's loop of Euler steps, with no loop.
- **Convolution:** `np.convolve(x, np.ones(k) / k, mode="valid")` is a moving average. The same operation filters signals in Lesson 9.1.

Not everything vectorizes. A Kalman filter's step depends on the step before, and so does a planner's search. Write those as loops, but make each step an array operation.

---

## 4. Broadcasting

When two arrays of different shapes meet, NumPy compares their shapes **from the right**. Each pair of sizes must be equal, or one of them must be 1, which is stretched to match. A missing dimension counts as 1:

| a | b | a − b | Used for |
|---|---|---|---|
| (3,) | (3,) | (3,) | one vector minus another |
| (360, 2) | (2,) | (360, 2) | every point minus the robot's position |
| (360, 1) | (1, 3) | (360, 3) | a table of every pair |
| (50, 1, 2) | (1, 80, 2) | (50, 80, 2) | every point of A minus every point of B |
| (360, 2) | (360,) | **error** | the classic mistake: the 360 meets the 2 |
| (360, 2) | (360, 1) | (360, 2) | its fix: make it a column with `[:, None]` |

`None` (or `np.newaxis`) inserts a dimension of size 1, which is how `pairwise_distances` makes every pair: `A[:, None, :] - B[None, :, :]`.

---

## 5. Masks and indexing

A comparison gives a boolean array, and a boolean array selects:

```python
# & and |, with brackets: not "and" / "or"
valid = np.isfinite(r) & (r >= r_min) & (r <= r_max)
pts = pts[valid]                                       # only the rows where valid is True
r[r > r_max] = np.inf                                  # assign through a mask
```

An integer array picks rows by index: `B[idx]` for the nearest neighbours, `grid[j, i]` for map cells. There is one trap. With repeated indices, `grid[j, i] += 1` adds only **once** per distinct cell, because NumPy reads all the old values, adds 1, and writes them back. To count, use `np.add.at(grid, (j, i), 1)`:

| Code | Result, starting from [0, 0, 0] |
|---|---|
| `a[[0, 0, 1]] += 1` | [1, 1, 0] |
| `np.add.at(a, [0, 0, 1], 1)` | [2, 1, 0] |

The animation's map counts 33 000 lidar hits into 282 cells this way.

---

## 6. Five pitfalls

| Pitfall | What happens | Fix |
|---|---|---|
| A slice is a view | `first = ranges[:2]; first[0] = 99` changes `ranges` too | `ranges[:2].copy()` when you need your own |
| Integer arrays truncate | `cells = np.zeros(3, dtype=int); cells[0] = 0.7` stores 0, silently | Use float arrays, except for indices and counts |
| (N,) against (N, 1) | `x - x[:, None]` is an (N, N) table, not N differences | Check `.shape` whenever a result surprises you |
| float32 | 0.1 added 100 000 times gives 9998.557 in float32 (float64: 10000.000000019) | NumPy defaults to float64; watch data from images, GPUs and sensors |
| `==` on floats | `0.1 * 3 == 0.3` is False | `np.isclose`, `np.allclose` (Lesson 0.2) |

Most NumPy bugs are shape bugs, and they rarely raise errors: broadcasting happily turns a mistake into a bigger array. When a result surprises you, print its `.shape` first.

---

## 7. Random arrays

```python
rng = np.random.default_rng(seed)          # one generator, made once
noise = rng.normal(0.0, 0.01, size=(1000, 360))   # 1000 scans of 1 cm noise, in one call
```

The same seed gives identical arrays, which is why every simulation in the course takes `--seed` (Lesson 0.2). Make one generator and pass it to everything that needs randomness. The old functions such as `np.random.rand` share one hidden global state, so one part of a program can change another's random numbers.

---

## 8. Plots and animations

Matplotlib draws every figure and animation in the course. The essentials:

```python
import matplotlib.pyplot as plt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.plot(traj[:, 0], traj[:, 1], "-")        # a path: x column against y column
ax1.scatter(world[:, 0], world[:, 1], s=4)   # points
ax1.set_aspect("equal")                      # so circles look round and angles look right
# a map: row 0 at the bottom, axes in metres
ax2.imshow(grid, origin="lower", extent=[0, 6, 0, 4])
plt.show()
```

`origin="lower"` matters. Images put row 0 at the top, while maps put it at the bottom, where y = 0 is.

An animation is a function that updates the figure for frame `f`, and `FuncAnimation` calls it for f = 0, 1, 2, …:

```python
from matplotlib.animation import FuncAnimation
path, = ax1.plot([], [])
def update(f):
    # change the data of existing artists; don't draw new ones
    path.set_data(traj[:f, 0], traj[:f, 1])
    return (path,)
anim = FuncAnimation(fig, update, frames=len(traj), interval=50)
plt.show()        # or: anim.save("anim.gif", writer="pillow", fps=20)
```

Compute everything first and let `update` only change data, so the animation runs smoothly and saves quickly. The simulation's animation works this way: the robot laps the room, its scans are transformed into the world, and a map of hit counts fills in.

---

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the NumPy Lab](tool.html) (works on the course website). **Broadcasting**: set two shapes and see them stretched into the result, or the error. **Masks**: a live scan with its arrays and their shapes; drag the range limits and watch the mask, the points and the map cells. **Loop vs array**: the same trajectory by a loop of Euler steps and by two cumulative sums, step by step.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---|---|---|
| A loop over points or beams | Slow code, often 10–50 times slower | One array operation (sections 2–3) |
| Points as columns (2, N) in some places and rows (N, 2) in others | Transposes everywhere, wrong results | Rows are points, everywhere |
| `and` / `or` between arrays | "The truth value of an array is ambiguous" | `&`, `|`, `~`, with brackets |
| `grid[j, i] += 1` with repeated cells | Counts too low | `np.add.at` |
| Modifying a slice | The original changes too | `.copy()` |
| `imshow` without `origin="lower"` | Maps upside down | `origin="lower"` and `extent` |
| `np.random.rand` everywhere | Runs that can't be repeated | `rng = np.random.default_rng(seed)` |

---

## Check your understanding

<details>
<summary>1. pts has shape (500, 2) and R is a 2 × 2 rotation. Why is the rotated set pts @ R.T and not R @ pts?</summary>

Each point is a row $p^\top$. Rotating it is $R p$, which as a row is $(R p)^\top = p^\top R^\top$. Stacking all the rows gives `pts @ R.T`, shape (500, 2) @ (2, 2) = (500, 2). `R @ pts` fails, since (2, 2) @ (500, 2) has mismatched inner dimensions. `R @ pts.T` works but gives the points as columns, shape (2, 500), against the convention.

</details>

<details>
<summary>2. What is the shape of A[:, None, :] - B[None, :, :] for A of shape (50, 3) and B of shape (80, 3), and what is entry [i, j]?</summary>

(50, 1, 3) against (1, 80, 3) broadcasts to (50, 80, 3). Entry [i, j] is the vector A[i] − B[j], so summing the squares over the last axis and taking the square root gives the (50, 80) distance matrix.

</details>

<details>
<summary>3. A trajectory loop does theta += w * dt; x += v * dt * cos(theta), turning first and then moving. Does integrate_unicycle reproduce it?</summary>

No. That loop moves along the *new* heading, while `integrate_unicycle` moves along the old one, following Lesson 0.1's Euler step. To match the turn-first loop, use the cumulative heading *including* the current step: `cos(th[1:])` instead of `cos(th[:-1])`. Both are Euler methods, and they differ by $O(\Delta t)$ per step. Lesson 5.3 is about which is better, and about better ones.

</details>

<details>
<summary>4. A lidar driver returns ranges as float32. What can go wrong, and what would you do?</summary>

Single values are fine: float32 holds about 7 significant digits, so a 5 m range is good to a micrometre. Long sums and differences of close numbers are the problem, as with adding 0.1 a hundred thousand times. Convert once on arrival with `ranges.astype(np.float64)` and work in float64 from then on.

</details>

<details>
<summary>5. Which of these vectorize: transforming a scan, a running total of odometry, A* search, a Kalman filter over 1000 steps?</summary>

Transforming a scan: completely, as one matrix product. A running total of odometry: yes, with `cumsum`, because each step only adds to the previous one. A* and the Kalman filter: not across steps, because each step's decision or estimate depends on the previous step's result. Loop over the steps, and make each step array operations: a Kalman update is a few small matrix products.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/00-orientation/03-numerical-python/sim/numpy_sim.py
```

It prints all six acts (about a second, plus the timing loops) and then animates the robot lapping the room while its map of lidar hits fills in.

Try:

```bash
# just the numbers
python modules/00-orientation/03-numerical-python/sim/numpy_sim.py --headless

# other noise and dropped beams
python modules/00-orientation/03-numerical-python/sim/numpy_sim.py --seed 2

# save the animation
python modules/00-orientation/03-numerical-python/sim/numpy_sim.py --save numpy.gif
```

Then make the room bigger, change the lap's commands, or replace `np.add.at` with `+=` and watch the map go wrong.

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py) without loops over points or time steps, then:

```bash
pytest modules/00-orientation/03-numerical-python
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `rotation_matrix` | A rotation as an array |
| 2 | `transform_points` | Moving many points with one product |
| 3 | `ranges_to_points` | A lidar scan as points |
| 4 | `valid_mask` | Keeping the good readings |
| 5 | `pairwise_distances` | Every distance at once, by broadcasting |
| 6 | `nearest_neighbors` | The closest point, by `argmin` |
| 7 | `integrate_unicycle` | A trajectory by cumulative sums |
| 8 | `moving_average` | Smoothing, by convolution |
| 9 | `grid_cells` | Which map cell |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- The NumPy documentation, numpy.org/doc/stable: "NumPy: the absolute basics for beginners", "Broadcasting", and "Copies and views".
- J. VanderPlas, *Python Data Science Handbook*, O'Reilly, 2016, chapters 2 and 4 (free online).
- The Matplotlib documentation, matplotlib.org: the "Quick start guide" and "Animations using Matplotlib".
- C. R. Harris et al., "Array programming with NumPy", *Nature*, 585, 2020.

**Previous:** [0.2 Toolchain setup](../02-toolchain/) · **Next:** [1.1 Coordinate frames and 2D rigid transforms](../../01-spatial-math/01-2d-transforms/)
