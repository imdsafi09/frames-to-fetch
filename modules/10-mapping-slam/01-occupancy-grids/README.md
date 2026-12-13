# 10.1 Occupancy grid mapping

Module 9 localised a robot in a map someone gave it. Where does the map come from? This module builds it from the robot's own sensors. This lesson does the half that is easy to state: **mapping with known poses**. If the robot knew exactly where it was at every scan, what is the best map it can draw?

The answer is the **occupancy grid** (Moravec and Elfes, 1985). Divide the world into small cells, and give each cell a probability that something occupies it. Every lidar beam is evidence: the cells it passed through are probably free, and the cell where it stopped is probably occupied. Bayes' rule, run separately in every cell, turns the evidence into a map. It is the map format of ROS's `map_server`, of Lesson 9.5's localiser, and of the planners in Module 11.

> **Learning objectives.** By the end of this lesson you can:
> - derive the log-odds update for a binary cell, and explain why it is a sum
> - trace a beam through a grid with Bresenham's algorithm and apply an inverse sensor model
> - choose the update values, the clamping limits and the resolution, and know what each costs
> - measure a map's coverage, accuracy and entropy
> - explain why mapping needs accurate poses, which sets up SLAM in the rest of the module

---

## 1. Each cell is a binary Bayes filter

Each cell $m_i$ is either occupied or free, and does not move. Lesson 9.2's Bayes filter for a static binary state has no prediction step, and its update becomes very simple in **log-odds**:

$$l = \ln\frac{p}{1-p}, \qquad p = 1 - \frac{1}{1 + e^{l}}.$$

Bayes' rule for a static state, after measurements $z_1 \dots z_t$, becomes a sum:

$$l_{t,i} = l_{t-1,i} + \underbrace{\ln\frac{p(m_i \mid z_t, x_t)}{1 - p(m_i \mid z_t, x_t)}}_{\text{inverse sensor model}} - l_0.$$

$l_0$ is the prior, 0 for $p = 0.5$ ("unknown"). The inverse sensor model, $p(m_i \mid z_t, x_t)$, says how likely the cell is to be occupied given one scan from one pose.

The sum is what makes occupancy grids fast: one addition per cell per scan, with no products, normalisation or underflow. Every cell is updated independently. That assumption is wrong for neighbouring cells, but it is what keeps the problem tractable with millions of cells.

## 2. The inverse sensor model

For each beam:

- **Free cells.** Every cell the beam crossed before its endpoint gets $l_\text{free} = \ln(0.4/0.6) = -0.405$.
- **The hit cell.** The cell where it stopped gets $l_\text{occ} = \ln(0.7/0.3) = +0.847$.
- **Unknown cells.** Cells beyond the endpoint, or outside the beam, get nothing: the scan says nothing about them.

The values are deliberately mild. One reading should nudge a cell, not settle it: lidar beams graze corners, reflect off glass, and miss thin legs.

Which cells did the beam cross? **Bresenham's line algorithm** finds the digital line between two cells with integer arithmetic only. It steps along the longer axis and keeps an error term that decides when to step along the shorter one. It visits one cell per step and never strays more than half a cell from the true line.

Two details matter:

- **Each cell at most once per scan.** With 180 beams, the cells near the robot are crossed by dozens of beams per scan. Counting each crossing would make the robot's surroundings "very free" after a single scan, so we take the union of the free cells and update each once.
- **Hits beat free.** If one beam ends in a cell and another passes through it, the cell counts as a hit.

**Clamping.** Limit $l$ to $[l_\text{min}, l_\text{max}]$, here $[-2, 3.5]$, which is $p \in [0.12, 0.97]$. Section 4 shows why.

## 3. Mapping with known poses

The simulation drives the robot for 150 s through Lesson 9.5's building (14 × 9 m) with a 180-beam lidar (range 8 m, σ 0.02 m), scanning every 0.2 s into a 10 cm grid. The table counts the 12 600 cells inside the building; a cell is "known" if $p > 0.65$ or $p < 0.35$.

| Time | Coverage | Accuracy of known cells | Entropy |
|---|---|---|---|
| 0.2 s | 1.3 % | 95.68 % | 12.46 kbit |
| 2 s | 42.8 % | 99.63 % | 10.14 kbit |
| 10 s | 80.7 % | 99.11 % | 7.81 kbit |
| 30 s | 88.6 % | 99.53 % | 7.15 kbit |
| 150 s | 93.3 % | 99.54 % | 6.71 kbit |

A scan takes 3.8 ms here. The first room is mapped within seconds; then coverage creeps up as the robot looks behind boxes and into corners. The last 7 % is the inside of the boxes and the walls, which no beam can reach.

At the end, only 54 cells are wrong, and every one of them is on the boundary of an obstacle. The edge of a wall or box falls part-way through a cell, and whether that cell counts as occupied depends on exactly where the beams strike.

**Entropy** $\sum_i H(p_i)$ measures what is still unknown, in bits: 1 bit for every unknown cell. It falls from 12.6 kbit to 6.7 kbit, but no lower. Clamping at $l_\text{min} = -2$ caps a free cell at $p = 0.12$, which still has 0.53 bit of entropy. The map never becomes certain, by design.

## 4. A changing world: why clamp

The robot parks and keeps scanning a room. At $t = 60$ s a 0.5 m box is put in front of it; at $t = 120$ s the box is taken away.

| Clamp $[l_\text{min}, l_\text{max}]$ | Box shows ($p > 0.65$) | Box gone ($p < 0.35$) | Log-odds of a box cell at 120 s |
|---|---|---|---|
| None | 30.6 s | 59.6 s | 119.8 |
| [−5, 10] | 1.2 s | 5.2 s | 9.6 |
| [−2, 3.5] | 0.6 s | 2.0 s | 3.1 |

Without clamping, 300 scans of "free" make the cell so sure that the box needs half a minute of hits just to undo them. Once the box has been there for a minute, it takes a minute to forget it. The log-odds are a running *sum*, so the map's inertia grows without limit. Clamping caps the inertia: the map stays confident enough, and follows a person, a door or a moved chair within seconds.

## 5. Resolution

The same drive at four cell sizes:

| Cell | Cells | Memory (float32) | Time per scan | Coverage | Accuracy | The 10 cm pole |
|---|---|---|---|---|---|---|
| 5 cm | 60 000 | 234 KiB | 5.4 ms | 91.4 % | 99.87 % | mapped |
| 10 cm | 15 000 | 59 KiB | 2.4 ms | 93.4 % | 99.47 % | mapped |
| 20 cm | 3 750 | 15 KiB | 1.4 ms | 93.8 % | 99.05 % | mapped |
| 40 cm | 950 | 4 KiB | 1.0 ms | 98.6 % | 98.61 % | mapped |

Halving the cell size quadruples the cells (eight times in 3D). Coarse cells are covered sooner and are more forgiving of small pose errors. But they are mostly "partly occupied": a 40 cm cell that contains a 20 cm wall is occupied, so doorways shrink and narrow gaps close. Fine cells keep the geometry, but each needs its own beams to fill in.

Mobile robots typically use 5 cm cells indoors. Large or 3D maps use an **octree** (OctoMap), which stores big uniform regions as single nodes.

## 6. When the poses are wrong

Everything above assumed perfect poses. The same scans, mapped instead from the poses that wheel odometry gives (Lesson 8.3):

| Poses | Final pose error | Accuracy of known cells | Wrongly occupied cells |
|---|---|---|---|
| True | 0.00 m | 99.58 % | 18 |
| Odometry, σ 0.03 m/s, 0.02 rad/s | 0.21 m | 90.86 % | 393 |
| Odometry + 0.5°/s gyro bias | 6.06 m | 82.06 % | 778 |

Even modest odometry noise smears every wall into a thick band. A small gyro bias rotates later parts of the map against earlier ones, so the building gains ghost walls at angles. The scans are fine; the poses are the problem. The rest of this module fixes the poses using the scans themselves:

- [10.2](../02-icp/) aligns consecutive scans (scan matching).
- 10.3 estimates poses and landmarks together (EKF-SLAM).
- 10.4 optimises the whole trajectory (pose-graph SLAM).

### No-return beams

With a 3 m lidar, many beams in the open room return nothing. Ignoring them gives 87.1 % coverage. Using them to clear free space up to 3 m gives 90.5 %, with the same accuracy (99.5 %). Be careful, though: a beam can also return nothing because it hit glass or a black surface, and clearing along it then erases a real obstacle. Many systems clear along no-return beams only up to a shorter distance.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Grid Mapper](tool.html) (works on the course website). **Beam**: one beam through a grid, with the cells Bresenham's algorithm visits and the inverse sensor model's free and occupied updates; drag either end. **Mapping**: drive the robot through the building (or let it drive itself) and watch the log-odds map fill in, with $l_\text{occ}$, $l_\text{free}$, the clamp and the resolution to change, an obstacle to drop in or take away, and a "pose error" slider that shows how a drifting pose ruins the map. **Log-odds**: one cell's log-odds and probability under a sequence of hits and misses, with and without clamping.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Multiplying probabilities instead of adding log-odds | Slow, and cells stuck at exactly 0 or 1 | Store log-odds; convert to probability only for display |
| Updating a cell once per beam that crosses it | Space near the robot instantly "certain", far space never is | Each cell at most once per scan |
| Letting free beams overwrite hit cells | Thin walls flicker or vanish | Hits beat free in the same scan |
| No clamping | Moved furniture and people stay in the map for minutes | Clamp log-odds, e.g. to $p \in [0.12, 0.97]$ |
| $l_\text{occ}$ and $l_\text{free}$ too large | One stray reading creates or erases an obstacle | Keep them mild; let evidence accumulate |
| Clearing along every no-return beam | Glass and black surfaces erased from the map | Clear only up to a limited range, or not at all |
| Mapping from raw odometry | Smeared walls, doubled corridors | Correct the poses first (Lessons 10.2–10.4) |

---

## Check your understanding

<details>
<summary>1. A cell starts unknown. It is hit three times and seen free once, with l_occ = 0.847 and l_free = −0.405. What is its probability?</summary>

$l = 3 \times 0.847 - 0.405 = 2.136$, so $p = 1 - 1/(1 + e^{2.136}) = 0.894$. The order doesn't matter: the update is a sum.

</details>

<details>
<summary>2. Why are the update values small (0.7 and 0.4 rather than 0.99 and 0.01)?</summary>

Each reading is weak, error-prone evidence. A beam can graze a corner or miss a chair leg, and the cells aren't really independent. With mild values, many consistent readings make a cell certain, but one bad reading barely moves it. With extreme values, the map follows its latest reading, noise included.

</details>

<details>
<summary>3. A beam from cell (0, 0) to cell (2, 7): how many cells does Bresenham's algorithm visit, and why that many?</summary>

Eight: one per step along the longer axis (columns 0 to 7). Along the rows the line advances 2 cells over 7 columns, so Bresenham steps a row only when its error term says the true line has moved more than half a cell.

</details>

<details>
<summary>4. Without clamping, an obstacle observed for 10 minutes then removed would take how long to clear, with 5 scans a second?</summary>

The cell's log-odds reach about $3000 \times 0.847 = 2541$. Each scan subtracts 0.405, so it takes about 6270 scans, or 21 minutes, to bring it back below 0. Clamped at 3.5, it takes 9 scans, under 2 seconds.

</details>

<details>
<summary>5. Why do the wrong cells always lie on obstacle boundaries?</summary>

A boundary cell is partly occupied. Whether a beam ends in it, or just in front of it, depends on where exactly the surface crosses the cell and on the range noise, so the evidence is mixed. Every interior free or occupied cell gets consistent evidence.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/10-mapping-slam/01-occupancy-grids/sim/ogm_sim.py
```

It prints all five acts and animates:

- the map filling in from known poses, with the robot's path
- coverage, accuracy and entropy over time
- one box cell's log-odds through "appears, then goes", for three clamps
- the map drawn from biased odometry

Try:

```bash
# another drive and noise
python modules/10-mapping-slam/01-occupancy-grids/sim/ogm_sim.py --seed 2

# just the numbers
python modules/10-mapping-slam/01-occupancy-grids/sim/ogm_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/10-mapping-slam/01-occupancy-grids
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `logodds` | Probability to log-odds |
| 2 | `logodds_to_prob` | And back, without overflow |
| 3 | `world_to_cell` | Indexing the grid |
| 4 | `bresenham` | The cells a beam crosses |
| 5 | `scan_endpoints` | Where the beams stopped |
| 6 | `ray_cells` | The inverse sensor model for one beam |
| 7 | `integrate_scan` | One scan into the map, with clamping |
| 8 | `map_entropy` | How much is still unknown |
| 9 | `map_scores` | Coverage and accuracy against the truth |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- H. Moravec and A. Elfes, "High resolution maps from wide angle sonar", ICRA 1985.
- S. Thrun, W. Burgard and D. Fox, *Probabilistic Robotics*, MIT Press, 2005: chapter 9 (occupancy grid mapping).
- J. E. Bresenham, "Algorithm for computer control of a digital plotter", *IBM Systems Journal*, 1965.
- A. Hornung et al., "OctoMap: an efficient probabilistic 3D mapping framework based on octrees", *Autonomous Robots*, 2013.

**Previous:** [9.5 Particle filters](../../09-state-estimation/05-particle-filters/) · **Next:** [10.2 Scan matching (ICP)](../02-icp/)
