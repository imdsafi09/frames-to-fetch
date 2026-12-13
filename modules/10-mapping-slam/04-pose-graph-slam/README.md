# 10.4 Pose-graph SLAM

Lesson 10.3's EKF-SLAM had two fundamental problems:

- **It is overconfident.** It linearises once, at a guess that later turns out wrong, and it can never revisit that decision.
- **It is expensive.** It carries a dense covariance that grows with the square of the map.

Modern SLAM systems take a different view (Lu and Milios, 1997). They keep **every pose the robot has been at**, not just the current one. Each piece of evidence becomes a soft constraint between two poses, and they solve for the whole trajectory at once by **nonlinear least squares**.

That is **pose-graph SLAM** (or *graph-based SLAM*). It is the back end of Cartographer, ORB-SLAM, RTAB-Map, and most of what runs on robots today. It also ties this module together:

- **Odometry and scan matching (10.2)** give the edges.
- **Loop closures** give the long-range edges.
- **The optimised poses draw the occupancy grid of 10.1.**

> **Learning objectives.** By the end of this lesson you can:
> - describe SLAM as a graph of poses and relative-pose constraints
> - write an edge's error and its Jacobians, and build the normal equations
> - optimise the graph with Gauss-Newton, and explain why the graph needs an anchor
> - explain why the information matrix is sparse, and what that means for cost
> - protect the optimisation against false loop closures with a robust kernel
> - read pose uncertainties from the optimised graph

---

## 1. The graph

- **Nodes** are poses $x_i = (x, y, \theta)$, one added every second or every metre.
- **Edges** are measurements of one node relative to another: $z_{ij}$ is "node $j$ as seen from node $i$". Each comes with an **information matrix** $\Omega_{ij}$, the inverse of its covariance.
  - **Odometry edges** join consecutive nodes. They come from the wheels, or better, from scan matching.
  - **Loop-closure edges** join the current node to an old one the robot has come back to. They come from matching the current scan against the scans stored at nearby old nodes.

The graph throws nothing away. A loop closure doesn't nudge only the current estimate: it bends the whole loop of poses that led to it.

## 2. The error of an edge, and the objective

Write poses as homogeneous transforms $X_i$. The measured relative pose is $Z_{ij}$, and the poses predict $X_i^{-1} X_j$. The error is the difference, as a transform:

$$e_{ij} = \operatorname{t2v}\!\left(Z_{ij}^{-1}\, X_i^{-1} X_j\right) = \begin{bmatrix} R_z^\top \big( R_i^\top (t_j - t_i) - t_z \big) \\ \theta_j - \theta_i - \theta_z \end{bmatrix}.$$

SLAM is then

$$x^* = \arg\min_x \; \sum_{(i,j)} e_{ij}^\top\, \Omega_{ij}\, e_{ij} = \arg\min_x \chi^2(x).$$

Each term is a spring between two poses: $\Omega_{ij}$ is its stiffness, and $z_{ij}$ its rest length and angle. The optimised graph is the shape where all the springs balance.

## 3. Gauss-Newton on a graph

Linearise every error around the current guess: $e_{ij}(x + \Delta x) \approx e_{ij} + A_{ij}\,\Delta x_i + B_{ij}\,\Delta x_j$. The Jacobians are

$$A_{ij} = \begin{bmatrix} -R_z^\top R_i^\top & R_z^\top \tfrac{\partial R_i^\top}{\partial \theta_i} (t_j - t_i) \\ 0\;\;0 & -1 \end{bmatrix}, \qquad
B_{ij} = \begin{bmatrix} R_z^\top R_i^\top & 0 \\ 0\;\;0 & 1 \end{bmatrix}.$$

Setting the gradient of the quadratic to zero gives the **normal equations** $H\,\Delta x = -b$. Each edge adds four $3 \times 3$ blocks to $H$ and two to $b$:

$$H_{ii} \mathrel{+}= A^\top \Omega A,\quad H_{ij} \mathrel{+}= A^\top \Omega B,\quad H_{ji} \mathrel{+}= B^\top \Omega A,\quad H_{jj} \mathrel{+}= B^\top \Omega B,\quad b_i \mathrel{+}= A^\top \Omega e,\quad b_j \mathrel{+}= B^\top \Omega e.$$

Then solve, update $x \leftarrow x + \Delta x$, wrap the angles, and repeat. That is Lesson 3.2's Newton iteration, applied to a least-squares problem with thousands of unknowns.

**The anchor.** Every edge is relative, so moving the whole graph rigidly changes nothing: $H$ is singular, with a three-dimensional null space. Fix one node, conventionally the first, by adding a large value to its block of $H$.

Unlike the EKF, Gauss-Newton **re-linearises at every iteration**, around the latest estimate of *every* pose. An early mistake in heading is not baked in for good.

## 4. The simulation: the whole module in one run

The robot drives 300 s through Lesson 10.1's building.

- **Nodes.** One every second: 301 in all.
- **Odometry edges.** 300, with σ of 2 cm and 0.8° per second, about what Lesson 10.2's scan-matching odometry delivers.
- **Loop closures.** Whenever the robot is within 0.8 m and 60° of a node at least 20 s older, it adds a loop closure (σ 5 cm, 1°): 92 in all, the first after 118 s.

Optimisation starts from the odometry chain.

| Iteration | $\chi^2$ | Position error (RMS) | Worst |
|---|---|---|---|
| 0 (odometry) | 126 077 | 1.141 m | 3.88 m |
| 1 | 16 641 | 0.707 m | 1.67 m |
| 2 | 320 | 0.119 m | 0.24 m |
| 3 | 280 | 0.105 m | 0.24 m |

The errors are measured after the best rigid alignment with the truth, the standard *absolute trajectory error*. The next paragraph explains why.

**Convergence.** Gauss-Newton converges in three iterations; each takes 120 ms with a dense NumPy solve. The final $\chi^2 = 280$ matches its 276 degrees of freedom (3 per edge, minus 3 per free node): the residuals are exactly as large as the noise says they should be.

**Why align?** Measured relative to node 0 without alignment, the error falls from 2.49 m to 0.12 m. On other seeds it can stay larger, 0.18–0.37 m. Drift that happens *before* the first loop closure rotates everything after it. No loop closure connects back to the start, so nothing can undo that rotation. The graph fixes the map's *shape* wherever loops constrain it. Its placement relative to the start is only as good as the unlooped part.

### The graph growing

| Time | Nodes | Loop closures | Odometry error | Optimised error |
|---|---|---|---|---|
| 60 s | 61 | 0 | 0.34 m | 0.34 m |
| 120 s | 121 | 2 | 0.77 m | 0.12 m |
| 180 s | 181 | 32 | 0.79 m | 0.10 m |
| 240 s | 241 | 62 | 1.00 m | 0.12 m |
| 300 s | 301 | 92 | 1.14 m | 0.11 m |

Without loop closures, optimising changes nothing: the odometry chain is already the least-squares answer. The first two closures alone cut the error by a factor of six. After that, the error stays flat while odometry keeps drifting.

## 5. False loop closures

Loop closures come from place recognition and scan matching, and those sometimes fail: two corridors look alike, two doorways match. One wrong loop closure is a stiff spring pulling two distant parts of the map together. To test this, the simulation adds 10 false closures, each claiming that places more than 3 m apart coincide:

| Optimiser | RMS error | Worst | Weight of the false closures | Lowest weight of a true closure |
|---|---|---|---|---|
| Least squares, without the false closures | 0.106 m | 0.24 m | | |
| Least squares | 4.19 m | 7.77 m | 1 | 1 |
| Cauchy kernel, $c = 3$ | 0.096 m | 0.22 m | ≤ 0.0005 | 0.57 |

Plain least squares lets the 10 bad springs crumple the map. A **robust kernel** replaces $e^\top\Omega e$ with a function that grows more slowly for large errors. In practice that means *iteratively reweighted least squares*: each edge gets a weight

$$w = \frac{1}{1 + e^\top \Omega e / c^2}$$

(Cauchy), recomputed every iteration. An edge that keeps disagreeing with everything else fades out: here to a weight of 0.0005. The true closures keep weights above 0.57.

This works because the true closures agree with each other and with the odometry, and the false ones don't. If false closures outnumber true ones in a region, no kernel can tell which are which. Systems then add explicit outlier tests: switchable constraints, dynamic covariance scaling, or consistency checks between closures.

## 6. The map

Lesson 10.1's occupancy grid (10 cm cells), built from the same 301 scans, placed with each set of poses:

| Poses | Position error | Map accuracy | Wrongly occupied cells |
|---|---|---|---|
| Odometry | 1.141 m | 81.85 % | 643 |
| Pose graph | 0.106 m | 95.00 % | 302 |
| Truth | 0 | 99.72 % | 19 |

This is the end-to-end result of the module: a building mapped from a robot's own sensors, without being told where it was. The remaining gap to the truth comes from the 10 cm residual errors. Real systems close that gap by refining the scan matches against the optimised map, and by optimising landmarks or scan points along with the poses (bundle adjustment).

## 7. Uncertainty

The optimised $H$ is the information matrix of the whole trajectory, so its inverse is the covariance:

| | Largest position σ | Mean |
|---|---|---|
| Odometry edges only | 1.82 m (the last node) | |
| With loop closures | 0.38 m | 0.22 m |

The actual error lies inside 2σ at every node. Loop closures don't just move the poses; they make the estimate *sure* of them, and correctly so. The marginals come from blocks of $H^{-1}$. Sparse solvers can compute the needed blocks without forming the whole inverse.

## 8. Sparsity: why graphs scale

Each edge touches only its two nodes' blocks of $H$. Here $H$ is 903 × 903, with 8193 non-zeros (1.0 %): a band along the diagonal from the odometry, plus a scattering of off-diagonal blocks from the loop closures.

| Nodes | $H$ size | Non-zeros | Fraction | Dense solve (NumPy) |
|---|---|---|---|---|
| 100 | 300² | 2 322 | 2.6 % | 7 ms |
| 200 | 600² | 4 702 | 1.3 % | 12 ms |
| 400 | 1200² | 9 462 | 0.7 % | 98 ms |
| 800 | 2400² | 18 982 | 0.3 % | 284 ms |

The non-zeros grow *linearly* with the graph, but the dense solve grows with the cube. A **sparse Cholesky factorisation**, with a good variable ordering, exploits the structure. That is what g2o, GTSAM and Ceres do, and it solves graphs with hundreds of thousands of poses in seconds. Incremental solvers (iSAM2) go further, updating the factorisation as each node arrives rather than starting over.

Compare EKF-SLAM: its covariance is *dense*, because marginalising out the past poses connects every landmark to every other. The graph keeps the past poses, and stays sparse.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Pose Graph Lab](tool.html) (works on the course website). **Optimise**: a loop of poses built from noisy odometry; add the loop closure, then run Gauss-Newton one iteration at a time and watch the springs pull the loop shut, or drag any pose out of place and let the graph pull it back. **Outliers**: add false loop closures and compare least squares with the Cauchy kernel, with each edge coloured by its weight. **Sparsity**: the same graph's information matrix $H$, block by block, as loop closures add off-diagonal entries.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| No anchor | Singular $H$, or a graph that drifts as a whole | Fix one node: a large value on its block of $H$ |
| A weak anchor when computing covariances | Every σ huge, all equal to the anchor's slack | Anchor firmly (or remove its rows and columns) before inverting |
| Not wrapping the angle error | A loop closure across ±π twists the map | Wrap $e_\theta$ (and the updated θ) to $(-\pi, \pi]$ |
| Composing the relative pose in the wrong order | Optimisation diverges, or converges to nonsense | $z_{ij}$ is $j$ in $i$'s frame: $X_i^{-1} X_j$ |
| Information matrices that don't match the noise | Final $\chi^2$ far from the degrees of freedom | Set $\Omega$ from the real noise; check $\chi^2 \approx$ 3 × edges − 3 × free nodes |
| Trusting every loop closure | One false match crumples the map | A robust kernel, plus consistency checks |
| A dense solver on a big graph | Seconds or minutes per iteration | Sparse Cholesky (g2o, GTSAM, Ceres) |

---

## Check your understanding

<details>
<summary>1. With only odometry edges, what does optimisation change, and why?</summary>

Nothing. A chain has exactly one solution where every edge's error is zero: compose the odometry from the anchor. Optimisation only matters when edges disagree, which loop closures make them do.

</details>

<details>
<summary>2. Why is H singular without an anchor, and what are its null-space directions?</summary>

Every error depends only on relative poses, so moving every node by the same rigid motion leaves χ² unchanged. Those motions (two translations and a rotation) are directions of zero curvature: $H$ has a three-dimensional null space. Fixing one node removes it.

</details>

<details>
<summary>3. The final χ² is 280 with 276 degrees of freedom. What would 2800 mean? And 28?</summary>

2800: the residuals are about √10 ≈ 3 times larger than the information matrices claim. The noise is underestimated, or some edges are wrong, perhaps a false loop closure. 28: the noise is overestimated, so the information matrices are too timid, and the uncertainties will be too large.

</details>

<details>
<summary>4. Why does a robust kernel reject false closures but keep true ones?</summary>

After a few iterations, the poses are pulled to where most of the evidence puts them. The true closures fit that solution, so their errors are small and their weights near 1. The false ones contradict it, so their errors stay large and their weights fall towards 0. That releases their pull and lets the solution settle further. It works only while the true evidence outweighs the false.

</details>

<details>
<summary>5. EKF-SLAM's covariance is dense; the pose graph's information matrix is sparse. Where does the density come from?</summary>

From marginalising out past poses. The EKF keeps only the current pose, so each time it moves on it folds the old pose's connections into the landmarks. Every pair of landmarks seen from a common pose becomes directly correlated. The graph keeps the old poses as variables, so every edge stays local and $H$ stays sparse.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/10-mapping-slam/04-pose-graph-slam/sim/posegraph_sim.py
```

It prints all six acts and animates:

- the graph relaxing from the odometry guess, iteration by iteration
- $\chi^2$ on a log scale
- the sparsity pattern of $H$
- the occupancy grids from odometry and from the optimised graph

Try:

```bash
# other noise
python modules/10-mapping-slam/04-pose-graph-slam/sim/posegraph_sim.py --seed 2

# just the numbers
python modules/10-mapping-slam/04-pose-graph-slam/sim/posegraph_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/10-mapping-slam/04-pose-graph-slam
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `v2t` | A pose as a homogeneous matrix |
| 2 | `t2v` | And back |
| 3 | `relative_pose` | The measurement model |
| 4 | `edge_error` | One edge's error |
| 5 | `edge_jacobians` | A and B |
| 6 | `build_system` | Accumulating H and b |
| 7 | `gauss_newton_step` | Anchor, solve, update |
| 8 | `optimize` | Iterate to convergence |
| 9 | `chain_odometry` | The initial guess |
| 10 | `cauchy_weight` | A robust kernel |
| 11 | `marginal_covariance` | Uncertainty from H |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- F. Lu and E. Milios, "Globally consistent range scan alignment for environment mapping", *Autonomous Robots*, 1997.
- G. Grisetti, R. Kümmerle, C. Stachniss and W. Burgard, "A tutorial on graph-based SLAM", *IEEE Intelligent Transportation Systems Magazine*, 2010.
- R. Kümmerle et al., "g2o: a general framework for graph optimization", ICRA 2011.
- F. Dellaert and M. Kaess, "Factor graphs for robot perception", *Foundations and Trends in Robotics*, 2017.
- N. Sünderhauf and P. Protzel, "Switchable constraints for robust pose graph SLAM", IROS 2012.
- C. Cadena et al., "Past, present, and future of simultaneous localization and mapping", *IEEE Trans. Robotics*, 2016.

**Previous:** [10.3 EKF-SLAM](../03-ekf-slam/) · **Next:** [11.1 Configuration space](../../11-motion-planning/01-configuration-space/)
