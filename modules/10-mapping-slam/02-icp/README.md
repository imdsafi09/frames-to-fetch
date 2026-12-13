# 10.2 Scan matching (ICP)

Lesson 10.1 ended with a map ruined by bad poses: wheel odometry with a small gyro bias turned a clean building into a tangle of ghost walls. The scans themselves were fine. Two scans taken a moment apart see mostly the same walls, so lining them up tells the robot how it moved. That is **scan matching**, and its workhorse is the **Iterative Closest Point** algorithm (Besl and McKay; Chen and Medioni; both 1992).

ICP finds the rigid transform that moves one point cloud onto another, without being told which point is which. It is how a lidar robot does odometry, how 3D scanners stitch views together, and the front end of most of the SLAM systems in the rest of this module.

> **Learning objectives.** By the end of this lesson you can:
> - solve for the best rigid transform between paired points in closed form (SVD)
> - run ICP, and explain why it converges only from a good enough initial guess
> - derive point-to-plane ICP as a Gauss-Newton problem, and say why it converges faster
> - reject outliers so moving objects and partial overlap don't bias the result
> - read the alignment Hessian to detect degenerate scenes such as long corridors
> - chain ICP into scan-matching odometry, and explain why it still drifts

---

## 1. Known correspondences: a closed-form answer

Suppose we already knew that point $a_i$ of one scan and point $b_i$ of the other are the same spot on a wall. We want the rotation $R$ and translation $t$ minimising

$$E(R, t) = \sum_i \lVert R a_i + t - b_i \rVert^2 .$$

The answer has a closed form (the Kabsch, or Arun–Huang–Blostein, method):

1. **Centre both clouds.** Subtract the centroids: $a_i' = a_i - \bar a$ and $b_i' = b_i - \bar b$. The best translation simply carries one centroid onto the other, so the problem left is pure rotation.
2. **Build the cross-covariance.** $H = \sum_i a_i' \, b_i'^{\top}$.
3. **Take the SVD.** $H = U S V^\top$, then $R = V U^\top$. If $\det R = -1$, that is a reflection: flip the sign of the last column of $V$ and recompute.
4. **Recover the translation.** $t = \bar b - R \bar a$.

There is no iteration and no initial guess. With noise-free pairs it is exact; with noisy pairs it is the least-squares optimum.

## 2. ICP: guess the pairs, solve, repeat

Real scans come with no labels. ICP guesses the pairs, solves, and repeats:

1. Move the new scan (the **source**) by the current estimate.
2. Pair every source point with its **nearest neighbour** in the previous scan (the **destination**).
3. Throw away bad pairs (section 4).
4. Solve for the best transform for those pairs (section 1), and compose it onto the estimate.
5. Repeat until the update is negligible.

Each iteration can only lower the error for the current pairs, and re-pairing can only lower it further, so ICP always converges. It converges to the *nearest* minimum, though, not necessarily the right one. When the initial guess is poor, nearest neighbours pair points on the wrong walls, and ICP locks in a wrong answer. That is why ICP is always seeded with a prediction, usually from wheel odometry or an IMU.

**Point-to-point is slow.** Consecutive scans sample a wall at different spots, so even at the right pose a point is a few centimetres from its "nearest neighbour". Those spurious distances pull along the wall, so point-to-point ICP slides there in small steps.

### Point-to-plane

The fix (Chen and Medioni) is to measure only the distance *across* the surface, along the destination point's normal $n_i$:

$$E = \sum_i \big( n_i \cdot (R p_i + t - q_i) \big)^2 .$$

A point may slide freely along the wall it belongs to. There is no closed form any more, but for a small increment $(\delta x, \delta y, \delta\theta)$, $R(\delta\theta)\,p \approx p + \delta\theta\,(-p_y, p_x)$. Each residual then becomes linear in the increment, with the Jacobian row

$$J_i = \big[\, n_x,\; n_y,\; n \cdot (-p_y,\, p_x) \,\big],$$

and each iteration is one Gauss-Newton step (the least-squares cousin of Lesson 3.2's Newton–Raphson): solve $J^\top J\,\delta = -J^\top r$. The normals come from the destination scan: at each point, the direction of least spread among its few nearest neighbours.

The simulation takes two scans 1 s apart in Lesson 10.1's building. The robot moved 0.30 m and turned 28.4° in between, and ICP starts from "no motion":

| Method | Iterations | Translation error | Rotation error | Time |
|---|---|---|---|---|
| Point-to-point | 22 | 13.3 mm | 1.21° | 22 ms |
| Point-to-plane | 11 | 2.2 mm | 0.03° | 12 ms |

The rotation error after each iteration:

| Iteration | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Point-to-point | 28.4° | 24.9° | 21.8° | 19.6° | 17.6° | 15.6° | 13.4° |
| Point-to-plane | 28.4° | 21.8° | 15.3° | 6.7° | 1.2° | 0.14° | 0.05° |

Point-to-plane closes in quadratically once it is near; point-to-point crawls. It even stopped early, 1.2° short, because its steps had become smaller than the stopping tolerance. Real systems use point-to-plane.

## 3. How good must the initial guess be?

From 40 random pairs of scans 1 s apart, ICP is started with the initial guess off by a set amount in a random direction. A run succeeds if it ends within 5 cm and 1°.

| Initial error | Point-to-point success | Point-to-plane success | Median iterations (point / plane) |
|---|---|---|---|
| 10 cm, 2° | 90 % | 100 % | 12 / 5 |
| 30 cm, 5° | 90 % | 100 % | 16 / 6 |
| 60 cm, 10° | 95 % | 100 % | 22 / 6 |
| 100 cm, 20° | 90 % | 98 % | 26 / 8 |
| 150 cm, 30° | 75 % | 85 % | 31 / 10 |

In a building full of distinctive corners, the **basin of convergence** is wide: a metre and 20°. Point-to-plane needs a third of the iterations, but its basin is not always the wider one. Its step linearises the rotation, so a large rotation error can throw it onto the wrong walls. In the tool's room, from a 30° error, point-to-point converges from 83 % of the starts and point-to-plane from 15 %. Some systems therefore run a few point-to-point iterations first, then switch. Wheel odometry over a fraction of a second is far better than that. The basin shrinks in repetitive scenes, such as rows of shelves or identical doorways, where a wrong alignment can look as good as the right one. Then ICP needs a better initial guess, or a global method to find one.

## 4. Outliers: rejecting bad pairs

Two scans never see exactly the same things:

- **Partial overlap.** The new scan sees round a corner that the old one couldn't, and the old one saw walls now behind the robot.
- **Moving objects.** People, doors and other robots.

Every such point still gets a "nearest neighbour", and those pairs pull the solution towards them. Even starting from the exact answer, plain ICP drifts off by centimetres because of partial overlap alone.

The test uses scans 2 s apart (about 1 m) with a 0.4 m "person" 1 m in front of the robot in the new scan only. ICP is point-to-plane, starting 10 cm and 2° off:

| Rejection | Success | Mean translation error |
|---|---|---|
| None | 5 % | 16.3 cm |
| Pairs farther than 0.3 m dropped | 98 % | 1.0 cm |
| Trimmed: keep the closest 80 % | 98 % | 0.7 cm |

Both rules work:

- **A fixed distance gate** needs a threshold. Set it too small and a poor initial guess leaves too few pairs; set it too large and it rejects nothing. Many systems shrink it as the iterations converge.
- **Trimming** (trimmed ICP) needs no units, only a guess of the overlap fraction.

Robust loss functions (Huber, Cauchy) do the same thing smoothly, by down-weighting rather than dropping, much as Lesson 9.1's beam-model mixture keeps one stray beam from bending a pose score. All the other runs in this lesson drop the worst 10 %.

## 5. Degeneracy: when the scan can't tell

$J^\top J$ in point-to-plane ICP is the **alignment Hessian**: it says how sharply the error rises in each direction of $(x, y, \theta)$. A small eigenvalue marks a direction the scan barely constrains.

In the test, the robot moves 0.50 m along $+x$ between two scans, and ICP starts from "no motion":

| Scene | Eigenvalues of $J^\top J$ | Motion found, point-to-point | Motion found, point-to-plane |
|---|---|---|---|
| A featureless corridor | 4.5, 161, 604 | 0.00 m | 0.00 m |
| The corridor with a doorway | 15, 150, 613 | 0.00 m | 0.53 m |
| A room of the building | 70, 95, 565 | 0.50 m | 0.50 m |

In a straight corridor, every normal points across it: nothing in the scan changes when the robot slides along it. ICP reports no motion, perfectly confident, and the error at its answer is as low as at the truth.

- **A doorway** gives point-to-plane enough to find the motion. Point-to-point still misses it, because the hundreds of wall pairs outvote the few doorway pairs.
- **The smallest eigenvalue** never reaches zero, even in the corridor, because noisy normals tilt slightly. Its size relative to the others, and the direction of its eigenvector (along the corridor), are what to watch.

Practical systems check this. They fall back on wheel odometry along the weak direction, or inflate the match's covariance there before fusing it with other sensors (Module 9).

## 6. Scan-matching odometry

The whole 150 s drive from Lesson 10.1, with a scan every 0.4 s. Each scan is matched onto the previous one, starting from wheel odometry's prediction (which has the 0.5°/s gyro bias), and the relative transforms are chained:

| Poses | Final error | RMS position error | Map accuracy (Lesson 10.1's grid) |
|---|---|---|---|
| True | 0 | 0 | 99.78 % |
| Wheel odometry | 5.86 m, 74.4° | 3.20 m | 84.58 % |
| ICP odometry | 0.11 m, 4.6° | 0.30 m | 90.05 % |

ICP took 6.6 ms and a median of 4 iterations per scan in plain NumPy. Real implementations use k-d trees for the neighbour search and run at the lidar's full rate.

ICP corrects the gyro bias almost completely: scan matching measures rotation directly, from the walls. But each match carries a small error, and chaining 375 of them makes the errors add up, as in any odometry. After 150 s, the heading is 4.6° off, and the map's accuracy is 90 % rather than 99.8 %.

Matching each scan to the *map built so far*, rather than to the previous scan, slows the drift. It cannot stop it, because the map is built from the drifting poses. What stops it is recognising a place seen before and closing the loop. That is SLAM, in Lessons 10.3 and 10.4.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the ICP Lab](tool.html) (works on the course website). **Step**: drag the new scan to a starting guess and run ICP one iteration at a time, with the nearest-neighbour pairs drawn; switch between point-to-point and point-to-plane, set how many pairs to keep, and add a person to the new scan. **Basin**: ICP started from a grid of offsets around the true motion, each square green if it converged and red if not, for any rotation error. **Corridor**: a corridor, a corridor with a doorway and a room, with the matching error as the scan slides along the corridor, the alignment Hessian's eigenvalues and the motion each method finds.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| No outlier rejection | Centimetre biases even from the right answer; one person drags the match | Trim the worst pairs, or gate by distance |
| Starting from "no motion" at speed | ICP locks onto the wrong walls | Seed it with wheel odometry or an IMU |
| Forgetting the reflection check in the SVD | A mirrored "rotation" with $\det R = -1$ | Flip the last column of $V$ when $\det(VU^\top) < 0$ |
| Point-to-point on sparse scans | Dozens of iterations, stops short | Point-to-plane, with normals from the destination scan |
| Stopping only on a tiny step | Trimmed ICP can flip between two sets of pairs forever | Also cap the iterations, or detect the cycle |
| Trusting ICP in a corridor | Odometry stalls while the robot drives | Check the Hessian's smallest eigenvalue; fuse with wheel odometry |
| Composing transforms in the wrong order | Trajectory curls the wrong way | ICP gives $T_{A\to B}$ in A's frame: pose$_B$ = pose$_A \circ T$ |

---

## Check your understanding

<details>
<summary>1. Why does the best translation carry one centroid onto the other?</summary>

Set $\partial E / \partial t = 0$: $\sum_i (R a_i + t - b_i) = 0$, so $t = \bar b - R \bar a$. Substituting back removes $t$, leaving a pure rotation problem on the centred points.

</details>

<details>
<summary>2. ICP always reduces its error, yet it can end at the wrong answer. How?</summary>

It reduces the error for the pairs it has chosen, and re-pairing reduces it further, so it settles in a local minimum. If the initial guess is far off, the nearest neighbours pair points with the wrong walls, and that wrong alignment is a local minimum too.

</details>

<details>
<summary>3. Why does point-to-plane converge in far fewer iterations?</summary>

Point-to-point penalises the offset along the wall that comes only from the two scans sampling different spots. That spurious pull fights the real correction, so the steps shrink. Point-to-plane measures only the distance across the surface, which is the part that says something about the pose. Each iteration is a Gauss-Newton step that converges quadratically near the answer.

</details>

<details>
<summary>4. In a corridor, ICP says the robot didn't move. What does the alignment Hessian show, and what should the robot do?</summary>

The Hessian has a near-zero eigenvalue, with its eigenvector along the corridor. The scan cannot measure that motion. The robot should take that component from wheel odometry (or the IMU), or give the scan match a large variance in that direction when fusing it.

</details>

<details>
<summary>5. ICP odometry fixed the gyro bias, but it still drifts. Why can't better matching remove the drift?</summary>

Each match has a small, independent error. Chaining matches adds them up like a random walk, so the error grows with the distance travelled. Only an observation that ties the current pose to an old one, a loop closure, can pull the accumulated error back.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/10-mapping-slam/02-icp/sim/icp_sim.py
```

It prints all five acts and animates:

- one scan pair being aligned iteration by iteration, by point-to-point and by point-to-plane, with the pairs drawn
- the basin of convergence
- the corridor test
- the 150 s trajectory from wheel odometry and from ICP

Try:

```bash
# another drive and noise
python modules/10-mapping-slam/02-icp/sim/icp_sim.py --seed 2

# just the numbers
python modules/10-mapping-slam/02-icp/sim/icp_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/10-mapping-slam/02-icp
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `transform_points` | Moving a cloud by $(x, y, \theta)$ |
| 2 | `compose` | Chaining transforms |
| 3 | `nearest_neighbors` | Correspondences |
| 4 | `best_fit_transform` | The SVD solution, with the reflection check |
| 5 | `icp_point_to_point` | The full loop, with a distance gate |
| 6 | `estimate_normals` | Normals from neighbours |
| 7 | `point_to_plane_step` | One Gauss-Newton step |
| 8 | `icp_point_to_plane` | The loop, point-to-plane |
| 9 | `trimmed_mask` | Trimmed ICP's rejection |
| 10 | `alignment_hessian` | Detecting degeneracy |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- P. J. Besl and N. D. McKay, "A method for registration of 3-D shapes", *IEEE Trans. PAMI*, 1992.
- Y. Chen and G. Medioni, "Object modelling by registration of multiple range images", *Image and Vision Computing*, 1992.
- K. S. Arun, T. S. Huang and S. D. Blostein, "Least-squares fitting of two 3-D point sets", *IEEE Trans. PAMI*, 1987.
- S. Rusinkiewicz and M. Levoy, "Efficient variants of the ICP algorithm", 3DIM 2001.
- F. Pomerleau, F. Colas and R. Siegwart, "A review of point cloud registration algorithms for mobile robotics", *Foundations and Trends in Robotics*, 2015.
- A. Censi, "An ICP variant using a point-to-line metric" (PLICP), ICRA 2008.

**Previous:** [10.1 Occupancy grid mapping](../01-occupancy-grids/) · **Next:** [10.3 EKF-SLAM](../03-ekf-slam/)
