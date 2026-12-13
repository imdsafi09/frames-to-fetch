# 10.3 EKF-SLAM

Lesson 9.4's EKF localised a robot in a map it was given. Lesson 10.1 built a map from poses it was given. **SLAM** (simultaneous localisation and mapping) does both at once, from nothing but odometry and observations. That is a chicken-and-egg problem: to place a landmark you need the pose, and to correct the pose you need the landmarks.

The oldest answer (Smith, Self and Cheeseman, 1990) is to stop treating them separately. Put the robot's pose **and every landmark** into one state vector, and run one extended Kalman filter on it. That is **EKF-SLAM**. It is simple, it works, and it reveals the structure of the SLAM problem. Its limits motivate Lesson 10.4.

> **Learning objectives.** By the end of this lesson you can:
> - write the EKF-SLAM state, and the prediction step that moves only the robot
> - derive the range-bearing measurement Jacobian and the update
> - add a newly seen landmark to the state with the right covariance
> - explain how loop closure works through correlations, and why the map knows itself better than it knows where it is
> - associate measurements with landmarks using the Mahalanobis distance and a gate
> - measure a filter's consistency with NEES, and say why EKF-SLAM is overconfident
> - state the $O(n^2)$ cost, and what it means for large maps

---

## 1. One state for everything

$$\mu = \begin{bmatrix} x & y & \theta & l_{1x} & l_{1y} & \cdots & l_{nx} & l_{ny} \end{bmatrix}^\top, \qquad
\Sigma = \begin{bmatrix} \Sigma_{rr} & \Sigma_{rm} \\ \Sigma_{mr} & \Sigma_{mm} \end{bmatrix}.$$

The state starts with only the robot, with $\Sigma = 0$: the start pose *defines* the map's frame. It grows by two entries for each new landmark.

The off-diagonal blocks are where everything interesting happens:

- $\Sigma_{rm}$ records that the robot's estimated position and every landmark's are wrong *together*.
- $\Sigma_{mm}$ records that landmarks are wrong together.

## 2. Prediction: only the robot moves

With the unicycle model of Lesson 8.1, $x_{t} = f(x_{t-1}, u_t)$, $u = (v, \omega)$ and Jacobians $G = \partial f / \partial x$, $V = \partial f / \partial u$:

$$\Sigma_{rr} \leftarrow G\,\Sigma_{rr}\,G^\top + V M V^\top, \qquad \Sigma_{rm} \leftarrow G\,\Sigma_{rm}, \qquad \Sigma_{mm} \text{ unchanged}.$$

$M$ is the covariance of the odometry noise. The landmarks don't move, so the prediction costs $O(n)$, not $O(n^2)$.

## 3. Update: one measurement corrects everything

A landmark $j$ at range $r$ and bearing $\phi$:

$$h_j(\mu) = \begin{bmatrix} \sqrt{q} \\ \operatorname{atan2}(\delta_y, \delta_x) - \theta \end{bmatrix}, \qquad \delta = l_j - (x, y), \quad q = \lVert\delta\rVert^2 .$$

Its Jacobian is zero except in the robot's three columns and landmark $j$'s two:

$$H_j = \frac{1}{q}\begin{bmatrix} -\sqrt{q}\,\delta_x & -\sqrt{q}\,\delta_y & 0 & \sqrt{q}\,\delta_x & \sqrt{q}\,\delta_y \\ \delta_y & -\delta_x & -q & -\delta_y & \delta_x \end{bmatrix}.$$

Then the update is the ordinary EKF update from Lesson 9.4: $S = H \Sigma H^\top + Q$, $K = \Sigma H^\top S^{-1}$, $\mu \leftarrow \mu + K\nu$. Wrap the bearing of the innovation $\nu$ before using it.

$H$ is sparse, but the gain $K = \Sigma H^\top S^{-1}$ is **dense**: it has a row for every entry of the state. Seeing one landmark therefore moves the robot *and every other landmark it is correlated with*. That is how one observation corrects a whole map.

### A new landmark

The first sighting adds the landmark at the inverse measurement $l = (x + r\cos(\theta + \phi),\; y + r\sin(\theta + \phi))$. Its covariance comes from the robot's uncertainty and the sensor's:

$$\Sigma_{ll} = G_r \Sigma_{rr} G_r^\top + G_z Q G_z^\top, \qquad \Sigma_{l\,\cdot} = G_r\,\Sigma_{r\,\cdot},$$

with $G_r = \partial l/\partial(x, y, \theta)$ and $G_z = \partial l / \partial(r, \phi)$.

The cross-covariance is not optional: the new landmark inherits the robot's error. With a 0.2 m, 5° pose uncertainty, a landmark first seen 3 m away has 0.35 m uncertainty across the beam. Its across-beam error is correlated 0.76 with the robot's heading.

## 4. The simulation: two laps among 24 poles

A robot drives two laps of a 37 m loop at 0.6 m/s.

- **Landmarks.** 24 poles, scattered over 20 × 14 m.
- **Sensor.** Range and bearing to every pole within 3 m, with σ 0.10 m and 2°.
- **Odometry.** Noise σ 0.10 m/s and 5°/s.
- **Data association.** Known for now.

| Time | Dead-reckoning error | SLAM error | SLAM σ (position, heading) |
|---|---|---|---|
| 20 s | 1.63 m | 0.04 m | 0.40 m, 3.0° |
| 40 s | 2.11 m | 0.44 m | 0.50 m, 3.6° |
| 60 s | 1.99 m | 0.58 m | 0.70 m, 3.7° |
| 80 s | 2.19 m | 0.09 m | 0.15 m, 2.1° |
| 120 s | 2.65 m | 0.23 m | 0.22 m, 1.7° |
| 170 s | 2.14 m | 0.35 m | 0.30 m, 1.6° |

Averaged over the run, the position error is 2.03 m for dead reckoning and 0.21 m for SLAM. The SLAM error stays inside its own 2σ the whole time.

Two of the 24 poles never come within 3 m of the route, so 22 are mapped. Their RMS error is 0.28 m, and the worst is 0.43 m.

### Loop closure

During the first lap the robot keeps meeting new landmarks. Each one is placed from an already uncertain pose, so the uncertainty ratchets up, to σ = 0.68 m by 67 s.

Then the robot sees a pole from the start of the lap, one it placed when it was nearly certain. **In that one update, its position σ drops from 0.68 m to 0.21 m.** The correction also flows back through $\Sigma_{rm}$ and $\Sigma_{mm}$ to every landmark placed along the way: the whole lap's map snaps into shape. After the loop closes, the second lap re-observes known landmarks, and σ stays at 0.15–0.30 m.

## 5. Correlations: the map knows itself

| Time | Mean \|correlation\| between landmark x's | σ of a landmark (mean) | σ of the vector to its nearest neighbour (mean) |
|---|---|---|---|
| 30 s | 0.45 | 0.36 m | 0.17 m |
| 60 s | 0.64 | 0.50 m | 0.13 m |
| 100 s | 0.68 | 0.25 m | 0.08 m |
| 169 s | 0.68 | 0.20 m | 0.06 m |

The landmarks become strongly correlated. They share most of their error: whatever the robot's error was when it saw them. So each landmark's *absolute* position stays uncertain (0.20 m). But the vector between two neighbouring landmarks is known to 6 cm, and getting better.

That is the essential structure of SLAM, proved by Dissanayake et al. in 2001:

- **The map converges to a rigid shape.** The landmark correlations tend to 1, and the relative uncertainties tend to zero.
- **Its absolute placement is limited by the uncertainty the robot had when it first saw the landmarks.**

Throwing the correlations away (treating each landmark separately) loses exactly this knowledge. The result is overconfident, and the loop-closure effect disappears.

## 6. Consistency: is the filter honest?

A filter is **consistent** if its covariance matches its actual errors. The test is the **normalised estimation error squared**:

$$\text{NEES} = e^\top P^{-1} e .$$

For a consistent filter it averages the dimension of $e$, here 3 (Lesson 9.3). The simulation averages it over 16 runs:

| Odometry noise | Mean NEES 0–60 s | 60–120 s | 120–170 s | Time inside the 95 % band |
|---|---|---|---|---|
| As the filter models it | 3.3 | 5.8 | 8.5 | 33 % |
| Heading noise 2× the model | 7.2 | 19.0 | 29.0 | 0 % |

Even with a perfect noise model, EKF-SLAM becomes **overconfident** over time: its covariance says it is more certain than it is. Its Jacobians are evaluated at the *estimated* heading, not the true one. That linearisation lets the filter "learn" heading information that the measurements do not contain: the world's orientation is unobservable, since only the start fixes it. The error compounds with every update. Across seeds, the robot's position stays within its own 2σ anywhere from 38 % to 100 % of the time.

The fixes are an observability-constrained EKF, which restricts the Jacobians, or re-linearising over the whole trajectory, as Lesson 10.4 does.

## 7. Data association

Real landmarks don't come with names. Each measurement must be matched to a landmark in the state, or declared new:

- **Euclidean nearest neighbour.** Project the measurement into the world, and take the closest landmark within 1 m. It ignores how uncertain things are.
- **Mahalanobis nearest neighbour.** For each candidate $j$, compute $d^2_j = \nu_j^\top S_j^{-1} \nu_j$, which accounts for the robot's uncertainty, the landmark's and the sensor's. Take the smallest if it is below the **gate**: $\chi^2_2(0.99) = 9.21$. If the smallest is above 25, it's a new landmark. In between, it is ambiguous, so skip it.

| Field | Association | Wrong matches | Landmarks made | Final pose error | Landmark RMS |
|---|---|---|---|---|---|
| 24 poles | Known | 0 | 22 of 24 | 0.35 m | 0.28 m |
| 24 poles | Euclidean | 0 | 22 of 24 | 0.35 m | 0.28 m |
| 24 poles | Mahalanobis, gated | 0 | 22 of 24 | 0.39 m | 0.31 m |
| 24 pairs, 0.6 m apart | Known | 0 | 43 of 48 | 0.16 m | 0.08 m |
| 24 pairs, 0.6 m apart | Euclidean | 3243 | 26 of 48 | 2.04 m | 1.88 m |
| 24 pairs, 0.6 m apart | Mahalanobis, gated | 187 | 42 of 48 | 0.21 m | 0.15 m |

With well-separated landmarks, anything works. Once landmarks come in pairs, Euclidean matching confuses twins:

1. A wrong match pulls the pose the wrong way.
2. That makes the next match wrong too.
3. The map merges pairs into single landmarks and the filter diverges.

Mahalanobis gating cuts the wrong matches by a factor of 17 and stays close to the oracle. It is not perfect: one wrong match in an EKF is **permanent**, since there is no way to undo an update. Practical systems therefore:

- match several measurements jointly, as in joint compatibility branch and bound (JCBB);
- use distinctive features with descriptors;
- or defer the decision, which is easy in Lesson 10.4's graph formulation.

## 8. The cost

The update touches the whole $(3 + 2n)^2$ covariance:

| Landmarks | State size | Covariance memory | Time per update (NumPy) |
|---|---|---|---|
| 25 | 53 | 0.02 MiB | 0.05 ms |
| 100 | 203 | 0.31 MiB | 0.5 ms |
| 200 | 403 | 1.2 MiB | 2.8 ms |
| 400 | 803 | 4.9 MiB | 13 ms |
| 800 | 1603 | 19.6 MiB | 64 ms |

Doubling the landmarks roughly quadruples the time and memory, and that is per measurement. A building with thousands of features and dozens of measurements a second is out of reach. EKF-SLAM is still used for small maps of distinct landmarks, but large-scale SLAM went another way: the sparse graph of Lesson 10.4.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the SLAM Lab](tool.html) (works on the course website). **Drive**: EKF-SLAM running live on this lesson's loop, with 2σ ellipses for the robot and every landmark, dead reckoning for comparison, and the sensor range, odometry noise and the noise the filter *assumes* to change; watch the loop close and the NEES drift. **Matrix**: the same run's correlation matrix, filling in and saturating as the map becomes rigid, with each landmark's absolute σ against its σ relative to its neighbour. **Association**: a scan seen from a pose with a heading error; compare Euclidean and Mahalanobis matching, with the gates drawn, as the landmarks crowd together.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Not wrapping the bearing innovation | Huge jumps when a landmark is behind the robot | Wrap $\nu_\phi$ to $(-\pi, \pi]$ before using it |
| Initialising a landmark without its cross-covariance | Overconfident map; loop closure doesn't propagate | $\Sigma_{l\cdot} = G_r \Sigma_{r\cdot}$ |
| Giving the start pose an uncertainty | The whole map floats; nothing to anchor it | $\Sigma_0 = 0$: the start defines the frame |
| Euclidean data association | Twins merged, divergence near clutter | Mahalanobis distance with a $\chi^2$ gate |
| Accepting ambiguous matches | One bad update corrupts the map for good | Skip measurements that fit two landmarks; match jointly |
| Trusting the covariance on long runs | NEES far above the dimension, failed gates | Inflate the noise, use observability constraints, or re-linearise (10.4) |
| A dense matrix with thousands of landmarks | Seconds per update | Submaps, or a sparse formulation (10.4) |

---

## Check your understanding

<details>
<summary>1. The robot observes a landmark it placed a minute ago. Why does a landmark it has not seen for 30 s also move?</summary>

Both landmarks were placed from poses whose errors were correlated, so the filter knows their errors are correlated ($\Sigma_{mm}$ off-diagonal). The gain $K = \Sigma H^\top S^{-1}$ has a non-zero row for every correlated entry. Correcting one landmark and the robot therefore corrects the other, in proportion to their correlation.

</details>

<details>
<summary>2. After two laps, each landmark's absolute σ is still 0.2 m, but neighbouring landmarks are related to within 6 cm. How?</summary>

The landmarks share most of their error, the robot's uncertainty when it first saw them. Shared error cancels in the difference: $\Sigma_{ii} + \Sigma_{jj} - 2\Sigma_{ij}$ is small when $\Sigma_{ij} \approx \Sigma_{ii} \approx \Sigma_{jj}$. The map is a rigid shape whose absolute placement is uncertain.

</details>

<details>
<summary>3. Why is prediction O(n) but update O(n²)?</summary>

Prediction changes only the robot's 3 rows and columns ($G\Sigma_{rm}$ is 3 × 2n). The update's gain is dense, and $\Sigma - K S K^\top$ changes every one of the $(3 + 2n)^2$ entries.

</details>

<details>
<summary>4. A measurement's d² is 4 to landmark A and 6 to landmark B. What should the robot do, and why not just pick A?</summary>

Both are inside the 9.21 gate, so both are plausible. An EKF update can't be undone, and a wrong match corrupts the map permanently. A careful system skips the measurement, or resolves it jointly with the other measurements in the scan (JCBB). Picking A is right only if B is far outside the gate.

</details>

<details>
<summary>5. With a perfect noise model, why does the NEES still climb above 3?</summary>

The Jacobians are evaluated at the estimate, not the truth. With a wrong heading, the linearised model wrongly suggests that the measurements contain information about the global orientation, which no measurement can give. The covariance shrinks in a direction where the real uncertainty doesn't, and the filter becomes overconfident.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/10-mapping-slam/03-ekf-slam/sim/ekfslam_sim.py
```

It prints all six acts and animates:

- the map building up, with 2σ ellipses, the SLAM path and dead reckoning
- the correlation matrix filling in
- the heading error against its 2σ
- the position error against its 2σ, with the loop closure marked

Try:

```bash
# other noise
python modules/10-mapping-slam/03-ekf-slam/sim/ekfslam_sim.py --seed 4

# just the numbers
python modules/10-mapping-slam/03-ekf-slam/sim/ekfslam_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/10-mapping-slam/03-ekf-slam
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `motion_model` | The unicycle step |
| 2 | `motion_jacobians` | G and V |
| 3 | `predict` | Moving only the robot's block |
| 4 | `observe` | Expected range and bearing |
| 5 | `observation_jacobian` | The sparse H |
| 6 | `update` | The EKF update, with wrapping and the Joseph form |
| 7 | `add_landmark` | Augmenting the state with its cross-covariance |
| 8 | `associate` | Mahalanobis nearest neighbour with a gate |
| 9 | `nees` | Consistency |
| 10 | `landmark_difference_cov` | What the map knows about itself |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- R. Smith, M. Self and P. Cheeseman, "Estimating uncertain spatial relationships in robotics", in *Autonomous Robot Vehicles*, Springer, 1990.
- M. W. M. G. Dissanayake et al., "A solution to the simultaneous localization and map building (SLAM) problem", *IEEE Trans. Robotics and Automation*, 2001.
- J. Neira and J. D. Tardós, "Data association in stochastic mapping using the joint compatibility test", *IEEE Trans. Robotics and Automation*, 2001.
- G. P. Huang, A. I. Mourikis and S. I. Roumeliotis, "Observability-based rules for designing consistent EKF SLAM estimators", *IJRR*, 2010.
- H. Durrant-Whyte and T. Bailey, "Simultaneous localization and mapping: part I", *IEEE Robotics and Automation Magazine*, 2006.
- S. Thrun, W. Burgard and D. Fox, *Probabilistic Robotics*, MIT Press, 2005: chapter 10.

**Previous:** [10.2 Scan matching (ICP)](../02-icp/) · **Next:** [10.4 Pose-graph SLAM](../04-pose-graph-slam/)
