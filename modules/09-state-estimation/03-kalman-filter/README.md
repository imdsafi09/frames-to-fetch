# 9.3 The Kalman filter

Lesson 9.2's histogram filter can represent any belief, but it needs a number for every cell, and that cost explodes with dimension. The **Kalman filter** makes one strong assumption instead: the belief is Gaussian. Then a mean vector and a covariance matrix describe it completely, in any dimension.

The assumption is *exact* when the motion and measurement models are linear and their noises are Gaussian. In that case the Bayes filter's two steps turn into a handful of matrix equations. Rudolf Kálmán published them in 1960, and within a decade they were navigating Apollo to the Moon. They still run in every phone, drone, car and robot that fuses sensors.

> **Learning objectives.** By the end of this lesson you can:
> - write the Kalman filter's prediction and update equations, and connect them to Lesson 9.2's Gaussian Bayes rule
> - build a constant-velocity model and estimate a velocity that is never measured
> - tune the process and measurement noise, and test a filter's consistency with NEES and NIS
> - fuse an accelerometer with GPS, estimating the accelerometer's bias as part of the state
> - smooth a whole record with the Rauch–Tung–Striebel smoother

---

## 1. The linear-Gaussian model

The state $x$ (say, position and velocity) evolves and is observed as

$$x_k = F\,x_{k-1} + B\,u_k + w_k,\quad w_k \sim \mathcal N(0, Q), \qquad z_k = H\,x_k + v_k,\quad v_k \sim \mathcal N(0, R).$$

$F$ is the motion model, $B u$ any known input (a commanded acceleration, say), and $Q$ the **process noise**: everything the motion model leaves out. $H$ picks out what the sensor sees, and $R$ is the **measurement noise** from Lesson 9.1.

## 2. The filter

A linear map of a Gaussian is Gaussian, so prediction is exact:

$$\textbf{predict:}\qquad \bar x = F\,x + B\,u, \qquad \bar P = F\,P\,F^\top + Q.$$

The update multiplies by the measurement's Gaussian. Lesson 9.2 did this in one dimension; the matrix version is

$$\textbf{update:}\qquad y = z - H\bar x,\quad S = H\bar P H^\top + R,\quad K = \bar P H^\top S^{-1},$$

$$x = \bar x + K\,y, \qquad P = (I - KH)\,\bar P.$$

- $y$ is the **innovation**: the surprise, or how far the measurement is from what was predicted. $S$ is its expected covariance.
- $K$, the **Kalman gain**, weighs that surprise. When $\bar P$ is large relative to $R$, the filter trusts the measurement ($K \to H^{-1}$). When it is small, the filter trusts its prediction ($K \to 0$).
- In one dimension with $H = 1$, $K = \bar P/(\bar P + R)$, and this is exactly the precision-weighted average of Lesson 9.2.

In code, use the **Joseph form** $P = (I - KH)\bar P(I - KH)^\top + KRK^\top$. It is algebraically the same, but it stays symmetric and positive under rounding.

**Unmeasured states.** The update changes *every* state that is correlated with the measured one. In a constant-velocity model, the prediction $\bar P = F P F^\top$ correlates position with velocity, so measuring position corrects velocity too.

## 3. Tracking with a constant-velocity model

For one axis with state $(p, v)$, driven by white-noise acceleration of spectral density $q$:

$$F = \begin{bmatrix}1 & \Delta t\\ 0 & 1\end{bmatrix}, \qquad Q = q\begin{bmatrix}\Delta t^3/3 & \Delta t^2/2\\ \Delta t^2/2 & \Delta t\end{bmatrix}.$$

A cart cruises, speeds up, brakes, stops and reverses. Its position is measured at 10 Hz with σ = 0.5 m. A constant-velocity filter with $q = 1$:

| | Raw | Kalman filter |
|--|--|--|
| Position RMS | 0.475 m | 0.220 m |
| Velocity RMS | 6.95 m/s (differencing the fixes) | **0.388 m/s** (never measured) |

Differencing noisy positions amplifies the noise by $\sqrt2/\Delta t$. The filter instead *infers* velocity from many fixes at once. With fixed $F$, $Q$, $H$ and $R$, the gain settles within 1.6 s to a constant, here $K = (0.299,\ 0.529\ \text{s}^{-1})$. That is the solution of the **Riccati equation**, and for a time-invariant system you could hard-code it as a fixed filter.

### Tuning the process noise

The cart's manoeuvres are not in a constant-velocity model, and $q$ says how much to expect them:

| $q$ (m²/s³) | RMS position | Worst position | RMS velocity | Mean NEES (should be 2) |
|-----|------|------|------|------|
| 0.001 | 1.10 m | 2.78 m | 0.80 m/s | 252 |
| 0.01 | 0.45 m | 1.38 m | 0.54 m/s | 21 |
| 0.1 | **0.24 m** | 0.77 m | 0.37 m/s | 2.3 |
| 1 | 0.25 m | 0.82 m | 0.42 m/s | 1.1 |
| 10 | 0.31 m | 1.01 m | 0.89 m/s | 1.1 |
| 100 | 0.38 m | 1.25 m | 2.06 m/s | 1.1 |

Too small a $q$ makes the filter stubborn: it lags through every manoeuvre, and it is badly *overconfident* (NEES of 252 means its covariance is ~100× too small). Too large a $q$ trusts each noisy fix too much. A useful rule: $q$ of the order of (typical acceleration)² × (how long it lasts). Then check consistency, which is the next section.

## 4. Is the filter telling the truth? NEES and NIS

A filter reports its own uncertainty $P$. A **consistent** filter's errors match it. Two statistics test this:

$$\text{NEES} = e^\top P^{-1} e \quad (e = x_{true} - x), \qquad \text{NIS} = y^\top S^{-1} y.$$

For a consistent filter, NEES is χ²-distributed with $n$ degrees of freedom (mean $n$), and NIS with $m$ (mean $m$). NEES needs the truth, so it's for simulation. NIS needs only the innovations, so it can be **monitored on the real robot**. Averaged over $N$ runs, the 95 % bounds come from χ² with $Nn$ degrees of freedom, divided by $N$.

Over 100 runs of a true constant-velocity target, the bounds are NEES ∈ [1.63, 2.41] and NIS ∈ [0.74, 1.30]:

| Filter | Mean NEES | Steps inside | Mean NIS | Steps inside | RMS position |
|--------|-----------|--------------|----------|--------------|--------------|
| Correct model | 2.38 | 93 % | 0.99 | 93 % | 0.253 m |
| R too small (σ assumed 0.25 m) | 5.52 | 0 % | 3.65 | 0 % | 0.270 m |
| R too large (σ assumed 1 m) | 1.62 | 2 % | 0.29 | 0 % | 0.280 m |
| Correlated noise (τ = 2 s), R correct | **8.06** | 0 % | **0.25** | 1 % | 0.519 m |

A wrong $R$ shows clearly in both statistics, so the NIS lets you tune $R$ from real data. The last row is the dangerous one. Lesson 9.1's correlated noise (GPS, say) makes the measurements *smooth*, so the innovations look small and the NIS says "too cautious". Meanwhile the real errors are 3× larger than the filter thinks. A NIS that is too *small* is a warning, not a compliment. The cure is to model the correlation: add the slowly-varying error as an extra state, exactly as the next section does for an accelerometer bias.

## 5. Fusion: accelerometer + GPS

The classic pairing: an accelerometer at 100 Hz (noise σ 0.1 m/s², bias 0.05 m/s²) drives the prediction as the input $u$, and GPS at 1 Hz (σ 1.5 m) corrects it. GPS is lost from 60 s to 80 s. Averaged over 10 runs:

| Estimator | RMS (20–120 s) | RMS in the outage | Worst in the outage | Error at 120 s |
|-----------|---------------|-------------------|---------------------|----------------|
| Accelerometer alone | 176 m | 125 m | 160 m | 360 m |
| GPS alone (last fix held) | 23.8 m | 52.8 m | 93.9 m | 4.5 m |
| Kalman, accelerometer input, no bias state | 9.73 m | 18.9 m | 32.0 m | 5.7 m |
| Kalman, **with the bias in the state** | **0.93 m** | **1.55 m** | 1.86 m | 0.32 m |
| RTS smoother (section 6) | 0.30 m | 0.32 m | 0.39 m | 0.32 m |

Without a bias state, the filter blames the bias's effects on its velocity and keeps being dragged off. **State augmentation** fixes this. Add the bias $b$ to the state, $x = (p, v, b)$, with $\dot b = 0$ plus a tiny random walk, and subtract it in the motion model: $\dot v = a_{meas} - b$. GPS makes the bias *observable*: it settles to 0.049 m/s² (true 0.05) within half a minute. During the outage, the filter coasts on the corrected accelerometer. Its own 2σ grows to 4.7 m, and the true error stayed inside that in 9 of 10 runs.

This is the shape of nearly every navigation filter: a fast, drifting sensor for prediction, a slow absolute sensor for updates, and the drifting sensor's errors in the state.

## 6. Smoothing: using the future

A filter estimates $x_k$ from measurements up to time $k$. For mapping, offline analysis or replaying a log, you can also use the measurements that came *after*. The **Rauch–Tung–Striebel smoother** runs the filter forward, then sweeps backwards:

$$C_k = P_k F^\top \bar P_{k+1}^{-1}, \qquad x_k^s = x_k + C_k\,(x_{k+1}^s - \bar x_{k+1}), \qquad P_k^s = P_k + C_k\,(P_{k+1}^s - \bar P_{k+1})\,C_k^\top.$$

On the same data, it cuts the outage RMS from 1.55 m to 0.32 m. The outage is bridged from both ends, and at its middle the smoothed σ is 0.42 m against the filter's 1.36 m. Lesson 10.4's pose-graph SLAM is a smoother too, just a nonlinear one.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Kalman Lab](tool.html) (works on the course website). **1D filter**: a robot on a line, step by step: the belief's Gaussian moves and widens in the prediction, the measurement's Gaussian appears, and their product is the update, with the gain and variance traced over time. **Tracking**: a target manoeuvring in a plane, tracked from noisy fixes with its covariance ellipse and velocity arrow, with $q$, $R$ and the fix rate to tune and NEES/NIS running. **Fusion**: accelerometer plus GPS, with or without the bias state, and an outage button.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| $P = (I - KH)\bar P$ with rounding errors | $P$ loses symmetry or goes negative and the filter diverges | Use the Joseph form, or symmetrise $P$ |
| $q$ chosen to make the plot look smooth | Lag through manoeuvres and a hugely overconfident $P$ | Choose $q$ from the expected accelerations, then check NEES/NIS |
| Ignoring a sensor bias | A steady drag on the estimate, and worse during outages | Put the bias in the state |
| Treating correlated noise as white | NIS too small, real errors much larger than $P$ says | Model the correlation as an extra state, or inflate $R$ and update less often |
| Starting with a tiny $P_0$ when the initial state is a guess | The filter ignores the first measurements and converges slowly | Start with a large $P_0$ for anything you don't know |
| Inverting $S$ when you only need to solve with it | Slow and less accurate | Use a linear solve (or Cholesky) instead of an explicit inverse |

---

## Check your understanding

<details>
<summary>1. In one dimension, the prediction variance is 4 and the measurement variance is 1. What are the gain and the updated variance?</summary>

$K = 4/(4 + 1) = 0.8$ and $P = (1 - 0.8) \times 4 = 0.8$. The filter moves 80 % of the way toward the measurement.

</details>

<details>
<summary>2. Position is measured but velocity isn't. How does the update correct velocity?</summary>

Through the off-diagonal term of $\bar P$. Prediction makes position and velocity correlated (a position error now came from a velocity error before), so the gain's velocity row $K_v = \bar P_{pv}/S$ is non-zero, and position surprises correct the velocity.

</details>

<details>
<summary>3. Over 50 runs a 3-state filter averages NEES = 9. What does that tell you?</summary>

The mean should be 3, and the 95 % band for an average over 50 runs (χ² with 150 degrees of freedom, divided by 50) is roughly [2.4, 3.7]. At 9, the filter's covariance is about 3× too small: it is overconfident. Increase $Q$ (or $R$), or look for a missing state such as a bias.

</details>

<details>
<summary>4. Why can you monitor the NIS on a real robot but not the NEES?</summary>

The NEES needs the true state, which you don't have outside simulation or a motion-capture lab. The NIS uses only the innovations and their predicted covariance, which the filter computes anyway.

</details>

<details>
<summary>5. Why does adding the accelerometer bias to the state help even when GPS is available all the time?</summary>

Without it, the filter has no way to explain a steady disagreement between the integrated accelerometer and GPS. It keeps correcting position and velocity, which lag behind, and the error never goes away. With the bias as a state, it attributes the disagreement to its real cause, and then the prediction itself is right.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/09-state-estimation/03-kalman-filter/sim/kalman_sim.py
```

It prints all five acts and animates four panels:

- the velocity estimate with its 2σ band, against the differenced fixes
- the effect of tuning $q$
- NEES over 100 runs for the four filters of act 3
- the fusion errors through the GPS outage, filtered and smoothed

Try:

```bash
# another set of noise
python modules/09-state-estimation/03-kalman-filter/sim/kalman_sim.py --seed 4

# just the numbers
python modules/09-state-estimation/03-kalman-filter/sim/kalman_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/09-state-estimation/03-kalman-filter
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `kf_predict` | The prediction step |
| 2 | `kf_update` | The update step, in Joseph form |
| 3 | `cv_model` | The constant-velocity model |
| 4 | `run_kf` | The whole filter |
| 5 | `nees` | Consistency against the truth |
| 6 | `nis` | Consistency from the innovations |
| 7 | `chi2_interval` | Bounds for the consistency tests |
| 8 | `steady_state_gain` | The Riccati recursion |
| 9 | `rts_smoother` | The Rauch–Tung–Striebel smoother |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- R. E. Kalman, "A new approach to linear filtering and prediction problems", *Journal of Basic Engineering*, 1960.
- Y. Bar-Shalom, X. R. Li and T. Kirubarajan, *Estimation with Applications to Tracking and Navigation*, Wiley, 2001: the consistency tests (chapter 5) and tracking models.
- D. Simon, *Optimal State Estimation: Kalman, H∞, and Nonlinear Approaches*, Wiley, 2006.
- H. E. Rauch, F. Tung and C. T. Striebel, "Maximum likelihood estimates of linear dynamic systems", *AIAA Journal*, 1965.

**Previous:** [9.2 Probability review and the Bayes filter](../02-bayes-filter/) · **Next:** [9.4 Extended and Unscented Kalman filters](../04-ekf-ukf/)
