# 9.4 Extended and Unscented Kalman filters

Lesson 9.3's Kalman filter is exact, but only for linear models. Almost nothing in robotics is linear. A unicycle's position update has $\cos\theta$ in it. A landmark's bearing is an $\operatorname{atan2}$ of the robot's position. A camera divides by depth. Push a Gaussian through any of these and what comes out is not Gaussian.

There are two standard ways to keep going anyway, and both keep the belief Gaussian:

- The **extended Kalman filter (EKF)** linearises the models around the current estimate with their Jacobians.
- The **unscented Kalman filter (UKF)** pushes a handful of carefully chosen points through the real models, and fits a Gaussian to where they land.

This lesson builds both for the classic problem: a robot localising itself from range and bearing readings to known landmarks.

> **Learning objectives.** By the end of this lesson you can:
> - derive the Jacobians of a motion model and a range-bearing measurement, and check them numerically
> - write the EKF's prediction and update, with angles handled correctly
> - build sigma points and the unscented transform, and the UKF update from them
> - explain when linearisation fails, and measure it with NEES
> - recognise and fix the two most common EKF bugs

---

## 1. The models

The robot is Lesson 8.1's unicycle, with state $x = (x, y, \theta)$ and control $u = (v, \omega)$:

$$f(x, u) = \begin{pmatrix} x + v\,\Delta t\cos\theta \\ y + v\,\Delta t\sin\theta \\ \theta + \omega\,\Delta t \end{pmatrix}.$$

The odometry is noisy: the real $(v, \omega)$ is the commanded one plus noise with covariance $M$.

A landmark at $(l_x, l_y)$ is measured as a range and a bearing. With $\delta_x = l_x - x$ and $\delta_y = l_y - y$:

$$h(x) = \begin{pmatrix} \sqrt{\delta_x^2 + \delta_y^2} \\ \operatorname{atan2}(\delta_y, \delta_x) - \theta \end{pmatrix}, \qquad \text{noise } R.$$

This is what Lesson 9.1's lidar gives once a landmark is recognised in the scan. Every angle (the heading, a bearing, a bearing innovation) is wrapped to $(-\pi, \pi]$ after any arithmetic on it.

## 2. The extended Kalman filter

Take the Kalman filter and, wherever it needs $F$ or $H$, use the Jacobian of $f$ or $h$ evaluated at the current estimate. The means go through the real nonlinear functions.

**Predict:**

$$\bar x = f(x, u), \qquad \bar P = F_x\,P\,F_x^\top + F_u\,M\,F_u^\top,$$

$$F_x = \frac{\partial f}{\partial x} = \begin{pmatrix} 1 & 0 & -v\Delta t\sin\theta \\ 0 & 1 & v\Delta t\cos\theta \\ 0 & 0 & 1 \end{pmatrix}, \qquad F_u = \frac{\partial f}{\partial u} = \begin{pmatrix} \Delta t\cos\theta & 0 \\ \Delta t\sin\theta & 0 \\ 0 & \Delta t \end{pmatrix}.$$

$F_u M F_u^\top$ maps the odometry noise into the state. It plays the role of Lesson 9.3's $Q$, and it changes with the heading.

**Update**, with $q = \delta_x^2 + \delta_y^2$ and $r = \sqrt q$:

$$H = \frac{\partial h}{\partial x} = \begin{pmatrix} -\delta_x/r & -\delta_y/r & 0 \\ \delta_y/q & -\delta_x/q & -1 \end{pmatrix},$$

$$y = z - h(\bar x)\ \text{(bearing wrapped)}, \quad S = H\bar PH^\top + R, \quad K = \bar PH^\top S^{-1}, \quad x = \bar x + Ky\ \text{(}\theta\text{ wrapped)}.$$

The covariance update is Lesson 9.3's Joseph form. Several landmarks seen at once are simply applied one after another.

**Always check a Jacobian numerically.** A central difference, column by column, takes five lines:

$$J_{:,j} \approx \frac{h(x + \varepsilon e_j) - h(x - \varepsilon e_j)}{2\varepsilon}.$$

Get one sign wrong and the filter still runs. It just quietly does the wrong thing (§6).

## 3. When linearisation fails: the banana

Linearisation replaces the function with its tangent at the mean. That is fine if the function is nearly straight across the spread of the belief, and wrong if it is not.

The cleanest test is to convert a range-bearing reading to $x$-$y$: range 10 m (σ 0.1 m) at bearing 0. A range-only sensor with a wide beam (sonar) or a poorly known heading gives large bearing uncertainty, and the true distribution of points bends into a **banana**. Its mean is pulled *inside* the arc, because $E[\cos b] = \cos b_0\,e^{-\sigma_b^2/2} < \cos b_0$.

Three answers for its mean and covariance:

| Bearing σ | Exact mean $x$ | EKF: mean error | EKF: $\sigma_x$ ratio | EKF: points in its 2σ ellipse | UKF: mean error | UKF: $\sigma_x$ ratio | UKF: in 2σ |
|---|---|---|---|---|---|---|---|
| 5° | 9.962 m | +0.038 m | 0.88 | 83.1 % | +0.000 m | 1.11 | 89.8 % |
| 15° | 9.663 m | +0.337 m | 0.21 | 50.7 % | +0.000 m | 1.42 | 91.8 % |
| 30° | 8.719 m | +1.281 m | 0.06 | 27.9 % | +0.002 m | 1.51 | 91.8 % |
| 45° | 7.346 m | +2.654 m | 0.03 | 19.1 % | +0.017 m | 1.62 | 91.6 % |

A correct Gaussian's 2σ ellipse holds 86.5 % of the points. The "ratio" columns compare each answer's $\sigma_x$ to the true one.

The linearised mean sits on the arc, where no sample is: 2.65 m off at 45°. Its $\sigma_x$ is 30× too small, so its ellipse is a thin vertical sliver that misses 81 % of the samples. The unscented mean is right to within 2 cm. Its covariance errs on the side of caution, which is the safe direction for a filter.

## 4. The unscented transform

Rather than approximate the *function*, approximate the *distribution*. For an $n$-dimensional Gaussian, pick $2n + 1$ **sigma points** that have exactly its mean and covariance:

$$\lambda = \alpha^2(n + \kappa) - n, \qquad L = \operatorname{chol}\big((n + \lambda)P\big),$$

$$\mathcal X_0 = x, \qquad \mathcal X_i = x + L_{:,i}, \qquad \mathcal X_{n+i} = x - L_{:,i},$$

with weights

$$W^m_0 = \frac{\lambda}{n + \lambda}, \qquad W^c_0 = W^m_0 + 1 - \alpha^2 + \beta, \qquad W^m_i = W^c_i = \frac{1}{2(n + \lambda)}.$$

Push each point through the real function, $\mathcal Y_i = g(\mathcal X_i)$, and read off

$$\hat y = \sum W^m_i\,\mathcal Y_i, \qquad P_y = \sum W^c_i\,(\mathcal Y_i - \hat y)(\mathcal Y_i - \hat y)^\top.$$

This is exact for linear $g$, and correct to second order for any smooth $g$, against the EKF's first. It needs no derivatives at all.

The parameters: $\alpha$ sets the spread, $\kappa$ adds a little extra spread, and $\beta = 2$ is optimal for Gaussians. This lesson uses $\alpha = 1$, $\kappa = 0$ for the 3-state filter, so $\lambda = 0$ and $W_0^m = 0$. The banana above used $\kappa = 1$, i.e. $n + \kappa = 3$, the classic choice. Smaller $\alpha$ (say $10^{-3}$) keeps the points close to the mean but makes $W_0$ large and negative, which can hurt numerically.

**Angles need care.** A mean of angles is not their arithmetic mean: $\pi - 0.1$ and $-\pi + 0.1$ average to $\pm\pi$, not to 0. Average the angle components as $\operatorname{atan2}\big(\sum W_i \sin\phi_i, \sum W_i\cos\phi_i\big)$, and wrap every angle residual before it enters a covariance.

## 5. The unscented Kalman filter

**Predict:** sigma points of $(x, P)$, each pushed through $f(\cdot, u)$; their unscented mean and covariance, plus $F_u M F_u^\top$ for the odometry noise. (Alternatively, augment the state with the control noise and push $(x, u)$ sigma points together. That avoids even $F_u$.)

**Update:** sigma points of $(\bar x, \bar P)$, each pushed through $h$, giving $\hat z$ and $S = P_{zz} + R$, plus the cross-covariance

$$P_{xz} = \sum W^c_i\,(\mathcal X_i - \bar x)(\mathcal Z_i - \hat z)^\top, \qquad K = P_{xz}S^{-1}, \qquad x = \bar x + K(z - \hat z), \qquad P = \bar P - KSK^\top.$$

$P_{xz}$ takes the place of $\bar P H^\top$, which is all the EKF ever used $H$ for.

### The two, side by side

The simulation runs both. The robot circles 6 m from the centre among five landmarks for 60 s. Odometry noise is σ 0.1 m/s and 0.05 rad/s at 10 Hz. Range-bearing readings (σ 0.1 m and 2°) of every landmark within 12 m arrive at 2 Hz. Over 20 runs:

| Estimator | RMS position | RMS heading | Mean NEES (3 states) |
|---|---|---|---|
| Dead reckoning | 0.860 m | 4.41° | |
| EKF | 0.054 m | 0.86° | 3.01 |
| UKF | 0.054 m | 0.86° | 3.01 |

Identical, and both consistent (NEES 3). With landmarks a few metres away, 2° bearings and a well-known heading, the models are nearly linear across the belief and linearisation costs nothing. This is the usual situation, and the reason the EKF has been the workhorse for decades.

### Where they differ: a large initial uncertainty

Now a harder problem: the car's heading is unknown at start-up, and the only sensor is GPS (σ 0.5 m at 1 Hz). It drives at 2 m/s, and the filter must work out the heading from how the position fixes move. With heading uncertainty σ, $\cos\theta$ is very nonlinear across the belief. Over 40 runs:

| Heading σ at start | Filter | Median NEES, first 10 s | Median NEES, 10–30 s | Mean heading error 5–15 s | Runs > 5° off at 30 s |
|---|---|---|---|---|---|
| 10° | EKF | 3.2 | 2.5 | 1.6° | 0 % |
| 10° | UKF | 3.2 | 2.5 | 1.6° | 0 % |
| 60° | EKF | 4.4 | 2.8 | 2.0° | 0 % |
| 60° | UKF | 4.0 | 2.6 | 1.9° | 0 % |
| 120° | EKF | 7.3 | 4.0 | 7.4° | 10 % |
| 120° | UKF | 4.2 | 2.9 | 3.8° | 5 % |

At 10°, no difference. At 120°, the EKF is overconfident for its first 25 s (NEES 7, more than twice what it should be) and its heading error is twice the UKF's. Both still fail in a few runs, because no Gaussian can represent "the heading is somewhere around the whole circle". That belief needs Lesson 9.5's particle filter, or a bank of filters started at several headings.

So the UKF is the better default when the belief is wide relative to the model's curvature. The EKF is a cheaper choice when it isn't, which, once a filter has converged, is most of the time.

## 6. The classic bugs

Both bugs below compile, run and produce a plausible-looking trajectory for a while. Over 10 runs of the localisation:

| EKF | RMS position | Mean NEES | Runs lost (> 1 m off at the end) |
|---|---|---|---|
| Correct | 0.055 m | 2.5 | 0 of 10 |
| Bearing innovation not wrapped | 0.927 m | 287.4 | 2 of 10 |
| $\partial\,\text{bearing}/\partial\theta = +1$ instead of $-1$ | 8.011 m | 106 850 | 10 of 10 |

**The unwrapped innovation.** When a landmark is behind the robot, its predicted bearing can be $+179°$ and the measurement $-179°$. Unwrapped, the innovation is $-358°$ where it should be $+2°$, and one update throws the heading away. In the simulation this happens only on the parts of the circle where a landmark sits behind, so the error jumps up there and recovers in between.

**The wrong sign.** It looks innocent, but it tells the filter that turning left moves a landmark's bearing left. Every heading correction then goes the wrong way. A numerical Jacobian check catches it at once: the largest difference between $H$ and its numerical version is $8 \times 10^{-11}$ for the correct one and 2.00 with the bug.

### Cost

One predict plus one update takes 76 µs for the EKF and 248 µs for the UKF here (in Python, so the absolute numbers matter less than the ratio of about 3×). The UKF needs $2n + 1 = 7$ calls to each model, plus a Cholesky factorisation; the EKF needs Jacobians, which someone has to derive, code and check. For a 15-state navigation filter at 200 Hz, either is easy on a modern CPU.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Nonlinear Lab](tool.html) (works on the course website). **Banana**: a range-bearing reading turned into $x$-$y$; drag the bearing and range σ and watch the samples bend away from the EKF's ellipse while the UKF's sigma points follow them. **Localisation**: a robot circling among landmarks you can drag, with the EKF and UKF side by side, their covariance ellipses, and the bugs from §6 to switch on. **Alignment**: GPS-only heading alignment from an unknown start, with the EKF's and UKF's heading estimates and 2σ fans, and their NEES.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Bearing innovation (or heading) not wrapped | Sudden jumps of the heading, often near ±180° | Wrap every angle difference, every time |
| A sign or term wrong in a Jacobian | The filter runs, then drifts or diverges | Check every Jacobian against central differences |
| Averaging angles arithmetically in a UKF | A mean of 0 when the sigma points straddle ±180° | Use the circular mean, and wrap the residuals |
| Starting the EKF with a large uncertainty in a nonlinear state | Overconfidence, slow or false convergence | Use a UKF, a better initial guess, or several filters / particles |
| Evaluating $H$ at the predicted state, then updating several times with it | Errors when many measurements arrive at once | Recompute $H$ after each sequential update |
| Cholesky failing in the UKF | $P$ has gone non-positive-definite through rounding | Symmetrise $P$ after each step; add a tiny jitter if needed |

---

## Check your understanding

<details>
<summary>1. Why does the EKF use f(x, u) for the mean but F_x for the covariance?</summary>

The mean can go through the real model, so it does. A covariance can only be propagated in closed form through a linear map, so for that the EKF uses the model's best local linear approximation, its Jacobian.

</details>

<details>
<summary>2. A landmark is 10 m away. How much does a 1 cm error in the robot's y position change its bearing, if the landmark is straight ahead along x?</summary>

The bearing row of $H$ gives $\partial b/\partial y = -\delta_x/q = -10/100 = -0.1$ rad/m, so 1 cm changes the bearing by 0.001 rad, about 0.06°. Distant landmarks constrain the heading well but the position poorly through their bearings.

</details>

<details>
<summary>3. How many sigma points does a 15-state UKF use, and how do they compare with the EKF's cost?</summary>

$2 \times 15 + 1 = 31$ points, so 31 evaluations of each model per step, plus a 15×15 Cholesky. The EKF evaluates each model once, plus its Jacobian. If the Jacobian is cheap, the EKF is several times faster; if it would have to be computed numerically, they are about even.

</details>

<details>
<summary>4. In the banana, why is the unscented mean right but the linearised mean on the arc?</summary>

The linearised mean is $g(\bar x)$: the function at the mean. But the mean of a curved function is not the function at the mean. The sigma points sit at ±1.7σ of bearing, on the curve itself, and their weighted average falls inside the arc, where the true mean is.

</details>

<details>
<summary>5. Both filters sometimes fail to align a heading that starts with σ 120°. Why can no Kalman-type filter fix this?</summary>

The true belief at the start is spread around the whole circle, and after the first fixes it may have several separate modes. A Gaussian has a single peak and an elliptical shape; it cannot represent that. A particle filter (Lesson 9.5) or a bank of Gaussians can.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/09-state-estimation/04-ekf-ukf/sim/ekf_ukf_sim.py
```

It prints all five acts and animates four panels:

- the banana at bearing σ 45°, with the exact, linearised and unscented ellipses
- an EKF localising among the landmarks, against dead reckoning
- the median NEES of EKF and UKF while aligning a heading from GPS
- the position error with each of the classic bugs

Try:

```bash
# another set of noise for act 2
python modules/09-state-estimation/04-ekf-ukf/sim/ekf_ukf_sim.py --seed 3

# just the numbers
python modules/09-state-estimation/04-ekf-ukf/sim/ekf_ukf_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/09-state-estimation/04-ekf-ukf
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `motion_jacobians` | The motion model's Jacobians |
| 2 | `measurement_jacobian` | The range-bearing Jacobian |
| 3 | `numerical_jacobian` | Checking a Jacobian by central differences |
| 4 | `ekf_predict` | The EKF's prediction |
| 5 | `ekf_update` | The EKF's update, with the bearing wrapped |
| 6 | `sigma_points` | Sigma points and weights |
| 7 | `unscented_transform` | The unscented transform, with circular means |
| 8 | `ukf_update` | The UKF's update |
| 9 | `polar_moments` | The exact banana, for comparison |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- S. Thrun, W. Burgard and D. Fox, *Probabilistic Robotics*, MIT Press, 2005: chapter 3 (EKF and UKF) and chapter 7 (EKF localisation with landmarks).
- S. J. Julier and J. K. Uhlmann, "Unscented filtering and nonlinear estimation", *Proceedings of the IEEE*, 2004.
- E. A. Wan and R. van der Merwe, "The unscented Kalman filter for nonlinear estimation", IEEE AS-SPCC, 2000: the scaled sigma points used here.
- J. Solà, "Quaternion kinematics for the error-state Kalman filter", 2017: the error-state form that 3D navigation filters use.

**Previous:** [9.3 The Kalman filter](../03-kalman-filter/) · **Next:** [9.5 Particle filters](../05-particle-filters/)
