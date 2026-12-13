# 9.1 Sensor models and noise: encoders, IMU, lidar, GPS, camera

Lesson 8.3 showed that dead reckoning drifts. Fixing that means combining several sensors, and that in turn needs each sensor described honestly: not "it measures the heading", but "it measures the heading plus a bias that wanders like this, plus noise this large, and now and then a reading that's nonsense". That description is a **sensor model**, and every estimator in this module (Bayes, Kalman and particle filters) is only as good as the models it's given.

This lesson takes the five sensors a mobile robot is most likely to carry. For each one it builds a model and simulates it, then measures what the model predicts: how the errors grow, average away or fool you.

> **Learning objectives.** By the end of this lesson you can:
> - split a sensor's error into quantisation, white noise, bias and correlated noise, and say which ones averaging removes
> - read a gyro's Allan deviation plot for its angle random walk, bias instability and rate random walk
> - predict how fast an integrated gyro or accelerometer drifts, and fuse the two with a complementary filter
> - write down and use the lidar beam model, and explain why a plain Gaussian fails on real scans
> - predict how stereo depth error grows with distance

---

## 1. The anatomy of a sensor error

Almost every sensor model is a version of

$$z = h(x) + b + \nu.$$

Here $h(x)$ is the **measurement function**: what a perfect sensor would read in state $x$. $b$ is a **bias**, constant or slowly wandering. $\nu$ is the **noise**, which is new at every sample. Four kinds of error turn up again and again:

| Error | Example | Does averaging remove it? |
|-------|---------|---------------------------|
| Quantisation | An encoder that counts whole ticks | Partly: when the signal moves across several ticks, the error behaves like uniform noise of standard deviation $\Delta/\sqrt{12}$ |
| White noise | Thermal noise in a gyro | Yes: averaging $n$ samples divides it by $\sqrt n$ |
| Bias | A gyro that reads 0.25 °/s at rest | No: it has to be calibrated out or estimated |
| Correlated noise | GPS multipath and atmospheric errors | Only over times much longer than the correlation time |

The simplest model for correlated noise is the **first-order Gauss–Markov process**:

$$x_{k+1} = \phi\,x_k + \sigma\sqrt{1 - \phi^2}\;w_k, \qquad \phi = e^{-\Delta t/\tau_c}, \quad w_k \sim \mathcal N(0, 1).$$

It has standard deviation $\sigma$, and samples $j$ steps apart have correlation $\phi^{j}$. It "remembers" over its correlation time $\tau_c$. The standard deviation of the mean of $n$ consecutive samples is

$$\sigma_{\bar x} = \frac{\sigma}{n}\sqrt{n + 2\sum_{k=1}^{n-1}(n - k)\,\phi^k}.$$

With $\phi = 0$ this is the familiar $\sigma/\sqrt n$. With $\phi = 1$ it's $\sigma$ itself: averaging a constant achieves nothing.

## 2. Wheel encoders: quantisation

An encoder with $C$ counts per revolution reports $\lfloor \theta C / 2\pi \rfloor$, so its resolution is $\Delta = 2\pi/C$. Velocity is usually estimated by counting the ticks in each sample period $\Delta t$. The position error at each end of the interval is roughly uniform over one count, so the velocity error is about

$$\sigma_v \approx \frac{\Delta}{\sqrt 6\,\Delta t}.$$

The $\sqrt 6$ comes from the difference of two independent uniform errors. With 2000 counts per revolution ($\Delta = 3.14$ mrad):

| Sample period | Wheel speed | RMS velocity error | Predicted $\Delta/(\sqrt 6\,\Delta t)$ | Delay |
|------|------|------|------|------|
| 1 ms | 0.5 rad/s | 1.10 rad/s | 1.28 rad/s | 0.5 ms |
| 1 ms | 5 rad/s | 1.50 rad/s | 1.28 rad/s | 0.5 ms |
| 10 ms | 0.5 rad/s | 0.119 rad/s | 0.128 rad/s | 5 ms |
| 100 ms | 0.5 rad/s | 0.013 rad/s | 0.013 rad/s | 50 ms |

At 1 kHz the error is *larger than the speed itself*: the wheel moves a sixth of a count per sample, so each estimate is either 0 or 3.14 rad/s. The prediction is also only rough there, because the ticks are no longer random relative to the samples. Sampling slower trades noise for delay, and that delay matters inside a control loop (Lesson 6.2). At low speeds, real drives instead time the interval *between* ticks, or use an observer.

## 3. Gyroscopes and the Allan deviation

A MEMS gyro at rest outputs its bias plus three kinds of random error, each with its own signature over averaging time:

- **Angle random walk** $N$ is white noise on the rate. Integrated, it makes the heading wander as $\sigma_\theta = N\sqrt t$.
- **Bias instability** $B$ is the bias drifting slowly. It sets the best stability you can ever get by averaging.
- **Rate random walk** $K$ is the bias itself random-walking, which wins over long times.

The **Allan deviation** separates them. Cut a long recording at rest into blocks of length $\tau$, average each block, and compute

$$\sigma^2(\tau) = \tfrac12\big\langle(\bar\omega_{k+1} - \bar\omega_k)^2\big\rangle.$$

On a log–log plot, white noise falls with slope $-\tfrac12$ ($\sigma = N/\sqrt\tau$), the bias instability makes a flat floor near $0.664\,B$, and rate random walk rises with slope $+\tfrac12$ ($\sigma = K\sqrt{\tau/3}$).

The simulation records six hours of a gyro with $N = 0.01$ °/s/√Hz, a wandering bias and $K = 10^{-4}$ °/s/√s, then reads the plot:

| | Recovered | Simulated |
|--|--|--|
| Angle random walk $N$ | 0.0099 °/s/√Hz (0.60 °/√h) | 0.0100 |
| Bias instability $B$ | 5.9 °/h, at τ = 120 s | |
| Rate random walk $K$ | 1.2 × 10⁻⁴ °/s/√s | 1.0 × 10⁻⁴ |

$K$ is read from the longest averaging times, where there are only a handful of blocks, so it's only good to about ±30 %. A gyro datasheet quotes the same numbers, and the Allan plot is how you check them on your own unit.

What does this mean for heading? Over 200 runs at rest, with a 0.25 °/s turn-on bias:

| Time | Uncalibrated | After 10 s of calibration at rest | White noise alone, $N\sqrt t$ |
|------|------|------|------|
| 10 s | 2.5° | 0.04° | 0.03° |
| 60 s | 15° | 0.21° | 0.08° |
| 600 s | 150° | 2.2° | 0.24° |

Calibration means averaging the gyro at rest for 10 s at start-up and subtracting that average. It removes almost all the error. What remains after ten minutes is mostly the bias *wandering* since the calibration, not the white noise. That is why heading needs an outside reference sooner or later: a magnetometer, a compass from map matching, or GPS motion.

## 4. Accelerometers: double integration and tilt

An accelerometer measures **specific force**: acceleration minus gravity. At rest it reads $+g$ upward. Integrating it twice for position is the textbook IMU idea, and the numbers show why it fails on its own (bias 0.02 m/s², tilt error 0.5°, noise 150 µg/√Hz):

| Time | From the bias, $\tfrac12 b t^2$ | From the tilt, $\tfrac12 g\sin(0.5°)\,t^2$ | From the noise (simulated / $N_a\sqrt{t^3/3}$) |
|------|------|------|------|
| 1 s | 0.01 m | 0.04 m | 0.001 m / 0.001 m |
| 10 s | 1.0 m | 4.3 m | 0.027 m / 0.027 m |
| 60 s | 36 m | 154 m | 0.39 m / 0.39 m |

The noise is not the problem. The bias and, worse, a tiny tilt error are: half a degree of tilt leaks $g\sin 0.5° = 0.086$ m/s² of gravity into the horizontal. An IMU is excellent for a second or two and useless for a minute, unless something else keeps correcting it.

At rest, though, the gravity reading *is* the tilt:

$$\phi = \operatorname{atan2}(a_y, a_z), \qquad \theta = \operatorname{atan2}\!\big(-a_x, \sqrt{a_y^2 + a_z^2}\big).$$

### Fusing the two: the complementary filter

The gyro is smooth but drifts. The accelerometer's tilt doesn't drift, but it is noisy and corrupted whenever the robot accelerates. Each is good where the other is bad, so blend them:

$$\hat\theta_k = \alpha\,(\hat\theta_{k-1} + \omega_k\,\Delta t) + (1 - \alpha)\,\theta_{acc,k}.$$

This is a high-pass filter on the gyro and a low-pass filter on the accelerometer, with crossover time constant $\tau = \alpha\Delta t/(1 - \alpha)$. A constant gyro bias $b$ leaves a steady error of only $b\tau$.

In the simulation a board swings ±30° for 60 s at 100 Hz. The gyro has a 0.3 °/s bias, and the accelerometer sees 0.5 m/s² of vibration plus eight 3 m/s² shoves:

| Estimate | RMS error | Worst error |
|----------|-----------|-------------|
| Gyro alone (integrated) | 10.4° | 18.0° |
| Accelerometer alone | 4.5° | 22.0° |
| Complementary, α = 0.9 (τ = 0.09 s) | 3.3° | 16.3° |
| Complementary, α = 0.98 (τ = 0.49 s) | 2.4° | 9.5° |
| Complementary, α = 0.995 (τ = 2 s) | **1.4°** | 4.0° |
| Complementary, α = 0.999 (τ = 10 s) | 2.4° | 3.4° |

Too small an α and the shoves come through; too large and the gyro bias does ($b\tau = 3°$ at τ = 10 s). The best τ balances the two. Lesson 9.3's Kalman filter finds that balance automatically, from the noise models.

## 5. GPS: correlated error

A consumer GPS position error is dominated by slowly changing effects: the atmosphere, satellite geometry, multipath. Model it as a Gauss–Markov process (σ = 1.5 m, τ_c = 60 s) plus 0.5 m of white noise, sampled at 1 Hz. Averaging a parked receiver gives:

| Averaging time | RMS error of the average | Predicted (correlated model) | If it were white, σ/√n |
|------|------|------|------|
| 1 s | 1.57 m | 1.58 m | 1.58 m |
| 10 s | 1.46 m | 1.47 m | 0.50 m |
| 60 s | 1.30 m | 1.29 m | 0.20 m |
| 600 s | 0.65 m | 0.64 m | 0.06 m |

Treating GPS noise as white would promise 6 cm after ten minutes. The truth is 65 cm. The same mistake inside a filter makes it overconfident: it believes each new fix is independent information when it mostly repeats the last one. The usual fixes are to inflate the measurement noise, to update less often, or to add the correlated error to the filter's state.

## 6. Lidar: the beam model

A lidar beam doesn't always return the distance to the mapped wall. The **beam model** (Thrun, Burgard and Fox) writes the likelihood of a range $z$, when the map predicts $z^*$, as a mixture of four cases:

$$p(z \mid z^*) = w_{hit}\,p_{hit} + w_{short}\,p_{short} + w_{max}\,p_{max} + w_{rand}\,p_{rand}.$$

- **Hit** $\mathcal N(z; z^*, \sigma_{hit}^2)$, cut to $[0, z_{max}]$ and renormalised: the beam reached the mapped surface.
- **Short** $\lambda e^{-\lambda z}$ on $[0, z^*]$, renormalised: something not in the map (a person, a chair) got in the way.
- **Max**, a point mass at $z_{max}$: no return, from glass, a dark surface or open space.
- **Rand**, uniform on $[0, z_{max})$: crosstalk, reflections and other nonsense.

Why bother? Scoring a pose means multiplying the likelihoods of all its beams. A plain Gaussian gives an outlier beam a likelihood of essentially zero, and the score then gets *bent* to explain it.

The simulation takes a 90-beam scan in a mapped room. Two people are standing there who aren't in the map, 7 beams hit them, 3 return nothing and 2 are random. It then scores poses around the true one:

| Coordinate | Best pose with a plain Gaussian (σ 5 cm) | Best pose with the beam model |
|-----------|------------------------------|---------------------|
| x | 21 cm off | 0 cm |
| y | 14 cm off | 1 cm off |
| heading | 6.4° off | 0.0° |

Twelve bad beams out of 90 are enough to pull a Gaussian scorer 20 cm away. With the mixture they cost only a constant: they're "explained" by the short, max and random cases wherever the robot is. Lesson 9.5's particle filter uses exactly this model.

## 7. Cameras: stereo depth

A stereo pair with focal length $f$ (pixels) and baseline $b$ finds depth from disparity: $Z = fb/d$. A small disparity error $\sigma_d$ becomes

$$\sigma_Z = \Big|\frac{\partial Z}{\partial d}\Big|\,\sigma_d = \frac{Z^2}{f\,b}\,\sigma_d.$$

With $f = 700$ px, $b = 12$ cm and $\sigma_d = 0.25$ px:

| Distance | Simulated RMS error | $Z^2\sigma_d/(fb)$ | Relative |
|------|------|------|------|
| 1 m | 3 mm | 3 mm | 0.3 % |
| 2 m | 12 mm | 12 mm | 0.6 % |
| 5 m | 7.5 cm | 7.4 cm | 1.5 % |
| 10 m | 30 cm | 30 cm | 3.0 % |
| 20 m | 1.21 m | 1.19 m | 6.0 % |

The error *quadruples* each time the distance doubles. Far points are much less trustworthy than near ones, so a filter must weight them that way. The noise is also no longer Gaussian far out: $1/d$ skews it toward long ranges. Lesson 9.4 deals with this kind of nonlinearity. Module 12 covers camera models properly.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Sensor Lab](tool.html) (works on the course website). **Gyro**: simulate a gyro at rest from its noise parameters, watch its Allan deviation form, and see the heading it drifts to with and without calibration. **Tilt fusion**: a swinging board measured by a biased gyro and a shaken accelerometer, with a complementary filter whose α you tune. **Lidar**: drag the robot and the people around a mapped room, then compare how a plain Gaussian and the beam model score poses near the truth.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Treating correlated noise as white | A filter that is confident and wrong, and averaging that doesn't help | Model the correlation time: Gauss–Markov states, or inflated and less frequent updates |
| Never calibrating the gyro bias at start-up | Heading off by degrees within seconds | Average at rest, and keep estimating the bias online |
| Differentiating encoder counts too fast | Velocity jumping between 0 and a large value | Use longer windows, time between ticks, or an observer |
| Taking tilt from the accelerometer while the robot accelerates | Tilt errors during every start and stop | Fuse with the gyro (complementary or Kalman filter) |
| Scoring lidar scans with a plain Gaussian | Localisation pulled away by people and glass | Use the beam model's mixture, or a robust likelihood |
| Giving distant stereo points the same weight as near ones | Far points dominate and distort the estimate | Weight by $1/\sigma_Z^2$, with $\sigma_Z \propto Z^2$ |

---

## Check your understanding

<details>
<summary>1. A 4096-count encoder is sampled at 500 Hz. Roughly what velocity noise do you expect from quantisation?</summary>

$\Delta = 2\pi/4096 = 1.53$ mrad, so $\sigma_v \approx \Delta/(\sqrt6\,\Delta t) = 1.53\times10^{-3}/(2.45 \times 0.002) \approx 0.31$ rad/s, provided the wheel moves several counts per sample. Below that, expect it to jump between whole-count values.

</details>

<details>
<summary>2. A gyro's datasheet gives an angle random walk of 0.3 °/√h. What heading standard deviation does that alone produce after 1 hour, and after 1 minute?</summary>

$\sigma_\theta = N\sqrt t$: 0.3° after one hour, and $0.3\sqrt{1/60} \approx 0.04°$ after one minute. Bias drift usually dominates long before this.

</details>

<details>
<summary>3. On an Allan deviation plot, what slopes tell you about white noise, bias instability and rate random walk?</summary>

A slope of −½ means white rate noise (angle random walk), read at τ = 1 s. A flat bottom means bias instability, at about 0.664 B. A slope of +½ means rate random walk, read at τ = 3 s.

</details>

<details>
<summary>4. A complementary filter runs at 200 Hz with α = 0.99, and the gyro has an uncorrected bias of 0.1 °/s. What steady tilt error results?</summary>

$\tau = \alpha\Delta t/(1 - \alpha) = 0.99 \times 0.005/0.01 = 0.495$ s, so the error is $b\tau \approx 0.05°$.

</details>

<details>
<summary>5. Why does the beam model have a "short" term, and why is it exponential?</summary>

Unmapped obstacles (people, furniture) cut beams short. The chance a beam survives to range $z$ falls as each extra metre offers another chance to be blocked, which gives an exponential. Without this term, one person in front of the robot would dominate the scan's score.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/09-state-estimation/01-sensor-models/sim/sensors_sim.py
```

It prints all six acts and shows four panels:

- the gyro's Allan deviation with its three fitted lines
- the swinging board's tilt from the gyro, the accelerometer and the complementary filter
- the lidar scan in the mapped room
- how a plain Gaussian and the beam model score poses near the truth

Try:

```bash
# another random seed
python modules/09-state-estimation/01-sensor-models/sim/sensors_sim.py --seed 3

# just the numbers
python modules/09-state-estimation/01-sensor-models/sim/sensors_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/09-state-estimation/01-sensor-models
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `encoder_velocity` | Velocity from quantised counts |
| 2 | `gauss_markov` | Simulating correlated noise |
| 3 | `mean_std_correlated` | How far averaging helps |
| 4 | `allan_deviation` | The Allan deviation of a rate signal |
| 5 | `allan_params` | Reading N, B and K off the plot |
| 6 | `accel_tilt` | Roll and pitch from gravity |
| 7 | `complementary_step` | Fusing gyro and accelerometer |
| 8 | `beam_model` | The lidar beam model's four cases |
| 9 | `scan_log_likelihood` | Scoring a whole scan |
| 10 | `stereo_depth_sigma` | Stereo depth error |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- S. Thrun, W. Burgard and D. Fox, *Probabilistic Robotics*, MIT Press, 2005: chapter 6 (measurement models, including the beam model).
- IEEE Std 952-1997, *IEEE Standard Specification Format Guide and Test Procedure for Single-Axis Interferometric Fiber Optic Gyros*: Annex C defines the Allan variance method.
- N. El-Sheimy, H. Hou and X. Niu, "Analysis and modeling of inertial sensors using Allan variance", *IEEE Transactions on Instrumentation and Measurement*, 2008.
- P. D. Groves, *Principles of GNSS, Inertial, and Multisensor Integrated Navigation Systems*, 2nd ed., Artech House, 2013.

**Previous:** [8.4 Path following: pure pursuit and Stanley](../../08-mobile-kinematics/04-path-following/) · **Next:** [9.2 Probability review and the Bayes filter](../02-bayes-filter/)
