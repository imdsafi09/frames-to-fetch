# 8.3 Odometry and dead reckoning (and why it drifts)

A robot that wants to know where it is can count. Encoders on its wheels report how far each one turned, and integrating the motion they imply gives a pose estimate, updated hundreds of times a second at almost no cost. This is **odometry**. More generally, estimating position by integrating measured motion from a known start is **dead reckoning**: ships did it for centuries with a log line, a compass and a clock.

Odometry is in every wheeled robot, and every one of them gets lost if it relies on odometry alone. This lesson builds odometry from encoder ticks and looks at its two kinds of error. **Systematic** errors come from wrong parameters, and calibration removes most of them. **Random** errors come from the floor and the wheels, and no calibration can remove them. The lesson shows how the random part grows, how to predict its size, where that prediction breaks, and how a gyro helps when a wheel slips.

> **Learning objectives.** By the end of this lesson you can:
> - turn encoder ticks into a pose estimate, step by step
> - explain how unequal wheel radii and a wrong track width each distort odometry, and calibrate both from two simple tests
> - propagate wheel noise into a pose covariance, and say why sideways error grows faster than distance
> - recognise when the linearised covariance stops describing the real uncertainty
> - combine wheel odometry with a gyro so that each covers the other's weakness

---

## 1. From ticks to a pose

An encoder counts **ticks**: $N$ per wheel revolution. A wheel of radius $r$ that counted $\Delta n$ ticks rolled

$$s = \frac{2\pi r\,\Delta n}{N}.$$

From the two wheels' distances $s_L$ and $s_R$ over one reading interval, Lesson 8.1 gives the motion of the robot:

$$\Delta s = \frac{s_R + s_L}{2}, \qquad \Delta\theta = \frac{s_R - s_L}{b},$$

and the pose update uses the heading halfway through the step:

$$x' = x + \Delta s\cos\!\Big(\theta + \frac{\Delta\theta}{2}\Big), \quad y' = y + \Delta s\sin\!\Big(\theta + \frac{\Delta\theta}{2}\Big), \quad \theta' = \theta + \Delta\theta.$$

That's all of odometry. The simulation's robot has 50 mm wheels, a 300 mm track and 2000 ticks per revolution, so one tick is 0.157 mm of travel, or 0.030° of heading from one wheel. Resolution is rarely the problem. The problem is that the numbers $r_L$, $r_R$ and $b$ in these formulas are never quite right, and that wheels don't always roll the way the formulas assume.

## 2. Systematic errors and calibration

The simulation's robot is specified with 50.0 mm wheels and a 300 mm track. Its real left wheel is 49.9 mm, its right 50.2 mm (tyre wear or an uneven load is enough), and its effective track is 305 mm (wide tyres don't touch the floor at one point). These are errors of 0.2 %, 0.4 % and 1.7 %. The robot drives a perfect 4 m square, and odometry with the specified parameters reports:

| Direction | Position error at the end | Heading error |
|-----------|---------------------------|---------------|
| Counter-clockwise | 642 mm | −12.7° |
| Clockwise | 1117 mm | −23.9° |

Errors of a fraction of a percent produce a metre of error in 16 m of driving. The two directions also differ, and that difference is the key to separating the two causes:

- **Unequal radii** make every straight leg look curved. The right wheel is larger, so it rolls further per tick, and the odometry, assuming equal wheels, believes the robot veered right: −4.6° per 4 m leg, **whichever way the square is driven**.
- **A wrong track width** scales every turn. The real track is wider, so the odometry over-counts each turn by about 1.6 %, **in the direction of the turn**. That's +5.6° over a counter-clockwise lap and −5.6° over a clockwise one.

Clockwise, the two add (−18.3° − 5.6°); counter-clockwise, they partly cancel (−18.3° + 5.6°). Borenstein and Feng's **UMBmark** procedure uses exactly this. Drive a square both ways several times, measure the end points, and the two error types can be separated and corrected.

A simpler pair of tests, used in exercise 5, recovers all three parameters at once:

1. **Drive straight** for a measured distance $D$ (here 5 m, measured to ±2 mm) and note the small heading change $\Delta\theta$ (±0.1°). The arc length is $S = D\,\frac{\Delta\theta/2}{\sin(\Delta\theta/2)}$, and with wheel angles $\varphi = 2\pi\,\Delta n / N$:
   $$r_L\varphi_L + r_R\varphi_R = 2S, \qquad r_R\varphi_R - r_L\varphi_L = b\,\Delta\theta.$$
2. **Spin in place** an exact number of turns (here 5) with wheel angles $\psi$:
   $$r_R\psi_R - r_L\psi_L = 2\pi \cdot \text{turns} \cdot b.$$

The unknowns $r_L$, $r_R$ and $b$ appear linearly, so it's a 3×3 linear system:

| | Specification | Calibrated | True |
|---|---|---|---|
| Left radius | 50.00 mm | 49.92 mm | 49.90 mm |
| Right radius | 50.00 mm | 50.22 mm | 50.20 mm |
| Track width | 300.00 mm | 305.17 mm | 305.00 mm |

With these, the square errors drop from 642 mm to **4.4 mm** counter-clockwise and from 1117 mm to **9.4 mm** clockwise. Calibration is the cheapest accuracy a mobile robot can get. Redo it when the tyres or the load change.

## 3. Random errors and how they grow

After calibration, what remains is random. Floors are uneven, tyres compress and creep, and grit and seams make wheels skip. A common model gives each wheel's distance an independent error whose variance grows with the distance rolled: $\sigma_s^2 = k\,|s|$. The simulation uses $k = 2 \times 10^{-6}$ m, a standard deviation of 1.4 mm per metre per wheel, which is a good robot on a good floor.

To predict the resulting pose uncertainty, linearise the update of Section 1 and propagate a covariance $P$ over $(x, y, \theta)$, step by step:

$$P' = F_p\,P\,F_p^\mathsf{T} + F_s\,Q\,F_s^\mathsf{T}, \qquad Q = \operatorname{diag}(k|s_L|,\ k|s_R|),$$

where $F_p$ and $F_s$ are the Jacobians of the update with respect to the pose and the wheel distances (exercise 6 writes them out). This is the prediction step of the Kalman filter in Module 9. Checked against 3000 Monte Carlo runs of a straight 20 m drive:

| Distance | σ along (propagated / MC) | σ sideways | σ heading | Inside the 2σ ellipse |
|----------|------------------------|------------|-----------|---------------------|
| 1 m | 1.0 / 1.0 mm | 3.8 / 3.8 mm | 0.38 / 0.38° | 86.7 % |
| 2 m | 1.4 / 1.4 mm | 10.9 / 11.0 mm | 0.54 / 0.55° | 86.3 % |
| 5 m | 2.2 / 2.2 mm | 43.0 / 43.6 mm | 0.85 / 0.85° | 86.0 % |
| 10 m | 3.2 / 3.4 mm | 121.7 / 121.9 mm | 1.21 / 1.19° | 84.5 % |
| 20 m | 4.5 / 6.7 mm | 344.3 / 337.2 mm | 1.71 / 1.68° | 74.9 % |

The errors grow at different rates:

- **Along the path**, the errors simply add up, so σ grows as $\sqrt d$.
- **Heading** also adds up independent errors, so it too grows as $\sqrt d$. The heading error after 10 m is about 1.2°.
- **Sideways**, every heading error is *carried forward* and integrated into position. A heading error that grows as $\sqrt d$, integrated over $d$, grows as $d^{1.5}$: roughly $\sigma_y \approx d\,\sigma_\theta(d)/\sqrt 3$.

So from 2 m to 20 m, the along error grows 3.2 times and the sideways error 32 times. **Heading is what loses a robot.** A 1° heading error puts it 17 mm off course for every metre it drives. That's why so much effort goes into heading: careful track-width calibration, gyros, compasses and landmarks.

## 4. The banana: where the ellipse fails

A Gaussian's 2σ ellipse should contain 86.5 % of the samples. At 1 m it holds 86.7 %. At 20 m it holds only 74.9 %, even though each σ is still predicted well. The reason is the *shape* of the cloud. A robot whose heading drifted to one side and back drove a slightly curved path, so it ended up a little *short* of where a straight run would have taken it, as well as to the side. The true positions lie on an arc, a **banana**. The linearised ellipse is straight: here it is 344 mm wide but only 4.5 mm deep, so even a 4 mm bend leaves points outside. More noise makes it far worse:

| Noise $k$ | σ heading after 20 m | Mean of the true positions, behind the estimate | Inside the 2σ ellipse |
|-----------|---------------------|-----------------------------------------------|---------------------|
| 2 × 10⁻⁶ m | 1.7° | 4.3 mm | 74.2 % |
| 2 × 10⁻⁵ m | 5.4° | 43.5 mm | 48.5 % |
| 2 × 10⁻⁴ m | 17.1° | 432 mm | 17.5 % |
| 1 × 10⁻³ m | 38.2° | 2.04 m | 4.4 % |

Linearisation assumes $\cos\theta \approx 1$ and $\sin\theta \approx \theta$ over the spread of heading errors. Once that spread reaches several degrees, the assumption fails, and a covariance can no longer describe where the robot is. This is the gap that the unscented Kalman filter and the particle filter fill in Module 9. A particle filter simply keeps the banana.

## 5. Slip, and a second opinion from a gyro

Random noise is one thing. A **wheel slipping**, on a wet patch, a cable or a ramp edge, is another: the wheel turns but the robot doesn't move to match. In the simulation, the right wheel spins 40 % faster than it rolls for 1.5 s of a 60 s route. Odometry believes the robot turned left by 34° that it never turned, and everything after that is wrong.

A **gyro** measures the turn rate directly, independent of the wheels, so it can't be fooled by slip. But a gyro has its own weakness: a **bias**. A small constant offset, integrated, becomes a heading drift that grows without limit. The simulation's gyro has a bias of 0.057°/s, which is 34° in ten minutes. Each sensor fails where the other is strong. **Gyrodometry** (Borenstein and Feng) uses the wheels' heading change normally and switches to the gyro's for any step where the two disagree by more than a threshold, because that is where a wheel has slipped. Mean end errors over 100 runs:

| Method | Mean end error | Worst heading error |
|--------|----------------|---------------------|
| Wheels only | 4242 mm | 33.5° |
| Gyro heading only (wheels for distance) | 401 mm | 4.3° |
| Gyrodometry | **182 mm** | 4.2° |

The gyro alone avoids the slip but drifts with its bias, and the combination beats both. But nothing here *stops* the growth. Every one of these estimates is still integrating relative measurements, so its error grows with distance and time. Only **absolute** measurements bound it: landmarks, beacons, GPS or a map. Combining those with odometry in a principled way is state estimation, the subject of Module 9.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Odometry Lab](tool.html) (works on the course website). **Calibrate**: give the real robot wrong wheel radii and track width, drive the square both ways, and watch the two error types add in one direction and cancel in the other. Then calibrate. **Uncertainty**: drive with noisy wheels and watch the propagated ellipse grow along a path, against a cloud of Monte Carlo robots that turns into a banana as the noise rises. **Slip**: put a slippery patch on the route and compare wheels, gyro and gyrodometry, with the gyro bias and slip size under your control.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Using the datasheet wheel radius and track width | Errors of metres over tens of metres, different clockwise and counter-clockwise | Calibrate: straight run and spins, or UMBmark |
| Calibrating on one floor and running on another | The error comes back | Recalibrate when the tyres, load or floor change |
| Testing odometry only by driving out and back | Systematic errors cancel on the way back and look small | Drive squares in both directions |
| Treating the covariance as the truth for long dead-reckoning runs | Filters become overconfident and reject good measurements | Bound the drift with absolute measurements, or use a non-linear filter |
| Integrating a gyro without estimating its bias | Heading drifts steadily, even standing still | Estimate the bias at rest, and keep estimating it |
| Assuming a slipping wheel is just more noise | A single large, sudden heading jump | Detect it, for example from wheel–gyro disagreement |

---

## Check your understanding

<details>
<summary>1. An encoder has 1024 lines read in quadrature (4 ticks per line) on a wheel of radius 40 mm. How far does the wheel roll per tick?</summary>

$N = 4096$ ticks per revolution, so $2\pi \times 40/4096 = 0.061$ mm per tick.

</details>

<details>
<summary>2. The robot spins exactly one full turn, but odometry reports 370°. Is the specified track width too small or too large, and what should it be if the spec says 300 mm?</summary>

Odometry computes $\Delta\theta = (s_R - s_L)/b$, so it over-counts when $b$ is too small. The real track is $300 \times 370/360 = 308$ mm.

</details>

<details>
<summary>3. After 10 m of straight driving, a robot's random heading error has a standard deviation of 1.2°. Roughly how large is its sideways position error?</summary>

$\sigma_y \approx d\,\sigma_\theta/\sqrt 3 = 10 \times 0.021/1.73 \approx 0.12$ m. The heading error built up gradually, so on average it acted over only part of the distance. A 1.2° error present from the start would give $10 \times 0.021 = 0.21$ m.

</details>

<details>
<summary>4. Why does the linearised 2σ ellipse fail after a long run, even though the propagated standard deviations are close to the Monte Carlo ones?</summary>

The cloud of true positions curves: a robot whose heading wandered ended up both to the side *and* short. The covariance describes an ellipse, which can't curve, so it covers the spread in each direction but not the shape. It needs $\cos\theta \approx 1$ over the heading spread, which fails once that spread is several degrees.

</details>

<details>
<summary>5. Why is gyrodometry better than both the wheels alone and the gyro alone?</summary>

The wheels give an unbiased heading but are fooled by slip. The gyro ignores slip but drifts with its bias. Using the wheels except where they disagree sharply with the gyro takes the gyro's heading only for the few slipping steps, so it gets the slip immunity without integrating the bias for long.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/08-mobile-kinematics/03-odometry/sim/odometry_sim.py
```

It prints all five acts and animates four panels:

- the square as odometry sees it, before and after calibration
- the banana-shaped cloud of true positions against the linearised ellipse
- the along and sideways errors against distance, propagated and by Monte Carlo
- the slippery route, with wheels, gyro and gyrodometry

Try:

```bash
# a rougher floor
python modules/08-mobile-kinematics/03-odometry/sim/odometry_sim.py --noise 2e-5

# just the numbers
python modules/08-mobile-kinematics/03-odometry/sim/odometry_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/08-mobile-kinematics/03-odometry
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `ticks_to_distance` | Encoder ticks to wheel distance |
| 2 | `wheel_increments` | Wheel distances to forward motion and turn |
| 3 | `odometry_update` | The midpoint pose update |
| 4 | `dead_reckon` | A pose history from encoder counts |
| 5 | `calibrate` | Radii and track width from a straight run and spins |
| 6 | `propagate_cov` | Wheel noise to pose covariance |
| 7 | `error_ellipse` | The ellipse of a position covariance |
| 8 | `mc_endpoints` | Monte Carlo of where the robot really is |
| 9 | `gyrodometry_step` | Wheels and a gyro together |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- J. Borenstein and L. Feng, "Measurement and correction of systematic odometry errors in mobile robots", *IEEE Transactions on Robotics and Automation*, 1996: the UMBmark test.
- J. Borenstein and L. Feng, "Gyrodometry: a new method for combining data from gyros and odometry in mobile robots", *IEEE International Conference on Robotics and Automation*, 1996.
- R. Siegwart, I. R. Nourbakhsh and D. Scaramuzza, *Introduction to Autonomous Mobile Robots*, MIT Press: Chapter 5, on odometric position estimation and its error model.
- S. Thrun, W. Burgard and D. Fox, *Probabilistic Robotics*, MIT Press: Chapter 5, on odometry motion models and the banana-shaped distributions they produce.

**Previous:** [8.2 Car-like (Ackermann / bicycle) model](../02-car-like/) · **Next:** [8.4 Path following: pure pursuit and Stanley](../04-path-following/)
