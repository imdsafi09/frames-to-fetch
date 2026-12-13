# 8.4 Path following: pure pursuit and Stanley

A planner hands the vehicle a path: a line on the map from here to the goal. Something must turn that line into steering commands, many times a second, while the vehicle moves, the steering lags and the position estimate jitters. That is **path following**, and two controllers dominate it.

**Pure pursuit** steers the rear axle along an arc toward a point a fixed distance ahead on the path. **Stanley** steers the front wheels to line up with the path and to cancel the sideways error at the front axle. Stanley was the controller of the Stanford car that won the 2005 DARPA Grand Challenge. Both are a few lines of geometry, both are used on real vehicles today, and each has one main tuning knob. This lesson derives both, measures them on a test course, and shows what limits them: corners, noise, speed and a steering actuator that can't respond instantly.

> **Learning objectives.** By the end of this lesson you can:
> - measure a vehicle's position relative to a path: the nearest point, the signed cross-track error and the heading error
> - derive and implement pure pursuit, and choose its lookahead distance for a given speed and steering system
> - derive and implement the Stanley controller, and predict how fast it closes an error
> - explain why lookahead should grow with speed, and why steering lag sets a lower limit on it
> - compare the two controllers on tracking error and steering effort

---

## 1. Where am I relative to the path?

Store the path as a polyline, points $P_0, \dots, P_N$, with **arc length** $s$ along it. For the vehicle's reference point $q$, project onto each segment $P_i \to P_{i+1}$ (direction $d$) at fraction

$$t = \operatorname{clip}\!\Big(\frac{(q - P_i)\cdot d}{|d|^2},\ 0,\ 1\Big),$$

and keep the nearest of these foot points. Two errors describe how the vehicle sits relative to the path, where $\psi$ is the path's direction at the foot point $f$:

$$e = -(q_x - f_x)\sin\psi + (q_y - f_y)\cos\psi \quad\text{(cross-track error, positive to the left)}, \qquad \theta_e = \theta - \psi \quad\text{(heading error)}.$$

In a real controller, search only near the previous nearest point. That is faster, and on a path that crosses itself or doubles back, it stops the vehicle from jumping to the wrong part of the path.

The simulation's car is Lesson 8.2's bicycle: a 2.7 m wheelbase and ±35° of lock. Its steering actuator is realistic, with a 0.15 s lag and at most 0.6 rad/s. It follows a 219 m course:

- a straight
- a 90° left curve of radius 25 m
- a straight
- a 3.5 m lane change
- a 90° right curve
- a final straight

At 10 m/s the curves need 4 m/s² of sideways acceleration, the comfortable limit of Lesson 8.2. Acts 1–3 add a little localisation noise to the pose the controller sees: σ = 3 cm in position and 0.3° in heading, at every 100 Hz step, which is good GNSS/IMU fusion.

## 2. Pure pursuit

Pick the **goal point** $g$ on the path a **lookahead distance** $L_d$ ahead of the rear axle's nearest point. Draw the circular arc that leaves the rear axle along its current heading and passes through $g$. If $g$ is at distance $d$ and bearing $\alpha$ from the heading, simple geometry gives that arc's curvature, and Lesson 8.2 gives the steering angle that drives it:

$$\kappa = \frac{2\sin\alpha}{d}, \qquad \delta = \arctan(L\kappa) = \arctan\frac{2L\sin\alpha}{d}.$$

The car never reaches the goal point. It moves on, and so does the goal: hence the name, after the way a pursuer chases a moving target. On a circle, the arc through the goal point *is* the path, so pure pursuit asks for exactly the right curvature. Its errors come from changes in curvature, because it sees a corner $L_d$ early and starts turning before the corner begins.

### The lookahead trade-off

At 10 m/s, with noise:

| Lookahead $L_d$ | Worst $\lvert e\rvert$ | Where | RMS $e$ | Steering activity (RMS rate) |
|-----|-----|-----|-----|-----|
| 1.5 m | leaves the road after 53 m | | | |
| 2.5 m | 0.040 m | left curve | 0.013 m | 12.9°/s |
| 4 m | 0.036 m | left curve | 0.012 m | 6.6°/s |
| 6 m | 0.091 m | left curve | 0.027 m | 4.6°/s |
| 10 m | 0.304 m | left curve | 0.136 m | 3.5°/s |
| 20 m | 1.512 m | right curve | 0.924 m | 3.0°/s |

A **long** lookahead is smooth and calm, but it cuts every corner: 1.5 m inside the curve with 20 m. A **short** one hugs the path but reacts to every centimetre of noise. It saws at the steering wheel (12.9°/s at 2.5 m), and at 1.5 m the car weaves out of control. The best region here is around 4 m.

### Why pure pursuit is stable, and what makes it unstable

Linearise about a straight path. With small $e$ and $\theta_e$, the goal point sits at $-(e + L_d\theta_e)$ to the side of the car, so $\kappa \approx -2(e + L_d\theta_e)/L_d^2$. With $\dot e = v\theta_e$ and $\dot\theta_e = v\kappa$:

$$\ddot e + \frac{2v}{L_d}\,\dot e + \frac{2v^2}{L_d^2}\,e = 0, \qquad \omega_n = \frac{\sqrt 2\,v}{L_d}, \qquad \zeta = \frac{1}{\sqrt 2} = 0.707.$$

The damping ratio is 0.707 *whatever the lookahead and speed*, a textbook-perfect second-order response with 4.3 % overshoot. Only the speed of the response changes. Its time scale is $L_d/v$, the **lookahead time**. The simulation confirms the 4.3 % with ideal steering, for every lookahead from 2 m to 10 m.

Real steering lags, and a lag $\tau$ only matters when it is comparable to the lookahead time. At 10 m/s, from a 0.5 m offset:

| Lookahead | Ideal steering | Lag 0.15 s | Lag 0.4 s |
|-----------|---------------|-----------|-----------|
| 2 m | 4.2 % | **unstable** | **unstable** |
| 4 m | 4.3 % | 14.6 % | **unstable** |
| 6 m | 4.3 % | 7.7 % | 34.9 % |
| 10 m | 4.3 % | 4.9 % | 17.3 % |

The lagged runs also have the 0.6 rad/s rate limit. As a rule of thumb, keep the lookahead time $L_d/v$ well above the steering lag, at least two to three times $\tau$.

### Speed

The lookahead *time* is what sets the dynamics, so the natural choice is a lookahead that grows with speed: $L_d = \max(L_{min},\ t_{la}\,v)$. With noise:

| Speed | Fixed 2.5 m: worst $\lvert e\rvert$, steering activity | $L_d = \max(2.5\text{ m}, 0.5\text{ s} \times v)$: worst $\lvert e\rvert$, steering activity |
|------|------|------|
| 3 m/s | 0.020 m, 11.1°/s | 2.5 m: 0.020 m, 11.1°/s |
| 6 m/s | 0.023 m, 11.5°/s | 3 m: 0.029 m, 8.6°/s |
| 10 m/s | 0.040 m, 12.9°/s | 5 m: 0.060 m, 5.3°/s |
| 14 m/s | **leaves the road** | 7 m: 0.107 m, 5.1°/s |

The fixed lookahead tracks slightly better while it works, and then fails abruptly at speed. The scaled one gives up a few centimetres to keep the steering calm and the system stable at every speed. Nearly every real pure-pursuit implementation scales its lookahead with speed.

## 3. The Stanley controller

Stanley takes the **front axle** as its reference point and combines two terms:

$$\delta = -\theta_e - \arctan\frac{k\,e}{k_{soft} + v}.$$

The first term turns the front wheels parallel to the path. The second steers them toward it, at an angle that grows with the error. Dividing by speed keeps the approach angle sensible at any speed, and $k_{soft}$ (here 1 m/s) prevents a division by zero at a standstill.

Why the front axle? Because steering acts on it directly. The front wheels roll in the direction $\theta + \delta$, so the front axle's sideways velocity relative to the path is $v\sin(\theta_e + \delta)$. Substituting the control law:

$$\dot e = -v\sin\!\Big(\arctan\frac{k e}{k_{soft} + v}\Big) \approx -\frac{k\,v}{k_{soft} + v}\,e.$$

The error dynamics are **first order**: for small errors, $e$ decays exponentially at rate $kv/(k_{soft} + v)$, which is close to $k$ at speed. The simulation checks this with ideal steering: after 1 s at 10 m/s with $k = 1$, the error is 0.400 of its start, against $e^{-10/11} = 0.403$. For large errors the arctan saturates, and the car approaches the path at a steep but bounded angle. Hoffmann and colleagues show that the kinematic law converges from any starting error.

At 10 m/s, with the same noise (errors at the front axle):

| Gain $k$ | Worst $\lvert e\rvert$ | RMS $e$ | Steering activity |
|------|------|------|------|
| 0.5 | 0.149 m | 0.065 m | 4.7°/s |
| 1 | 0.129 m | 0.049 m | 5.0°/s |
| 2.5 | 0.099 m | 0.030 m | 6.1°/s |
| 5 | 0.079 m | 0.021 m | 8.4°/s |
| 10 | 0.067 m | 0.016 m | 13.8°/s |

It's the same trade-off as before, with the gain as the knob: higher $k$ tracks tighter but works the steering harder. Stanley also feeds the measured heading straight into the steering, so heading noise passes directly to the wheels. On this course and with this noise, pure pursuit with a 4 m lookahead tracks at least as well for similar steering effort. Stanley's strengths lie elsewhere. It has no lookahead to retune with speed, a precise first-order error response, and no corner cutting. The race version added a yaw-rate damping term and compensation for the steering servo, which matter at high speed.

### Recovering from an offset

From 2 m off a straight road at 10 m/s, with the steering lag but no noise:

| Controller | To within 0.1 m | Overshoot |
|------------|-----------------|-----------|
| Pure pursuit, $L_d = 5$ m | 1.79 s, 17.9 m | 15.7 % |
| Pure pursuit, $L_d = 10$ m | 1.92 s, 19.2 m | 4.8 % |
| Stanley, $k = 1$ | 3.37 s, 33.7 m | 0 % |
| Stanley, $k = 2.5$ | 1.69 s, 16.9 m | 6.7 % |

Pure pursuit with a 5 m lookahead, a lookahead time of 0.5 s, is close enough to the 0.15 s lag to overshoot by 15.7 % (the kinematic theory says 4.3 %). Stanley with a low gain creeps in exponentially without overshoot. With a higher gain it is the fastest, and the lag makes it overshoot a little.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Tracking Lab](tool.html) (works on the course website). **Pure pursuit**: drive the course with the goal point and the pursuit arc drawn live, and change the lookahead, speed, steering lag and noise to find the corner-cutting and weaving limits. **Stanley**: the same course with the front-axle error, heading term and correction term shown, and the gain to tune. **Step response**: start off the path, compare both controllers' cross-track error over time, and see the 0.707 damping of pure pursuit vanish as the steering lag grows.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Searching the whole path for the nearest point | The car jumps to another part of a path that loops back, and it's slow | Search a window around the previous nearest point |
| Getting the sign of the cross-track error backwards | The controller steers away from the path | Define $e$ positive to the left, and test both sides |
| A fixed short lookahead at high speed | Weaving, then loss of control | Scale the lookahead with speed: keep $L_d/v$ well above the steering lag |
| A long lookahead to smooth the steering | Corners cut by metres | Scale with speed, with a sensible minimum, and accept the trade-off |
| Using the rear axle in the Stanley law | Sluggish, oscillatory tracking | Stanley's errors are measured at the front axle |
| Tuning in a simulation with perfect steering and perfect localisation | Works in simulation, weaves on the vehicle | Model the actuator lag and rate limit, and add realistic noise |

---

## Check your understanding

<details>
<summary>1. A car with a 2.7 m wheelbase is 1 m to the left of a straight path, parallel to it. Pure pursuit uses a 5 m lookahead. What steering angle does it command?</summary>

The goal point is 5 m ahead along the path: at bearing $\alpha = \arctan(-1/5) = -11.3°$ and distance $d = 5.10$ m. So $\delta = \arctan(2 \times 2.7 \times \sin(-11.3°)/5.10) = -11.7°$, to the right.

</details>

<details>
<summary>2. Why does pure pursuit follow a circular path exactly, yet cut corners?</summary>

On a circle, the arc through the car (along its heading) and the goal point is the circle itself, so it commands exactly the right curvature. Where the curvature changes, it sees the change $L_d$ early and turns too soon. A longer lookahead means an earlier and larger corner cut.

</details>

<details>
<summary>3. A vehicle will drive at 20 m/s with a 0.2 s steering lag. Roughly what pure-pursuit lookahead should you start from?</summary>

Keep the lookahead time well above the lag: at least about 0.5 s, so $L_d \gtrsim 0.5 \times 20 = 10$ m, and tune from there.

</details>

<details>
<summary>4. Stanley with k = 2 and k_soft = 1 m/s drives at 9 m/s. Roughly how long does a small cross-track error take to halve?</summary>

The rate is $kv/(k_{soft} + v) = 2 \times 9/10 = 1.8$ /s, so the error halves in $\ln 2/1.8 \approx 0.39$ s.

</details>

<details>
<summary>5. Why is pure pursuit's damping ratio 0.707 for any lookahead and speed, and why doesn't that make it immune to oscillation?</summary>

Lookahead and speed only appear together, as the time scale $L_d/v$, so they set how fast the response is, not its shape. A real steering actuator adds its own lag. Once the lookahead time approaches that lag, the extra delay erodes the damping, giving overshoot, weaving and finally instability.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/08-mobile-kinematics/04-path-following/sim/follow_sim.py
```

It prints all five acts and animates four panels:

- pure pursuit through the left curve with a 4 m and a 20 m lookahead
- Stanley with a low and a high gain
- recovery from a 2 m offset
- pure pursuit's response at 10 m/s with ideal and slow steering

Try:

```bash
# a slower car: the short lookaheads survive
python modules/08-mobile-kinematics/04-path-following/sim/follow_sim.py --speed 6

# just the numbers
python modules/08-mobile-kinematics/04-path-following/sim/follow_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/08-mobile-kinematics/04-path-following
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `path_arclength` | Arc length along a polyline |
| 2 | `nearest_on_path` | Projecting a point onto the path |
| 3 | `path_errors` | Signed cross-track and heading errors |
| 4 | `point_at` | The point at a given arc length |
| 5 | `pure_pursuit` | The goal point, the pursuit arc and its steering angle |
| 6 | `stanley` | The Stanley law at the front axle |
| 7 | `steering_step` | A steering actuator with lag and limits |
| 8 | `follow` | Closing the loop with any controller |
| 9 | `tracking_metrics` | Worst and RMS cross-track error |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- R. C. Coulter, *Implementation of the Pure Pursuit Path Tracking Algorithm*, Carnegie Mellon University Robotics Institute report CMU-RI-TR-92-01, 1992.
- S. Thrun et al., "Stanley: the robot that won the DARPA Grand Challenge", *Journal of Field Robotics*, 2006.
- G. M. Hoffmann, C. J. Tomlin, M. Montemerlo and S. Thrun, "Autonomous automobile trajectory tracking for off-road driving: controller design, experimental validation and racing", *American Control Conference*, 2007.
- J. M. Snider, *Automatic Steering Methods for Autonomous Automobile Path Tracking*, Carnegie Mellon University Robotics Institute report CMU-RI-TR-09-08, 2009: a side-by-side comparison of these and other controllers.

**Previous:** [8.3 Odometry and dead reckoning](../03-odometry/) · **Next:** [9.1 Sensor models and noise](../../09-state-estimation/01-sensor-models/)
