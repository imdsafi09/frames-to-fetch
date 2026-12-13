# 8.1 Differential drive and the unicycle model

Part III leaves the fixed arm behind. A mobile robot carries its base with it, and its "joints" are wheels that roll on the floor. The simplest and most common design is the **differential drive**: two wheels on one axle, each with its own motor, plus a caster or two for balance. Robot vacuums, warehouse robots, the TurtleBot and most research platforms work this way. Steering comes from driving the wheels at different speeds.

This lesson works out how wheel speeds become motion and back, where the robot turns about, and how to integrate its motion accurately. It also covers what to do when a command asks more than the motors can give. Finally, it looks at the defining property of wheeled robots: they **cannot move sideways**, yet they can still reach any position and heading.

> **Learning objectives.** By the end of this lesson you can:
> - convert between wheel speeds and the robot's forward speed and turn rate, in both directions
> - find the instantaneous centre of curvature and the turning radius for any pair of wheel speeds
> - integrate the unicycle model exactly over a step, and say why Euler steps drift
> - respect wheel-speed limits without changing the path the robot follows
> - explain the no-sideways (nonholonomic) constraint, and plan manoeuvres that move the robot sideways anyway

---

## 1. From wheels to motion

Let the wheels have radius $r$ and sit a **track width** $b$ apart, and let them turn at $\omega_L$ and $\omega_R$ rad/s. Without slipping, each wheel's contact point moves forward at $r\omega$. The midpoint of the axle moves at the average, and the robot turns at the difference divided by the lever arm between them:

$$v = \frac{r(\omega_R + \omega_L)}{2}, \qquad \omega = \frac{r(\omega_R - \omega_L)}{b}.$$

Inverting gives the wheel speeds a controller must command to get a desired $(v, \omega)$:

$$\omega_L = \frac{v - \omega b/2}{r}, \qquad \omega_R = \frac{v + \omega b/2}{r}.$$

The simulation's robot has $r = 0.05$ m, $b = 0.30$ m and wheels limited to 10 rad/s. That allows 0.5 m/s straight ahead, or 3.33 rad/s spinning in place.

### The instantaneous centre of curvature

At any instant, a robot with $\omega \neq 0$ is rotating about a point on the line through its axle: the **instantaneous centre of curvature (ICC)**. Its distance from the robot is the turning radius

$$R = \frac{v}{\omega} = \frac{b}{2}\,\frac{\omega_R + \omega_L}{\omega_R - \omega_L},$$

with positive $R$ meaning the centre is on the left. For a robot at $(x, y, \theta)$, the centre is at $(x - R\sin\theta,\ y + R\cos\theta)$.

| $\omega_L, \omega_R$ (rad/s) | $v$ (m/s) | $\omega$ (rad/s) | $R$ | Motion |
|---------------------------|-----------|------------------|-----|--------|
| 4, 4 | 0.20 | 0 | ∞ | straight ahead |
| −3, 3 | 0 | 1.00 | 0 | spin in place: the ICC is the robot itself |
| 2, 6 | 0.20 | 0.67 | +0.300 m | arc to the left |
| 6, 2 | 0.20 | −0.67 | −0.300 m | arc to the right |
| 0, 6 | 0.15 | 1.00 | +0.150 m | pivot about the stopped left wheel, $R = b/2$ |
| −2, 6 | 0.10 | 1.33 | +0.075 m | centre between the wheels |

Equal speeds put the ICC at infinity; opposite speeds put it at the robot's centre. Every other pair puts it somewhere along the axle line.

## 2. The unicycle model

Wheel details only matter for converting commands. Above that, a differential-drive robot is described by its pose $(x, y, \theta)$ and the **unicycle model**:

$$\dot x = v\cos\theta, \qquad \dot y = v\sin\theta, \qquad \dot\theta = \omega.$$

The robot moves along its heading and turns. The same model fits tracked vehicles, many legged robots seen from above, and, loosely, a person walking. It is the starting point for most mobile-robot planning and control.

### Integrating it

With $(v, \omega)$ held constant over a step $\Delta t$, the robot traces an exact circular arc about the ICC:

$$x' = x + \frac{v}{\omega}\big(\sin(\theta + \omega\Delta t) - \sin\theta\big), \quad y' = y - \frac{v}{\omega}\big(\cos(\theta + \omega\Delta t) - \cos\theta\big), \quad \theta' = \theta + \omega\Delta t,$$

which becomes a straight line as $\omega \to 0$. Handle that case separately in code, because dividing by a tiny $\omega$ loses precision. The tempting shortcut is a forward-Euler step, $x' = x + v\cos\theta\,\Delta t$ and so on. It moves along the *old* heading for the whole step and so cuts every turn wide. A middle ground uses the heading at mid-step, $\theta + \omega\Delta t/2$. It is second order, like the exact arc.

This matters for **odometry**: estimating the pose from wheel encoders, which report how far each wheel turned between readings. The simulation drives a two-loop path at 0.4 m/s for 16 s and integrates the encoder readings three ways:

| Encoder rate | Euler | Midpoint | Exact arc |
|--------------|-------|----------|-----------|
| 5 Hz | 80.0 mm | 4.86 mm | 3.20 mm |
| 10 Hz | 40.0 mm | 1.21 mm | 0.80 mm |
| 20 Hz | 20.0 mm | 0.30 mm | 0.20 mm |
| 50 Hz | 8.0 mm | 0.05 mm | 0.03 mm |
| 100 Hz | 4.0 mm | 0.01 mm | 0.01 mm |

These are worst position errors against the true path. Euler's error halves when the rate doubles, so it is first order. The other two quarter, so they are second order. The exact arc is exact only while the wheel speeds are constant, so what remains is the error from their changing within a step. Lesson 8.3 adds the real enemy of odometry: wheel slip and miscalibration, which no integrator can fix.

A warning about testing: after one full lap of a circle, Euler's error almost cancels by symmetry. It is 0.8 mm at 0.1 s steps, while halfway round it is 100 mm. Check integrators against the exact solution at many points, not just where a closed path returns.

## 3. Respecting the wheel-speed limits

A controller asks for $(v, \omega)$ and the motors have a limit $|\omega_{L,R}| \le \omega_{max}$. The tempting fix is to clip each wheel to its limit. Take a request for $v = 0.45$ m/s and $\omega = 2.0$ rad/s, a 0.225 m radius. It needs wheel speeds of 3 and 15 rad/s:

| Method | $v$ | $\omega$ | Radius | Off the intended arc after 1.5 s |
|--------|-----|----------|--------|----------------------------------|
| Clip each wheel | 0.325 m/s | 1.17 rad/s | 0.279 m | **67.9 mm** |
| Scale both by one factor | 0.300 m/s | 1.33 rad/s | 0.225 m | 0 mm |

Clipping only the fast wheel changes their *ratio*, and the ratio sets the radius, so the robot swings wide. Dividing $v$ and $\omega$ by the same factor, $k = \max(|\omega_L|, |\omega_R|)/\omega_{max}$, keeps the radius. The robot follows the arc it was asked for, just more slowly. It's the same idea as time-scaling a spline in Lesson 7.3: keep the path, change the speed.

## 4. The constraint: no sideways motion

A wheel rolls forward and back but won't slide sideways. In world coordinates, the robot's velocity to its own left must be zero:

$$-\dot x \sin\theta + \dot y \cos\theta = 0.$$

This **nonholonomic constraint** limits the robot's *velocities*, not its *positions*. Three numbers describe the pose, yet only two can be changed at any moment, $v$ and $\omega$, and a step straight to the side is impossible. Even so, every pose is reachable, because the constraint can't be integrated into a restriction on position. (A *holonomic* constraint, such as a train on its track, removes positions outright.)

How do you move sideways, then? Combine the motions you have. Drive forward $d$, turn by $\varphi$, drive back $d$, turn back by $\varphi$. Heading and forward position nearly return to where they were, but the robot has shifted $d\sin\varphi$ to the side:

| Turn $\varphi$ | Side shift per cycle | Forward creep | Cycles for 0.20 m | Distance driven |
|---------------|----------------------|---------------|-------------------|-----------------|
| 5° | 8.7 mm | 0.4 mm | 23 | 4.60 m |
| 10° | 17.4 mm | 1.5 mm | 12 | 2.40 m |
| 20° | 34.2 mm | 6.0 mm | 6 | 1.20 m |
| 45° | 70.7 mm | 29.3 mm | 3 | 0.60 m |

For small manoeuvres the shift is proportional to $d \cdot \varphi$, the *product* of the two motions. Shrink both by half and the shift drops by four. This is the signature of a **Lie bracket**: alternating two motions produces a third direction that neither gives alone. Sideways creeping by tiny wiggles is therefore very inefficient. Bigger, smoother manoeuvres are better, and **parallel parking** is the classic one. Two reverse arcs of radius 0.3 m, turning 48.2° one way and then back, move the robot 200 mm to the side. That uses 447 mm of kerb length, and the heading ends where it started.

## 5. Driving to a point

The simplest useful controller just heads for a goal. With the distance $\rho$ to the goal and its bearing $\alpha$ relative to the current heading:

$$v = \min(k_\rho\,\rho,\ v_{max})\cos\alpha \ \ (\text{never negative}), \qquad \omega = k_\alpha\,\alpha.$$

The robot turns toward the goal and slows down while it is facing away from it. The $\cos\alpha$ factor stops it driving off in the wrong direction. From four starting poses to the goal (2, 1):

| Start pose | Time | Path length | Straight-line distance |
|------------|------|-------------|------------------------|
| (0, 0, 0°) | 8.42 s | 2.24 m | 2.24 m |
| (0, 2, −90°) | 8.59 s | 2.27 m | 2.24 m |
| (3.5, 0, 90°) | 7.69 s | 1.83 m | 1.80 m |
| (2.5, 1.2, 0°), goal behind it | 5.58 s | 0.58 m | 0.54 m |

Each run stops within 10 mm. This controller goes to a *point* and ignores the final heading. Arriving at a full pose is harder, precisely because of the constraint above. It is the subject of path following in Lesson 8.4.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Drive Lab](tool.html) (works on the course website). **Drive**: steer the robot with two wheel-speed sliders (or the arrow keys) and watch the ICC and turning circle move live, with the wheel limits and the clip-or-scale choice. **Integrate** runs odometry with Euler, midpoint and exact-arc steps at an update rate you choose, against the true path. **Sideways**: move the robot sideways with forward–turn–back–turn wiggles of any size, or by parallel parking, and see why the shift goes as the product of the two motions.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Using the wheel *diameter*, or half the track width, in the formulas | Speeds or turn rates off by a factor of 2 | $v = r(\omega_R + \omega_L)/2$ and $\omega = r(\omega_R - \omega_L)/b$, with $b$ the full track width |
| Mixing up which wheel is which, or the sign of $\omega$ | Turns the wrong way | Counter-clockwise (left) is positive: the right wheel faster means turning left |
| Dividing by $\omega$ when driving straight | Huge numbers or NaN in odometry | Use the straight-line formula when $\lvert\omega\rvert$ is tiny |
| Euler steps in odometry at a low rate | The estimate cuts outside every turn | Exact arc or midpoint steps |
| Clipping wheels separately at the limit | The robot swings wide of the commanded arc | Scale $v$ and $\omega$ by one factor |
| Checking an integrator only after a closed loop | Errors cancel and it looks perfect | Compare against the exact solution along the way |

---

## Check your understanding

<details>
<summary>1. A robot with r = 0.05 m and b = 0.3 m has its left wheel at 5 rad/s and its right at 7 rad/s. What are v, ω and the turning radius?</summary>

$v = 0.05 \times 12/2 = 0.30$ m/s, $\omega = 0.05 \times 2/0.3 = 0.333$ rad/s, $R = v/\omega = 0.9$ m, to the left.

</details>

<details>
<summary>2. Where is the ICC when one wheel is stopped? When the wheels turn at equal and opposite speeds?</summary>

One wheel stopped: the ICC is at the stopped wheel ($R = \pm b/2$), and the robot pivots about it. Equal and opposite: $v = 0$, so the ICC is at the axle's midpoint and the robot spins in place.

</details>

<details>
<summary>3. Odometry runs at 10 Hz with Euler steps and has 40 mm of error on the simulation's path. Roughly what would it have at 40 Hz? And with exact arcs at 10 Hz?</summary>

Euler is first order, so ¼ of the error: about 10 mm. Exact arcs are second order and already far better at 10 Hz: 0.8 mm on this path.

</details>

<details>
<summary>4. A planner asks for v = 0.4 m/s, ω = 4 rad/s on the simulation's robot (wheel limit 10 rad/s). What should be sent to the wheels?</summary>

The wheels would need $(0.4 \mp 0.6)/0.05 = -4$ and $20$ rad/s. Scale by $k = 20/10 = 2$: $v = 0.2$ m/s and $\omega = 2$ rad/s, so the wheels get −2 and 10 rad/s. The radius stays 0.1 m.

</details>

<details>
<summary>5. Why can a differential-drive robot reach any pose, even though it can't move sideways?</summary>

The constraint restricts velocities, not positions: it is nonholonomic. Combining motions, such as forward, turn, back, turn back, produces net sideways motion (the Lie bracket of driving and turning). So every pose is reachable; some just need a manoeuvre.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/08-mobile-kinematics/01-differential-drive/sim/diffdrive_sim.py
```

It prints all five acts and animates four panels:

- odometry of the two-loop drive, integrated three ways
- the clipped and scaled turns
- the sideways manoeuvres, with the robot parallel parking
- four robots driving to the same point

Try:

```bash
# odometry at a slow update rate
python modules/08-mobile-kinematics/01-differential-drive/sim/diffdrive_sim.py --rate 5

# just the numbers
python modules/08-mobile-kinematics/01-differential-drive/sim/diffdrive_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/08-mobile-kinematics/01-differential-drive
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `wheels_to_body` | Wheel speeds to forward speed and turn rate |
| 2 | `body_to_wheels` | The wheel speeds for a command |
| 3 | `icc` | The instantaneous centre of curvature and turning radius |
| 4 | `step_exact` | An exact arc over one step |
| 5 | `step_euler` | The Euler step, and why it drifts |
| 6 | `saturate` | Wheel limits without changing the arc |
| 7 | `sideways_speed` | The nonholonomic constraint |
| 8 | `run_commands` | Driving a sequence of commands |
| 9 | `go_to_point` | A controller that drives to a point |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- R. Siegwart, I. R. Nourbakhsh and D. Scaramuzza, *Introduction to Autonomous Mobile Robots*, MIT Press: Chapter 3, on wheel kinematics, constraints and manoeuvrability.
- K. M. Lynch and F. C. Park, *Modern Robotics*, Cambridge University Press (free online): Chapter 13, on wheeled mobile robots, nonholonomic constraints and controllability.
- P. Corke, *Robotics, Vision and Control*, Springer: Chapter 4, on mobile robot vehicles, with driving to a point and a pose.
- S. M. LaValle, *Planning Algorithms*, Cambridge University Press (free online): Chapter 15, on nonholonomic systems and Lie brackets.

**Previous:** [7.3 Splines through waypoints](../../07-trajectory/03-splines/) · **Next:** [8.2 Car-like (Ackermann / bicycle) model](../02-car-like/)
