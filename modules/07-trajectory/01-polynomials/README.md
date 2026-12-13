# 7.1 Point-to-point: cubic and quintic polynomials

Module 6's controllers follow a reference, $\mathbf q_{ref}(t)$. This module is about making that reference. A robot told to jump from one pose to another in an instant would demand infinite torque; told to go "as fast as possible" it would slam into its limits and shake. A **trajectory** says where the robot should be at every moment, and choosing it well matters as much as the controller that follows it.

This lesson builds the simplest and most used trajectories: a polynomial in time from one point to the next. Cubics match position and velocity at both ends; quintics match acceleration too. Along the way come the questions every trajectory raises: how long a move must take to respect the motors' limits, how several joints finish together, how to pass through points without stopping, whether to plan in joint space or in the task space, and why smoothness keeps a robot from shaking.

> **Learning objectives.** By the end of this lesson you can:
> - derive cubic and quintic polynomials from boundary conditions, and solve for any polynomial through any conditions
> - state the peak velocity, acceleration and jerk of a rest-to-rest move, and size its duration to the robot's limits
> - synchronise several joints so they start and stop together
> - plan through via points with piecewise cubics, and explain why one high-degree polynomial is a bad idea
> - choose between joint-space and task-space trajectories, and explain why jerk excites vibration

---

## 1. Path and trajectory

A **path** is a geometric curve: the set of poses the robot passes through. A **trajectory** adds timing: a path with a schedule, $\mathbf q(t)$. One path can be traversed by many trajectories, quickly or slowly, smoothly or abruptly. This lesson moves each joint from $q_0$ to $q_1$ in a time $T$, with conditions on how it starts and stops. Write $\Delta = q_1 - q_0$ and $s = t/T$ for the normalised time.

The simplest trajectory, a straight line $q(t) = q_0 + \Delta\,s$, starts and stops with a jump in velocity: an infinite acceleration, which no motor can supply. We need a curve whose velocity starts and ends at zero, and the lowest-degree polynomial that can do that is a cubic.

---

## 2. The cubic

A cubic $q(t) = c_0 + c_1 t + c_2 t^2 + c_3 t^3$ has four coefficients, enough for four conditions: the position and velocity at both ends (exercise 1). Setting $q(0) = q_0$, $\dot q(0) = v_0$, $q(T) = q_1$, $\dot q(T) = v_1$ and solving gives

$$
c_0 = q_0, \quad c_1 = v_0, \quad c_2 = \frac{3\Delta - (2v_0 + v_1)T}{T^2}, \quad c_3 = \frac{-2\Delta + (v_0 + v_1)T}{T^3}.
$$

Rest to rest ($v_0 = v_1 = 0$) it is $q = q_0 + \Delta\,(3s^2 - 2s^3)$, with

$$
\dot q_{max} = \frac{3}{2}\frac{\Delta}{T}\ \text{(at the middle)}, \qquad \ddot q_{max} = 6\,\frac{\Delta}{T^2}\ \text{(at the ends)}, \qquad \dddot q = -12\,\frac{\Delta}{T^3}.
$$

The peak acceleration is at the very start and end. The robot is at rest a moment before, so the acceleration **jumps** from 0 to $6\Delta/T^2$ at $t = 0$ and back at $t = T$. That step is an infinite jerk, and section 7 shows what it does.

---

## 3. The quintic

Add conditions on the acceleration at both ends and we need six coefficients: a quintic (exercise 2). For a rest-to-rest move with zero acceleration at the ends,

$$
q = q_0 + \Delta\,(10s^3 - 15s^4 + 6s^5),
$$

and in general (exercise 2 has the full formula, including nonzero end velocities and accelerations)

$$
\dot q_{max} = \frac{15}{8}\frac{\Delta}{T}, \qquad \ddot q_{max} = \frac{10}{\sqrt 3}\frac{\Delta}{T^2} \approx 5.77\,\frac{\Delta}{T^2}\ \text{(at } s = \tfrac12 \mp \tfrac{\sqrt3}{6}\text{)}, \qquad |\dddot q|_{max} = 60\,\frac{\Delta}{T^3}.
$$

A 90° move in 1 s:

| profile | peak velocity | peak acceleration | peak jerk | acceleration at the ends |
|---|---|---|---|---|
| cubic | 135.0 °/s | 540.0 °/s² | 1080 °/s³ | 540 → −540 °/s² (jumps) |
| quintic | 168.8 °/s | 519.6 °/s² | 5400 °/s³ | 0 → 0 |

The quintic needs 25% more speed and about the same acceleration, but its acceleration rises smoothly from zero. Its jerk is finite everywhere: large, but never infinite.

### Any boundary conditions

Both are special cases of one recipe (exercise 4). Each condition "the $k$-th derivative at time $t_i$ equals $b_i$" is one linear equation in the coefficients, since

$$
\frac{d^k}{dt^k}\sum_j c_j t^j = \sum_{j \ge k} \frac{j!}{(j-k)!}\, c_j\, t^{j-k}.
$$

With $n$ conditions, a polynomial of degree $n - 1$ satisfies them all: stack the equations into $A\mathbf c = \mathbf b$ and solve. This handles a via point, a nonzero start speed, a specified jerk, or anything else you want to pin down. To evaluate a polynomial and its derivatives (exercise 3), differentiate the coefficient list: $[c_0, c_1, c_2, \dots] \to [c_1, 2c_2, 3c_3, \dots]$.

---

## 4. How long must a move take?

The peaks scale as $\Delta/T$, $\Delta/T^2$ and $\Delta/T^3$: halving the time doubles the speed, quadruples the acceleration (and the torque to provide it), and multiplies the jerk by eight. A joint with limits $v_{max}$ and $a_{max}$ needs (exercise 6)

$$
T \ge \max\left(k_v\frac{|\Delta|}{v_{max}},\ \sqrt{k_a\frac{|\Delta|}{a_{max}}}\right), \qquad (k_v, k_a) = \begin{cases} (1.5,\ 6) & \text{cubic} \\ (1.875,\ 5.77) & \text{quintic.} \end{cases}
$$

A multi-joint robot should start and stop all its joints together, so that the motion looks like one coordinated move and the path between the poses doesn't depend on which joint happens to be fastest. Each joint's own minimum time is computed, the largest wins, and every joint is stretched to that duration:

| joint | move | $v_{max}$ | $a_{max}$ | its own $T$ | limited by | at the common $T$: peak $v$, peak $a$ |
|---|---|---|---|---|---|---|
| 1 | 120° | 180 °/s | 400 °/s² | 1.316 s | acceleration | 95.0 %, 100.0 % |
| 2 | −45° | 180 °/s | 400 °/s² | 0.806 s | acceleration | 35.6 %, 37.5 % |
| 3 | 80° | 180 °/s | 400 °/s² | 1.075 s | acceleration | 63.3 %, 66.7 % |
| 4 | 170° | 360 °/s | 800 °/s² | 1.108 s | acceleration | 67.3 %, 70.8 % |
| 5 | −30° | 360 °/s | 800 °/s² | 0.465 s | acceleration | 11.9 %, 12.5 % |
| 6 | 200° | 360 °/s | 800 °/s² | 1.201 s | acceleration | 79.1 %, 83.3 % |

Joint 1 sets the pace at 1.316 s and reaches its acceleration limit; the others take the same time at a fraction of theirs. In reality the binding limit is usually torque, which depends on the whole arm's pose and speed (Lesson 6.3's inverse dynamics); scaling time until the torques fit is the same idea, with more arithmetic.

---

## 5. Through via points

Real tasks pass through intermediate **via points**: around an obstacle, over a fixture. Stopping at each one is wasteful. Instead, give each interior point a velocity and join the points with cubics (exercise 8); position and velocity are then continuous across the knots. A common heuristic picks the velocities (exercise 7): zero at the ends; at an interior point, the average of the neighbouring segments' slopes if they agree in sign, and zero where the path turns back.

Through 0°, 40°, 100°, 70°, 120°, 110°, 60°, 90° at one-second intervals:

| trajectory | peak speed | peak acceleration | range of $q$ (the knots span 0° to 120°) |
|---|---|---|---|
| piecewise cubic, heuristic velocities | 80.5 °/s | 300.0 °/s² | 0° to 120° |
| stop at every point (rest-to-rest quintics) | 112.5 °/s | 346.4 °/s² | 0° to 120° |
| one degree-9 polynomial through all of them | 125.0 °/s | 531.4 °/s² | −9.3° to 132.1° |

Flowing through the points is gentler than stopping at each. Why not fit one polynomial through everything? Its degree grows with the number of points, and high-degree polynomials wiggle between their knots (Runge's phenomenon): this one overshoots below the start and above the highest point, with peaks of speed and acceleration in places no knot asked for. Piecewise low-degree curves stay local.

The piecewise cubic's weakness is that its acceleration jumps at the knots, here by 200, 80, 120, 300, 120 and 60 °/s². Choosing the knot velocities so that the acceleration is continuous too gives a **cubic spline**: that, and smoother alternatives, are Lesson 7.3.

---

## 6. Joint space or task space?

For an arm, the polynomials can be planned in two places:

- **Joint space**: each joint follows its own quintic from $\mathbf q_A$ to $\mathbf q_B$. This is simple, always feasible between reachable poses, and the joint limits are easy to check. But the hand's path between A and B is whatever the kinematics make of it.
- **Task space**: the hand follows a straight line $\mathbf x(t) = \mathbf x_A + s(t)(\mathbf x_B - \mathbf x_A)$, with $s(t)$ a quintic from 0 to 1, and inverse kinematics gives the joints at every instant. The path is exactly the one you want, but the joints' motion is whatever the line demands.

On Lesson 6.3's two-link arm, in 1 s:

| hand move | joint-space quintic: hand off the line | peak joint speeds: joint space | peak joint speeds: straight line |
|---|---|---|---|
| (0.2, 0.3) → (0.55, −0.1) m | 98.9 mm | (97, 85) °/s | (136, 124) °/s |
| (−0.3, 0.12) → (0.3, 0.12) m | 203.1 mm | (256, 0) °/s | (642, 151) °/s |

The second line passes 0.12 m from the shoulder, close to the inner edge of the workspace (0.1 m), where the shoulder must swing through almost 180° in a short stretch of line: 642 °/s, against 256 °/s for the joint-space move. Near singularities, a task-space straight line can demand joint speeds far beyond the joint-space plan's. Robots therefore move between distant poses in joint space ("move joint" in industrial robot languages) and use task-space lines ("move linear") for approaches, insertions and welding, where the path matters.

---

## 7. Why smoothness matters: vibration

Every robot is a little springy: the links flex, the gearboxes wind up, a gripper holds its part through rubber pads. A move shakes these modes, and they keep ringing after the robot has stopped, which spoils precision until they die out. Model the payload as a mass on a spring of natural frequency $\omega_n$ riding on the moving stage. Its deflection $y$ obeys (exercise 9)

$$
\ddot y + 2\zeta\omega_n\dot y + \omega_n^2\,y = -\ddot x_{stage}(t).
$$

An abrupt change in the stage's acceleration kicks the payload. The cubic's acceleration steps at both ends; the quintic's acceleration is continuous, and only its jerk steps. For a 0.2 m move with a 5 Hz payload ($\zeta = 0.02$), the vibration left behind is:

| $T$ | $T$ / period | cubic | quintic |
|---|---|---|---|
| 0.2 s | 1.0 | 57.2 mm | 86.8 mm |
| 0.4 s | 2.0 | 13.5 mm | 5.16 mm |
| 0.6 s | 3.0 | 5.69 mm | 1.03 mm |
| 0.8 s | 4.0 | 3.05 mm | 0.387 mm |
| 1.0 s | 5.0 | 1.86 mm | 0.200 mm |

For moves a few vibration periods long, the quintic leaves five to ten times less. The envelope falls as $1/T^2$ for the cubic, whose acceleration steps by $6\Delta/T^2$, and as $1/T^3$ for the quintic, whose jerk steps by $60\Delta/T^3$. The residual also dips to near zero at particular durations, where the kick at the end cancels the ringing from the start. Input shaping and S-curve profiles exploit this (Lesson 7.2). For moves as short as one period, no smooth profile helps much: the move itself is too violent for the payload.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Trajectory Lab](tool.html) (works on the course website). **Profiles**: a cubic or quintic between any boundary conditions, with its position, velocity, acceleration and jerk linked to a moving joint carrying a springy payload, and the peaks against the formulas. **Via points**: drag points on the timeline and compare piecewise cubics, stopping at every point, and one polynomial through all of them. **Space**: drag the two-link arm's start and goal and compare a joint-space quintic with a straight line in task space, including near the workspace's edge.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Starting a move with a jump in velocity (linear interpolation) | A jerk and a bang at every start and stop | Use at least a cubic, rest to rest |
| Choosing $T$ without checking limits | Saturated motors and tracking errors on fast moves | Size $T$ from $v_{max}$ and $a_{max}$ (and the torques) |
| Timing each joint separately | Joints finish at different times; an odd, unplanned path | Synchronise: all joints use the slowest joint's $T$ |
| Fitting one high-degree polynomial through many points | Overshoot and wiggles between the points | Piecewise cubics or splines (Lesson 7.3) |
| Planning a task-space line through or near a singularity | Joint speeds explode partway | Plan in joint space there, or reroute the line |
| Ignoring jerk on a springy robot | Ringing after every stop, slow settling | Quintic or S-curve profiles, and durations of several periods |

---

## Check your understanding

<details>
<summary>1. A joint must move 60° rest to rest with a cubic, with velocity limited to 90 °/s and acceleration to 360 °/s². What is the shortest duration, and which limit binds?</summary>

Velocity: $T \ge 1.5 \times 60/90 = 1.0$ s. Acceleration: $T \ge \sqrt{6 \times 60/360} = 1.0$ s. Both bind at once: $T = 1.0$ s, and the move reaches both limits.

</details>

<details>
<summary>2. Why does a cubic need four coefficients and a quintic six?</summary>

Each condition is one equation. Position and velocity at two ends are four conditions, so a cubic (four coefficients). Add acceleration at both ends for six conditions, a quintic. In general, $n$ conditions need a polynomial of degree $n - 1$.

</details>

<details>
<summary>3. You halve a quintic move's duration. By what factors do the peak velocity, acceleration and jerk change? And the torque needed to accelerate a link?</summary>

Velocity ×2, acceleration ×4, jerk ×8. The inertial torque $M\ddot q$ scales with acceleration, ×4; gravity torque doesn't change.

</details>

<details>
<summary>4. At a via point the path goes from rising to falling. What velocity does the heuristic give it, and why?</summary>

Zero. The slopes on either side have opposite signs, so the joint must reverse there. Averaging them would give a velocity that carries the joint past the point and back, an overshoot.

</details>

<details>
<summary>5. A cubic move leaves a 5 Hz payload ringing with 1.9 mm amplitude after a 1 s move. Roughly what would a 2 s cubic leave, and a 2 s quintic?</summary>

The cubic's residual falls about as $1/T^2$, so roughly a quarter, about 0.5 mm; the simulation gives 0.39 mm (exactly where it lands depends on the dips). The quintic starts lower, 0.2 mm at 1 s, and falls about as $1/T^3$, to roughly 0.025 mm; the simulation gives 0.034 mm.

</details>

---

## Your turn

### 1. Run the simulation
The simulation compares cubic and quintic moves, synchronises a six-joint move to its limits, plans through via points, compares joint-space and straight-line motions on the two-link arm, and measures the vibration a move leaves in a springy payload.

```bash
python modules/07-trajectory/01-polynomials/sim/trajectory_sim.py
```

Predict **before** you run it: which profile needs the higher peak velocity for the same move and time? Which leaves less vibration? Then experiment:

```bash
# a faster move
python modules/07-trajectory/01-polynomials/sim/trajectory_sim.py --T 0.6

# a floppier payload
python modules/07-trajectory/01-polynomials/sim/trajectory_sim.py --fn 2

# just the numbers
python modules/07-trajectory/01-polynomials/sim/trajectory_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/07-trajectory/01-polynomials
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `cubic_coeffs` | Position and velocity at both ends |
| 2 | `quintic_coeffs` | Plus acceleration at both ends |
| 3 | `poly_eval` | A polynomial and its derivatives up to jerk |
| 4 | `poly_coeffs` | Any boundary conditions, as a linear system |
| 5 | `rest_to_rest_peaks` | Peak velocity, acceleration and jerk |
| 6 | `min_time` | The shortest move within limits, and synchronising joints |
| 7 | `via_velocities` | The knot-velocity heuristic |
| 8 | `piecewise_cubic` | A path through via points |
| 9 | `residual_vibration` | What a move leaves in a springy payload |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- J. J. Craig, *Introduction to Robotics: Mechanics and Control*, Pearson: Chapter 7, on cubic and quintic polynomials, via points and the velocity heuristic.
- K. M. Lynch and F. C. Park, *Modern Robotics*, Cambridge University Press (free online): Chapter 9.1–9.2, on point-to-point trajectories and time scaling.
- L. Biagiotti and C. Melchiorri, *Trajectory Planning for Automatic Machines and Robots*, Springer: polynomials, their peaks, and residual vibration, in depth.
- B. Siciliano, L. Sciavicco, L. Villani and G. Oriolo, *Robotics: Modelling, Planning and Control*, Springer: Chapter 4, on joint-space and operational-space trajectories.

**Previous:** [6.4 Task-space control, impedance and admittance](../../06-control/04-task-space-impedance/) · **Next:** [7.2 Trapezoidal and S-curve velocity profiles](../02-velocity-profiles/)
