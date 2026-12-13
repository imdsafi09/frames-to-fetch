# 7.3 Splines through waypoints

Lesson 7.1 left two unsatisfying ways through a list of waypoints. Piecewise cubics with heuristic velocities never stop, but their acceleration jumps at every knot. One high-degree polynomial is perfectly smooth, but it wiggles and overshoots. This lesson builds the standard answer, the **cubic spline**: piecewise cubics whose velocity *and acceleration* are continuous everywhere. They come from one small linear system that is fast to solve, and they are the smoothest curve through the points in a precise sense.

Splines raise new questions of their own. Moving one waypoint changes the whole curve, which **B-splines** avoid with local control. When to pass each waypoint matters as much as where, and the wrong knot times put loops in a path. Finally, a spline must be timed to the robot's limits. That is where this lesson ends, and where Module 7 meets the controllers of Module 6.

> **Learning objectives.** By the end of this lesson you can:
> - derive the cubic spline's tridiagonal system, and solve it in O(n) with the Thomas algorithm
> - choose natural or clamped end conditions, and explain why the spline minimises ∫q̈² dt
> - explain why an interpolating spline is global, and use B-splines for local control
> - choose uniform, centripetal or chord-length knot times, and recognise the loops a bad choice causes
> - time a spline to velocity and acceleration limits, and compare it with stopping at every waypoint

---

## 1. Why not piecewise cubics?

A cubic segment has four coefficients. 7.1's piecewise cubic used them all on the position and velocity at its two ends. The velocities came from a heuristic, the average of the neighbouring slopes. Nothing was left to make the acceleration agree where two segments meet. Through 7.1's eight via points (0°, 40°, 100°, 70°, 120°, 110°, 60°, 90° at t = 0…7 s):

| Trajectory | Peak speed | Peak acceleration | Largest jump in $\ddot q$ | $\int \ddot q^2\,dt$ | End velocities |
|------------|-----------|-------------------|---------------------------|---------------------|----------------|
| 7.1's heuristic piecewise cubic | 80.5 °/s | 300.0 °/s² | **299.9 °/s²** | 27.66 rad²/s³ | 0, 0 °/s |
| Natural spline | 78.7 °/s | 206.1 °/s² | 0 | **17.44** rad²/s³ | 26.4, 52.6 °/s |
| Clamped spline (rest to rest) | 80.6 °/s | 200.1 °/s² | 0 | 21.10 rad²/s³ | 0, 0 °/s |

A jump of 300 °/s² in acceleration is a jump in motor torque, a jolt at every waypoint. The splines remove it and lower the peak acceleration by a third along the way. Their velocity is about the same.

## 2. The cubic spline

The trick is to stop choosing the knot velocities and let continuity choose them. Describe each segment by its end positions and its end **accelerations** $M_i = \ddot q(t_i)$, the "moments". On segment $i$, of length $h_i = t_{i+1} - t_i$, the acceleration is linear between $M_i$ and $M_{i+1}$. Integrating twice and matching the positions at both ends gives, with $s = t - t_i$ and $u = t_{i+1} - t$:

$$q(t) = \frac{M_i u^3 + M_{i+1} s^3}{6h_i} + \left(\frac{q_i}{h_i} - \frac{M_i h_i}{6}\right) u + \left(\frac{q_{i+1}}{h_i} - \frac{M_{i+1} h_i}{6}\right) s.$$

Acceleration is now continuous by construction, because neighbouring segments share their $M$ at the knot. What's left is to make the **velocity** continuous at each interior knot. Differentiate the formula on both sides of knot $i$, set the two equal, and with slopes $s_i = (q_{i+1} - q_i)/h_i$:

$$h_{i-1} M_{i-1} + 2(h_{i-1} + h_i) M_i + h_i M_{i+1} = 6(s_i - s_{i-1}), \qquad i = 1, \dots, n-1.$$

That is $n - 1$ equations for $n + 1$ unknowns. Two end conditions close the system:

- **Natural:** $M_0 = M_n = 0$, no acceleration at the ends. The curve straightens out at its ends, but the velocity there is whatever comes out, 26 and 53 °/s in the table.
- **Clamped:** the end velocities are given, usually zero for a robot that starts and stops at rest. The first and last rows become $2h_0 M_0 + h_0 M_1 = 6(s_0 - v_0)$ and $h_{n-1} M_{n-1} + 2h_{n-1} M_n = 6(v_n - s_{n-1})$.

Every row touches only three neighbouring unknowns, so the matrix is **tridiagonal**. It's also diagonally dominant, since the middle coefficient is larger than the other two together. The **Thomas algorithm** solves it in two sweeps. A forward pass eliminates the entries below the diagonal, row by row, and back substitution then runs from the last unknown up. That's $O(n)$ work: a thousand waypoints cost a few thousand operations, where a general solver would need about a billion.

### The smoothest curve through the points

Why "spline"? Draughtsmen drew smooth curves through points with a thin flexible strip, the spline, held in place by weights. A thin elastic strip settles where its bending energy, roughly $\int (\text{curvature})^2$, is least. The cubic spline is the exact mathematical version: **of all twice-differentiable curves through the waypoints with the same end conditions, it has the least $\int \ddot q^2\,dt$**. Its acceleration energy is exact from the moments, because $\ddot q$ is linear on each segment:

$$\int \ddot q^2\,dt = \sum_i \frac{h_i}{3}\left(M_i^2 + M_i M_{i+1} + M_{i+1}^2\right).$$

In the table, the clamped spline's 21.1 rad²/s³ beats the heuristic's 27.7, and both start and stop at rest. The natural spline's 17.4 is lower still, because it's free to keep moving at the ends.

## 3. Global or local?

A spline has a cost: every moment depends on every waypoint. Moving waypoint 4 by 30° changes the clamped spline everywhere:

| Segment | 0–1 | 1–2 | 2–3 | 3–4 | 4–5 | 5–6 | 6–7 |
|---------|-----|-----|-----|-----|-----|-----|-----|
| Largest change | 0.2° | 1.1° | 4.1° | 30.0° | 30.0° | 4.0° | 0.9° |

The change dies away fast, though. Past the neighbouring knot, the change in the knot accelerations shrinks by a factor 0.267 per knot in the simulation. On an endless row of equal segments it would be exactly $2 - \sqrt3 \approx 0.268$, the decay rate of the tridiagonal system's inverse. Five knots away, the effect is below 0.2 %. For a robot that replans as it goes, or a path edited by hand, "small but nonzero everywhere" can still matter.

### B-splines: local control

A **uniform cubic B-spline** gives up passing through the points to get locality. It is driven by **control points** $P_k$. Each segment is a weighted average of four consecutive control points, and with $s \in [0, 1]$ along the segment:

$$B(s) = \begin{bmatrix} 1 & s & s^2 & s^3 \end{bmatrix} \frac{1}{6}\begin{bmatrix} 1 & 4 & 1 & 0 \\ -3 & 0 & 3 & 0 \\ 3 & -6 & 3 & 0 \\ -1 & 3 & -3 & 1 \end{bmatrix} \begin{bmatrix} P_k \\ P_{k+1} \\ P_{k+2} \\ P_{k+3} \end{bmatrix}.$$

The weights are never negative and always sum to 1, and the curve is $C^2$ across segments. Three properties follow:

- **Local control.** A control point affects only the four segments that use it. Moving waypoint 4 by 30°, with the waypoints used as control points, changes only four segments: by 5°, 20°, 20° and 5°. The 20° is the largest weight, $4/6$, times 30°.
- **Convex hull.** Each segment stays inside the convex hull of its four control points. A B-spline never overshoots its control polygon, which is useful for keeping a path inside a safe corridor.
- **Approximation.** The curve passes *near* the control points, not through them. With 7.1's waypoints as control points, it misses the interior ones by up to 15°.

To make a B-spline pass through points $Q_0, \dots, Q_n$, solve for control points with $(P_{i-1} + 4P_i + P_{i+1})/6 = Q_i$, which is tridiagonal again. With natural ends the result is *exactly* the natural cubic spline on uniform knots; the simulation finds them equal to $10^{-15}$. So interpolating brings back global behaviour. The real choice is between **interpolating** (pass through every point, global) and **approximating** (local control, close to the points). Motion planners that produce many intermediate points often prefer B-splines. When the waypoints themselves matter, as with taught poses or a weld seam, use an interpolating spline.

## 4. When to pass each waypoint

So far the knot times were given. Often they aren't: you have the waypoints and must decide when the robot passes each. Three standard choices space the knots by the distance between waypoints raised to a power $\alpha$:

$$t_{i+1} - t_i \;\propto\; \lVert p_{i+1} - p_i \rVert^{\alpha}, \qquad \alpha = 0 \text{ (uniform)},\; 0.5 \text{ (centripetal)},\; 1 \text{ (chord length)}.$$

Uniform knots give every segment the same time, however long or short it is. A short segment then has to be crossed slowly, and a long one quickly, so the curve swings wide around the short one. Here is a planar path through six waypoints, two of them only 0.18 m apart:

| Knot times | Path length | Farthest off the polyline | Self-crossings | Peak curvature |
|------------|-------------|---------------------------|----------------|----------------|
| Uniform | 5.850 m | 247 mm | **1 (a loop)** | 11 339 1/m |
| Centripetal | 5.794 m | 225 mm | 0 | 10.4 1/m |
| Chord length | 5.837 m | 201 mm | 0 | 2.8 1/m |

Uniform knots tie a tiny loop at the short segment, with a curvature over 11 000 per metre, a near-cusp. A robot following it would have to stop and spin there. The centripetal spacing is the "safe" choice for paths. For the closely related Catmull–Rom curves it is proven never to produce cusps or loops within a segment, and in practice splines behave the same way. Chord length gives the smoothest curve here, but it can overshoot on paths with sharp turns.

## 5. Timing a spline to the robot's limits

Knot times also decide how fast the robot moves. Stretching every knot time by a factor $k$ keeps the path the same and scales the derivatives: velocity by $1/k$, acceleration by $1/k^2$. The smallest stretch that respects every joint's limits is

$$k = \max_j \max\left(\frac{\max|\dot q_j|}{v_{max,j}},\ \sqrt{\frac{\max|\ddot q_j|}{a_{max,j}}}\right).$$

The peaks are cheap to find exactly. $\ddot q$ is linear on each segment, so its peak is at a knot. $\dot q$ is quadratic, so its peak is at a knot or where $\ddot q$ crosses zero.

Here is a six-joint arm through five waypoints, with 7.1's joint limits:

| Trajectory | Duration | Binding |
|------------|----------|---------|
| Spline, uniform knot times, then scaled | 3.718 s | joint 4, acceleration |
| Spline, centripetal knot times, then scaled | 2.893 s | joint 4, acceleration |
| Spline, chord-length knot times, then scaled | 3.680 s | joint 2, acceleration |
| Spline, each segment's duration tuned | **2.649 s** | every segment at a limit |
| Stop at every waypoint (7.2's synchronised trapezoids) | 2.660 s | four full stops |

The knot spacing matters even here, in joint space. Over 100 random sets of six waypoints, centripetal spacing gave the fastest move 69 times, chord length 30 times, and uniform once.

Scaling all knot times together leaves time on the table. Only one segment reaches a limit, and the others could go faster. Tuning each segment's duration means stretching segments that hit a limit and squeezing those that don't, until every segment just reaches one. With that tuning the spline takes 2.65 s. That is no faster than stopping at every waypoint with trapezoids (2.66 s)! A cubic's acceleration is a straight line within each segment, so it touches the limit only at instants. A trapezoid rides its limit for whole phases. The spline's advantage is not raw speed. It never stops and never jerks: its acceleration is continuous, where the trapezoids' jumps four times per stop. Going fastest *along a fixed path* is a separate problem, time-optimal path parameterisation, which drives the robot at its torque limits all along the path. Further reading has the details.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Spline Lab](tool.html) (works on the course website). **Waypoints**: drag points on a timeline and compare 7.1's piecewise cubic with natural and clamped splines, with linked velocity and acceleration plots and the energy ∫q̈². **Local**: drag one point of a path and watch the change spread through an interpolating spline but stay within four segments of a B-spline. **Knots**: drag waypoints in the plane and compare uniform, centripetal and chord-length knot times as a robot drives each path within a speed limit.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Solving the spline system with a general dense solver | Slow for long paths | It's tridiagonal: the Thomas algorithm is O(n) |
| Natural ends on a robot that must start and stop at rest | Nonzero velocity at the start: a jump from rest | Use clamped ends with zero velocity |
| Uniform knot times on unevenly spaced waypoints | Loops, cusps and wild swings near short segments | Centripetal (or chord-length) knot spacing |
| Expecting a B-spline to pass through its control points | The robot misses the taught poses | Interpolate (solve for control points), or use an interpolating spline |
| Editing one waypoint and assuming the rest of the path stays put | Small changes everywhere, a surprise far from the edit | Use B-splines when local edits matter |
| Scaling a spline's time by the velocity limit only | Acceleration limit exceeded | $k$ must cover both: $\max(v/v_{max}, \sqrt{a/a_{max}})$ |

---

## Check your understanding

<details>
<summary>1. Why can't 7.1's piecewise cubic with heuristic velocities have continuous acceleration, while a spline can?</summary>

Each cubic has four coefficients, and 7.1 spent them all on the position and velocity at both ends, with the velocities picked by a rule of thumb. The spline instead treats the knot velocities as unknowns. Equivalently it uses the knot accelerations as unknowns, which makes acceleration continuous by construction. It then chooses them so the velocity is continuous too.

</details>

<details>
<summary>2. A spline passes through 11 waypoints. How many unknowns and equations does the moment system have?</summary>

11 moments $M_0 \dots M_{10}$. There are 9 continuity equations at the interior knots plus 2 end conditions, so 11 equations in a tridiagonal 11 × 11 system.

</details>

<details>
<summary>3. In a long spline with evenly spaced knots, you move one waypoint. Roughly how much does the knot acceleration change five knots away, compared with the change at the knot next to the moved point?</summary>

It falls by about $2 - \sqrt3 \approx 0.268$ per knot, so four steps further it is $0.268^4 \approx 0.005$, about 0.5 % of the change next door.

</details>

<details>
<summary>4. A control point of a uniform cubic B-spline moves 30°. What is the most the curve can move, and how many segments move?</summary>

At most $\tfrac{4}{6} \times 30° = 20°$. That is where the moved point has its largest weight, at the knot the curve passes nearest to it. Only the four segments that use that control point move.

</details>

<details>
<summary>5. A spline trajectory takes 2.0 s and reaches 80 % of a joint's velocity limit and 150 % of its acceleration limit. How long must it take?</summary>

$k = \max(0.8, \sqrt{1.5}) = 1.225$, so 2.45 s. At that stretch the acceleration just reaches its limit and the velocity is at $0.8 / 1.225 = 65$ % of its limit.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/07-trajectory/03-splines/sim/spline_sim.py
```

It prints all four acts and plots them. You'll see a robot path under each knot spacing, with a zoom on the loop that uniform knot times make. There are also the accelerations through 7.1's via points, the effect of moving one waypoint on a spline and on a B-spline, and the six-joint arm timed to its limits. Try:

```bash
# move the waypoint further
python modules/07-trajectory/03-splines/sim/spline_sim.py --shift 60

# just the numbers
python modules/07-trajectory/03-splines/sim/spline_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/07-trajectory/03-splines
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `thomas` | Solving a tridiagonal system in O(n) |
| 2 | `spline_moments` | The spline's knot accelerations, natural or clamped |
| 3 | `spline_eval` | Position, velocity and acceleration from the moments |
| 4 | `acceleration_energy` | ∫q̈² dt, which the spline minimises |
| 5 | `knot_times` | Uniform, centripetal and chord-length spacing |
| 6 | `bspline_eval` | A uniform cubic B-spline from its control points |
| 7 | `bspline_interpolate` | Control points so the B-spline passes through the waypoints |
| 8 | `time_scale_factor` | The stretch that respects every joint's limits |
| 9 | `plan_joint_path` | Knot times, a clamped spline and time scaling together |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- L. Biagiotti and C. Melchiorri, *Trajectory Planning for Automatic Machines and Robots*, Springer: cubic splines, B-splines and smoothing splines for robot trajectories.
- C. de Boor, *A Practical Guide to Splines*, Springer: the classic on splines, B-splines and their properties.
- B. Siciliano, L. Sciavicco, L. Villani and G. Oriolo, *Robotics: Modelling, Planning and Control*, Springer: Chapter 4, on interpolating polynomials and splines through a sequence of points.
- C. Yuksel, S. Schaefer and J. Keyser, "Parameterization and applications of Catmull–Rom curves", *Computer-Aided Design*, 2011: why centripetal spacing has no loops or cusps.
- H. Pham, "A new approach to time-optimal path parameterization based on reachability analysis", *IEEE Transactions on Robotics*, 2018: going as fast as the torques allow along a fixed path.

**Previous:** [7.2 Trapezoidal and S-curve velocity profiles](../02-velocity-profiles/) · **Next:** [8.1 Differential drive and the unicycle model](../../08-mobile-kinematics/01-differential-drive/)
