# 4.2 Singularities and the manipulability ellipse

Lesson 4.1 built the Jacobian, the map from joint rates to the tool's velocity, and inverted it to jog the tool. That inversion fails at some configurations: $J$ loses rank, some direction of tool motion can't be produced by **any** joint rates, and close by, ordinary tool speeds need enormous joint speeds. These configurations are **singularities**. Every arm has them, and a robot programmer meets them as a jog that stops with "singularity" on the pendant, or a straight-line move that sends the wrist spinning half a turn in a fraction of a second.

This lesson finds the singularities, measures how close an arm is to one, and shows what to do about them.

> **Learning objectives.** By the end of this lesson you can:
> - find the singular configurations of an arm from $\det J$, and name the six-axis arm's three kinds
> - draw the velocity and force ellipses of a configuration from the SVD of $J$, and explain why one is the other turned inside out
> - compute the manipulability and the condition number, and pick a posture with them
> - find the tool motions lost and the joint motions that do nothing at a singularity
> - predict the joint speeds of a move near a singularity, and choose between avoiding, slowing down and damping

---

## 1. Where the Jacobian loses rank

A configuration $q$ is **singular** when $J(q)$ has lower rank than it normally has. For a square $J$, such as a six-joint arm moving the tool in six dimensions, that's simply

$$
\det J(q) = 0 .
$$

At a singularity two things happen together, two faces of the same rank loss (Section 4 makes them precise):

- some direction of tool motion is **lost**: no joint rates produce it;
- some joint motion does **nothing** at the tool: a self-motion, at least for an instant.

**The two-link arm.** With link lengths $l_1, l_2$ and the tip as the tool point (Lesson 2.1),

$$
J = \begin{bmatrix} -l_1 s_1 - l_2 s_{12} & -l_2 s_{12} \\ l_1 c_1 + l_2 c_{12} & l_2 c_{12} \end{bmatrix}, \qquad \det J = l_1 l_2 \sin\theta_2 .
$$

The arm is singular when $\theta_2 = 0$ (stretched straight) or $\theta_2 = 180^\circ$ (folded back). Stretched, both joints move the tip perpendicular to the arm, and nothing moves it along the arm: the lost direction is radial, straight out from the base, which makes sense because the tip is already as far out as it can go. These **boundary singularities** sit on the edge of the workspace. **Interior singularities** lie inside it, where the arm could otherwise move freely, and they are the dangerous ones, because a path can cross them by accident.

Note that $\det J$ doesn't depend on $\theta_1$: turning the whole arm about the base changes nothing about its ability to move. That's general. Singularities depend on the arm's shape, not on where it points.

---

## 2. The six-axis arm's three singularities

For the six-axis arm of Lessons 2.3 to 4.1, the determinant of the geometric Jacobian factors neatly. The simulation checks this against the numerical determinant at 500 random configurations, with agreement to $10^{-16}$:

$$
\det J = -a_2 a_3 \,\underbrace{\sin\theta_3}_{\text{elbow}}\,\underbrace{\sin\theta_5}_{\text{wrist}}\,\underbrace{\left(a_2 c_2 + a_3 c_{23} + d_5 s_{234}\right)}_{\text{shoulder}} .
$$

Each factor is one kind of singularity (exercise 8 names them):

| Singularity | Condition | Geometry | Lost tool motion |
|---|---|---|---|
| **Elbow** | $\theta_3 = 0$ or $180^\circ$ | upper arm and forearm in line, stretched or folded | along the line from shoulder to wrist |
| **Wrist** | $\theta_5 = 0$ or $180^\circ$ | axes 4 and 6 parallel | a rotation, and with this offset wrist some translation with it |
| **Shoulder** | the third factor $= 0$ | the wrist passes over the axis of joint 1 | sideways, out of the arm's vertical plane |

The elbow singularity is a boundary singularity of the arm's reach. The other two are interior, and the **wrist singularity** is met constantly: whenever the tool points along the forearm's direction, axes 4 and 6 line up and turning one is the same as turning the other. The joint motion that does nothing is then mostly joints 4 and 6 turning in opposite directions (the simulation finds $(0, -0.05, -0.10, 0.77, 0, -0.62)$; joints 2 and 3 join in slightly because this wrist's axes are offset rather than crossing at a point).

Notice what isn't in the determinant: $\theta_1$ and $\theta_6$. Turning the base or the last joint never makes the arm more or less singular.

---

## 3. The velocity and force ellipses

Being singular is yes or no. Engineering needs to know **how close**. The answer comes from the singular value decomposition of Lesson 3.3:

$$
J = U \Sigma V^T, \qquad \sigma_1 \ge \sigma_2 \ge \dots \ge 0 .
$$

Feed in every joint velocity of unit size, $\lVert \dot q \rVert = 1$. The tool velocities $J\dot q$ fill an ellipse (an ellipsoid in 3D, a hyper-ellipsoid in 6D): the **velocity (manipulability) ellipse**. Its axes point along the columns of $U$, with half-lengths $\sigma_i$ (exercise 2). A long axis is a direction the tool moves easily; a short one is a direction it resists. As the arm nears a singularity the smallest $\sigma$ goes to zero and the ellipse **squashes flat**. At the singularity it is a line, the lost direction being the one the flat ellipse has no thickness in.

The **force ellipse** asks the reverse question. Joint torques and tool forces are related by $\tau = J^T F$ (the subject of Lesson 4.3). The tool forces that need unit torque, $\lVert \tau \rVert = 1$, fill an ellipse with the **same axes** and **reciprocal** half-lengths $1/\sigma_i$ (exercise 3). Where the arm moves fast it pushes weakly, and the other way around, like a gearbox. At a singularity the force ellipse becomes infinitely long: a stretched arm holds a load along its own length with no torque at all, because the links carry it. A weightlifter at the top of a squat, knees locked straight, uses exactly this.

**Example.** The planar arm with $l_1 = 0.35$, $l_2 = 0.30$ m at $\theta = (-40^\circ, 60^\circ)$ has $\sigma = (0.621, 0.146)$. The tip moves 4.2 times more easily one way than the other, and pushes 4.2 times harder in the slow direction: the force ellipse has half-lengths $(1/0.146, 1/0.621) = (6.83, 1.61)$ N per N·m.

Units need care in 6D. Rows of $J$ for angular velocity (rad/s) and linear velocity (m/s) don't compare, so the ellipsoid's shape depends on the length you choose to compare them with. A common fix is to study the translational $3 \times n$ block on its own, or to scale the angular rows by a characteristic length of the arm.

---

## 4. Measuring distance to a singularity

Three numbers come from the singular values:

| Measure | Formula | Meaning |
|---|---|---|
| **Manipulability** | $w = \sqrt{\det(JJ^T)} = \sigma_1\sigma_2\cdots\sigma_m$ | volume of the velocity ellipse (exercise 1) |
| **Smallest singular value** | $\sigma_{\min}$ | the speed of the slowest tool direction per unit joint speed |
| **Condition number** | $\kappa = \sigma_{\max}/\sigma_{\min} \ge 1$ | how far from round the ellipse is (exercise 4) |

All three show a singularity: $w = 0$, $\sigma_{\min} = 0$, $\kappa = \infty$. They disagree about what is **best**.

**The two-link arm.** Here $w = l_1 l_2 \lvert\sin\theta_2\rvert$, largest at $\theta_2 = 90^\circ$, with the tip at a distance $\sqrt{l_1^2 + l_2^2}$ from the base. Human arms work in roughly this posture when writing or using tools: elbow bent near a right angle. But the ellipse at $90^\circ$ isn't round. The condition number, which depends only on $\theta_2$, is smallest a little further round (exercise 9):

- with equal links, at $\cos\theta_2 = -\tfrac{2}{3}$, that's $\theta_2 = 131.8^\circ$, where $\kappa = 1.618$, the golden ratio;
- with $l_1 = 0.35$, $l_2 = 0.30$ m, at $\theta_2 = 134.0^\circ$, where $\kappa = 1.31$;
- with $l_1 = \sqrt 2\, l_2$, at $\theta_2 = 135^\circ$, where $\kappa = 1$: an **isotropic** posture, where the tip moves and pushes equally well in every direction.

Volume measures how much the arm can do, roundness how evenly it does it. Designers use both to choose link lengths and to place a task inside the workspace, and controllers use $\sigma_{\min}$ or $w$ to switch on damping (Section 6).

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Singularity Lab](tool.html) (works on the course website). **Ellipse**: drag a two- or three-link arm and watch the velocity ellipse at the tip squash flat as it nears a singularity, or switch to the force ellipse and watch it stretch. **Workspace map**: colour the whole workspace by manipulability or condition number and change the link ratio to find the isotropic ring. **Through a singularity**: send the tip along a straight line past the base and watch the shoulder's speed climb as the line gets closer, with exact inverse kinematics or with damping.

---

## 5. Joint speeds near a singularity

Near a singularity, inverting $J$ divides by small numbers. Using the SVD,

$$
\dot q = J^{-1} V = \sum_i \frac{u_i^T V}{\sigma_i}\, v_i ,
$$

so the part of the commanded tool velocity along the weakest direction $u_{\min}$ is divided by $\sigma_{\min}$. The joint rates grow like $1/\sigma_{\min}$ (exercise 5). Close to a singularity $\sigma_{\min}$ shrinks roughly in proportion to the distance from it, so the joint speeds grow like one over that distance.

**The wrist flip.** The simulation drives the six-axis arm's gripper 30 cm sideways in a straight line at up to 250 mm/s with its orientation held fixed, set $\alpha$ away from the orientation that would put $\theta_5$ exactly through zero. The closest pass has $\lvert\theta_5\rvert = \alpha$:

| $\alpha$ | peak $\dot\theta_4$ | peak $\dot\theta_6$ | $\theta_4$ turns in the pass (±0.1 s) | slow down to stay under 180 °/s |
|---|---|---|---|---|
| $10^\circ$ | 157 °/s | 130 °/s | $30^\circ$ | not needed |
| $5^\circ$ | 318 °/s | 259 °/s | $58^\circ$ | 1.8× |
| $2^\circ$ | 798 °/s | 645 °/s | $115^\circ$ | 4.4× |
| $1^\circ$ | 1597 °/s | 1289 °/s | $155^\circ$ | 8.9× |
| $0.5^\circ$ | 3190 °/s | 2572 °/s | $179^\circ$ | 17.7× |

Halve the miss and the wrist turns twice as fast: the peak speed is proportional to $1/\alpha$. The total swing doesn't shrink: joints 4 and 6 still turn about half a turn in opposite directions, but in less and less time. That's the **wrist flip**, and it explains the rule of thumb in robot programming to keep $\theta_5$ away from zero on straight-line moves. With $\alpha = 0$ exactly the move needs an instantaneous half turn, which no motor can make.

Along the closest pass the manipulability falls to 3.8% of its starting value. On the $10^\circ$ line it only falls to 57%. Singularities are sharp: they hurt only very close by, which is why paths that just miss them are the problem.

Most controllers stop the robot rather than let a joint exceed its speed limit, so the operator sees the move abort halfway with a singularity error.

---

## 6. Living with singularities

There is no way to remove a singularity of an arm; there are only ways to avoid it or to pass it gracefully. For the closest pass above ($\alpha = 0.5^\circ$):

| Strategy | Fastest joint | On the path? | Cost |
|---|---|---|---|
| Exact IK at full speed | 3190 °/s | yes | impossible: 18 times over the limit |
| Exact IK, the move slowed 17.7× | 180 °/s | yes | 31.9 s instead of 1.8 s |
| Adaptive damped least squares | 166 °/s | off by up to 4.8 mm and $0.8^\circ$ | a path error near the singularity |

- **Avoid it.** Plan the cell so the tasks sit in well-conditioned regions: choose the robot's mounting, tilt the tool a few degrees, or pick the IK branch that keeps $\theta_5$ away from zero. Tilting by $10^\circ$ made the problem disappear in the table of Section 5.
- **Slow down.** Scale the timing of the move so the fastest joint stays under its limit (Lesson 4.1's time scaling, with the joint limits instead of the tool's). The path is exact but the move takes longer.
- **Damp it.** Lesson 3.3's adaptive damped least squares switches damping on only when $\sigma_{\min}$ falls below a threshold. The joints stay within their limits at full speed, and the tool leaves the path briefly in the nearly lost direction, then comes back.
- **Move in joint space.** Near a singularity, a joint-space move between two poses doesn't care: it just interpolates the joint angles. The straight line in Cartesian space is lost.
- **Add a joint.** A redundant arm (Lesson 3.3) can use its extra freedom to keep away from singularities while following the path. Seven-axis arms do this.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Testing $\det J = 0$ exactly | Never true in floating point; the arm "is never singular" | Compare $\sigma_{\min}$ (or $w$) against a threshold |
| Using $\det J$ for a non-square $J$ | Error, or nonsense for a redundant arm | $w = \sqrt{\det(JJ^T)}$ works for any $m \le n$ |
| Mixing angular and linear rows in one ellipsoid | Shape and $\kappa$ change with the units chosen | Study the blocks separately, or scale by a characteristic length |
| Taking the force ellipse's axes as $1/\sigma$ in the order of $\sigma$ | Long and short axes swapped | Same axes $U$; the slowest direction is the strongest |
| Reading low manipulability as "the arm is slow everywhere" | Over-conservative limits | Look at the ellipse: only one direction may be weak |
| Planning a straight line that just misses the singularity | A sudden wrist flip in the middle of a move | Tilt the tool, change the IK branch, or move in joint space |
| Planning for $\theta_5 = 0$ because there "the wrist is straight" | A singular pose at the target | Teach poses with the wrist bent a few degrees |

---

## Check your understanding

<details>
<summary>1. A two-link arm has equal links of 0.3 m. Where in its workspace are its singularities, and which are on the boundary?</summary>

$\det J = l_1 l_2 \sin\theta_2 = 0$ at $\theta_2 = 0$ (stretched: the outer circle, radius 0.6 m) and $\theta_2 = 180^\circ$ (folded: the tip back at the base, radius 0). Both are on the boundary of the workspace; with equal links the inner "boundary" shrinks to the single point at the base. With unequal links the folded singularity becomes an inner circle of radius $\lvert l_1 - l_2 \rvert$.

</details>

<details>
<summary>2. The velocity ellipse of a configuration has half-lengths 0.8 and 0.1 m/s per rad/s. What is the condition number, and what does the force ellipse look like?</summary>

$\kappa = 0.8/0.1 = 8$. The force ellipse has the same axes and half-lengths $1/0.8 = 1.25$ and $1/0.1 = 10$ N per N·m: long where the velocity ellipse is short. The arm moves 8 times more easily along the first axis and pushes 8 times harder along the second.

</details>

<details>
<summary>3. Why do det J and the manipulability not depend on θ1 or θ6 for the six-axis arm?</summary>

Turning joint 1 rotates the entire arm about the base axis. Every column of $J$ is rotated by the same rotation, $J \to \mathrm{diag}(R, R)\,J$, and that doesn't change the determinant or the singular values. Turning joint 6 spins only the gripper, about the axis the tool point lies on: no joint axis moves and neither does the tool point, so $J$ doesn't change at all. Neither joint changes the arm's shape.

</details>

<details>
<summary>4. Line A passes 2° from the wrist singularity and line B passes 0.5° from it, both at the same tool speed. How do their peak wrist speeds compare?</summary>

The peak joint speed grows like $1/\alpha$, so line B's is about four times line A's (the simulation: 3190 against 798 °/s). The wrist swings about the same half turn in both cases; B just does it four times faster.

</details>

<details>
<summary>5. Damping keeps the joint speeds bounded. Why not damp all the time?</summary>

Damping trades accuracy for speed in every direction, not just the lost one: with constant $\lambda$ the tool lags and leaves the path even far from singularities (Lesson 3.3). Adaptive damping turns it on only when $\sigma_{\min}$ is small, so the path is exact where the arm can follow it, and the error appears only where it must.

</details>

---

## Your turn

### 1. Run the simulation
The simulation checks the factored determinant, prints the lost motion and self-motion at each kind of singularity, drives the six-axis arm along straight lines closer and closer to the wrist singularity, and compares exact IK, slowing down and damping through the closest pass.

```bash
python modules/04-velocity-kinematics/02-singularities/sim/wrist_flip_sim.py
```

Predict **before** you run it: if the line passes twice as close to the singularity, how much faster does joint 4 turn? Does the wrist swing further, or just faster? Then experiment:

```bash
# a slower move
python modules/04-velocity-kinematics/02-singularities/sim/wrist_flip_sim.py --speed 0.1

# closer still
python modules/04-velocity-kinematics/02-singularities/sim/wrist_flip_sim.py --alphas 4 1 0.25 0.1

# just the numbers
python modules/04-velocity-kinematics/02-singularities/sim/wrist_flip_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/04-velocity-kinematics/02-singularities
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `manipulability` | $w = \sqrt{\det(JJ^T)}$ |
| 2 | `velocity_ellipse` | Axes and half-lengths from the SVD |
| 3 | `force_ellipse` | Same axes, reciprocal lengths |
| 4 | `condition_number` | $\kappa = \sigma_{\max}/\sigma_{\min}$, infinite when singular |
| 5 | `peak_joint_rate` | Joint speeds for a tool velocity near a singularity |
| 6 | `lost_directions` | Tool motions no joint rates can produce |
| 7 | `self_motions` | Joint motions that don't move the tool |
| 8 | `singularity_type` | Elbow, wrist or shoulder, from the factored $\det J$ |
| 9 | `best_condition_2r` | The two-link arm's best-conditioned posture |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Sections 5.3 and 5.4 (singularities, manipulability ellipsoids). Free online.
- B. Siciliano, L. Sciavicco, L. Villani and G. Oriolo, *Robotics: Modelling, Planning and Control*, Sections 3.3 and 3.9 (kinematic singularities, manipulability ellipsoids).
- T. Yoshikawa, "Manipulability of robotic mechanisms," *International Journal of Robotics Research* 4(2), 1985: the paper that introduced $w$.
- J. K. Salisbury and J. J. Craig, "Articulated hands: force control and kinematic issues," *International Journal of Robotics Research* 1(1), 1982: the condition number and isotropic postures.

**Previous:** [4.1 The manipulator Jacobian](../01-manipulator-jacobian/) · **Next:** [4.3 Statics: mapping forces to joint torques](../03-statics/)
