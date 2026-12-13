# 4.1 The manipulator Jacobian

Module 3 used the Jacobian as a tool for solving IK: a matrix of derivatives to linearise with. This module takes it seriously as what it physically is, the map from **joint velocities to tool velocity**:

$$
\begin{bmatrix}\omega \\ v\end{bmatrix} = J(q)\,\dot q .
$$

Every robot controller evaluates this map hundreds of times a second. When the operator holds "+X" on the teach pendant, the controller inverts it to find the joint rates. When a person comes close, it applies it to the measured joint rates to check the tool's speed. Lesson 4.2 looks at where $J$ loses rank (singularities), and Lesson 4.3 at its transpose, which maps tool forces to joint torques. This lesson builds $J$ for any serial arm, in the three forms you will meet, and puts it to work.

> **Learning objectives.** By the end of this lesson you can:
> - write the velocity of any point of a rigid body from its angular velocity
> - build the geometric Jacobian of a serial arm, with revolute and prismatic joints, from its DH frames
> - convert between the geometric, space and body Jacobians, and move the reference point to a tool tip
> - compute the joint rates for a jog in the base or the tool frame, and the tool speed of a joint move
> - explain why the analytic (Euler-angle) Jacobian has singularities that the arm doesn't

---

## 1. Velocity of a rigid body

A rigid body moving in space has an **angular velocity** $\omega$ (axis and rate of its turning, the same for the whole body) and, at each of its points, a linear velocity. Pick one point as reference, moving at $v_A$. A point at offset $r = p_B - p_A$ turns about it, so (exercise 1)

$$
\boxed{\ v_B = v_A + \omega \times r\ }
$$

Six numbers, $(\omega, v_A)$, describe the motion of every point of the body. This is the **twist** of Lesson 1.5, written angular part first as in Lessons 2.4 and 3.2. Changing the reference point changes $v$ but not $\omega$. The difference $\omega \times r$ is perpendicular to $r$, so two points of a rigid body never approach or separate.

**One revolute joint.** A link turning at rate $\dot q$ about a unit axis $z$ through the point $o$ has $\omega = z\dot q$, and a point $p$ on it moves at $v = z \times (p - o)\,\dot q$: perpendicular to both the axis and the lever arm, and proportional to the distance from the axis.

**One prismatic joint.** A link sliding along $z$ at rate $\dot q$ has $\omega = 0$ and every point moves at $v = z\dot q$.

---

## 2. The geometric Jacobian

For a serial arm, joint velocities simply **add**. The tool's angular velocity is the sum of every joint's contribution, and so is its velocity, each joint swinging everything beyond it. Column $i$ of the Jacobian is the twist the tool would have if joint $i$ alone moved at 1 rad/s (or 1 m/s).

With DH frames (Lesson 2.3), joint $i$ moves about or along $z_{i-1}$, through the origin $o_{i-1}$. For a tool point $p$ (exercise 2):

$$
\boxed{\ J_i = \begin{bmatrix} z_{i-1} \\ z_{i-1} \times (p - o_{i-1}) \end{bmatrix}\ \text{(revolute)}, \qquad J_i = \begin{bmatrix} 0 \\ z_{i-1} \end{bmatrix}\ \text{(prismatic)}}
$$

All vectors are in base coordinates, read straight from the frames ${}^0T_{i-1}$ that forward kinematics computes anyway. No differentiation is needed. This is the **geometric Jacobian**: $6 \times n$, rows $(\omega; v)$, with $v$ the velocity of the chosen tool point.

> **Example: the planar arm again.** For the 2R arm of Lesson 3.2 (0.35, 0.30 m) at $(-40^\circ, 60^\circ)$, every $z$ is the page normal, and $z \times r$ turns $r$ by $90^\circ$. That's exactly Lesson 3.2's rule, and the $v_x, v_y$ rows are its $J = \begin{bmatrix} 0.122 & -0.103 \\ 0.550 & 0.282 \end{bmatrix}$. With $\dot q = (30, -20)^\circ$/s, joint 1 contributes $(0.064, 0.288)$ m/s and joint 2 $(0.036, -0.098)$. The tip moves at $(0.100, 0.190)$ m/s, or 214 mm/s.

> **Example: a SCARA with a sliding quill.** At $q = (30^\circ, 60^\circ, 0.1\text{ m}, 0)$ the tool is at $(0.303, 0.475, 0.24)$ m and
> $$J = \begin{bmatrix} 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \\ 1 & 1 & 0 & -1 \\ -0.475 & -0.300 & 0 & 0 \\ 0.303 & 0 & 0 & 0 \\ 0 & 0 & -1 & 0 \end{bmatrix}.$$
> Read it column by column. Joint 1 swings the tool about the base axis: $(-y, x)$. Joint 2 swings it about the elbow. The quill moves it straight down, since $z_2$ points down after the elbow's $\alpha = \pi$. Joint 4 only turns it, the other way, because its axis is upside down. The two zero rows say that a SCARA can't tilt its tool. Six rows, only four joints: it reaches a four-dimensional set of tool velocities.

**Check it numerically.** Any FK can be differentiated by central differences: $v$ from $\big(p(q + he_i) - p(q - he_i)\big)/2h$, and $\omega$ from $\dot R R^\top$, which is skew-symmetric with $\omega$ as its entries. On the six-axis arm, over 500 random configurations, the formula and finite differences agree to $2.6 \times 10^{-10}$.

---

## 3. Three Jacobians, one arm

You'll meet the same object in three forms. They hold the same information and differ only in the reference point and the coordinates.

| Form | $\omega$ in | $v$ is the velocity of | Natural with |
|---|---|---|---|
| Geometric $J$ | base frame | the tool point $p$, in base coordinates | DH frames; jogging; speed limits |
| Space $J_s$ (Lesson 2.4) | base frame | the body point at the **base origin**, in base coordinates | screw axes, $\log(T_d T^{-1})$ |
| Body $J_b$ (Lesson 3.2) | tool frame | the tool frame's origin, in **tool** coordinates | $\log(T^{-1} T_d)$; tool-frame jogging |

**Moving the reference point** (exercise 3). Section 1's rule, applied to every column: keep the angular rows and add $\omega \times r$ to the linear ones,

$$
J' = \begin{bmatrix} J_\omega \\ J_v - [r]\,J_\omega \end{bmatrix}.
$$

With $r = p$ this turns the space Jacobian into the geometric one. With $r = R\,r_{\text{tool}}$ it moves the geometric Jacobian from the flange to a gripper tip. The two Jacobians of the six-axis arm, from DH frames and from Lesson 2.4's screw axes, agree to $7 \times 10^{-16}$.

**Changing coordinates** (exercise 4). The body Jacobian is the space Jacobian seen from the tool, $J_b = [\mathrm{Ad}_{T^{-1}}] J_s$, the adjoint of Lesson 2.4. Equivalently, $J_b$ is the geometric Jacobian at the flange origin with both halves rotated by $R^\top$.

**A numerical Jacobian for any arm** (exercise 5). Lesson 3.2's pose error gives a check that needs only FK: column $i$ of the body Jacobian is

$$
\frac{\log\big(T^{-1} T(q + he_i)\big) - \log\big(T^{-1} T(q - he_i)\big)}{2h}.
$$

> **Example: the six-axis arm at its ready configuration** $(0, -100^\circ, 110^\circ, -100^\circ, -90^\circ, 0)$, with a 15 cm gripper pointing straight down at $(-0.407, -0.109, 0.207)$ m:
> $$J = \begin{bmatrix} 0 & 0 & 0 & 0 & -1 & 0 \\ 0 & -1 & -1 & -1 & 0 & 0 \\ 1 & 0 & 0 & 0 & 0 & -1 \\ 0.109 & -0.118 & 0.300 & 0.232 & 0 & 0 \\ -0.407 & 0 & 0 & 0 & -0.232 & 0 \\ 0 & -0.407 & -0.481 & -0.095 & 0 & 0 \end{bmatrix}.$$
> Joints 2, 3 and 4 share the axis direction $-y$: they are the three parallel axes. Joint 6's axis is the gripper's own axis and passes through the tip, so its linear entries are zero. It spins the gripper without moving the tip.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Jacobian Lab](tool.html) (works on the course website). **Velocities**: drive the joints of a planar arm and see each column's contribution add up at the tip, or at any point you drag along the arm. **Jogging**: hold the jog buttons in the base or tool frame and watch the joint rates the controller computes, open loop or closed loop. **Euler rates**: turn a frame at a steady angular velocity and watch the Euler-angle rates explode as the pitch nears $90^\circ$.

---

## 4. Jogging: from tool velocity to joint rates

To move the tool at a commanded $(\omega, v)$, solve $J\dot q = (\omega; v)$ for the joint rates (exercise 7). For a six-joint arm away from singularities, $J$ is square and invertible; otherwise use Lesson 3.3's damped least squares. Teach pendants offer two frames:

- **Base frame:** $v$ and $\omega$ are given in base coordinates. "+X" moves the tool parallel to the base's $x$ axis, whatever its orientation.
- **Tool frame:** they are given in tool coordinates, so rotate them first, $v_{\text{base}} = R\,v_{\text{tool}}$. "+Z" moves the tool along its own axis, the natural way to approach a part, and a rotation spins the tool about its own tip.

> **Example.** For "+X at 100 mm/s" at the ready configuration, the joint rates are $(0, -14.1, 11.4, 2.7, 0, 0)$ °/s. Only the three parallel joints move: they act like a planar 3R arm in the vertical plane, keeping the gripper pointing down. A spin about the tool's own axis moves joint 6 alone.

**Open loop drifts.** A controller can't integrate exactly: each cycle (8 ms here) it takes a straight step along the current tangent $J^{-1}V\,\Delta t$, and the tangent changes during the step. The simulation holds the button for 3 s:

| Jog | Open loop, worst drift | Closed loop, worst drift |
|---|---|---|
| +X in the base frame, 100 mm/s | 0.341 mm | 0.002 mm |
| Tilt about the tool's $x$, 20°/s (tip should stay put) | 0.461 mm | 0.006 mm |

The fix is the closed loop of every real controller: compare where the tool **is** with where it should be by now, and add a correction, $V_{\text{cmd}} = V + K\,(\text{pose error})$. This is Lesson 3.2's Newton step, run once per cycle. It also corrects for anything else, such as the arm sagging under a load.

---

## 5. Speed monitoring: from joint rates to tool velocity

The other direction is just as important. When a person may be close, the tool's speed is capped: 250 mm/s is the standard limit for manual "reduced speed" mode while teaching (ISO 10218-1), and collaborative cells set their own limits by risk assessment. A joint move looks gentle in joint space, but its tool speed depends on the configuration. The simulation's move from ready, peaking at 120 °/s per joint, lasts 0.94 s:

| Point | Peak speed |
|---|---|
| Gripper tip | 1284 mm/s |
| Wrist | 1100 mm/s |
| Elbow | 585 mm/s |

To keep the tip under 250 mm/s, every joint rate is scaled by $250/1284 = 0.195$ (exercise 6), and the move takes 4.81 s. Scaling all rates by the same factor keeps the path and slows the timing. The speed of any point on the arm comes from the same Jacobian, using only the joints before that point: here, the origin of the frame at the elbow or wrist. A real speed monitor checks several points, because on other moves the elbow can be the fastest part of the arm.

---

## 6. The analytic Jacobian and representation singularities

Some controllers describe the tool's orientation with Euler angles $\eta = (\psi, \theta, \phi)$ (ZYX: yaw, pitch, roll, Lesson 1.3) and want the rates $\dot\eta$, not $\omega$. The two are related by a $3 \times 3$ matrix whose columns are the three rotation axes where they currently sit (exercise 8):

$$
\omega = E(\eta)\,\dot\eta, \qquad E = \begin{bmatrix} 0 & -\sin\psi & \cos\psi\cos\theta \\ 0 & \cos\psi & \sin\psi\cos\theta \\ 1 & 0 & -\sin\theta \end{bmatrix}, \qquad \lvert\det E\rvert = \lvert\cos\theta\rvert.
$$

The **analytic Jacobian** maps joint rates to $(\dot\eta; \dot p)$ (exercise 9):

$$
J_A = \begin{bmatrix} E^{-1} & 0 \\ 0 & I \end{bmatrix} J .
$$

At $\theta = \pm 90^\circ$, $E$ is singular: that's gimbal lock, and the yaw and roll axes line up. Turning about the base $x$ axis at $\omega$ with $\psi = 0$ needs $\dot\phi = \omega/\cos\theta$ and $\dot\psi = \omega\tan\theta$: at $89^\circ$, 57 times the actual rotation rate.

The simulation turns the gripper at a steady 30 °/s through a pitch of $87^\circ$:

- yaw and roll rates peak at **572 °/s** and **573 °/s**;
- the joints never exceed **45 °/s**;
- the geometric Jacobian's condition number stays below **11**, while the analytic one reaches **154**.

Nothing happens to the arm. The singularity belongs to the three numbers chosen to describe its orientation, a **representation singularity**. That's why controllers do their velocity kinematics with $\omega$ (geometric or body Jacobians) and use Euler angles, if at all, only for display. A true **kinematic singularity**, where $J$ itself loses rank and the arm really can't move some way, is the subject of Lesson 4.2.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Using $z_i$, $o_i$ instead of $z_{i-1}$, $o_{i-1}$ | Every column off by one joint; FK checks still pass | In standard DH, joint $i$ moves about $z_{i-1}$ |
| $(p - o)\times z$ instead of $z \times (p - o)$ | Every linear velocity reversed | Axis first: $\omega \times r$ |
| Linear rows for the flange when the tool tip is wanted | Jogs and speed limits wrong by the tool's length | `shift_reference` by $R\,r_{\text{tool}}$ |
| Mixing $(v; \omega)$ and $(\omega; v)$ orderings | A Jacobian that "works" for pure translations only | Fix one convention (here $\omega$ first) and stick to it |
| Body twist with a space Jacobian | Correct at the home pose, wrong elsewhere | $J_b = [\mathrm{Ad}_{T^{-1}}]J_s$ |
| Tool-frame jog without rotating by $R$ | "+Z" moves along the base $z$ | $v_{\text{base}} = R\,v_{\text{tool}}$ |
| Integrating $\dot q = J^{-1}V$ open loop | The tool slowly leaves the line | Feed back the pose error every cycle |
| Euler-angle rates as an orientation velocity | Rates explode near pitch $\pm 90^\circ$ | Use $\omega$; Euler angles only for display |

---

## Check your understanding

<details>
<summary>1. A wheel of radius 0.3 m rolls without slipping at 2 m/s. How fast does the top of the wheel move, and the contact point?</summary>

Take the contact point as reference: it is momentarily at rest, $v_A = 0$. The wheel turns at $\omega = 2/0.3$ rad/s. The top is at $r = 0.6$ m straight up, so $\lvert\omega \times r\rvert = 4$ m/s: twice the speed of the axle, which is at 0.3 m and moves at 2 m/s.

</details>

<details>
<summary>2. Why does the Jacobian of a revolute joint contain z × (p − o) and not the derivative of some formula?</summary>

Turning joint $i$ rotates everything beyond it rigidly about the line through $o_{i-1}$ along $z_{i-1}$. A rigid rotation at unit rate moves the point $p$ at $z \times (p - o)$ (Section 1). Differentiating FK gives the same vector, but the geometry gives it directly from the frames FK already computed.

</details>

<details>
<summary>3. The last joint of the six-axis arm has a zero linear part at the gripper tip. What does that mean, and when would it not be zero?</summary>

The gripper tip lies on joint 6's axis, so turning joint 6 spins the gripper about its tip without moving it. With an offset tool, such as a gripper finger off the axis or a bent welding torch, the tip is off the axis, and joint 6 moves it on a circle: $z \times (p - o) \ne 0$.

</details>

<details>
<summary>4. A joint move is scaled by 0.5 to obey a tool speed limit. Does the tool follow the same path?</summary>

Yes. Every joint rate is halved at every instant, so the configurations are visited in the same order, just twice as slowly; the path in joint space and therefore in Cartesian space is unchanged. Only the timing changes. (Accelerations drop by a factor of four.)

</details>

<details>
<summary>5. A controller reports "singular" whenever the tool points straight sideways, although the arm moves perfectly well there. What's the likely bug?</summary>

It works with an analytic Jacobian built on Euler angles, whose rate matrix $E$ is singular at pitch $\pm 90^\circ$ (here, tool pointing sideways). The arm's geometric Jacobian is fine. Working with angular velocity, or another Euler sequence whose singularity lies elsewhere, removes it.

</details>

---

## Your turn

### 1. Run the simulation
The simulation checks three Jacobians against each other, jogs the six-axis arm open and closed loop, measures the speed of the tool, wrist and elbow during a joint move, and turns the tool through an Euler-angle singularity.

```bash
python modules/04-velocity-kinematics/01-manipulator-jacobian/sim/jog_and_speed_sim.py
```

Predict **before** you run it: which joints move for a "+X" jog with the gripper pointing down? How much slower must the joint move run to keep the tip under 250 mm/s? Then experiment:

```bash
# a looser speed limit
python modules/04-velocity-kinematics/01-manipulator-jacobian/sim/jog_and_speed_sim.py --limit 0.5

# a faster joint move
python modules/04-velocity-kinematics/01-manipulator-jacobian/sim/jog_and_speed_sim.py --joint-speed 180

# just the numbers
python modules/04-velocity-kinematics/01-manipulator-jacobian/sim/jog_and_speed_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/04-velocity-kinematics/01-manipulator-jacobian
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `point_velocity` | $v_B = v_A + \omega \times r$ |
| 2 | `geometric_jacobian` | Columns from DH frames, revolute and prismatic |
| 3 | `shift_reference` | Moving the reference point; space → geometric |
| 4 | `body_from_space` | $J_b = [\mathrm{Ad}_{T^{-1}}]J_s$ |
| 5 | `numerical_body_jacobian` | Finite differences on the pose, for any FK |
| 6 | `speed_limit_scale` | Slowing a move to a tool speed limit |
| 7 | `jog_rates` | Joint rates for a base- or tool-frame jog |
| 8 | `euler_zyx_rate_matrix` | Euler-angle rates and $\omega$ |
| 9 | `analytic_jacobian` | The analytic Jacobian and its singularity |

The DH, product-of-exponentials and SE(3) logarithm helpers of Lessons 2.3, 2.4 and 3.2 are given at the top of the file. Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Chapter 5 (velocity kinematics: space and body Jacobians). Free online.
- B. Siciliano, L. Sciavicco, L. Villani and G. Oriolo, *Robotics: Modelling, Planning and Control*, Chapter 3 (the geometric and analytic Jacobians).
- M. W. Spong, S. Hutchinson and M. Vidyasagar, *Robot Modeling and Control*, Chapter 4 (velocity kinematics with DH frames).
- ISO 10218-1 (safety of industrial robots, including the 250 mm/s reduced-speed mode) and ISO/TS 15066 (collaborative robots), for how speed limits near people are set.

**Previous:** [3.3 Damped least squares and redundancy](../../03-inverse-kinematics/03-damped-least-squares/) · **Next:** [4.2 Singularities and the manipulability ellipse](../02-singularities/)
