# 1.2 Rotations in 3D: Rotation Matrices and SO(3)

A quadrotor's flight controller runs a loop hundreds of times a second: read the gyroscope, update "which way am I facing?", correct the motors. A robot arm's wrist must point a gripper at a cup. A phone turns its screen when you tilt it. All three need to represent, combine and update **orientation in 3D**.

In Lesson 1.1, orientation was one angle, and rotations added up like numbers. In 3D that comfort disappears. There are three degrees of freedom, and **the order of rotations changes the result**. This lesson builds the representation that handles 3D properly, the rotation matrix, and ends by integrating a real gyroscope signal with it.

> **Learning objectives.** By the end of this lesson you can:
> - build ${}^{A}R_{B}$ from the axes of $\{B\}$, and read those axes back off any rotation matrix
> - state and check the defining properties of $SO(3)$
> - write the elementary rotations $R_x, R_y, R_z$ and explain the sign pattern of $R_y$
> - show with a concrete example that 3D rotations do not commute, and read a product in both the fixed and moving frames
> - derive Rodrigues' formula and convert between a rotation matrix and axis–angle
> - integrate gyroscope readings into orientation without leaving $SO(3)$

---

## 1. From 2D to 3D: what carries over

Almost everything from Lesson 1.1 survives unchanged:

| Idea | 2D (Lesson 1.1) | 3D (this lesson) |
|------|-----------------|------------------|
| Columns of ${}^{A}R_{B}$ | axes of $\{B\}$ in $\{A\}$ | same |
| Inverse | $R^{\mathsf T}$ | same |
| Composition | ${}^{A}R_{C} = {}^{A}R_{B}\,{}^{B}R_{C}$ | same |
| Fixed vs moving frame | pre- vs post-multiply | same |
| Degrees of freedom | 1 | **3** |
| Commutative? | yes | **no** |

Throughout, frames are **right-handed**: $\hat{\mathbf z} = \hat{\mathbf x} \times \hat{\mathbf y}$. Axes are drawn x red, y green, z blue, and world $z$ points up.

---

## 2. The rotation matrix: columns are axes

Let $\{B\}$ share its origin with $\{A\}$. The argument from 1.1 works word for word: a point with ${}^{B}\mathbf{p} = (u, v, w)$ is reached by walking $u$ along $\hat{\mathbf x}_B$, $v$ along $\hat{\mathbf y}_B$ and $w$ along $\hat{\mathbf z}_B$. So

$$
{}^{A}\mathbf{p} = u\,{}^{A}\hat{\mathbf x}_B + v\,{}^{A}\hat{\mathbf y}_B + w\,{}^{A}\hat{\mathbf z}_B
= \underbrace{\begin{bmatrix} {}^{A}\hat{\mathbf x}_B & {}^{A}\hat{\mathbf y}_B & {}^{A}\hat{\mathbf z}_B \end{bmatrix}}_{{}^{A}R_{B}} {}^{B}\mathbf{p}.
$$

Each entry is a dot product between one axis of $A$ and one axis of $B$, which is why rotation matrices are also called **direction cosine matrices**:

$$
{}^{A}R_{B} = \begin{bmatrix}
\hat{\mathbf x}_A\!\cdot\!\hat{\mathbf x}_B & \hat{\mathbf x}_A\!\cdot\!\hat{\mathbf y}_B & \hat{\mathbf x}_A\!\cdot\!\hat{\mathbf z}_B \\
\hat{\mathbf y}_A\!\cdot\!\hat{\mathbf x}_B & \hat{\mathbf y}_A\!\cdot\!\hat{\mathbf y}_B & \hat{\mathbf y}_A\!\cdot\!\hat{\mathbf z}_B \\
\hat{\mathbf z}_A\!\cdot\!\hat{\mathbf x}_B & \hat{\mathbf z}_A\!\cdot\!\hat{\mathbf y}_B & \hat{\mathbf z}_A\!\cdot\!\hat{\mathbf z}_B
\end{bmatrix}.
$$

Reading **down a column** gives an axis of $B$ in $A$'s coordinates. Reading **along a row** gives an axis of $A$ in $B$'s coordinates. That second fact is the whole reason the inverse is the transpose.

**Worked example.** A camera is mounted so that its $x$ axis points along the robot's $y$, its $y$ along the robot's $z$, and its $z$ along the robot's $x$. Write the columns straight down:

$$
{}^{R}R_{C} = \begin{bmatrix} 0 & 0 & 1 \\ 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}.
$$

No trigonometry was needed. This is the most common way rotation matrices are actually built in practice, for sensor mounts, CAD frames and URDF files.

<!-- tool: tool.html height=680 -->
> **Interactive:** [Open the Rotation Lab](tool.html) (runs on the course website)

In the **Columns are axes** tab, drag the body to spin it and watch each coloured column track the matching coloured axis. The dashed drop-lines are the direction cosines.

---

## 3. The group SO(3)

The three columns are unit length and mutually perpendicular, so

$$
R^{\mathsf T} R = I \qquad\text{and}\qquad \det R = +1.
$$

- $R^{\mathsf T}R = I$ gives **6 independent constraints** (3 unit lengths and 3 right angles) on 9 numbers. That leaves $9 - 6 = 3$ degrees of freedom, as expected for orientation in 3D.
- $\det R = \hat{\mathbf x}_B \cdot (\hat{\mathbf y}_B \times \hat{\mathbf z}_B) = +1$ says $\{B\}$ is right-handed. An orthogonal matrix with $\det = -1$ is a mirror reflection, which no physical motion can produce.
- Inverse: $R^{-1} = R^{\mathsf T}$, and ${}^{B}R_{A} = ({}^{A}R_{B})^{\mathsf T}$.
- Rotations preserve lengths, angles and cross products: $R(\mathbf a \times \mathbf b) = R\mathbf a \times R\mathbf b$.

The set of all such matrices, under multiplication, is the **special orthogonal group** $SO(3)$. "Group" means the product of two rotations is a rotation, every rotation has an inverse, and $I$ is the "do nothing" rotation. It does **not** mean $AB = BA$.

> **Why use 9 numbers for 3 DOF?** The redundancy buys you a representation with no singularities (Lesson 1.3 shows what goes wrong with 3-number representations) and composition by plain matrix multiplication. The price is that numerical errors can push a matrix **off** $SO(3)$. Section 7 shows this happening and how to fix it.

---

## 4. Elementary rotations

Rotating about one coordinate axis leaves that axis fixed and turns the other two exactly as in 2D:

$$
R_x(\theta)=\begin{bmatrix}1&0&0\\0&\cos\theta&-\sin\theta\\0&\sin\theta&\cos\theta\end{bmatrix},\quad
R_y(\theta)=\begin{bmatrix}\cos\theta&0&\sin\theta\\0&1&0\\-\sin\theta&0&\cos\theta\end{bmatrix},\quad
R_z(\theta)=\begin{bmatrix}\cos\theta&-\sin\theta&0\\\sin\theta&\cos\theta&0\\0&0&1\end{bmatrix}.
$$

**Why is $R_y$'s minus sign at the bottom?** The axes cycle as $x \to y \to z \to x$. A rotation about $z$ turns $x$ toward $y$. A rotation about $x$ turns $y$ toward $z$. A rotation about $y$ turns $z$ toward $x$, so in $R_y$ the "first" axis of the 2D block is $z$, not $x$. Written in the usual $x, z$ order, the block looks transposed. If you're ever unsure, check one column: $R_y(90^\circ)$ must send $\hat{\mathbf z}$ to $+\hat{\mathbf x}$, so column 3 is $(1, 0, 0)$. ✓

---

## 5. Composition, and why order matters

Composition works exactly as in 2D, with the same cancellation rule: ${}^{A}R_{C} = {}^{A}R_{B}\,{}^{B}R_{C}$. But now **order matters even for pure rotations**:

$$
R_x(90^\circ)\,R_z(90^\circ) = \begin{bmatrix}0&-1&0\\0&0&-1\\1&0&0\end{bmatrix}
\;\neq\;
\begin{bmatrix}0&0&1\\1&0&0\\0&1&0\end{bmatrix} = R_z(90^\circ)\,R_x(90^\circ).
$$

Try it with a book: turn it 90° about one edge, then 90° about another, then reset and do the same two turns in the opposite order. It ends up in a different place. (The second product, by the way, is exactly the camera mount from the worked example in Section 2.)

### Two readings of one product

As in Lesson 1.1, $R_{\text{new}} = R\,M$ applies $M$ about the body's **own current axes** (moving frame), and $R_{\text{new}} = M\,R$ applies it about the **world axes** (fixed frame). It follows that a product like $R_z(\beta)\,R_x(\alpha)$, starting from $I$, can be read two equivalent ways:

| Reading | Steps |
|---------|-------|
| **Moving frame** (read left to right) | rotate $\beta$ about $z$, then $\alpha$ about the body's **new** $x$ |
| **Fixed frame** (read right to left) | rotate $\alpha$ about world $x$, then $\beta$ about world $z$ |

Both describe the same final orientation. The **Order matters** tab plays $R_x R_z$ and $R_z R_x$ side by side, using the moving-frame reading, so you can watch the two bodies diverge.

---

## 6. Axis–angle and Rodrigues' formula

**Euler's rotation theorem:** every rotation in 3D, however it was built, is a *single* rotation by some angle $\theta$ about some fixed axis $\hat{\mathbf k}$. (The axis is the eigenvector of $R$ with eigenvalue $1$: the one direction the rotation leaves alone.)

To build $R$ from $(\hat{\mathbf k}, \theta)$, split a vector $\mathbf v$ into its part along the axis and its part perpendicular to it:

$$
\mathbf v_{\parallel} = (\hat{\mathbf k}\cdot\mathbf v)\,\hat{\mathbf k}, \qquad \mathbf v_{\perp} = \mathbf v - \mathbf v_{\parallel}.
$$

The parallel part does not move. The perpendicular part rotates by $\theta$ in the plane spanned by $\mathbf v_\perp$ and $\hat{\mathbf k} \times \mathbf v$:

$$
\mathbf v' = \mathbf v_{\parallel} + \cos\theta\,\mathbf v_{\perp} + \sin\theta\,(\hat{\mathbf k}\times\mathbf v).
$$

To write this as a matrix, define the **skew-symmetric** (cross-product) matrix

$$
[\mathbf k]_\times = \begin{bmatrix} 0 & -k_z & k_y \\ k_z & 0 & -k_x \\ -k_y & k_x & 0 \end{bmatrix}, \qquad [\mathbf k]_\times\,\mathbf v = \mathbf k \times \mathbf v.
$$

Using $\mathbf v_\perp = -[\hat{\mathbf k}]_\times^2\,\mathbf v$ (two cross products with a unit vector project onto the plane, with a sign flip), the result collapses to **Rodrigues' formula**:

$$
\boxed{\;R(\hat{\mathbf k}, \theta) = I + \sin\theta\,[\hat{\mathbf k}]_\times + (1 - \cos\theta)\,[\hat{\mathbf k}]_\times^2\;}
$$

**Going back (matrix → axis–angle).** Take the trace of Rodrigues' formula ($\operatorname{tr}[\hat{\mathbf k}]_\times = 0$, $\operatorname{tr}[\hat{\mathbf k}]_\times^2 = -2$):

$$
\operatorname{tr} R = 1 + 2\cos\theta \;\Rightarrow\; \theta = \arccos\frac{\operatorname{tr}R - 1}{2}, \qquad
[\hat{\mathbf k}]_\times = \frac{R - R^{\mathsf T}}{2\sin\theta}.
$$

Two special cases need care in code:
- $\theta \approx 0$: no rotation, so the axis is undefined. Any axis works.
- $\theta \approx \pi$: $\sin\theta \approx 0$ and the formula divides by zero. Use $R + I = 2\hat{\mathbf k}\hat{\mathbf k}^{\mathsf T}$ instead and take a non-zero column.

The product $\boldsymbol\phi = \theta\hat{\mathbf k}$ is called the **rotation vector**, and the map $\boldsymbol\phi \mapsto R$ is the **exponential map**, $R = \exp([\boldsymbol\phi]_\times)$. (Expand the matrix exponential as a power series and Rodrigues' formula drops out.) The **Axis–angle** tab lets you aim the axis, sweep $\theta$, and watch a point travel around its circle.

A useful consequence: the **angle between two orientations** $R_1, R_2$ is the angle of the relative rotation $R_1^{\mathsf T}R_2$. This is how orientation error is measured in the simulation below.

---

## 7. Angular velocity: integrating a gyroscope

A rotating body's orientation $R(t)$ changes continuously. Differentiate $R^{\mathsf T}R = I$:

$$
\dot R^{\mathsf T} R + R^{\mathsf T}\dot R = 0 \;\Rightarrow\; R^{\mathsf T}\dot R \text{ is skew-symmetric} \;\Rightarrow\; R^{\mathsf T}\dot R = [\boldsymbol\omega_b]_\times.
$$

So

$$
\boxed{\;\dot R = R\,[\boldsymbol\omega_b]_\times = [\boldsymbol\omega_s]_\times\,R, \qquad \boldsymbol\omega_s = R\,\boldsymbol\omega_b\;}
$$

where $\boldsymbol\omega_b$ is the angular velocity in **body** coordinates and $\boldsymbol\omega_s$ the same angular velocity in **world** (space) coordinates. A gyroscope is bolted to the body, so it measures $\boldsymbol\omega_b$. The body-frame form, with $R$ on the left, is the one to integrate.

**Exact update.** If $\boldsymbol\omega_b$ is constant over one sample period $\Delta t$, the body turns by angle $\lVert\boldsymbol\omega_b\rVert\Delta t$ about $\hat{\boldsymbol\omega}_b$, so

$$
R_{k+1} = R_k\,\exp\!\big([\boldsymbol\omega_b]_\times\Delta t\big) = R_k\,R\!\left(\hat{\boldsymbol\omega}_b,\ \lVert\boldsymbol\omega_b\rVert\Delta t\right).
$$

The product of rotations is a rotation, so $R_k$ stays in $SO(3)$ forever (up to round-off).

**The tempting shortcut.** Forward Euler, $R_{k+1} = R_k\,(I + [\boldsymbol\omega_b]_\times\Delta t)$, looks fine but is **not** a rotation. With $S = [\boldsymbol\omega_b]_\times\Delta t$ and $S^{\mathsf T} = -S$:

$$
(I+S)^{\mathsf T}(I+S) = I - S^2 \neq I.
$$

Every step stretches the axes perpendicular to $\boldsymbol\omega$ by a factor of $\sqrt{1 + \lVert\boldsymbol\omega\rVert^2\Delta t^2}$. At 50 Hz and 1.5 rad/s that's only $1 + 4.5\times10^{-4}$ per step, but after 20 seconds (1000 steps) the axes are about **57 % too long**, and the "rotation matrix" is now a shear-and-stretch. The **Integrating ω** tab shows this happening live.

Two standard fixes:
1. Use the exponential update above.
2. Re-orthonormalise after each step (Gram–Schmidt, or the SVD projection $R \leftarrow UV^{\mathsf T}$, which gives the nearest rotation matrix).

Even perfect integration cannot fix a **biased gyro**. A bias of $0.01$ rad/s, which is typical for a cheap MEMS IMU, can add up to $0.6^\circ$ of error every second (exactly that much for a body that is not rotating, less when tumbling partly averages it out), and nothing in the gyro signal reveals it. That is why real systems fuse the gyroscope with gravity (accelerometer) and heading (magnetometer, vision) measurements, which is the subject of Module 9.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Wrong sign in $R_y$ | Pitch goes the wrong way | Check that $R_y(90^\circ)$ sends $\hat{\mathbf z} \to \hat{\mathbf x}$ |
| Multiplying rotations in the wrong order | Correct for single-axis tests, wrong for combined motions | Decide: body axes (post-multiply) or world axes (pre-multiply)? |
| Integrating the gyro as $\dot R = [\boldsymbol\omega]_\times R$ | Fine while level, wrong once tilted | The gyro measures the **body** rate: $\dot R = R[\boldsymbol\omega_b]_\times$ |
| Forward-Euler integration of $R$ | Axes grow, $\det R$ drifts from 1 | Exponential update, or re-orthonormalise |
| `arccos` of a trace slightly above 3 | `NaN` angle for tiny rotations | Clip the argument to $[-1, 1]$ |
| Dividing by $\sin\theta$ near $\theta = \pi$ | Axis explodes for half-turns | Use $R + I = 2\hat{\mathbf k}\hat{\mathbf k}^{\mathsf T}$ |
| Checking $R^{\mathsf T}R = I$ with `==` | Never true in floating point | Use a tolerance |

---

## Check your understanding

<details>
<summary>1. A matrix has orthonormal columns but det = −1. What is it, physically?</summary>

A reflection, possibly combined with a rotation. It turns a right-handed frame into a left-handed one, which no physical motion can do. It is in $O(3)$ but not in $SO(3)$.

</details>

<details>
<summary>2. What is the axis and angle of R_z(90°)·R_x(90°)?</summary>

Its trace is $0$, so $\cos\theta = -\tfrac12$ and $\theta = 120^\circ$. The skew part gives the axis $\hat{\mathbf k} = \tfrac{1}{\sqrt3}(1, 1, 1)$. Sanity check: rotating $120^\circ$ about the diagonal cycles $x \to y \to z \to x$, which is exactly what the matrix's columns say.

</details>

<details>
<summary>3. A drone is pitched nose-down. Its gyro reads ω_b = (0, 0, 1) rad/s. Is it spinning about the world's vertical?</summary>

No. It is spinning about its own $z$ axis, which is tilted. The world-frame rate is $\boldsymbol\omega_s = R\,\boldsymbol\omega_b$, the body's $z$ column scaled by 1 rad/s. Integrating $\dot R = [\boldsymbol\omega_b]_\times R$ would wrongly treat it as a yaw about world $z$.

</details>

<details>
<summary>4. Why does forward Euler stretch the frame instead of shrinking it?</summary>

$(I+S)^{\mathsf T}(I+S) = I - S^2$, and for skew-symmetric $S$, $-S^2$ is positive semidefinite (it equals $\lVert\mathbf s\rVert^2 I - \mathbf s\mathbf s^{\mathsf T}$). So column lengths can only grow. Geometrically, each Euler step moves a point along the *tangent* to its circle, which always ends up slightly outside the circle.

</details>

<details>
<summary>5. How many numbers does it take to store an orientation, and why do we often use more?</summary>

Three is the minimum, since there are 3 DOF. But every 3-number representation has singularities somewhere (Lesson 1.3 shows gimbal lock). Rotation matrices (9 numbers) and quaternions (4 numbers, Lesson 1.4) avoid this, at the cost of constraints that must be maintained numerically.

</details>

---

## Your turn

### 1. Run the simulation
A body tumbles through 20 s of time-varying rotation. A simulated gyro reports $\boldsymbol\omega_b$ at 50 Hz, and three integrators race to track the true orientation.

```bash
python modules/01-spatial-math/02-3d-rotations/sim/imu_attitude_sim.py
```

Then experiment:

```bash
# only the naive integrator, so you can watch the frame inflate
python modules/01-spatial-math/02-3d-rotations/sim/imu_attitude_sim.py --methods euler

# a realistic cheap-gyro bias: no integrator can fix this
python modules/01-spatial-math/02-3d-rotations/sim/imu_attitude_sim.py --bias 0.01 --noise 0.005

# integrate as if the gyro measured world-frame rates
python modules/01-spatial-math/02-3d-rotations/sim/imu_attitude_sim.py --bug space-frame

# a slower IMU makes every error bigger
python modules/01-spatial-math/02-3d-rotations/sim/imu_attitude_sim.py --rate 20
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/01-spatial-math/02-3d-rotations
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `rotx`, `roty`, `rotz` | Elementary rotations |
| 2 | `is_rotation` | Checking membership in $SO(3)$ |
| 3 | `skew`, `unskew` | The cross-product matrix and back |
| 4 | `axis_angle_to_R` | Rodrigues' formula |
| 5 | `R_to_axis_angle` | The inverse, including the $\theta \approx \pi$ case |
| 6 | `angle_between` | Orientation error |
| 7 | `orthonormalize` | Projecting back onto $SO(3)$ with the SVD |
| 8 | `integrate_gyro` | The exponential update |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Sections 3.2.1 to 3.2.3 (rotation matrices, angular velocity, exponential coordinates).
- P. Corke, *Robotics, Vision and Control*, 3rd ed., Section 2.3.
- J. Solà, J. Deray, D. Atchuthan, "A micro Lie theory for state estimation in robotics", arXiv:1812.01537. The clearest short guide to $\exp$ and $\log$ on $SO(3)$, and a preview of where this lesson leads.

**Previous:** [1.1 Coordinate frames and 2D rigid transforms](../01-2d-transforms/) · **Next:** [1.3 Euler angles, gimbal lock, axis–angle](../03-euler-angles/)
