# 1.3 Euler Angles, Gimbal Lock and Axis–Angle

Ask a pilot how the aircraft is oriented and you'll hear three numbers: **heading, pitch and bank**. Ask a robot arm's teach pendant, a drone's ground station or a URDF file, and you'll get three numbers too: roll, pitch, yaw. Three numbers is the minimum for 3 DOF, and people find them easy to picture.

Lesson 1.2 used nine numbers (a rotation matrix) instead. This lesson explains why. Every three-number description of orientation **breaks somewhere**. For Euler angles the breakdown has a name, **gimbal lock**: it nearly caught out Apollo 11, and it still crashes flight software that integrates Euler angles naively. You'll see exactly where the breakdown comes from, how to convert safely, and how to choose a representation that doesn't break where your robot operates.

> **Learning objectives.** By the end of this lesson you can:
> - build a rotation matrix from Euler angles for any sequence, intrinsic or extrinsic, and convert between the two readings
> - extract yaw–pitch–roll from a rotation matrix with `atan2`, including the gimbal-lock case
> - show algebraically why one degree of freedom vanishes at pitch $= \pm 90^\circ$
> - derive the Euler-angle rate equations and explain why they blow up at the singularity
> - interpolate orientations along the shortest path using axis–angle, and explain what goes wrong when Euler angles are interpolated
> - choose a representation for a given job

---

## 1. Euler angles: three rotations about coordinate axes

An **Euler-angle sequence** builds any orientation from three elementary rotations (Lesson 1.2, Section 4), one per angle:

$$
R = R_{a_1}(q_1)\,R_{a_2}(q_2)\,R_{a_3}(q_3), \qquad a_i \in \{x, y, z\},\ a_1 \neq a_2 \neq a_3.
$$

Consecutive axes must differ (two rotations about the same axis just add up), which leaves **12 sequences** in two families:

| Family | Sequences | Example use |
|--------|-----------|-------------|
| **Tait–Bryan** (three different axes) | XYZ, XZY, YXZ, YZX, ZXY, **ZYX** | yaw–pitch–roll for aircraft, ships, drones, mobile robots |
| **Proper Euler** (first axis = last axis) | XYX, XZX, YXY, YZY, **ZXZ**, ZYZ | spinning tops, orbital mechanics, some robot wrists |

### Intrinsic vs extrinsic

The same product can be read two ways, just as in Lessons 1.1 and 1.2:

- **Intrinsic** (moving axes), read **left to right**: rotate $q_1$ about $a_1$, then $q_2$ about the **new** $a_2$, then $q_3$ about the **newest** $a_3$. Often written $z$–$y'$–$x''$.
- **Extrinsic** (fixed axes), read **right to left**: rotate $q_3$ about the world's $a_3$, then $q_2$ about the world's $a_2$, then $q_1$ about the world's $a_1$.

So **intrinsic ZYX and extrinsic XYZ (with the angles in reverse order) are the same matrix**. This is the single biggest source of confusion with Euler angles. Software libraries disagree about which they mean, so always check the documentation, or test a single non-trivial case.

### Yaw–pitch–roll (this course's default)

We use intrinsic **ZYX**: yaw $\psi$ about $z$, then pitch $\theta$ about the new $y$, then roll $\phi$ about the newest $x$. ROS's URDF `rpy` attribute, documented as roll, pitch, yaw about the fixed X, Y, Z axes, is the extrinsic reading of the same matrix. Abbreviating $c_\theta = \cos\theta$ and so on:

$$
R = R_z(\psi)R_y(\theta)R_x(\phi) =
\begin{bmatrix}
c_\psi c_\theta & c_\psi s_\theta s_\phi - s_\psi c_\phi & c_\psi s_\theta c_\phi + s_\psi s_\phi \\
s_\psi c_\theta & s_\psi s_\theta s_\phi + c_\psi c_\phi & s_\psi s_\theta c_\phi - c_\psi s_\phi \\
-s_\theta & c_\theta s_\phi & c_\theta c_\phi
\end{bmatrix}.
$$

> **Sign check for $z$-up frames.** This course uses $x$ forward, $y$ left, $z$ up. Here a **positive pitch tips the nose down**, because $R_y(\theta)$ sends $\hat{\mathbf x}$ to $(\cos\theta, 0, -\sin\theta)$. Aerospace texts often use $z$ **down** (the NED convention), where positive pitch is nose up. The algebra is identical; only the intuition flips.

---

## 2. From a rotation matrix back to angles

Read the entries of the matrix above that contain the fewest angles:

$$
r_{31} = -\sin\theta, \qquad \frac{r_{21}}{r_{11}} = \tan\psi, \qquad \frac{r_{32}}{r_{33}} = \tan\phi.
$$

Use `atan2` so that every quadrant comes out right:

$$
\boxed{\;\theta = \operatorname{atan2}\!\left(-r_{31},\ \sqrt{r_{11}^2 + r_{21}^2}\right),\qquad
\psi = \operatorname{atan2}(r_{21},\ r_{11}),\qquad
\phi = \operatorname{atan2}(r_{32},\ r_{33})\;}
$$

The square root makes $\cos\theta \ge 0$, so this picks the solution with $\theta \in [-90^\circ, 90^\circ]$. There is always a second solution, $(\psi + \pi,\ \pi - \theta,\ \phi + \pi)$, which describes the **same orientation**. Euler angles are not unique, so never test two orientations for equality by comparing their angles.

**Worked example.** The camera mount from Lesson 1.2 was $R = \begin{bmatrix} 0&0&1\\1&0&0\\0&1&0 \end{bmatrix}$. Here $r_{31} = 0$ gives $\theta = 0$, $\psi = \operatorname{atan2}(1, 0) = 90^\circ$ and $\phi = \operatorname{atan2}(1, 0) = 90^\circ$. Check: $R_z(90^\circ)R_y(0)R_x(90^\circ) = R_z(90^\circ)R_x(90^\circ)$, which is exactly the product computed in Lesson 1.2. ✓

The formulas for $\psi$ and $\phi$ divide (implicitly) by $\cos\theta$. When $\cos\theta = 0$ both arguments of each `atan2` are zero, and the angles are **undefined**. That is not a bug in the formula. It is the subject of the next section.

<!-- tool: tool.html height=700 -->
> **Interactive:** [Open the Gimbal Lab](tool.html) (runs on the course website)

In the **Gimbal rig** tab, set pitch to $90^\circ$ and move the yaw and roll sliders. They now do the same thing.

---

## 3. Gimbal lock

### The algebra
Put $\theta = 90^\circ$ ($s_\theta = 1$, $c_\theta = 0$) into the matrix and use the angle-difference identities:

$$
R\big|_{\theta = 90^\circ} =
\begin{bmatrix}
0 & \sin(\phi - \psi) & \cos(\phi - \psi) \\
0 & \cos(\phi - \psi) & -\sin(\phi - \psi) \\
-1 & 0 & 0
\end{bmatrix}.
$$

$\psi$ and $\phi$ only appear as the difference $\phi - \psi$. Every pair with the same difference gives the **same orientation**. Two knobs now control one degree of freedom, and one direction of rotation can't be reached by any small change of the angles. (At $\theta = -90^\circ$, the sum $\phi + \psi$ plays the same role.)

### The geometry
In the intrinsic reading, yaw turns about world $z$, and roll turns about the body's $x$ axis *after* pitching. At $\theta = 90^\circ$ the body's $x$ axis has been tipped straight down onto world $z$, so the first and third rotation axes coincide. A physical gimbal (three nested rings, as in the tool) then has two rings spinning about the same line. To turn the body about the one remaining direction, the outer and inner rings would have to swing through large angles in an instant.

The Apollo spacecraft used a three-gimbal inertial platform. The flight software warned the crew as they approached lock, and Apollo 11 command module pilot Michael Collins famously joked about asking for a fourth gimbal for Christmas. Modern inertial units are strapdown: the sensors are bolted to the body, and orientation is computed in software (Lesson 1.2's exponential update). There are no physical gimbals to lock, but **software that stores Euler angles inherits exactly the same singularity**.

### The rates blow up
Differentiating $R = R_z(\psi)R_y(\theta)R_x(\phi)$ (the same way as $\dot R = R[\boldsymbol\omega_b]_\times$ in 1.2) relates the body angular velocity $\boldsymbol\omega_b = (p, q, r)$ to the angle rates:

$$
\begin{bmatrix} p \\ q \\ r \end{bmatrix} =
\underbrace{\begin{bmatrix} 1 & 0 & -s_\theta \\ 0 & c_\phi & s_\phi c_\theta \\ 0 & -s_\phi & c_\phi c_\theta \end{bmatrix}}_{J(\phi, \theta)}
\begin{bmatrix} \dot\phi \\ \dot\theta \\ \dot\psi \end{bmatrix},
\qquad \det J = \cos\theta.
$$

Inverting $J$ gives the rate equations that every textbook flight simulator integrates:

$$
\dot\phi = p + (q\,s_\phi + r\,c_\phi)\tan\theta, \qquad
\dot\theta = q\,c_\phi - r\,s_\phi, \qquad
\dot\psi = \frac{q\,s_\phi + r\,c_\phi}{\cos\theta}.
$$

As $\theta \to \pm 90^\circ$, a perfectly ordinary, bounded angular velocity demands unbounded $\dot\phi$ and $\dot\psi$. A real flight almost never passes *exactly* through the singularity, but passing near it is enough. In this lesson's simulation, an aircraft flying a loop never turns faster than about $120^\circ$/s, yet its ZYX angles must change at over $60{,}000^\circ$/s near the top. An attitude filter updating at a fixed gyro rate can't follow that, and it comes out of the loop with a heading error that never goes away. Updating faster helps, but the closer the pass, the faster you need to go, without limit.

> **The body is fine; the coordinates are not.** Nothing physical happens at pitch $90^\circ$: a rigid body can rotate about any axis at any time. The failure belongs entirely to the description. It is a *coordinate singularity*, like longitude at the North Pole: you can walk across the pole without trouble, but your longitude changes by $180^\circ$ in a single step.

---

## 4. Every 3-number representation has a singularity

You might hope another sequence avoids the problem. It doesn't: it only **moves** the problem.

- Every **Tait–Bryan** sequence locks when its **middle** angle is $\pm 90^\circ$ (here $\det J = \pm\cos q_2$).
- Every **proper Euler** sequence locks when its middle angle is $0$ or $180^\circ$ ($\det J = \pm\sin q_2$). For ZXZ that is the *level* attitude, which is a terrible choice for an aircraft but natural for a spinning top that is always tilted.

This is a theorem, not bad luck: **no three-parameter representation of 3D orientation is both global and free of singularities** (Stuelpnagel, 1964). The practical rule is to put the singularity where your system never goes:

| System | Usual choice | Singular at |
|--------|-------------|-------------|
| Car, ship, ground robot | ZYX yaw–pitch–roll | nose pointing straight up or down (never happens) |
| Airliner, camera gimbal | ZYX | vertical climb or dive (rare) |
| Aerobatic aircraft, spacecraft, VR headset, drone acrobatics | **don't use Euler angles internally**: rotation matrix or quaternion | none |

Using Euler angles for **display and input**, while storing orientation as a matrix or quaternion internally, is the standard pattern. It gives people readable numbers without ever integrating through a singularity.

---

## 5. Axis–angle revisited: the rotation vector

Lesson 1.2 introduced Rodrigues' formula $R = \exp([\theta\hat{\mathbf k}]_\times)$ and its inverse. Bundling axis and angle into the **rotation vector** $\boldsymbol\phi = \theta\hat{\mathbf k}$ gives another three-number representation. The inverse map is the **log map**:

$$
\boldsymbol\phi = \log(R), \qquad \lVert\boldsymbol\phi\rVert = \theta \in [0, \pi].
$$

The rotation vector has a singularity too, but in a much more convenient place:

- **Near the identity it is perfect.** Small rotations become small vectors, and they add almost like ordinary vectors. That's why orientation *errors* are usually expressed as rotation vectors, in controllers and in the Kalman filters of Module 9.
- **At $\theta = \pi$ it is ambiguous**: $\pi\hat{\mathbf k}$ and $-\pi\hat{\mathbf k}$ are the same rotation, so the log map jumps there.

### Interpolating orientations
To move smoothly from $R_0$ to $R_1$ (for a camera move, a robot wrist, or a keyframe animation), rotate at constant speed about the single axis that connects them:

$$
\boxed{\;R(s) = R_0\,\exp\!\big(s\,\log(R_0^{\mathsf T}R_1)\big), \qquad s \in [0, 1]\;}
$$

This is the **geodesic**, the shortest path in orientation space. It sweeps exactly the angle between $R_0$ and $R_1$, at a constant rate. Lesson 1.4 implements the same idea with quaternions (SLERP).

The tempting alternative, **linear interpolation of the Euler angles**, goes wrong in two ways:

1. **Wrap-around.** Going from yaw $170^\circ$ to yaw $-170^\circ$ is a $20^\circ$ turn, but the numbers differ by $340^\circ$. Naive interpolation swings the long way round.
2. **Wrong path, wrong speed.** Even with wrapping handled, each angle changes independently, so the body follows a longer, curved path at an uneven rate. Near gimbal lock the angles themselves misbehave: two orientations $20^\circ$ apart can differ by $180^\circ$ in both yaw *and* roll, so the angles sweep about nine times further than the body actually turns.

The **Interpolation** tab of the Gimbal Lab races the two methods.

---

## 6. Choosing a representation

| Representation | Numbers | Singularities | Composition | Interpolation | Typical use |
|----------------|---------|---------------|-------------|---------------|-------------|
| Rotation matrix | 9 (6 constraints) | none | matrix product | via log/exp | kinematics, transforms, rendering |
| Euler angles | 3 | gimbal lock | convert to matrix first | poor | human input/output, URDF, logs |
| Rotation vector (axis–angle) | 3 | ambiguous at $\pi$ | not directly | natural (geodesic) | small errors, estimation, control |
| Unit quaternion (Lesson 1.4) | 4 (1 constraint) | none (double cover) | quaternion product | SLERP | attitude estimation, games, VR, drones |

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Mixing up intrinsic and extrinsic conventions | Matches for single-axis tests, wrong for combined ones | Check the docs, then test a known non-trivial case |
| Using `asin(-r31)` for pitch, then dividing by `cos` | `NaN` or huge numbers near $\pm 90^\circ$ | Use the `atan2` formulas, and handle the lock case explicitly |
| Comparing Euler angles for equality | Two "different" triples are the same orientation | Compare matrices, or use the angle between them |
| Integrating angle rates as $\dot{\mathbf q} = \boldsymbol\omega$ | Correct only for one axis at a time | Use the rate equations, or better, integrate $R$ directly |
| Integrating Euler rates near pitch $\pm 90^\circ$ | Angle rates spike to hundreds of times the body rate; a permanent attitude error remains | Store attitude as a matrix or quaternion |
| Linear interpolation of Euler angles | Long way round, wobbly paths | Geodesic interpolation $R_0\exp(s\log(R_0^{\mathsf T}R_1))$ |
| Forgetting to wrap angle differences | 359° turns instead of 1° | Wrap differences to $(-\pi, \pi]$ |

---

## Check your understanding

<details>
<summary>1. A library returns Euler angles "XYZ, extrinsic, (a, b, c)". Write the rotation matrix.</summary>

Extrinsic XYZ means rotate $a$ about world $x$, then $b$ about world $y$, then $c$ about world $z$. Each new world-frame rotation pre-multiplies, so $R = R_z(c)R_y(b)R_x(a)$. That is our intrinsic ZYX with yaw $c$, pitch $b$ and roll $a$.

</details>

<details>
<summary>2. Pitch is exactly 90°. A converter returns yaw = 30°, roll = 0°. Another returns yaw = 0°, roll = 30°. Can both be right?</summary>

The first has $\phi - \psi = -30^\circ$ and the second has $\phi - \psi = +30^\circ$. Only the difference is defined at $\theta = +90^\circ$, so they are different orientations, and at most one of them is right. A triple of yaw $= 0^\circ$, roll $= -30^\circ$ *would* agree with the first. Converters handle the lock case by fixing one angle (commonly roll $= 0$) and putting everything into the other.

</details>

<details>
<summary>3. Which orientations lock ZXZ, and why is ZXZ a poor choice for a drone?</summary>

ZXZ locks when the middle angle is $0$ or $180^\circ$, so when the body's $z$ axis is parallel to world $z$, which means level (or upside down). A drone spends most of its time near level, so it would sit next to the singularity all the time.

</details>

<details>
<summary>4. Gyro reads p = 0, q = 0, r = 1 rad/s while pitch is 89°. What does ψ̇ come out as, and is the body really spinning that fast?</summary>

With roll $= 0$: $\dot\psi = r/\cos 89^\circ \approx 57$ rad/s, and also $\dot\phi = r\tan 89^\circ \approx 57$ rad/s. The body is turning at only 1 rad/s. The huge numbers are the coordinates struggling near the pole.

</details>

<details>
<summary>5. Why do orientation-error controllers use the rotation vector rather than Euler-angle differences?</summary>

Near zero error, the rotation vector is singularity-free and behaves like an ordinary 3D vector: its direction is the axis to correct about, and its length is how far to go. Euler-angle differences depend on the convention, wrap around, and misbehave near lock.

</details>

---

## Your turn

### 1. Run the simulation
An aircraft flies level, rolls to a 90° knife-edge, rolls back, then flies a full vertical loop. A gyro sampled at 100 Hz feeds four attitude integrators: three Euler-angle sequences (ZYX, XYZ, ZXZ), each updating its angles once per sample from the rate equations, and a rotation matrix using the exponential update from Lesson 1.2.

```bash
python modules/01-spatial-math/03-euler-angles/sim/aerobatics_euler_sim.py
```

Predict **before** you run it: which part of the flight hurts ZYX, which hurts XYZ, and why should ZXZ be uncomfortable for the whole flight? The printed report shows how much error each phase adds to each integrator, the peak angle rate each one had to follow, and how close each came to its singularity. Then experiment:

```bash
# 10x faster updates: the errors shrink, but 10x the computation, and closer passes need more
python modules/01-spatial-math/03-euler-angles/sim/aerobatics_euler_sim.py --rate 1000

# a smoother pilot flies closer to the singularities, even with a better (RK4) update
python modules/01-spatial-math/03-euler-angles/sim/aerobatics_euler_sim.py --method rk4 --wobble 0.1

# just the aircraft convention
python modules/01-spatial-math/03-euler-angles/sim/aerobatics_euler_sim.py --sequences ZYX
```

Notice that the matrix integrator gets the same gyro samples and stays exact in every run.

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/01-spatial-math/03-euler-angles
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `ypr_to_R` | Building ZYX yaw–pitch–roll |
| 2 | `R_to_ypr` | Extraction with `atan2`, including gimbal lock |
| 3 | `euler_to_R` | Any sequence, intrinsic or extrinsic |
| 4 | `euler_rate_matrix` | $\boldsymbol\omega_b = J(\mathbf q)\,\dot{\mathbf q}$ for any sequence |
| 5 | `is_gimbal_locked` | Detecting the singularity |
| 6 | `euler_rates` | Solving for $\dot{\mathbf q}$ from gyro readings |
| 7 | `log_so3`, `exp_so3` | The rotation vector |
| 8 | `interpolate` | Geodesic interpolation |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- J. Diebel, "Representing Attitude: Euler Angles, Unit Quaternions, and Rotation Vectors", Stanford, 2006. A compact reference with every conversion written out.
- J. Stuelpnagel, "On the Parametrization of the Three-Dimensional Rotation Group", *SIAM Review* 6(4), 1964. The proof that 3 numbers are never enough.
- K. M. Lynch and F. C. Park, *Modern Robotics*, Appendix B (other representations of rotations).
- REP 103, "Standard Units of Measure and Coordinate Conventions" (ROS). Read it once before you trust any `rpy` in the wild.

**Previous:** [1.2 Rotations in 3D](../02-3d-rotations/) · **Next:** [1.4 Quaternions](../04-quaternions/)
