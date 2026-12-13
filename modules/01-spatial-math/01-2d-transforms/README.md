# 1.1 Coordinate Frames and 2D Rigid Transforms

A mobile robot's lidar reports an obstacle **2.0 m straight ahead**. Where is that obstacle on the map?

You can't answer from the measurement alone. "Straight ahead" is relative to the lidar. The lidar is bolted somewhere on the robot, and the robot is somewhere in the room. Getting from the measurement to the map means chaining three frames: sensor → robot → world. Every robot, from a vacuum cleaner to a surgical arm, runs this computation thousands of times a second, and ROS keeps a whole subsystem (`tf2`) just to track it.

This lesson builds the tool for that job: the **rigid transform**. We stay in 2D, where you can draw every step. Lesson 1.5 lifts the same ideas to 3D almost unchanged.

> **Learning objectives.** By the end of this lesson you can:
> - say what "point $p$ expressed in frame $\{A\}$" means, and write it as ${}^{A}\mathbf{p}$
> - derive the 2D rotation matrix, and explain why its columns are the rotated frame's axes
> - build, compose and invert $3\times3$ homogeneous transforms
> - read one transform in three ways: a pose, a change of coordinates, and a motion
> - predict whether a motion should be pre- or post-multiplied, and why order matters

---

## 1. Frames and notation

A **frame** $\{A\}$ is an origin $O_A$ plus a pair of perpendicular unit axes $\hat{\mathbf{x}}_A, \hat{\mathbf{y}}_A$. We always use **right-handed** frames: rotating $\hat{\mathbf{x}}$ by $+90^\circ$ (counter-clockwise) gives $\hat{\mathbf{y}}$.

A point $p$ is a place in space. It has no coordinates until you pick a frame. We write

$$
{}^{A}\mathbf{p} = \begin{bmatrix} {}^{A}p_x \\ {}^{A}p_y \end{bmatrix}
$$

for the coordinates of $p$ **measured in** $\{A\}$. The same point has different coordinates in $\{B\}$, written ${}^{B}\mathbf{p}$. The leading superscript is not decoration. Adding ${}^{A}\mathbf{p} + {}^{B}\mathbf{q}$ is a bug, the same way adding metres to feet is.

The frames used throughout this course:

| Frame | Meaning |
|-------|---------|
| $\{W\}$ | world (or map): fixed, the reference for everything else |
| $\{R\}$ | robot body: moves with the robot, $x$ pointing forward |
| $\{S\}$ | sensor: bolted to the robot somewhere |

The axes are always drawn **x red, y green** (and later z blue).

---

## 2. Rotation in the plane

Let $\{B\}$ share its origin with $\{A\}$ but be rotated by angle $\theta$ (counter-clockwise positive). What is ${}^{A}\mathbf{p}$ given ${}^{B}\mathbf{p} = (u, v)$?

**Step 1: write $B$'s axes in $A$.** With basic trigonometry,

$$
{}^{A}\hat{\mathbf{x}}_B = \begin{bmatrix} \cos\theta \\ \sin\theta \end{bmatrix},
\qquad
{}^{A}\hat{\mathbf{y}}_B = \begin{bmatrix} -\sin\theta \\ \cos\theta \end{bmatrix}.
$$

**Step 2: rebuild the point from its coordinates.** "${}^{B}\mathbf{p} = (u, v)$" *means*: walk $u$ along $\hat{\mathbf{x}}_B$, then $v$ along $\hat{\mathbf{y}}_B$. So, in $A$'s coordinates,

$$
{}^{A}\mathbf{p} = u\,{}^{A}\hat{\mathbf{x}}_B + v\,{}^{A}\hat{\mathbf{y}}_B
= \underbrace{\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}}_{{}^{A}R_{B}}
\begin{bmatrix} u \\ v \end{bmatrix}.
$$

> **Key insight.** The columns of ${}^{A}R_{B}$ are the axes of $\{B\}$ written in $\{A\}$. You never need to memorise where the minus sign goes: draw the rotated axes and read them off.

### Properties of rotation matrices

Since the columns are perpendicular unit vectors:

- **Orthogonal:** $R^{\mathsf T} R = I$, so $R^{-1} = R^{\mathsf T}$. Inverting a rotation costs nothing.
- **Proper:** $\det R = +1$. (A $-1$ would be a reflection, which no physical rotation can produce.)
- **Lengths and angles are preserved:** $\lVert R\mathbf{v}\rVert = \lVert\mathbf{v}\rVert$.
- **In 2D only, rotations commute:** $R(\alpha)R(\beta) = R(\beta)R(\alpha) = R(\alpha+\beta)$. Enjoy it while it lasts: in 3D they don't (Lesson 1.2).

The set of all such matrices is the **special orthogonal group** $SO(2)$.

**Worked example.** $\{B\}$ is rotated $30^\circ$ from $\{A\}$, and ${}^{B}\mathbf{p} = (2, 0)$. Then
${}^{A}\mathbf{p} = (2\cos 30^\circ,\ 2\sin 30^\circ) = (1.732,\ 1.000)$.
The point lies on $B$'s x-axis, so in $A$ it lies along the direction $30^\circ$ above $A$'s x-axis, as expected.

---

## 3. Adding translation: rigid transforms

Now let $\{B\}$ also be **displaced**: its origin sits at ${}^{A}\mathbf{t}_B$ in $A$'s coordinates. Rotate first (to line the axes up), then add the offset:

$$
\boxed{\;{}^{A}\mathbf{p} = {}^{A}R_{B}\;{}^{B}\mathbf{p} + {}^{A}\mathbf{t}_{B}\;}
$$

The pair $({}^{A}R_{B},\ {}^{A}\mathbf{t}_{B})$ is the **pose** of $\{B\}$ relative to $\{A\}$: where $B$ is, and which way it faces. In 2D that is three numbers, $(\theta, t_x, t_y)$, so a rigid body in the plane has **3 degrees of freedom**.

Try it. Drag the frame's origin to translate it, and drag the ring on its x-axis to rotate it. Then drag the purple point and watch both of its coordinate vectors change.

<!-- tool: tool.html height=660 -->
> **Interactive:** [Open the Frame Explorer](tool.html) (runs on the course website)

Things to notice in the tool:
1. The point does not move when you move the frame, but ${}^{B}\mathbf{p}$ changes. Coordinates are a property of the point *and* the frame.
2. The purple rotation block of the matrix is always made of the frame's axes.
3. The orange translation column is always the frame's origin.

---

## 4. Homogeneous coordinates

The form $R\mathbf{p} + \mathbf{t}$ is correct, but it gets awkward once transforms are chained: each step adds another nested rotation and offset. The fix is to append a $1$ to every point:

$$
\underbrace{\begin{bmatrix} {}^{A}\mathbf{p} \\ 1 \end{bmatrix}}_{\tilde{\mathbf{p}}_A}
=
\underbrace{\begin{bmatrix} {}^{A}R_{B} & {}^{A}\mathbf{t}_{B} \\ \mathbf{0}^{\mathsf T} & 1 \end{bmatrix}}_{{}^{A}T_{B}}
\begin{bmatrix} {}^{B}\mathbf{p} \\ 1 \end{bmatrix},
\qquad
{}^{A}T_{B} = \begin{bmatrix} \cos\theta & -\sin\theta & t_x \\ \sin\theta & \cos\theta & t_y \\ 0 & 0 & 1 \end{bmatrix}.
$$

Multiply it out and the top two rows are exactly $R\,{}^{B}\mathbf{p} + \mathbf{t}$. The bottom row just keeps the $1$ in place. The rotation and the translation are now **one linear map**, so chaining transforms becomes plain matrix multiplication.

These matrices form the **special Euclidean group** $SE(2)$.

### Points vs directions
A **direction** (a velocity, a surface normal, the difference between two points) should rotate but must **not** translate. Give it a $0$ instead of a $1$:

$$
T \begin{bmatrix} \mathbf{v} \\ 0 \end{bmatrix} = \begin{bmatrix} R\mathbf{v} \\ 0 \end{bmatrix}.
$$

Translating a velocity vector is a classic bug. Homogeneous coordinates make the right behaviour automatic, as long as you pick the right last entry.

---

## 5. Composing transforms

Suppose you know where the robot is in the world, ${}^{W}T_{R}$, and where the sensor is on the robot, ${}^{R}T_{S}$. Apply them one after the other:

$$
{}^{W}\tilde{\mathbf{p}} = {}^{W}T_{R}\left({}^{R}T_{S}\;{}^{S}\tilde{\mathbf{p}}\right)
\quad\Longrightarrow\quad
\boxed{\;{}^{W}T_{S} = {}^{W}T_{R}\;{}^{R}T_{S}\;}
$$

> **The cancellation rule.** Write the frames so that adjacent ones match, and they "cancel": ${}^{W}T_{\color{red}R}\,{}^{\color{red}R}T_{S} = {}^{W}T_{S}$. If the inner frames don't match, as in ${}^{R}T_{S}\,{}^{W}T_{R}$, the product is meaningless. Write your variable names the same way (`T_W_S = T_W_R @ T_R_S`) and wrong-order bugs show up on sight.

**Worked example (the lidar problem from the top).**
The robot is at $(2, 1)$ facing $+y$, so $\theta = 90^\circ$. The lidar is mounted $0.3\,$m ahead of the robot's centre, facing forward. It reports an obstacle at range $2.0$, bearing $0$, so ${}^{S}\mathbf{p} = (2, 0)$.

$$
{}^{W}T_{R} = \begin{bmatrix} 0 & -1 & 2 \\ 1 & 0 & 1 \\ 0 & 0 & 1 \end{bmatrix},
\quad
{}^{R}T_{S} = \begin{bmatrix} 1 & 0 & 0.3 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix},
\quad
{}^{W}T_{S} = \begin{bmatrix} 0 & -1 & 2 \\ 1 & 0 & 1.3 \\ 0 & 0 & 1 \end{bmatrix}
$$

$$
{}^{W}\tilde{\mathbf{p}} = {}^{W}T_{S}\begin{bmatrix} 2 \\ 0 \\ 1\end{bmatrix} = \begin{bmatrix} 2 \\ 3.3 \\ 1\end{bmatrix}.
$$

Sanity check: the robot faces $+y$, and the obstacle is $0.3 + 2.0 = 2.3\,$m in front of the robot's centre. So it sits at $y = 1 + 2.3 = 3.3$, with $x$ unchanged at $2$. ✓

The **Chaining** tab of the Frame Explorer lets you build exactly this chain and watch ${}^{W}T_{S}$ update as you move each link.

---

## 6. Inverting a transform

If ${}^{A}T_{B}$ maps $B$-coordinates to $A$-coordinates, its inverse maps them back: ${}^{B}T_{A} = ({}^{A}T_{B})^{-1}$. Solve ${}^{A}\mathbf{p} = R\,{}^{B}\mathbf{p} + \mathbf{t}$ for ${}^{B}\mathbf{p}$:

$$
{}^{B}\mathbf{p} = R^{\mathsf T}\left({}^{A}\mathbf{p} - \mathbf{t}\right) = R^{\mathsf T}\,{}^{A}\mathbf{p} - R^{\mathsf T}\mathbf{t}
\quad\Longrightarrow\quad
\boxed{\;({}^{A}T_{B})^{-1} = \begin{bmatrix} R^{\mathsf T} & -R^{\mathsf T}\mathbf{t} \\ \mathbf{0}^{\mathsf T} & 1 \end{bmatrix}\;}
$$

Note that the new translation is $-R^{\mathsf T}\mathbf{t}$, **not** $-\mathbf{t}$. The vector from $B$'s origin back to $A$'s origin has to be expressed in $B$'s axes.

**Relative pose.** If you know two frames' poses in the world, the pose of one relative to the other is

$$
{}^{A}T_{B} = {}^{A}T_{W}\;{}^{W}T_{B} = ({}^{W}T_{A})^{-1}\;{}^{W}T_{B}.
$$

This one line answers "where is the charging dock relative to the robot?", "where is the cup relative to the gripper?", and so on.

---

## 7. Three readings of one matrix

The same ${}^{A}T_{B}$ can be read in three ways. Being fluent in all three is most of the skill.

| Reading | Statement | Typical use |
|---------|-----------|-------------|
| **Pose** | "Frame $\{B\}$ sits at $\mathbf{t}$, rotated by $\theta$, as seen from $\{A\}$." | Robot localization output, object poses |
| **Change of coordinates** | "Give me ${}^{B}\mathbf{p}$ and I return ${}^{A}\mathbf{p}$, the same point described differently." | Sensor data to map, the lidar example |
| **Motion (operator)** | "Take a point in one frame and move it: rotate by $\theta$ about the origin, then shift by $\mathbf{t}$." | Animation, moving a robot model, planning |

In the first two readings, nothing moves. In the third, something does.

---

## 8. Order matters: fixed frame vs moving frame

Rotations commute in 2D, but **rotations and translations do not**:

$$
\text{Trans}(1, 0)\,\text{Rot}(90^\circ) \neq \text{Rot}(90^\circ)\,\text{Trans}(1, 0).
$$

Here is the rule that tells you which order you want. Let $T$ be a robot's current pose and $M$ a motion.

- $T_{\text{new}} = T\,M$ (**post-multiply**): $M$ is interpreted in the **robot's own (moving) frame**. "Drive forward 1 m" means forward along wherever the robot is facing.
- $T_{\text{new}} = M\,T$ (**pre-multiply**): $M$ is interpreted in the **fixed (world) frame**. "Move 1 m in world $+x$" happens no matter which way the robot faces, and a rotation spins the robot **about the world origin**.

Odometry is post-multiplied: each wheel-encoder increment is measured in the robot's body frame. The **Order matters** tab animates both orders side by side so you can watch them diverge.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Multiplying in the wrong order (`T_R_S @ T_W_R`) | Map smeared or rotating around the wrong point | Name variables `T_A_B` and check the cancellation rule |
| Degrees passed to `cos`/`sin` | Everything spins wildly | Use radians internally; convert only at the UI |
| `atan(y/x)` instead of `atan2(y, x)` | Angle wrong by $180^\circ$ in half the quadrants | Always `atan2` |
| Inverting by negating ($-\theta$, $-\mathbf{t}$) | Inverse correct only when $\theta = 0$ | Use $(R^{\mathsf T}, -R^{\mathsf T}\mathbf{t})$ |
| Translating a direction vector | Velocities jump when the robot moves | Homogeneous $0$, or apply only $R$ |
| Subtracting or averaging raw angles | $179^\circ - (-179^\circ) = 358^\circ$ | Wrap to $(-\pi, \pi]$ |
| Mixing up ${}^{A}T_{B}$ and ${}^{B}T_{A}$ | A sensor mounted "behind" instead of "in front" | Say it aloud: "pose of B in A" |

---

## Check your understanding

<details>
<summary>1. A frame is rotated by θ = 180°. What is its rotation matrix, and what does it do to (1, 2)?</summary>

$R = \begin{bmatrix} -1 & 0 \\ 0 & -1 \end{bmatrix}$, which maps $(1, 2) \mapsto (-1, -2)$: a point reflection through the origin. It is still a rotation, because $\det R = +1$.

</details>

<details>
<summary>2. Why is the inverse translation −Rᵀt rather than −t?</summary>

$-\mathbf{t}$ is the vector from $B$'s origin to $A$'s origin, but written in $A$'s axes. The inverse transform needs it written in $B$'s axes, so it must be rotated by $R^{\mathsf T}$. The two agree only when $\theta = 0$.

</details>

<details>
<summary>3. The robot pose is T. You want it to turn 10° on the spot. Is that T·Rot(10°) or Rot(10°)·T?</summary>

$T\,\text{Rot}(10^\circ)$. "On the spot" means about the robot's own origin, which is a motion in its moving frame, so you post-multiply. $\text{Rot}(10^\circ)\,T$ would swing the robot along an arc around the *world* origin.

</details>

<details>
<summary>4. How many numbers does a 3×3 SE(2) matrix contain, and how many are independent?</summary>

Nine entries. Three are constant (the bottom row), and the four rotation entries are fixed by one angle. That leaves 3 independent numbers, $(\theta, t_x, t_y)$, which matches the 3 DOF of a rigid body in the plane.

</details>

<details>
<summary>5. A camera is mounted on the robot at ᴿT_C. You know ᵂT_R and a detected object ᶜT_O. Write ᵂT_O.</summary>

${}^{W}T_{O} = {}^{W}T_{R}\;{}^{R}T_{C}\;{}^{C}T_{O}$. The inner frames cancel pairwise.

</details>

---

## Your turn

### 1. Run the simulation
A differential-drive robot drives around a room with a lidar mounted off-centre and rotated. Each scan arrives in the **sensor frame**. The simulation transforms it to the **world frame** and accumulates a map.

```bash
python modules/01-spatial-math/01-2d-transforms/sim/lidar_frames_sim.py
```

Now break it on purpose and explain what you see:

```bash
# composes the transforms in the wrong order
python modules/01-spatial-math/01-2d-transforms/sim/lidar_frames_sim.py --bug wrong-order

# ignores where the lidar is mounted on the robot
python modules/01-spatial-math/01-2d-transforms/sim/lidar_frames_sim.py --bug no-mount

# uses degrees where radians are expected
python modules/01-spatial-math/01-2d-transforms/sim/lidar_frames_sim.py --bug degrees
```

Add `--save scan.gif` to save an animation.

### 2. Do the exercises
Open [`exercises.py`](exercises.py) and implement each function. The docstrings say exactly what is expected. Then check your work:

```bash
pytest modules/01-spatial-math/01-2d-transforms
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `rot2` | The 2D rotation matrix |
| 2 | `se2` | Building a homogeneous transform |
| 3 | `transform_points` | Applying $T$ to many points at once |
| 4 | `se2_inverse` | Inverting with $R^{\mathsf T}$ |
| 5 | `compose` | Chaining transforms |
| 6 | `se2_to_pose` | Recovering $(\theta, x, y)$ with `atan2` |
| 7 | `relative_pose` | ${}^{A}T_{B}$ from two world poses |
| 8 | `scan_to_world` | The full lidar pipeline |
| 9 | `move_in_body_frame` | Post-multiplication as body-frame motion |

Stuck? The reference implementations are in [`solutions.py`](solutions.py). Try for at least 20 minutes first.

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Ch. 3, "Rigid-Body Motions". Free preprint and videos at modernrobotics.org.
- P. Corke, *Robotics, Vision and Control*, 3rd ed., Ch. 2, "Representing Position and Orientation".
- ROS 2 `tf2` documentation, for how real robots keep a live tree of transforms.

**Previous:** [0.3 Numerical Python for robotics](../../00-orientation/03-numerical-python/) · **Next:** [1.2 Rotations in 3D: rotation matrices and SO(3)](../02-3d-rotations/)
