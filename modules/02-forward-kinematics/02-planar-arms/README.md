# 2.2 Planar Serial Arms

A SCARA robot on an electronics line picks a part off a conveyor and drops it in a bin, about once a second, all day. Its controller knows only joint angles: the motors are told "shoulder to $-70^\circ$, elbow to $80^\circ$", and the encoders report angles back. Everything else, from "is the suction cup over the part?" to "will this move hit the camera post?", needs the step from **joint angles** to **where the tool is**. That step is **forward kinematics** (FK).

Lesson 2.1 counted how many joint values a robot needs. This lesson computes what they do, for arms that move in a plane. Planar arms are not a toy case: seen from above, a SCARA is one, and so are the shoulder–elbow–wrist joints of most arms when they swing in a vertical plane. Everything here, especially **FK as a product of link transforms**, carries straight over to 3D in Lessons 2.3 and 2.4.

> **Learning objectives.** By the end of this lesson you can:
> - derive the forward kinematics of a 2R arm by geometry, and of any planar chain of revolute and prismatic joints as a product of $SE(2)$ transforms
> - attach frames to links consistently, and add base and tool transforms
> - find the reachable and dexterous workspaces of an all-revolute arm, and see how joint limits reshape them
> - explain why a straight line in joint space is a curve in the world
> - estimate how far small joint errors move the tool

---

## 1. The two-link arm, by geometry

Put the shoulder at the origin. Link 1 (length $l_1$) makes angle $\theta_1$ with the base $x$ axis. Link 2 (length $l_2$) makes angle $\theta_2$ with **link 1**, not with the base. Joint angles are **relative**: that is what an encoder at the elbow measures. Link 2's angle from the base is therefore $\theta_1 + \theta_2$, and the tip is at

$$
\begin{aligned}
x &= l_1\cos\theta_1 + l_2\cos(\theta_1 + \theta_2) \\
y &= l_1\sin\theta_1 + l_2\sin(\theta_1 + \theta_2) \\
\phi &= \theta_1 + \theta_2.
\end{aligned}
$$

(Exercise 1.) Here $\phi$ is the tip's orientation. Each link's angle from the base is the running sum of the joint angles (exercise 5):

$$
\phi_i = \theta_1 + \theta_2 + \dots + \theta_i.
$$

> **Example.** A SCARA with $l_1 = 0.35$ m and $l_2 = 0.30$ m at $\theta = (30^\circ, 45^\circ)$:
> $x = 0.35\cos 30^\circ + 0.30\cos 75^\circ = 0.303 + 0.078 = 0.381$ m,
> $y = 0.35\sin 30^\circ + 0.30\sin 75^\circ = 0.175 + 0.290 = 0.465$ m, and $\phi = 75^\circ$.

For two links, the geometry is easy to see. For five, or with a prismatic joint in the middle, it gets error-prone. A systematic method scales better.

---

## 2. Forward kinematics as a product of transforms

Attach a frame to the **end of each link**. Frame $\{0\}$ is the base; frame $\{i\}$ sits at the far end of link $i$, with its $x$ axis pointing along the link. To get from frame $\{i-1\}$ to frame $\{i\}$, first **turn** by the joint angle, then **walk** along the new $x$ axis by the link length:

$$
{}^{i-1}T_{i} = \operatorname{Rot}(\theta_i)\,\operatorname{Trans}(l_i, 0) =
\begin{bmatrix} \cos\theta_i & -\sin\theta_i & l_i\cos\theta_i \\ \sin\theta_i & \cos\theta_i & l_i\sin\theta_i \\ 0 & 0 & 1 \end{bmatrix}.
$$

Chaining them, exactly as in Lesson 1.1, gives the tip's pose in the base frame:

$$
\boxed{\ {}^{0}T_{n}(\mathbf q) = {}^{0}T_{1}(q_1)\;{}^{1}T_{2}(q_2)\cdots{}^{n-1}T_{n}(q_n)\ }
$$

(Exercises 2 and 3.) Multiply out the 2R case and the top-right column is exactly the $(x, y)$ of Section 1, while the rotation block is $\operatorname{Rot}(\theta_1 + \theta_2)$. The matrix product does the angle bookkeeping for you. The partial products ${}^{0}T_{1}, {}^{0}T_{2}, \dots$ give every joint's position along the way (exercise 4), which you need for drawing the arm, checking collisions and computing error bounds.

> **Example, continued.** Add the SCARA's suction cup, mounted $l_3 = 0.06$ m off the wrist axis, and turn the wrist by $\theta_3 = -30^\circ$. Then ${}^{0}T_{3} = {}^{0}T_{2}\,\operatorname{Rot}(-30^\circ)\operatorname{Trans}(0.06, 0)$. The cup ends up at $(0.423, 0.507)$ m, pointing at $\phi = 45^\circ$.

**The order inside each factor matters.** $\operatorname{Rot}(\theta)\operatorname{Trans}(l)$ means "turn, then walk along the new direction". $\operatorname{Trans}(l)\operatorname{Rot}(\theta)$ means "walk along the old direction, then turn", which puts every link pointing the way the *previous* link did. Both are valid $3 \times 3$ matrices, so the bug gives no error message, just a wrong answer. In the simulation, it lands the cup 30 cm away on average.

### Base and tool frames
A real cell has more frames than the arm itself:

$$
{}^{W}T_{\text{tool}} = {}^{W}T_{0}\;\, {}^{0}T_{n}(\mathbf q)\;\, {}^{n}T_{\text{tool}}.
$$

${}^{W}T_{0}$ says where the robot is bolted down in the workcell. ${}^{n}T_{\text{tool}}$ says where the useful point (the suction cup, the gripper's fingertips, the welding wire) sits relative to the last link's frame. Both are constant. Forgetting the tool transform is easy, because the arm "works" without it. It is just wrong by the tool's offset, everywhere: exactly 60 mm, at every station, in the simulation.

<!-- tool: tool.html height=700 -->
> **Interactive:** [Open the Planar Arm Lab](tool.html) (works on the course website). **Forward kinematics**: build an arm from R and P joints, drag its links, and watch each link transform and their product update. Show the absolute-angle mistake as a ghost, and the cloud of tip positions that small joint errors produce. **Workspace**: set link lengths and joint limits and see the reachable and dexterous regions. **Joint-space moves**: see why a straight line in joint space bends in the world.

---

## 3. Prismatic joints and other planar arms

A **prismatic** joint slides instead of turning. With the same convention, its joint transform is a translation along the current $x$ axis. A fixed **mounting angle** $\alpha_i$ lets a joint's axis point elsewhere:

$$
{}^{i-1}T_{i} = \operatorname{Rot}(\alpha_i)\; J_i(q_i)\; \operatorname{Trans}(l_i, 0), \qquad
J_i(q) = \begin{cases} \operatorname{Rot}(q) & \text{revolute (R)} \\ \operatorname{Trans}(q, 0) & \text{prismatic (P)} \end{cases}
$$

| Arm | Joints | FK (tip position) | Where you see it |
|-----|--------|-------------------|------------------|
| 2R | RR | Section 1 | SCARA (top view), most arms' shoulder–elbow |
| Polar | RP | $d\,(\cos\theta, \sin\theta)$ | telescoping arms, some cranes |
| Gantry (Cartesian) | PP, with $\alpha_2 = 90^\circ$ | $(d_1, d_2)$ | 3D printers, pick-and-place gantries, CNC |
| 3R | RRR | Section 2 | planar wrist positioning, the SCARA with its tool |

The gantry is the one arm whose FK is trivially linear, which is why machine tools love it. Every other arm on this list has sines and cosines, and therefore curved motions, a nonuniform workspace, and errors that depend on the pose.

---

## 4. Workspace: where can the tip go?

The **reachable workspace** is the set of tip positions the arm can reach in at least one orientation. With no joint limits, an all-revolute arm can reach every point in an annulus:

$$
r_{\max} = \sum_i l_i, \qquad r_{\min} = \max\!\Big(0,\ l_{\max} - \sum_{j \ne \max} l_j\Big).
$$

(Exercise 6.) $r_{\min}$ is how far the longest link sticks out past all the others folded back. A 2R arm with $l_1 = l_2$ can fold flat onto its base, so $r_{\min} = 0$. With $l_1 = 1$ and $l_2 = 0.5$, the tip can't come closer to the base than 0.5.

The **dexterous workspace** is smaller: the points the tip can reach in **every** orientation. For a 3R arm, fixing the tip at $\mathbf p$ with orientation $\phi$ puts the wrist (joint 3) at $\mathbf p - l_3(\cos\phi, \sin\phi)$. As $\phi$ runs through all angles, the wrist circles $\mathbf p$ at radius $l_3$. That whole circle must fit inside the 2R workspace of the first two links:

$$
|l_1 - l_2| + l_3 \;\le\; \lvert\mathbf p\rvert \;\le\; l_1 + l_2 - l_3.
$$

(Exercise 7.) For the SCARA ($0.35$, $0.30$, $0.06$), the cup can reach anywhere within 0.71 m, but with *any* orientation only between 0.11 m and 0.59 m. If $l_3 > \min(l_1, l_2)$, the dexterous workspace is empty: a long tool can't be pointed every way at any one spot.

### Joint limits change everything
Real joints don't turn freely. Cables, hard stops and the arm's own body limit them, and the workspace changes shape:

- A **shoulder limit** cuts a wedge out of the back of the workspace. The SCARA's $\pm 130^\circ$ removes everything behind the base.
- An **elbow limit** stops the forearm folding back onto the upper arm. That opens a **hole** around the base: with the elbow limited to $\pm 145^\circ$, the wrist can't come closer than $\sqrt{l_1^2 + l_2^2 + 2l_1 l_2\cos 145^\circ} = 0.20$ m.

There's rarely a closed form once limits are involved. Sample instead: draw random joint vectors within the limits, run FK, and plot the tips. That is what the simulation's workspace panel and the tool's **Workspace** tab do.

### More than one way to get there
Most reachable points can be reached by more than one configuration: a 2R arm can reach a point **elbow-up** or **elbow-down**. FK is a function, with one configuration giving one pose. The reverse, from a pose to its configurations, is **inverse kinematics**, and it is the subject of Module 3.

---

## 5. Straight in joint space is curved in the world

The simplest way to move from configuration $\mathbf q_0$ to $\mathbf q_1$ is to interpolate the joints:

$$
\mathbf q(s) = \mathbf q_0 + s\,(\mathbf q_1 - \mathbf q_0), \qquad s \in [0, 1].
$$

Industrial controllers call this a **joint move** (`MoveJ`, `PTP`). It is fast, it never passes through a singularity, and every joint starts and stops together. But FK is nonlinear, so the **tool** follows a curve. Rotate only the base joint, and the tip sweeps an arc of radius $r$, bulging $r(1 - \cos\frac{\Delta\theta}{2})$ away from the straight chord (exercise 9).

In the simulation, every move of the SCARA's program bends by 20–52 cm, because each one swings the base by $95^\circ$ or more. A camera post stands beside the straight line from *pick 1* to *bin A*. The straight line clears its centre by 144 mm, more than its 82 mm radius, but the joint move passes 62 mm from its centre and hits it. **You can't judge a joint move's clearance from its endpoints.**

When the tool's path matters (gluing, welding, inserting a part), controllers offer a **linear move** (`MoveL`, `LIN`). It interpolates the *pose* in a straight line and solves inverse kinematics at every step. That has to wait for Module 3.

---

## 6. Small joint errors, large tip errors

Every joint angle is known only approximately: through encoder resolution, a zero-offset error from calibration, gear backlash. Suppose joint $i$ is off by a small $\delta\theta_i$. Everything beyond that joint rotates rigidly about it, so the tip moves by $\delta\theta_i$ times its distance from joint $i$, at right angles to the line between them. Adding up all the joints:

$$
\delta\mathbf p \approx \sum_i \delta\theta_i\; (\mathbf p - \mathbf o_i)^{\perp}, \qquad
\lvert\delta\mathbf p\rvert \le \sum_i \lvert\mathbf p - \mathbf o_i\rvert\, \lvert\delta\theta_i\rvert,
$$

where $\mathbf o_i$ is joint $i$'s position and $(x, y)^{\perp} = (-y, x)$ (exercise 8). It is the lever arm of Lesson 1.5 again: the base joint's error counts the most, because it has the longest lever.

> **Example.** For the SCARA at $(30^\circ, 45^\circ, -30^\circ)$, the cup is 0.66 m from the base joint, 0.35 m from the elbow and 0.06 m from the wrist. If every joint is off by $0.5^\circ$, the cup moves at most $1.07 \times 0.0087 = 9.4$ mm. A 17-bit encoder has a resolution of $360^\circ / 2^{17} = 0.0027^\circ$, which costs only 0.05 mm. Resolution is rarely the problem; **calibration** is.

In the simulation, joint 1's encoder zero is off by $0.5^\circ$. The cup lands 5.2 mm off on average, 8.7 mm per metre of reach, precisely $\delta\theta$ in radians. The sum above is the first appearance of the **manipulator Jacobian**, the matrix that maps joint velocities (or small joint errors) to tool velocities. Module 4 builds it properly.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Using joint angles as absolute link angles | Right for $\theta_1$ only; the arm "straightens" | Link $i$'s angle is $\theta_1 + \dots + \theta_i$, or just multiply the transforms |
| Degrees into `cos`/`sin` | Wild positions, still within reach, so they look plausible | Convert at the boundary: `np.deg2rad` when you read the program |
| $\operatorname{Trans}(l)\operatorname{Rot}(\theta)$ instead of $\operatorname{Rot}(\theta)\operatorname{Trans}(l)$ | Every link points the way the previous one did | Turn, then walk along the new $x$ |
| Forgetting the tool transform | Constant offset of the tool's size, everywhere | ${}^{W}T_{\text{tool}} = {}^{W}T_0\,{}^{0}T_n\,{}^{n}T_{\text{tool}}$ |
| Ignoring joint limits | Planned poses the robot refuses (or hits a hard stop) | Check limits; sample the real workspace |
| Assuming a joint move is straight | Collisions between "clear" waypoints | Check the path, or use a linear move |
| `atan(y/x)` for an angle | Wrong by $180^\circ$ in two quadrants | `atan2(y, x)` |

---

## Check your understanding

<details>
<summary>1. A 2R arm with l₁ = l₂ = 1 has θ = (90°, −90°). Where is the tip, and which way does it point?</summary>

Link 1 points straight up to $(0, 1)$. Link 2 is at $90^\circ - 90^\circ = 0^\circ$ from the base, so it points along $+x$. The tip is at $(1, 1)$, pointing at $\phi = 0^\circ$.

</details>

<details>
<summary>2. Someone computes the same arm's tip as l₁(cos θ₁, sin θ₁) + l₂(cos θ₂, sin θ₂). Where do they put it?</summary>

At $(0, 1) + (0, -1) = (0, 0)$, back at the base. That's the absolute-angle mistake: $\theta_2$ is measured from link 1, so link 2's direction is $\theta_1 + \theta_2$.

</details>

<details>
<summary>3. Three links of 0.5, 0.3 and 0.1 m. What are the reachable and dexterous workspaces?</summary>

Reachable: $r_{\max} = 0.9$, $r_{\min} = 0.5 - 0.4 = 0.1$, so $0.1 \le r \le 0.9$. Dexterous: $|0.5 - 0.3| + 0.1 = 0.3 \le r \le 0.8 - 0.1 = 0.7$.

</details>

<details>
<summary>4. A robot moves only its base joint from 0° to 90°, with the tool 1 m from the base. How far does the tool's path stray from the straight line?</summary>

It follows an arc of radius 1 m. The furthest point is at $45^\circ$, $1 - \cos 45^\circ = 0.29$ m from the chord. Anything within 29 cm on the base's side of that line is in danger.

</details>

<details>
<summary>5. Why does a base-joint calibration error matter more than the same error at the wrist?</summary>

The tool's error is the joint error times the distance from that joint to the tool. The base joint is the furthest from the tool, so it has the longest lever arm.

</details>

---

## Your turn

### 1. Run the simulation
A SCARA replays a taught pick-and-place program. The simulation computes where its suction cup goes with the correct forward kinematics and with five common mistakes, then plays the program's joint-space moves past a camera post.

```bash
python modules/02-forward-kinematics/02-planar-arms/sim/scara_program_sim.py
```

Predict **before** you run it: which mistakes will be off by centimetres and which by tens of centimetres? Which one is off by the *same* amount at every station? Then experiment:

```bash
# how good must joint 1's zero be for 1 mm at full reach (0.71 m)?
python modules/02-forward-kinematics/02-planar-arms/sim/scara_program_sim.py --variants correct,joint1-offset --offset 0.08

# just the numbers
python modules/02-forward-kinematics/02-planar-arms/sim/scara_program_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/02-forward-kinematics/02-planar-arms
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `fk_2r` | FK by geometry |
| 2 | `link_transform` | $\operatorname{Rot}(\alpha)\,J(q)\,\operatorname{Trans}(l)$ for R and P joints |
| 3 | `fk_chain` | FK as a product of transforms, with a tool |
| 4 | `joint_origins` | Every joint's position |
| 5 | `absolute_angles` | Relative to absolute angles |
| 6 | `workspace_radii` | The reachable annulus |
| 7 | `dexterous_radii` | Reaching a point in every orientation |
| 8 | `tool_error_bound` | Joint errors at the tool: the lever arm |
| 9 | `joint_path_deviation` | Joint moves bend |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Chapter 4 (forward kinematics), Section 4.1 (planar examples).
- J. J. Craig, *Introduction to Robotics: Mechanics and Control*, Chapter 3 (manipulator kinematics) and Chapter 4 (workspace).
- M. W. Spong, S. Hutchinson and M. Vidyasagar, *Robot Modeling and Control*, Chapter 3.
- B. Siciliano et al., *Robotics: Modelling, Planning and Control*, Section 2.9 (kinematics of typical structures, including SCARA).

**Previous:** [2.1 Joints, links and degrees of freedom](../01-dof/) · **Next:** [2.3 Denavit–Hartenberg parameters](../03-dh-parameters/)
