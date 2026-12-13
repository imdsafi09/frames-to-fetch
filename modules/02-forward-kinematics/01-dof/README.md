# 2.1 Joints, Links and Degrees of Freedom

Before you can compute where a robot's gripper is, you have to answer a simpler question: **how many numbers does it take to say what the robot is doing?** That number is its degrees of freedom (DOF). It tells you how many motors the machine needs, how many joint angles forward kinematics takes as input, and whether a task is possible at all. Six motors can place a gripper at any position and orientation within reach. Five cannot. Seven leave a spare freedom that a controller can use to avoid obstacles.

For a serial arm the answer is easy: count the joints. For machines with **closed loops**, such as a car's windshield wiper, an excavator's hydraulic arm, a Delta pick-and-place robot or a flight simulator's motion platform, the count is no longer obvious. This lesson gives you a formula for it (Grübler's), shows you when that formula is wrong and how to catch it numerically, and introduces the **configuration space**: the set of all the robot's possible configurations, whose shape (a circle, a torus, $SO(3)$) matters as much as its dimension.

> **Learning objectives.** By the end of this lesson you can:
> - name the common joint types and the freedoms each one allows
> - count the DOF of planar and spatial mechanisms with Grübler's formula, including closed chains and parallel robots
> - recognise when special geometry breaks Grübler's count, and compute the true local mobility from the rank of a constraint Jacobian
> - describe a robot's configuration space, including its topology (why joint angles live on a torus)
> - classify a four-bar linkage with Grashof's rule and solve its loop-closure equation with Newton's method

---

## 1. Freedoms of a rigid body

The **configuration** of a robot is a complete description of where every point of it is. Its **degrees of freedom** are the smallest number of real numbers that determine the configuration. The set of all configurations is the **configuration space**, or C-space, and the DOF is its dimension.

A rigid body that moves in a plane has **3 DOF**: two for the position of a reference point, one for the orientation ($x, y, \theta$, a pose in $SE(2)$ from Lesson 1.1). A rigid body in space has **6 DOF**: three for position and three for orientation (a pose in $SE(3)$, Lesson 1.5).

You can reach the same numbers by counting points and constraints. In the plane, pick three points on the body: 6 coordinates. They are rigidly linked, so their three pairwise distances are fixed: 3 constraints. $6 - 3 = 3$. In space, three points give 9 coordinates minus 3 distances, so 6. This **"coordinates minus independent constraints"** idea is the key to the whole lesson:

$$
\text{dof} = (\text{number of variables}) - (\text{number of independent constraints}).
$$

---

## 2. Joints: what they allow and what they remove

A **link** is a rigid body. A **joint** connects two links and allows some relative motion between them. The fixed frame (the floor, the robot's base) counts as a link too: the **ground**.

| Joint | Letter | Freedoms $f$ | Allows | Spatial constraints $6-f$ | Example |
|-------|:------:|:------------:|--------|:-------------------------:|---------|
| Revolute | R | 1 | rotation about an axis | 5 | almost every arm joint, door hinge |
| Prismatic | P | 1 | sliding along an axis | 5 | hydraulic cylinder, linear stage |
| Helical (screw) | H | 1 | rotation coupled with sliding (pitch $h$) | 5 | lead screw, bolt in a nut |
| Cylindrical | C | 2 | independent rotation and sliding on one axis | 4 | shock absorber's rod in its tube |
| Universal | U | 2 | rotation about two perpendicular axes | 4 | drive shaft, Stewart-platform base joint |
| Spherical | S | 3 | any rotation about a point | 3 | ball joint, human hip |

Revolute and prismatic joints dominate robotics because they are easy to drive with a single motor and to measure with a single encoder. U and S joints are usually **passive** (unactuated) and appear in parallel robots.

In the plane, only R and P joints make sense (a planar link has 3 freedoms; R and P each leave 1, so each removes 2). Contacts between curved surfaces are joints too: a wheel rolling without slipping on the ground has 1 freedom, and a pin sliding in a curved slot has 2.

---

## 3. Grübler's formula

Take a mechanism with $N$ links **including the ground**, and $J$ joints, where joint $i$ allows $f_i$ freedoms. Let $m$ be the freedoms of one free body: $m = 3$ in the plane, $m = 6$ in space.

- Before any joint is connected, the $N - 1$ moving links have $m(N-1)$ freedoms (the ground has none).
- Joint $i$ removes $m - f_i$ of them.

So

$$
\boxed{\ \text{dof} = m(N - 1) - \sum_{i=1}^{J}(m - f_i) = m(N - 1 - J) + \sum_{i=1}^{J} f_i\ }
$$

This is **Grübler's formula** (also called the Chebyshev–Grübler–Kutzbach criterion). It is valid only if every constraint the joints impose is **independent**. Section 4 shows what happens when they aren't.

Two counting rules prevent most mistakes:
- **Count the ground** as a link. Forgetting it gives an answer off by $m$.
- A pin that joins **$k$ links** at one point counts as **$k - 1$ joints**. Three links on one pin are two joints.

### Worked examples

| Mechanism | $m$ | $N$ | $J$ | Joints | DOF |
|-----------|:---:|:---:|:---:|--------|:---:|
| Planar 3R arm (open chain) | 3 | 4 | 3 | RRR | $3(4-1-3) + 3 = 3$ |
| Four-bar linkage | 3 | 4 | 4 | RRRR | $3(4-1-4) + 4 = 1$ |
| Slider-crank (piston engine) | 3 | 4 | 4 | RRRP | $3(-1) + 4 = 1$ |
| Five-bar linkage | 3 | 5 | 5 | RRRRR | $3(-1) + 5 = 2$ |
| Watt six-bar | 3 | 6 | 7 | 7 R | $3(-2) + 7 = 1$ |
| Triangle of links (a truss) | 3 | 3 | 3 | RRR | $3(-1) + 3 = 0$ |
| Six-axis industrial arm | 6 | 7 | 6 | 6 R | $6(0) + 6 = 6$ |
| Stewart platform (6 UPS legs) | 6 | 14 | 18 | 6U, 6P, 6S | $6(-5) + 36 = 6$ |

A few patterns are worth seeing:

- **Open chains** (serial arms) have $J = N - 1$, so the first term vanishes and $\text{dof} = \sum f_i$. Count the joints.
- **Each closed loop** costs $m$ freedoms. A four-bar has 4 joint angles but only 1 DOF, because closing the loop imposes 3 constraints (2 positions and 1 angle must match up). The four joint angles are not independent: give the crank angle, and the others follow.
- **Zero** means a structure: nothing moves. **Negative** means an *overconstrained* structure: it has more bracing than needed, so it holds internal stresses if the parts don't fit perfectly (a statically indeterminate truss).

The Stewart platform deserves a closer count. It has a fixed base, a moving platform, and six legs. Each leg is two links (a cylinder barrel and a rod) joined by an actuated prismatic joint P, attached to the base by a universal joint U and to the platform by a spherical joint S. So $N = 2 + 6 \times 2 = 14$, $J = 6 \times 3 = 18$, $\sum f_i = 6(2 + 1 + 3) = 36$, and $\text{dof} = 6(14 - 1 - 18) + 36 = 6$. The six leg lengths set the platform's full pose.

### Idle freedoms
If you built the Stewart platform with spherical joints at **both** ends of every leg (SPS), Grübler gives $6(-5) + 6(3+1+3) = 12$. The extra 6 are real but useless: each leg can spin about its own axis without moving anything else. These are **idle** (or passive) freedoms. Designers replace one S with a U to remove them, because a leg spinning freely wears its bearings and confuses cable routing. When you count, check for links that can spin in place.

> **Example: an excavator.** Model the cab as ground, plus the boom, the stick and the bucket: three links in a planar chain with 3 R joints. Each is driven by a hydraulic cylinder, which is two more links (barrel and rod) joined by a P joint and pinned to the two parts it drives with two R joints. So $N = 1 + 3 + 3 \times 2 = 10$ and $J = 3 + 3 \times 3 = 12$, all with $f = 1$. Then $\text{dof} = 3(10 - 1 - 12) + 12 = 3$. There are three DOF, one per cylinder, so the three cylinders are exactly the actuators the machine needs.

---

## 4. When Grübler is wrong, and how to catch it

Grübler's formula counts **parts**. It knows nothing about lengths, angles or axis directions. It assumes every joint's constraints are independent of the others, which is true for *generic* dimensions. For special dimensions, constraints can become redundant and the formula **undercounts**.

The classic case is a **parallelogram with an extra crank**. Take a parallelogram four-bar: ground and coupler of equal length, two equal parallel cranks. It has 1 DOF, and the coupler translates in a circle without rotating. Now add a third crank, of the same length and parallel to the other two, between the ground and the coupler. Grübler says $N = 5$, $J = 6$, so $\text{dof} = 3(5 - 1 - 6) + 6 = 0$: a structure. But it **moves**. The third crank's constraint is automatically satisfied by the motion the first two already allow, so it removes nothing. Coupled driving wheels on a steam locomotive work exactly this way, with three or more wheels joined by one side rod. If the pivot spacing is off by more than the bearing clearance, the rods bind: move one pivot a little, and the mechanism **really does lock**.

In space, special geometry is more common. The Bennett linkage is a spatial loop of four R joints, for which Grübler gives $6(4 - 1 - 4) + 4 = -2$. It moves with 1 DOF when its link lengths and twist angles satisfy a special relation.

### Counting numerically: the constraint Jacobian
A solver doesn't have to trust Grübler. Write the mechanism as $n$ variables $\mathbf x$ (point coordinates, or joint angles) subject to $k$ constraint equations $\mathbf c(\mathbf x) = \mathbf 0$. A planar bar between points $P$ and $Q$ of length $L$ gives one equation, $\lVert P - Q\rVert^2 - L^2 = 0$. A small motion $\delta\mathbf x$ keeps the constraints satisfied to first order if

$$
J_c\,\delta\mathbf x = \mathbf 0, \qquad J_c = \frac{\partial\mathbf c}{\partial\mathbf x}\ \ (k \times n).
$$

So the allowed motions form the **null space** of $J_c$, and the **local mobility** is

$$
\text{mobility} = n - \operatorname{rank} J_c.
$$

(Exercise 3.) Unlike Grübler, this counts only **independent** constraints, because dependent rows don't add to the rank. Compute the rank from singular values, never from a determinant: count those above a tolerance.

In the point-and-bar model, a four-bar has two moving points ($n = 4$) and three bars ($k = 3$), so generically $4 - 3 = 1$. For the parallelogram with an extra crank, $n = 6$ and $k = 6$, but at the parallelogram's dimensions the six rows have rank 5. One constraint is redundant, so the mobility is 1.

The rank test has its own blind spot: it is **first order**. At a **singular configuration**, the rank drops and $n - \operatorname{rank}$ overcounts. Fold a change-point four-bar (ground 2, crank 1, coupler 2, rocker 1) flat, with all four pivots on one line. Every bar is horizontal, so every row of $J_c$ has only $x$ components. The rank is 2, and the test reports mobility 2. The linkage still has 1 DOF, but at that instant two motion branches cross: it can continue as a parallelogram or fold the other way. A single number can't describe a branch point.

What the simulation finds, for nine mechanisms:

| Mechanism | Grübler | $n - \operatorname{rank} J_c$ | Moves? |
|-----------|:-------:|:-----------------------------:|:------:|
| four-bar, slider-crank, Watt six-bar | 1 | 1 | yes |
| five-bar | 2 | 2 | yes |
| 3R arm | 3 | 3 | yes |
| triangle | 0 | 0 | no |
| parallelogram + extra crank | **0** | **1** | **yes** |
| same, one pivot moved 0.15 | 0 | 0 | no |
| change-point four-bar folded flat | **1** | **2** (only at that pose) | yes, with 1 DOF |

Use each count for what it does well. **Grübler** is a quick design check on paper. **The rank** is what a simulator or CAD constraint solver uses, valid at one configuration. **Watching it move** settles the question.

<!-- tool: tool.html height=720 -->
> **Interactive:** [Open the Mechanism Lab](tool.html) (works on the course website). **Count the DOF**: drag any joint of nine mechanisms and compare Grübler with the Jacobian rank, then nudge the parallelogram's extra pivot and watch it lock. **Configuration space**: drive a 2R arm and see its path on a square that wraps into a torus. **Stewart platform**: set the platform's pose and read off the six leg lengths.

---

## 5. Configuration space and its shape

The DOF is the **dimension** of the C-space. Its **shape** (topology) matters too, because it decides what "distance" and "straight line" mean for the robot.

| System | C-space | Shape |
|--------|---------|-------|
| One revolute joint (no limits) | $\theta \in S^1$ | a circle: $\theta$ and $\theta + 2\pi$ are the same |
| One prismatic joint | $d \in [d_{\min}, d_{\max}] \subset \mathbb R$ | an interval |
| 2R arm (no limits) | $S^1 \times S^1 = T^2$ | a **torus** |
| $n$R arm | $T^n$ | an $n$-torus |
| Planar mobile robot | $\mathbb R^2 \times S^1$ | $(x, y, \theta)$ |
| Drone, or any free rigid body | $\mathbb R^3 \times SO(3)$ | position and orientation (Lessons 1.2–1.5) |

Plot a 2R arm's two joint angles on a square from $-\pi$ to $\pi$. The left edge is the same as the right edge, and the top is the same as the bottom. Glue the edges together and the square becomes the surface of a donut. Three consequences follow:

- **Distances wrap.** The configurations $(179^\circ, 0)$ and $(-179^\circ, 0)$ are $2^\circ$ apart, not $358^\circ$. A planner that subtracts angles naively sends the arm the long way round. Wrap each difference into $[-\pi, \pi)$ first (exercise 7).
- **Joint limits cut the torus.** A joint that can turn only $\pm 170^\circ$ really does live on an interval, and the "short way round" may not be allowed. Then the planner must go the long way.
- **Coordinates are local.** No single set of three angles covers $SO(3)$ without a singularity. That was gimbal lock in Lesson 1.3. The C-space's shape is the reason.

A **closed chain's** C-space sits *inside* the torus of its joint angles, as a lower-dimensional set cut out by the loop-closure equations. A four-bar's joint angles $(\theta_2, \theta_4)$ live on a torus, but the 1-DOF four-bar traces only a **curve** on it. That curve can have more than one piece. For a crank-rocker, the open and crossed assemblies are two separate loops. You can't get from one to the other without taking the linkage apart. For a change-point linkage, the two loops touch. That contact point is the folded-flat singular pose from Section 4.

---

## 6. The four-bar linkage

The four-bar is the simplest closed chain and one of the most useful machines ever designed: windshield wipers, bicycle suspensions, excavator buckets, knee prostheses and folding mechanisms all use it.

### Loop closure
Put the crank's ground pivot $O_2$ at the origin and the rocker's at $O_4 = (g, 0)$. The crank (length $a$, angle $\theta_2$), coupler ($b$, $\theta_3$) and rocker ($c$, $\theta_4$) must close the loop:

$$
\mathbf r(\theta_3, \theta_4) = a\begin{bmatrix}\cos\theta_2\\ \sin\theta_2\end{bmatrix} + b\begin{bmatrix}\cos\theta_3\\ \sin\theta_3\end{bmatrix} - \begin{bmatrix}g\\0\end{bmatrix} - c\begin{bmatrix}\cos\theta_4\\ \sin\theta_4\end{bmatrix} = \mathbf 0.
$$

That is two equations in two unknowns once $\theta_2$ is given (exercise 4). Newton's method solves it: $J\,\mathbf d = -\mathbf r$, then $(\theta_3, \theta_4) \mathrel{+}= \mathbf d$, with

$$
J = \frac{\partial \mathbf r}{\partial(\theta_3, \theta_4)} = \begin{bmatrix} -b\sin\theta_3 & c\sin\theta_4 \\ b\cos\theta_3 & -c\cos\theta_4 \end{bmatrix}.
$$

(Exercise 5.) The equations have **two** solutions for most crank angles, the open and the crossed assembly, and Newton finds whichever is nearer the starting guess. When you step the crank through a full turn, start each solve from the previous answer (**continuation**) and you stay on one assembly. The same pattern, loop-closure equations solved numerically and warm-started, is how simulators handle every closed chain.

### Grashof's rule: which links can turn all the way?
Let $s$ and $l$ be the shortest and longest links and $p, q$ the other two. **Grashof's condition** is

$$
s + l \le p + q.
$$

If it holds, at least one link can rotate fully relative to the others. *Which* link depends on where the shortest one sits:

| Condition | Shortest link is… | Type | Behaviour |
|-----------|-------------------|------|-----------|
| $s + l < p + q$ | the crank | crank-rocker | crank turns fully, rocker swings |
| | the ground | double-crank (drag link) | both cranks turn fully |
| | the rocker | rocker-crank | the output turns fully, the input swings |
| | the coupler | double-rocker | neither ground-pivoted link turns fully |
| $s + l > p + q$ | (any) | triple-rocker | no link turns fully |
| $s + l = p + q$ | (any) | change-point | can fold flat, where it can switch assembly |

(Exercise 6.) A **windshield wiper** is a crank-rocker: the motor turns the crank continuously, and the rocker swings the wiper arm back and forth.

### Swing and transmission angle
The rocker reverses when the crank and coupler line up, either extended ($|O_2 B| = b + a$) or folded ($|O_2 B| = b - a$). In the triangle $O_2 O_4 B$, the law of cosines gives the rocker's angle at each extreme, so the swing is

$$
\Delta\theta_4 = \left|\arccos\frac{g^2 + c^2 - (b+a)^2}{2gc} - \arccos\frac{g^2 + c^2 - (b-a)^2}{2gc}\right|.
$$

For the simulation's wiper ($g = 3$, $a = 1$, $b = 3.5$, $c = 2$), that is $127.2^\circ - 55.8^\circ = 71.4^\circ$, which matches the simulated sweep.

How well the coupler can push the rocker depends on the **transmission angle** $\mu$, the angle between coupler and rocker. At $\mu = 90^\circ$ all of the coupler's force turns the rocker. Near $0^\circ$ or $180^\circ$ it mostly pulls on the rocker's pivot, and the linkage jams or chatters. A common rule of thumb is to keep $\mu$ between about $40^\circ$ and $140^\circ$. Our wiper reaches $\mu = 29.0^\circ$ when the crank points straight at $O_4$, so it would be sluggish there. Improving it is the challenge in the simulation section below.

---

## 7. Task space, workspace and redundancy

The **task space** is where the job is described: for a planar pick-and-place it is $(x, y)$; for welding it is position plus the torch's pointing direction (5 numbers, since rotation about the torch axis doesn't matter); for general manipulation it is a full pose in $SE(3)$ (6). The **workspace** is the set of task-space points the robot can actually reach.

- **DOF = task dimension**: the usual case, such as a 6-DOF arm placing a gripper anywhere within reach.
- **DOF > task dimension**: the robot is **redundant**. A 7-DOF arm (like a human arm) can move its elbow while the hand stays still, and a controller can use that spare freedom to dodge obstacles or joint limits. A planar 3R arm positioning a point is redundant by one.
- **DOF < task dimension**: some poses are unreachable. A 4-DOF SCARA arm controls $(x, y, z, \text{yaw})$ but can never tilt its tool. For assembly on a flat table, that is exactly what you want.

Having enough DOF is necessary but not sufficient: the workspace has edges, and inside it there are singular configurations where the arm loses a direction of motion (Module 3).

### A note on wheels: holonomic vs nonholonomic
A car's configuration is $(x, y, \theta)$ plus the steering angle, but it cannot slide sideways. Rolling without slipping is a constraint on **velocity** ($\dot y\cos\theta - \dot x\sin\theta = 0$), not on position, and it can't be integrated into one. Such constraints are **nonholonomic**. They don't reduce the dimension of the C-space, since a car can still reach every $(x, y, \theta)$ (that's parallel parking), but they do restrict how it gets there. Grübler counts only holonomic (position) constraints. Module 8 treats mobile robots properly.

---

## 8. Parallel robots, briefly

In a **serial** arm each joint carries the next. In a **parallel** robot several chains (legs) connect the base to the platform side by side. A Stewart platform, a Delta robot and a hexapod machine tool are all parallel robots. They are stiff and fast, because the motors sit on the base and the legs share the load, but their workspaces are small.

Their kinematics is the mirror image of a serial arm's:

| | Serial arm | Parallel robot (Stewart) |
|-|-----------|--------------------------|
| Forward kinematics (joints → pose) | easy: multiply transforms (Lessons 2.2–2.4) | hard: a polynomial system with up to 40 real solutions |
| Inverse kinematics (pose → joints) | hard: multiple solutions, numerical methods (Module 4) | easy: each leg length is $\ell_i = \lVert \mathbf p + R\,\mathbf b_i - \mathbf a_i\rVert$ |

Here $\mathbf a_i$ is leg $i$'s base anchor, $\mathbf b_i$ its platform anchor in the platform frame, and $(R, \mathbf p)$ the platform's pose: a direct use of Lesson 1.5. The **Stewart platform** tab of the tool computes these lengths live and flags any leg outside its stroke.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Not counting the ground as a link | DOF off by 3 (planar) or 6 (spatial) | $N$ includes the fixed frame |
| Counting a pin that joins 3 links as 1 joint | DOF too high by $m - 1$ | $k$ links on one pin = $k - 1$ joints |
| Using $m = 3$ for a spatial mechanism (or 6 for a planar one) | Nonsense counts, often negative | Planar only if every link moves in parallel planes (R axes all perpendicular to them, P directions in them) |
| Trusting Grübler for special geometry | "Structure" that moves, or a mechanism that should move and binds | Check the rank of $J_c$ at a generic configuration |
| Rank from a determinant, or with no tolerance | Rank wrong by one near singular poses | Count singular values above a relative tolerance |
| Ignoring idle freedoms | Count is too high; legs spin in their bearings | Look for links that can spin about their own axis |
| Subtracting joint angles without wrapping | Arm goes the long way round | Wrap each difference into $[-\pi, \pi)$ |
| Solving loop closure from a fixed guess each time | Linkage jumps between assemblies mid-motion | Warm-start from the previous solution |

---

## Check your understanding

<details>
<summary>1. A planar mechanism has 8 links (including the ground) and 10 revolute joints. How many DOF?</summary>

$3(8 - 1 - 10) + 10 = -9 + 10 = 1$. It needs one motor.

</details>

<details>
<summary>2. Three links are pinned together at one point. How many joints is that?</summary>

Two. Fix one link; the other two can each rotate relative to it, so the pin allows 2 freedoms in total, the same as two separate R joints.

</details>

<details>
<summary>3. Why do Stewart platforms use a universal joint at one end of each leg rather than spherical joints at both?</summary>

With S at both ends, each leg can spin about its own axis without moving the platform: 6 idle freedoms, so Grübler gives 12 instead of 6. A U joint stops the spin and leaves the useful 6.

</details>

<details>
<summary>4. Grübler says your planar mechanism has −1 DOF, yet the prototype moves. Name two possible explanations.</summary>

Special geometry made some constraints redundant (equal, parallel links as in the parallelogram with an extra crank), or the joints have enough clearance that the "structure" can flex. Check the rank of $J_c$: if it is lower than the number of constraints, the geometry is special.

</details>

<details>
<summary>5. A four-bar has ground 2, crank 5, coupler 6, rocker 4. Which links can rotate fully?</summary>

$s + l = 2 + 6 = 8 < p + q = 5 + 4 = 9$, so it is Grashof, and the shortest link is the ground: a **double-crank**. Both ground-pivoted links (crank and rocker) turn fully.

</details>

<details>
<summary>6. A 2R arm's planner computes the distance from (170°, −170°) to (−170°, 170°) as 481°. What is the right answer?</summary>

Each joint differs by $20^\circ$ the short way, so the distance is $\sqrt{20^2 + 20^2} \approx 28.3^\circ$. The naive $\sqrt{340^2 + 340^2} \approx 481^\circ$ ignores that the C-space is a torus.

</details>

---

## Your turn

### 1. Run the simulation
The simulation counts the DOF of nine planar mechanisms three ways (Grübler, the Jacobian rank, and by moving them), then drives a four-bar windshield wiper.

```bash
python modules/02-forward-kinematics/01-dof/sim/mechanism_mobility_sim.py
```

Predict **before** you run it: which mechanisms will Grübler get wrong? Then experiment:

```bash
# a non-Grashof linkage: the crank can only rock
python modules/02-forward-kinematics/01-dof/sim/mechanism_mobility_sim.py --links 3,1.5,2,4

# design challenge: keep the wiper a crank-rocker, but raise the worst transmission angle above 40°.
# What happens to the swing? (The printout reports both.)
python modules/02-forward-kinematics/01-dof/sim/mechanism_mobility_sim.py --links 3,1,3,2.5 --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/02-forward-kinematics/01-dof
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `grubler` | $m(N - 1 - J) + \sum f_i$ |
| 2 | `grubler_from_joints` | Joint letters to freedoms |
| 3 | `numeric_mobility` | $n - \operatorname{rank} J_c$ with singular values |
| 4 | `fourbar_residual` | The loop-closure equation |
| 5 | `solve_fourbar` | Newton's method, and two assemblies |
| 6 | `grashof` | Which links rotate fully |
| 7 | `torus_distance` | Distances on a torus |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Chapter 2 (configuration space, Grübler's formula, C-space topology, holonomic and nonholonomic constraints).
- R. L. Norton, *Design of Machinery*, Chapters 2 and 4 (mobility, Grashof's condition, four-bar position analysis, transmission angle).
- G. Gogu, "Mobility of mechanisms: a critical review", *Mechanism and Machine Theory*, 2005. Why no simple formula always works.
- J.-P. Merlet, *Parallel Robots*, 2nd ed., Springer, 2006. Stewart platforms and their kinematics.
- P. Dietmaier, "The Stewart-Gough platform of general geometry can have 40 real postures", *Advances in Robot Kinematics*, 1998.

**Previous:** [1.5 Homogeneous transforms in 3D and SE(3)](../../01-spatial-math/05-se3/) · **Next:** [2.2 Planar serial arms](../02-planar-arms/)
