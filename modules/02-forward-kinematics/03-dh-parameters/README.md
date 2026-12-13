# 2.3 Denavit–Hartenberg Parameters

A six-axis collaborative arm arrives in a crate. Somewhere in its datasheet is a small table: six rows, four columns, 24 numbers. That table is the whole of the arm's geometry. Feed it to one short formula and you get the arm's forward kinematics, so you can build the digital twin, plan around obstacles and check that a taught program does what it should. Feed it to the *wrong* formula, one that looks almost the same, and the twin puts the tool three-quarters of a metre from where the real one is.

Lesson 2.2 computed forward kinematics as a product of link transforms in the plane, where every joint turns about a parallel axis. In 3D, joint axes point in all directions, and each link transform could need six numbers. The **Denavit–Hartenberg (DH) convention** places the frames so cleverly that **four numbers per joint** are enough. Introduced in 1955, it is still the most common way to publish a robot's kinematics.

> **Learning objectives.** By the end of this lesson you can:
> - state the DH rules for placing frames on a serial arm, including the special cases (parallel and intersecting axes)
> - read the four parameters $\theta_i, d_i, a_i, \alpha_i$ off a drawing of two joint axes, and write the link transform they define
> - compute an arm's forward kinematics from its DH table, and find its joint axes
> - tell standard from modified (Craig) DH tables, and convert one to the other
> - explain why DH breaks down for nearly parallel axes, and what that means for calibration

---

## 1. Why four numbers are enough

A general rigid transform between two frames has six degrees of freedom: three for rotation, three for translation. A chain of $n$ links would need $6n$ numbers. DH places each frame to remove two of them:

1. **$z_{i-1}$ lies along joint $i$'s axis.** A revolute joint turns about it; a prismatic joint slides along it.
2. **$x_i$ is perpendicular to $z_{i-1}$ and intersects it.**

Those two constraints cost two degrees of freedom, leaving four. The four that are left are two **screw motions**: one along $z_{i-1}$ and one along $x_i$.

$$
\boxed{\ A_i = {}^{i-1}T_{i} = \operatorname{Rot}_z(\theta_i)\;\operatorname{Trans}_z(d_i)\;\operatorname{Trans}_x(a_i)\;\operatorname{Rot}_x(\alpha_i)\ }
$$

Read it left to right as moves of a frame that starts at $\{i-1\}$: turn about $z$ by $\theta_i$, slide along $z$ by $d_i$, slide along the *new* $x$ by $a_i$, then twist about that $x$ by $\alpha_i$. You arrive at $\{i\}$. The tool's **Step through** tab plays these four moves one at a time.

---

## 2. Placing the frames

The rules for **standard DH** (also called "distal", because frame $i$ sits at the far end of link $i$):

1. Number the joints $1 \dots n$. Draw each joint's axis as a line in space.
2. **$z_{i-1}$ is the axis of joint $i$.** So $z_0$ is joint 1's axis and $z_{n-1}$ is joint $n$'s. Pick either direction along the line.
3. For each pair of consecutive axes $z_{i-1}$ and $z_i$, find their **common normal**: the one line that meets both at right angles. Its length is the shortest distance between the axes.
4. **Frame $i$'s origin** is where the common normal meets $z_i$. **$x_i$** points along the common normal, away from $z_{i-1}$.
5. $y_i = z_i \times x_i$ completes a right-handed frame.
6. Frame 0 sits anywhere on joint 1's axis, with any $x_0$ perpendicular to it. Frame $n$ (the tool) has $z_n$ along the tool's approach direction, by habit.

Three special cases need a choice:

| The two axes $z_{i-1}$, $z_i$ | Common normal | What you choose |
|-------------------------------|---------------|-----------------|
| **skew** (the general case) | unique | nothing |
| **intersect** | zero length | origin at the intersection; $x_i = \pm\, z_{i-1} \times z_i$ |
| **parallel** | infinitely many, all the same length | any one; the usual choice passes through $o_{i-1}$, making $d_i = 0$ |
| **the same line** | none | $x_i$ anywhere $\perp z_i$; usually $x_i = x_{i-1}$, so $\theta_i = 0$ and $a_i = 0$ |

(Exercises 7 and 8 implement these rules: the common normal of two lines, then the next frame.) For skew axes through $\mathbf p_1, \mathbf p_2$ with unit directions $\mathbf z_1, \mathbf z_2$, the common normal's length is

$$
a = \frac{\lvert (\mathbf p_2 - \mathbf p_1)\cdot(\mathbf z_1 \times \mathbf z_2) \rvert}{\lvert \mathbf z_1 \times \mathbf z_2 \rvert}.
$$

---

## 3. The four parameters

Once the frames are placed, the four numbers can be read off the drawing:

| Parameter | Name | Measured | From → to |
|-----------|------|----------|-----------|
| $\theta_i$ | joint angle | about $z_{i-1}$ | $x_{i-1}$ → $x_i$ |
| $d_i$ | link offset | along $z_{i-1}$ | $o_{i-1}$ → where the common normal meets $z_{i-1}$ |
| $a_i$ | link length | along $x_i$ | $z_{i-1}$ → $z_i$ (the common normal's length) |
| $\alpha_i$ | link twist | about $x_i$ | $z_{i-1}$ → $z_i$ |

$\theta_i$ and $d_i$ act along $z_{i-1}$, the joint's axis. That's why the **joint variable** is $\theta_i$ for a revolute joint and $d_i$ for a prismatic one. The other three numbers are constants of the link's shape. A table lists the variable's **offset**, its value at $q_i = 0$, and the arm then uses $\theta_i = \theta_i^{\text{table}} + q_i$ (or $d_i = d_i^{\text{table}} + q_i$).

Multiplying out the four elementary transforms (exercise 1):

$$
A_i =
\begin{bmatrix}
\cos\theta_i & -\sin\theta_i\cos\alpha_i & \sin\theta_i\sin\alpha_i & a_i\cos\theta_i \\
\sin\theta_i & \cos\theta_i\cos\alpha_i & -\cos\theta_i\sin\alpha_i & a_i\sin\theta_i \\
0 & \sin\alpha_i & \cos\alpha_i & d_i \\
0 & 0 & 0 & 1
\end{bmatrix}
$$

and the arm's forward kinematics is the product, exactly as in Lesson 2.2 (exercises 2 and 3):

$$
{}^{0}T_{n}(\mathbf q) = A_1(q_1)\,A_2(q_2)\cdots A_n(q_n).
$$

Every partial product ${}^{0}T_{i-1}$ gives joint $i$'s axis in the base frame: its third column is $z_{i-1}$, and its fourth is a point on the axis, $o_{i-1}$ (exercise 4). Module 4's Jacobian is built from exactly these.

<!-- tool: tool.html height=720 -->
> **Interactive:** [Open the DH Lab](tool.html) (works on the course website). **Step through**: watch a frame walk from the base to the tool, one elementary move at a time, on a 2R arm, a SCARA or a six-axis arm, and edit the table. **Find the parameters**: move a second joint axis around and see the common normal, the new frame and all four parameters, including what happens when the axes are nearly parallel. **Standard vs modified**: the same arm with both sets of frames and both tables.

---

## 4. Three arms, three tables

### The planar 2R arm
Both axes point out of the plane, so they're parallel: $\alpha_i = 0$, and with the common normal through $o_{i-1}$, $d_i = 0$. Each common normal runs along a link, so $a_i = l_i$:

| $i$ | $\theta_i$ | $d_i$ | $a_i$ | $\alpha_i$ |
|-----|-----------|-------|-------|-----------|
| 1 | $q_1$ | 0 | $l_1$ | 0 |
| 2 | $q_2$ | 0 | $l_2$ | 0 |

With $d = \alpha = 0$, $A_i$ is Lesson 2.2's $\operatorname{Rot}(\theta_i)\operatorname{Trans}(l_i)$, padded to 4×4. Planar FK was DH all along.

### The SCARA
The SCARA of Lesson 2.2, now in 3D: 0.35 m and 0.30 m arms on a 0.40 m column, a quill that slides down (joint 3, prismatic), and a 0.10 m tool that turns about the quill (joint 4).

| $i$ | $\theta_i$ | $d_i$ | $a_i$ | $\alpha_i$ |
|-----|-----------|-------|-------|-----------|
| 1 | $q_1$ | 0.40 | 0.35 | $0$ |
| 2 | $q_2$ | 0 | 0.30 | $180^\circ$ |
| 3 | 0 | $q_3$ | 0 | 0 |
| 4 | $q_4$ | 0.10 | 0 | 0 |

The $180^\circ$ twist on row 2 flips $z_2$ to point **down**, so a positive $q_3$ lowers the quill. It also means $q_4$ turns about a downward axis: seen from above, a positive $q_4$ turns the tool **clockwise**.

> **Example.** At $\mathbf q = (30^\circ, 45^\circ, 0.15\text{ m}, 20^\circ)$, the first link is
> $A_1 = \begin{bmatrix} 0.866 & -0.5 & 0 & 0.303 \\ 0.5 & 0.866 & 0 & 0.175 \\ 0 & 0 & 1 & 0.40 \\ 0 & 0 & 0 & 1 \end{bmatrix}$,
> and the product of all four puts the tool at $(0.381, 0.465, 0.150)$ m, pointing straight down, with its $x$ axis at $30^\circ + 45^\circ - 20^\circ = 55^\circ$. The $(x, y)$ is Lesson 2.2's answer; the height is $0.40 - 0.15 - 0.10$.

### A six-axis arm
Universal Robots publishes this table for its UR5:

| $i$ | $\theta_i$ | $d_i$ (m) | $a_i$ (m) | $\alpha_i$ |
|-----|-----------|-------|-------|-----------|
| 1 | $q_1$ | 0.089159 | 0 | $90^\circ$ |
| 2 | $q_2$ | 0 | −0.425 | 0 |
| 3 | $q_3$ | 0 | −0.39225 | 0 |
| 4 | $q_4$ | 0.10915 | 0 | $90^\circ$ |
| 5 | $q_5$ | 0.09465 | 0 | $-90^\circ$ |
| 6 | $q_6$ | 0.0823 | 0 | 0 |

Read the structure straight off it. Rows 2 and 3 have $\alpha = 0$: joints 2, 3 and 4 are **parallel**, a planar 3R arm (shoulder, elbow, wrist 1) standing on a turntable. Rows 4 and 5 have $a = 0$ and $\alpha = \pm 90^\circ$: each of the last three axes **meets the next at a right angle**. They don't all meet in one point, because $d_5$ offsets the middle one. The zero pose isn't the "home" pose you'd expect. At $\mathbf q = \mathbf 0$ the arm sticks out horizontally, with the tool at $(-0.817, -0.191, -0.005)$ m. At $(0, -90^\circ, 0, -90^\circ, 0, 0)$ it stands upright, with the tool 1.001 m up.

Negative $a$ values aren't allowed by the strict rules, where $a_i$ is a length. They appear because the manufacturer pointed $x_2$ and $x_3$ the other way, from $z_i$ back towards $z_{i-1}$. That's equivalent. Flipping $x_i$ adds $180^\circ$ to $\theta_i$ and negates $a_i$ and $\alpha_i$. $\theta_{i+1}$, which is measured from $x_i$, changes by $180^\circ$ too. Published tables are full of choices like this, so **the same arm has many valid DH tables.** The simulation refits row 2 by the strict rules and gets $\theta = 180^\circ$, $a = +0.425$: the same arm.

---

## 5. From a real arm to a table

Given a robot on a bench, or a CAD model, the recipe is mechanical (exercise 9):

1. Put the arm in the pose you want to call $\mathbf q = \mathbf 0$. Measure every joint axis as a line: a point and a direction.
2. Place frame 0 on joint 1's axis.
3. For each next axis, apply the rules of Section 2: find the common normal, place frame $i$, and read off $\theta_i, d_i, a_i, \alpha_i$. The $\theta_i$ you read (or $d_i$, for a prismatic joint) is the joint's offset.
4. Add frame $n$ at the tool.

Two practical notes:

- **The robot's zero and DH's zero may differ.** Encoders are zeroed where the factory found it convenient, often with the arm upright. Any difference goes into the offset column. Forgetting it is the most common way a correct table gives a wrong arm.
- **Base and tool transforms** work as in Lesson 2.2: ${}^{W}T_{\text{tool}} = {}^{W}T_0 \, A_1 \cdots A_n \, {}^{n}T_{\text{tool}}$. DH only covers frames 0 to $n$.

---

## 6. Standard vs modified DH

J. J. Craig's textbook popularised a second convention, **modified** (or "proximal") DH. It attaches frame $i$ at the *near* end of link $i$, on joint $i$'s own axis: $z_i$ is joint $i$'s axis, not joint $i+1$'s. The four moves come in a different order, with the $x$ moves first:

$$
{}^{i-1}T_{i} = \operatorname{Rot}_x(\alpha_{i-1})\;\operatorname{Trans}_x(a_{i-1})\;\operatorname{Rot}_z(\theta_i)\;\operatorname{Trans}_z(d_i)
$$

(Exercise 5.) The table's rows are $(\alpha_{i-1}, a_{i-1}, \theta_i, d_i)$, with subscripts that lag by one. The two conventions describe the same arm with the same numbers, just regrouped. Because $\operatorname{Trans}_x$ and $\operatorname{Rot}_x$ commute,

$$
\underbrace{\operatorname{Rot}_z\operatorname{Trans}_z\,[\operatorname{Trans}_x\operatorname{Rot}_x]}_{A_1}\;\underbrace{\operatorname{Rot}_z\operatorname{Trans}_z\,[\operatorname{Trans}_x\operatorname{Rot}_x]}_{A_2}\cdots
\;=\; \operatorname{Rot}_z\operatorname{Trans}_z\;\underbrace{[\operatorname{Rot}_x\operatorname{Trans}_x]\operatorname{Rot}_z\operatorname{Trans}_z}_{\text{modified link 2}}\cdots
$$

So to convert, **shift the $a$ and $\alpha$ columns down one row**. Put zeros in the first row, and keep the last row's $\operatorname{Trans}_x(a_n)\operatorname{Rot}_x(\alpha_n)$ as a tool transform (exercise 6). For the UR5, the modified table's first row is $(0, 0, q_1, 0.089)$, its second is $(90^\circ, 0, q_2, 0)$, and so on. Its tool transform is the identity, because $a_6 = \alpha_6 = 0$.

**How to tell which one you have.** Look at the column headers: $a_{i-1}, \alpha_{i-1}$ means modified. Check which axis the table's $z_i$ is attached to. When in doubt, compute a pose you can measure, such as the zero pose, both ways. Feeding a standard table to the modified formula gives a perfectly valid-looking matrix with no error message. For the UR5 it's **0.76 m off on average**, at random poses.

| | Standard (distal) | Modified (proximal) |
|---|---|---|
| Frame $i$ is on | joint $i+1$'s axis (far end of link $i$) | joint $i$'s axis (near end of link $i$) |
| Link transform | $\operatorname{Rot}_z\operatorname{Trans}_z\operatorname{Trans}_x\operatorname{Rot}_x$ | $\operatorname{Rot}_x\operatorname{Trans}_x\operatorname{Rot}_z\operatorname{Trans}_z$ |
| Row $i$ | $\theta_i, d_i, a_i, \alpha_i$ | $\alpha_{i-1}, a_{i-1}, \theta_i, d_i$ |
| Used by | Spong, Siciliano, Corke, many datasheets | Craig, Khalil, some datasheets |

---

## 7. DH's weak spot: nearly parallel axes

Joints 2 and 3 of the six-axis arm are parallel and 0.425 m apart, so by the rules $d_2 = 0$ and $\alpha_2 = 0$. No real arm is perfect, though. Suppose joint 3's axis is tilted by $\varepsilon = 0.1^\circ$, in the plane of the two axes. They are no longer parallel: they now **intersect**, far away, $0.425 / \tan\varepsilon = 243.5$ m along joint 2's axis. Refit the DH row by the rules (exercise 8 does this) and you get

$$
\varepsilon = 0: \ (d_2, a_2) = (0,\ 0.425) \qquad\longrightarrow\qquad \varepsilon = 0.1^\circ: \ (d_2, a_2) = (243.5\text{ m},\ 0).
$$

Tilt it $0.1^\circ$ the *other* way and $d_2$ jumps to $-243.5$ m. Meanwhile the tool moved by **0.76 mm**. A tiny, smooth change in the hardware makes a huge, discontinuous change in the parameters.

This matters most in **calibration**. Calibration measures the real arm and fits its kinematic parameters, to fix exactly the kind of joint-1 zero error that cost 5 mm in Lesson 2.2. A least-squares fit can't work with parameters that jump from 0 to 243 m for a sub-millimetre effect. The standard fixes are:

- **Hayati's modification**: for nearly parallel axes, replace $d_i$ with a small rotation about $y$.
- **The product of exponentials** (Lesson 2.4): describe each joint by its axis line directly, with no frame-placement rules to break.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| A standard table into the modified formula, or the other way round | The arm looks plausible but is decimetres off | Check the headers ($a_{i-1}$ means modified); test a known pose |
| Multiplying $A_n \cdots A_1$ | About as far off as the wrong formula: 0.78 m on average for the UR5 | Base first: ${}^{0}T_n = A_1 A_2 \cdots A_n$ |
| Reading $a$ and $d$ the wrong way round | Links stick out sideways | $d$ is along $z$ (the joint axis), $a$ along $x$ (the common normal) |
| A sign typo in an $\alpha$ | The wrist flips: for row 5 of the UR5, the tool is $2 d_6 = 165$ mm off, at every pose | Check the zero pose against the drawing |
| Ignoring the joint offset | Off by a constant angle at one joint | $\theta_i = \theta_i^{\text{table}} + q_i$ |
| $z_{i-1}$ on joint $i-1$'s axis | Every row describes the wrong joint | Joint $i$ turns about $z_{i-1}$ |
| Fitting DH parameters to a calibrated arm with parallel axes | Parameters jump by metres, and the fit diverges | Use Hayati's parameters or the product of exponentials |
| Degrees into `cos` | Nonsense poses | Convert once, when you load the table |

---

## Check your understanding

<details>
<summary>1. Write the DH table of a planar 3R arm with links 0.5, 0.3 and 0.1 m.</summary>

Three rows $(\theta_i, d_i, a_i, \alpha_i) = (q_i, 0, l_i, 0)$: $(q_1, 0, 0.5, 0)$, $(q_2, 0, 0.3, 0)$, $(q_3, 0, 0.1, 0)$. All the axes are parallel, so every $\alpha$ is zero and every $d$ is zero by the usual choice.

</details>

<details>
<summary>2. Why is the joint variable θ for a revolute joint but d for a prismatic one?</summary>

Joint $i$ turns about, or slides along, $z_{i-1}$. Of the four moves, only $\operatorname{Rot}_z(\theta_i)$ and $\operatorname{Trans}_z(d_i)$ act about or along $z_{i-1}$. So a revolute joint changes $\theta_i$ and a prismatic joint changes $d_i$.

</details>

<details>
<summary>3. Two consecutive joint axes intersect. Which parameter must be zero? And if they are parallel?</summary>

Intersecting: the common normal has zero length, so $a_i = 0$. Parallel: the twist between them is zero, so $\alpha_i = 0$ (or $180^\circ$ if $z_i$ points the other way). $d_i$ is then a free choice, and $d_i = 0$ is the usual one.

</details>

<details>
<summary>4. A table's columns are headed α<sub>i−1</sub>, a<sub>i−1</sub>, θ<sub>i</sub>, d<sub>i</sub>. Can you use the standard formula on it?</summary>

No. That's a modified (Craig) table. Use $\operatorname{Rot}_x(\alpha_{i-1})\operatorname{Trans}_x(a_{i-1})\operatorname{Rot}_z(\theta_i)\operatorname{Trans}_z(d_i)$, or convert it: shift the $a$ and $\alpha$ columns up one row, and the extra first-row $x$ moves become a base transform.

</details>

<details>
<summary>5. In the simulation, flipping the sign of the UR5's α₅ puts the tool exactly 165 mm off, at every pose. Why?</summary>

$\alpha_5$ is the twist from $z_4$ to $z_5$, so flipping it makes $z_5$ point the opposite way. Everything up to frame 5's origin is unchanged. Row 6 then measures $d_6 = 0.0823$ m along the reversed $z_5$, putting the flange on the other side of the wrist: $2 \times 0.0823 = 0.165$ m away.

</details>

---

## Your turn

### 1. Run the simulation
The simulation builds the six-axis arm's digital twin from its DH table. It walks through all 24 elementary moves, checks the twin against an independent model, measures what four ways of misreading the table cost, and refits a row as one axis tilts.

```bash
python modules/02-forward-kinematics/03-dh-parameters/sim/dh_datasheet_sim.py
```

Predict **before** you run it: which misreading will be off by the same amount at every pose? How far will the DH frame move for a $0.1^\circ$ tilt: millimetres, centimetres or metres? Then experiment:

```bash
# build a different pose (joint angles in degrees)
python modules/02-forward-kinematics/03-dh-parameters/sim/dh_datasheet_sim.py --pose 0,-90,0,-90,0,0

# just the numbers
python modules/02-forward-kinematics/03-dh-parameters/sim/dh_datasheet_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/02-forward-kinematics/03-dh-parameters
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `dh_transform` | $\operatorname{Rot}_z\operatorname{Trans}_z\operatorname{Trans}_x\operatorname{Rot}_x$ |
| 2 | `fk_dh` | FK from a table, with joint offsets, base and tool |
| 3 | `dh_frames` | Every frame along the arm |
| 4 | `joint_axes` | Where each joint's axis is |
| 5 | `mdh_transform` | The modified (Craig) link transform |
| 6 | `std_to_modified` | Converting between the conventions |
| 7 | `common_normal` | The shortest segment between two lines |
| 8 | `dh_step` | Placing the next frame by the DH rules |
| 9 | `dh_from_axes` | A whole table from measured joint axes |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- J. Denavit and R. S. Hartenberg, "A kinematic notation for lower-pair mechanisms based on matrices", *Journal of Applied Mechanics*, 1955. The original paper.
- M. W. Spong, S. Hutchinson and M. Vidyasagar, *Robot Modeling and Control*, Chapter 3 (standard DH, with many worked arms).
- J. J. Craig, *Introduction to Robotics: Mechanics and Control*, Chapter 3 (modified DH).
- P. Corke, *Robotics, Vision and Control*, Chapter 7, and his note "A simple and systematic approach to assigning Denavit–Hartenberg parameters", *IEEE Transactions on Robotics*, 2007.
- S. Hayati, "Robot arm geometric link parameter estimation", *IEEE Conference on Decision and Control*, 1983 (the parallel-axis fix).
- K. M. Lynch and F. C. Park, *Modern Robotics*, Appendix C (DH, and why the book prefers the product of exponentials).

**Previous:** [2.2 Planar serial arms](../02-planar-arms/) · **Next:** [2.4 Product of exponentials](../04-product-of-exponentials/)
