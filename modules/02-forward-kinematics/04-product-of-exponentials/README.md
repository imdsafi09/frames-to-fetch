# 2.4 Product of Exponentials

Lesson 2.3 ended with a problem. The six-axis arm's joints 2 and 3 are meant to be parallel, but on the real arm one is tilted by a tenth of a degree. That tilt changes the tool's position by less than a millimetre, yet its DH row jumps by 243 m. Calibration exists to find errors like this, and it can't fit parameters that behave that way.

The **product of exponentials** (PoE) formula avoids the problem by not attaching frames to links at all. It needs only two frames, the base $\{s\}$ and the tool $\{b\}$. Each joint is described by its **screw axis**: the line it turns about, written in the base frame with the arm in its home pose. A slightly tilted axis is simply a slightly different line. The parameters change by about the size of the error, with no jumps.

> **Learning objectives.** By the end of this lesson you can:
> - write a joint's screw axis $\mathcal S = (\omega, v)$ from its direction and a point on it
> - compute the exponential $e^{[\mathcal S]\theta}$ and say what motion it is
> - derive and use the space-form PoE formula $T(\theta) = e^{[\mathcal S_1]\theta_1}\cdots e^{[\mathcal S_n]\theta_n} M$, and its body form
> - convert a DH table to PoE, and explain why PoE is preferred for calibration
> - find every joint's axis at any configuration with the adjoint

---

## 1. A joint is a line in space

A revolute joint turns about a line. Describe the line by a unit direction $\hat\omega$ and any point $q$ on it. If the joint turns at 1 rad/s, everything beyond it moves with a **twist**, a 6-vector $\mathcal S = (\omega, v)$:

$$
\boxed{\ \mathcal S = \begin{bmatrix} \omega \\ v \end{bmatrix} = \begin{bmatrix} \hat\omega \\ -\hat\omega \times q \end{bmatrix}\ } \quad\text{(revolute)}, \qquad
\mathcal S = \begin{bmatrix} 0 \\ \hat v \end{bmatrix} \quad\text{(prismatic, sliding along } \hat v\text{)}.
$$

$\omega$ is the angular velocity. $v$ is the velocity of whatever point of the moving body is passing through the base frame's origin, which for a rotation about the line is $\omega \times (0 - q) = -\hat\omega \times q$. Any point on the line gives the same $v$, because sliding $q$ along $\hat\omega$ adds nothing to the cross product (exercise 1). A **screw joint** that advances $h$ metres per radian (its pitch) adds $h\hat\omega$ to $v$.

The 4×4 matrix form, used in the exponential, is

$$
[\mathcal S] = \begin{bmatrix} [\omega] & v \\ 0 & 0 \end{bmatrix},
$$

where $[\omega]$ is the skew matrix of Lesson 1.2 (exercise 2). Multiply it by a point $(p, 1)$ and you get that point's velocity, $\omega \times p + v$. That velocity is zero for points on the axis.

> **Example.** The SCARA's elbow (joint 2) turns about the vertical line through $(0.35, 0, 0)$ when the arm is at home, stretched along $x$. So $\hat\omega = (0, 0, 1)$ and $v = -(0, 0, 1) \times (0.35, 0, 0) = (0, -0.35, 0)$, giving $\mathcal S_2 = (0, 0, 1,\ 0, -0.35, 0)$. The quill slides down, so $\mathcal S_3 = (0, 0, 0,\ 0, 0, -1)$.

Some libraries order the twist $(v, \omega)$ instead. Check before you copy numbers.

---

## 2. The exponential: turning about a line

Turning joint $i$ by $\theta$, with everything else fixed, moves the body beyond it by the rigid motion $e^{[\mathcal S]\theta}$. That's the matrix exponential, a twist followed for time $\theta$ (the same exponential as Lesson 1.5's screw interpolation). For $\lVert\omega\rVert = 1$ it has a closed form (exercise 3):

$$
e^{[\mathcal S]\theta} = \begin{bmatrix} e^{[\omega]\theta} & \big(I\theta + (1 - \cos\theta)[\omega] + (\theta - \sin\theta)[\omega]^2\big)\, v \\ 0 & 1 \end{bmatrix},
\qquad e^{[\omega]\theta} = I + \sin\theta\,[\omega] + (1 - \cos\theta)[\omega]^2.
$$

The rotation part is Rodrigues' formula. For a revolute joint, with $v = -\omega \times q$, the translation simplifies to $(I - R)\,q$: rotate about the origin, then shift so that $q$ stays where it was. **Points on the axis don't move**, exactly as a hinge should behave. For a prismatic joint ($\omega = 0$) it is a plain translation by $v\theta$.

> **Example.** Turn the SCARA's elbow by $90^\circ$ (in the planar picture: the elbow at $(0.35, 0)$, the forearm reaching to $(0.65, 0)$):
> $e^{[\mathcal S_2]\pi/2} = \begin{bmatrix} 0 & -1 & 0 & 0.35 \\ 1 & 0 & 0 & -0.35 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$.
> It sends the forearm's tip $(0.65, 0, 0)$ to $(0.35, 0.30, 0)$, and leaves the elbow $(0.35, 0, 0)$ where it is.

---

## 3. Forward kinematics as a product of exponentials

Put the arm at its **home** configuration, $\theta = 0$, and write down two things:

- $M \in SE(3)$, the tool frame's pose at home;
- $\mathcal S_1, \dots, \mathcal S_n$, each joint's screw axis at home, in the base frame.

Now move the joints one at a time, **starting from the last**:

1. Turn joint $n$ by $\theta_n$. Only the tool moves, about axis $n$ where it is at home: $T = e^{[\mathcal S_n]\theta_n} M$.
2. Turn joint $n-1$ by $\theta_{n-1}$. Axis $n-1$ hasn't moved, because only joints *after* it have turned. Everything beyond it turns rigidly about it, including joint $n$ and the tool: $T = e^{[\mathcal S_{n-1}]\theta_{n-1}}\, e^{[\mathcal S_n]\theta_n} M$.
3. Continue down to joint 1.

$$
\boxed{\ T(\theta) = e^{[\mathcal S_1]\theta_1}\, e^{[\mathcal S_2]\theta_2} \cdots e^{[\mathcal S_n]\theta_n}\, M\ }
$$

(Exercise 4.) Going last-to-first is what makes every axis a **home** axis. You never need to know where axis 3 is after joints 1 and 2 have turned. Compare DH: one frame per link, with the four rules to place them and the special cases. Here there are no rules, just a home pose and one line per joint.

> **Example: the SCARA.** At home the arm points along $x$, with the tool 0.65 m out, 0.30 m up and pointing down:
>
> | $i$ | $\hat\omega_i$ | $q_i$ | $\mathcal S_i = (\omega, v)$ |
> |-----|----------------|-------|-------------------------------|
> | 1 | $(0, 0, 1)$ | $(0, 0, 0)$ | $(0, 0, 1,\ 0, 0, 0)$ |
> | 2 | $(0, 0, 1)$ | $(0.35, 0, 0)$ | $(0, 0, 1,\ 0, -0.35, 0)$ |
> | 3 | prismatic, down | | $(0, 0, 0,\ 0, 0, -1)$ |
> | 4 | $(0, 0, -1)$ | $(0.65, 0, 0)$ | $(0, 0, -1,\ 0, 0.65, 0)$ |
>
> $M = \begin{bmatrix} 1 & 0 & 0 & 0.65 \\ 0 & -1 & 0 & 0 \\ 0 & 0 & -1 & 0.30 \\ 0 & 0 & 0 & 1 \end{bmatrix}$.
> At $\theta = (30^\circ, 45^\circ, 0.15\text{ m}, 20^\circ)$ the product puts the tool at $(0.381, 0.465, 0.150)$, pointing down with its $x$ axis at $55^\circ$. That's exactly Lesson 2.3's DH answer. Joint 4's axis points down because the tool's $z$ does, as in the DH model; pick the other direction and $\theta_4$ changes sign.

<!-- tool: tool.html height=720 -->
> **Interactive:** [Open the PoE Lab](tool.html) (works on the course website). **Product**: see each joint's screw axis at home, then play the product from the last joint to the first, with every axis fixed in space. **One exponential**: put a screw axis anywhere, give it a pitch, and watch $e^{[\mathcal S]\theta}$ move a body. **DH vs PoE**: tilt one of two parallel axes and compare how both sets of parameters respond.

---

## 4. The body form and the adjoint

The same arm can be written with the screw axes in the **tool** frame at home, $\mathcal B_i$:

$$
T(\theta) = M\, e^{[\mathcal B_1]\theta_1}\, e^{[\mathcal B_2]\theta_2} \cdots e^{[\mathcal B_n]\theta_n}.
$$

(Exercise 7.) The two forms agree because $e^{M^{-1}[\mathcal S]M\,\theta} = M^{-1} e^{[\mathcal S]\theta} M$, so each exponential can be slid past $M$. Changing the frame a twist is written in is a linear map, the **adjoint** (exercises 5 and 6):

$$
[\mathrm{Ad}_T] = \begin{bmatrix} R & 0 \\ [p]R & R \end{bmatrix}, \qquad
\mathcal B_i = [\mathrm{Ad}_{M^{-1}}]\, \mathcal S_i .
$$

For the SCARA, $\mathcal B_4 = (0, 0, 1,\ 0, 0, 0)$: seen from the tool, joint 4 turns about the tool's own $z$ axis, because the tool sits on that axis. Use the space form when you think about the arm from its base. Use the body form for quantities naturally measured at the tool, such as a camera on the flange or forces at the gripper. They are the same arm.

---

## 5. From DH to PoE

A DH table already contains everything PoE needs. At $q = 0$, joint $i$'s axis is $z_{i-1}$ through $o_{i-1}$, and $M$ is the last DH frame (exercise 8):

$$
\mathcal S_i = \big(z_{i-1},\ -z_{i-1} \times o_{i-1}\big) \ \text{(R)}, \qquad \mathcal S_i = (0,\ z_{i-1}) \ \text{(P)}, \qquad M = {}^{0}T_{n}(0).
$$

For the six-axis arm (the UR5's published table) at home, stretched out along $-x$:

| $i$ | $\omega_i$ | $v_i$ | |
|-----|-----------|-------|-|
| 1 | $(0, 0, 1)$ | $(0, 0, 0)$ | the base, vertical through the origin |
| 2 | $(0, -1, 0)$ | $(0.089, 0, 0)$ | shoulder, horizontal, 0.089 m up |
| 3 | $(0, -1, 0)$ | $(0.089, 0, 0.425)$ | elbow: parallel to 2, 0.425 m along $-x$ |
| 4 | $(0, -1, 0)$ | $(0.089, 0, 0.817)$ | wrist 1: parallel again |
| 5 | $(0, 0, -1)$ | $(0.109, -0.817, 0)$ | wrist 2, vertical |
| 6 | $(0, -1, 0)$ | $(-0.005, 0, 0.817)$ | wrist 3 |

Parallel joints have identical $\omega$, and their $v$ differ by how far apart they are: no special case needed. The simulation checks that this PoE model and the DH model agree to $4 \times 10^{-16}$ m.

| | DH | PoE |
|---|---|---|
| Frames | one per link, placed by rules | two: base and tool |
| Numbers per joint | 4 (minimal) | 6 per joint, plus 6 for $M$ (redundant) |
| Special cases | parallel, intersecting, coincident axes | none |
| Prismatic joints | a different column varies | $\omega = 0$, same formula |
| Small change in the hardware | can jump the parameters (Section 6) | changes them by about the same amount |
| Where it's used | datasheets, Spong, Craig | Lynch & Park, calibration, modern libraries |

---

## 6. Why calibration uses PoE

Tilt joint 3's axis by $\varepsilon = 0.1^\circ$, as in Lesson 2.3. In PoE, $\omega_3$ turns by $0.1^\circ$, so its entries change by at most $\sin 0.1^\circ = 0.0017$, and $v_3$'s by about 0.2 mm. Small, smooth and continuous, in either direction of tilt. The same tilt sent DH's $d_2$ to $\pm 243.5$ m.

The simulation calibrates the six-axis arm. The real arm has joint 3 tilted $0.1^\circ$, joint 2 tilted $0.05^\circ$ the other way, joint 1's encoder zero off by $0.3^\circ$, joint 4's axis 0.4 mm off, and the flange 0.5 mm long. A laser tracker measures the flange at 40 random poses, with 0.02 mm of noise per axis. Both models are then fitted to the measurements by least squares, and tested on 300 new poses:

| Model | RMS error on new poses | Worst |
|-------|------------------------|-------|
| The datasheet, as published | 2.47 mm | 5.1 mm |
| DH table fitted (27 parameters) | 0.49 mm | 1.1 mm |
| PoE fitted (42 parameters) | **0.019 mm** | 0.04 mm |

The DH fit stalls at half a millimetre: no small change of the table can tilt joint 3 the way the real arm is tilted, so the fit distorts other parameters by up to 8 mm to compensate. The PoE fit gets down to the tracker's own noise. It finds joint 3's real axis to within $0.0007^\circ$, with joint 1's $0.3^\circ$ zero error absorbed into the axes after it. (A joint offset $\delta$ on joint $i$ is equivalent to moving every later axis and $M$ by $e^{[\mathcal S_i]\delta}$, so PoE needs no separate offset parameters.)

PoE's redundancy has a price: some parameters can't be seen in the data. Measuring only the flange's *position* says nothing about $M$'s rotation, and nothing about joint 6's axis if the flange point lies on it. A good fitting method has to leave those alone. The simulation uses Levenberg–Marquardt, whose damping does exactly that.

---

## 7. Where the axes are now

At a configuration $\theta$, joint $i$'s axis has been carried along by joints $1 \dots i-1$, but not by itself or by the joints after it:

$$
\mathcal S_i(\theta) = \big[\mathrm{Ad}_{\,e^{[\mathcal S_1]\theta_1} \cdots e^{[\mathcal S_{i-1}]\theta_{i-1}}}\big]\, \mathcal S_i .
$$

(Exercise 9.) These are the twists the tool would have if joint $i$ alone turned at 1 rad/s, right now. Stack them as columns and you have the **space Jacobian** $J_s(\theta) = [\mathcal S_1(\theta) \cdots \mathcal S_n(\theta)]$. It maps joint velocities to the tool's twist, and it's the subject of Module 4.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| $v = \omega \times q$ instead of $-\omega \times q$ | The joint turns about the mirror-image line | $v = -\omega \times q = q \times \omega$ |
| $M$ on the left in the space form | Every joint turns about the wrong place | Space: $e^{\cdots} \cdots M$. Body: $M e^{\cdots} \cdots$ |
| Space axes in the body formula (or the other way round) | Right at home, wrong everywhere else | $\mathcal B_i = [\mathrm{Ad}_{M^{-1}}]\mathcal S_i$ |
| Writing axes at the current pose instead of at home | Right for one pose only | Every $\mathcal S_i$ is measured with $\theta = 0$ |
| Exponentials in the wrong order | Plausible but wrong poses | Joint 1 on the left, joint $n$ next to $M$ |
| $(v, \omega)$ data into $(\omega, v)$ code | Nonsense motions | Check the library's convention |
| A non-unit $\omega$ with the unit-$\omega$ formula | Wrong angle and translation | Normalise, or scale $\theta$ by $\lVert\omega\rVert$ |
| Fitting every PoE parameter blindly | The fit wanders along unobservable directions | Damp the fit (Levenberg–Marquardt), or remove those directions |

---

## Check your understanding

<details>
<summary>1. A revolute joint's axis is vertical and passes through (0, 2, 0). What is its screw axis?</summary>

$\hat\omega = (0, 0, 1)$ and $v = -(0, 0, 1) \times (0, 2, 0) = -(-2, 0, 0) = (2, 0, 0)$, so $\mathcal S = (0, 0, 1,\ 2, 0, 0)$. Check: turning about that line, the point at the origin moves in the $+x$ direction, at 2 m/s.

</details>

<details>
<summary>2. Why does the PoE formula multiply e^{[S₁]θ₁} first and M last?</summary>

Think of moving the joints from the last to the first. Joint $n$ turns only the tool, about its home axis. Each earlier joint then turns everything beyond it, about an axis that hasn't moved yet because only later joints have turned. Applying motions on the left, in the base frame, builds up $e^{[\mathcal S_1]\theta_1}\cdots e^{[\mathcal S_n]\theta_n}M$.

</details>

<details>
<summary>3. Two joints are parallel, 0.4 m apart. What does that look like in their screw axes?</summary>

The same $\omega$. Their $v = -\omega \times q$ differ by $-\omega \times (q_2 - q_1)$, a vector of length 0.4 perpendicular to both the axes and the gap between them. Nothing special happens: no rule, no free choice.

</details>

<details>
<summary>4. Why can't you calibrate M's orientation by measuring only the flange's position?</summary>

The flange's position is $M$'s origin moved by the joint exponentials. Rotating $M$ about its own origin changes where the flange's axes point but not where its origin is, so position measurements are blind to it. Measure orientations too, or several points on the tool.

</details>

<details>
<summary>5. Joint 1's encoder zero is off by δ. Why doesn't the PoE model need an extra "offset" parameter for it?</summary>

$e^{[\mathcal S_1](\theta_1 + \delta)} = e^{[\mathcal S_1]\theta_1} e^{[\mathcal S_1]\delta}$, and $e^{[\mathcal S_1]\delta}$ can be moved to the right past every later exponential by replacing each $\mathcal S_j$ with $[\mathrm{Ad}_{e^{[\mathcal S_1]\delta}}]\mathcal S_j$. It ends up multiplying $M$. So the same arm is described by slightly moved axes and a slightly moved $M$, which are parameters the model already has.

</details>

---

## Your turn

### 1. Run the simulation
The simulation calibrates the six-axis arm from 40 laser-tracker measurements, once with its DH table and once with PoE, and tests both models on 300 new poses.

```bash
python modules/02-forward-kinematics/04-product-of-exponentials/sim/poe_calibration_sim.py
```

Predict **before** you run it: will fitting the DH table fix the arm completely? What's the best any model can do with a 0.02 mm tracker? Then experiment:

```bash
# fewer poses and a noisier tracker: when does PoE start to overfit?
python modules/02-forward-kinematics/04-product-of-exponentials/sim/poe_calibration_sim.py --poses 12 --noise 0.05

# just the numbers
python modules/02-forward-kinematics/04-product-of-exponentials/sim/poe_calibration_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/02-forward-kinematics/04-product-of-exponentials
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `screw_axis` | A joint as a twist $(\omega, -\omega \times q)$ |
| 2 | `twist_matrix` | The 4×4 matrix $[\mathcal S]$ |
| 3 | `exp_twist` | $e^{[\mathcal S]\theta}$ in closed form |
| 4 | `fk_space` | $e^{[\mathcal S_1]\theta_1}\cdots e^{[\mathcal S_n]\theta_n}M$ |
| 5 | `adjoint` | Re-expressing a twist in another frame |
| 6 | `space_to_body` | $\mathcal B_i = [\mathrm{Ad}_{M^{-1}}]\mathcal S_i$ |
| 7 | `fk_body` | $M e^{[\mathcal B_1]\theta_1}\cdots$ |
| 8 | `poe_from_dh` | DH table → screw axes and home pose |
| 9 | `space_axes` | The axes at any configuration (the space Jacobian's columns) |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Chapter 3 (twists, exponential coordinates, the adjoint) and Chapter 4 (PoE forward kinematics). Free online, with video lectures.
- R. W. Brockett, "Robotic manipulators and the product of exponentials formula", *Mathematical Theory of Networks and Systems*, 1984. Where the formula comes from.
- R. M. Murray, Z. Li and S. S. Sastry, *A Mathematical Introduction to Robotic Manipulation*, Chapters 2 and 3. Free online.
- K. Okamura and F. C. Park, "Kinematic calibration using the product of exponentials formula", *Robotica*, 1996. Calibration with PoE, and why it avoids DH's singularities.

**Previous:** [2.3 Denavit–Hartenberg parameters](../03-dh-parameters/) · **Next:** [3.1 Analytic IK of a 2-link arm](../../03-inverse-kinematics/01-analytic-ik/)
