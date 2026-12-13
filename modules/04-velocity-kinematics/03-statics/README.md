# 4.3 Statics: mapping forces to joint torques

Lessons 4.1 and 4.2 were about motion: joint rates in, tool velocity out. A robot spends much of its working life doing the opposite of moving fast. It holds a part still while a fixture clamps it, presses a polishing pad onto a surface with 30 N, holds a drill against its own reaction, or simply holds up its own weight. Each of these is a **statics** problem: no acceleration, every force in balance. The question is always the same: what torques must the motors supply?

The answer turns out to need nothing new. The Jacobian that maps joint rates to tool velocity also maps tool forces back to joint torques, transposed:

$$
\tau = J^T F .
$$

This lesson derives that, uses it to find the holding torques of a heavy arm, the payload it can lift and the force it can push with, turns it around to weigh a payload with the motors, and adds springs to the joints to see how far the tool gives way.

> **Learning objectives.** By the end of this lesson you can:
> - describe a force and a moment as a wrench, move it to another point, and express it in another frame
> - derive $\tau = J^T F$ from virtual work, and read each joint torque as a moment about that joint's axis
> - compute an arm's gravity holding torques and the payload it can hold at a pose
> - find the largest force a tool can push with in a given direction, and explain why a stretched arm needs no torque to hold a load along itself
> - estimate a tool force, or a payload's mass and centre of mass, from joint torques
> - compute the tool's compliance from joint stiffnesses, and explain why the tool doesn't always move the way it's pushed

---

## 1. Wrenches

A force $f$ applied at a point $p$ also has a **moment** about any other point: about the origin, $m = p \times f$. Together they form a **wrench**, written moment first to match the twist's angular-first order (Lessons 4.1 and 4.2):

$$
F = \begin{bmatrix} m \\ f \end{bmatrix} \in \mathbb{R}^6 .
$$

The two orderings line up so that the **power** a wrench delivers to a body moving with twist $V = (\omega; v)$ is a plain dot product:

$$
P = V^T F = \omega \cdot m + v \cdot f .
$$

Like a twist, a wrench is described about a reference point. Moving it from point $B$ to point $A$, with $r = p_B - p_A$, leaves the force alone and adds the moment of the force about the new point (exercise 2):

$$
\boxed{\ m_A = m_B + r \times f\ }
$$

It's the dual of Lesson 4.1's rule for twists, $v_B = v_A + \omega \times r$: one shifts the linear part, the other the angular part, and together they keep the power the same. In the same way, a wrench measured in the tool frame (a wrist force/torque sensor reports in its own frame) becomes a base-frame wrench through the transposed adjoint (exercise 3):

$$
F_s = [\mathrm{Ad}_{T_{sb}^{-1}}]^T F_b , \qquad \text{because } V_s = [\mathrm{Ad}_{T_{sb}}] V_b \text{ and } V_s^T F_s = V_b^T F_b .
$$

A **pure moment** ($f = 0$) is the same about every point. A **pure force** has a moment about every point not on its line of action.

---

## 2. Joint torques from a tool wrench: τ = Jᵀ F

Throughout this lesson $F$ is the wrench the tool **applies to the world**, and $\tau$ the torques the motors supply.

**Virtual work.** Hold the arm still, applying $F$. Imagine a tiny joint motion $\delta q$. The tool moves by $\delta x = J\,\delta q$. In equilibrium the work the motors put in equals the work the tool does on the world:

$$
\tau^T \delta q = F^T \delta x = F^T J\,\delta q \quad \text{for every } \delta q \quad\Longrightarrow\quad \boxed{\ \tau = J^T F\ }
$$

(exercise 1). The simulation checks this against finite differences of the work at 50 random configurations of the six-axis arm: the largest difference is $8 \times 10^{-9}$ N·m, the size of the finite-difference error.

**What each torque means.** Row $i$ of $J^T$ is column $i$ of $J$, $(z_{i-1};\ z_{i-1} \times (p - o_{i-1}))$. So

$$
\tau_i = z_{i-1} \cdot m + \big(z_{i-1} \times (p - o_{i-1})\big) \cdot f = z_{i-1} \cdot \big(m + (p - o_{i-1}) \times f\big) ,
$$

the moment of the wrench about joint $i$'s axis: exactly what a free-body diagram of everything beyond joint $i$ would give. For a planar arm pushing with a force, $\tau_i$ is the force times its **moment arm**, the perpendicular distance from joint $i$ to the force's line of action. A force whose line passes through a joint costs that joint nothing.

**Duality.** The same matrix runs both ways:

| Motion | Force |
|---|---|
| $V = J\,\dot q$ (joints to tool) | $\tau = J^T F$ (tool to joints) |
| velocity ellipse, half-axes $\sigma_i$ | force ellipse, half-axes $1/\sigma_i$ (Lesson 4.2) |
| a lost direction $u$: no $\dot q$ moves the tool along it | the same $u$: a force along it needs **no torque** ($J^T u = 0$) |

At a singularity the arm can't move along the lost direction, and for the same reason it can hold any force along it for free: the links carry the load in tension or compression. Lock your elbow straight to carry a heavy bag, and that's what you use.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Statics Lab](tool.html) (works on the course website). **Force → torque**: drag the force at the tip of a two- or three-link arm and watch each joint's torque, its moment arm, and the polygon of every force the torque limits allow. **Gravity**: hold a heavy arm and a payload up in a vertical plane and see which motor runs out first. **Stiffness**: give the joints springs, push the tip, and watch it give way, often not in the direction you pushed.

---

## 3. Holding the arm up: gravity torques

The arm's own weight is a set of forces too: $m_i g$ at the centre of mass $c_i$ of each link. To hold link $i$ still the arm must apply $-m_i g$ there, which takes torques through the Jacobian of that **point** (only the joints before link $i$ move it). Summing over the links (exercise 4):

$$
\tau_g = \sum_i J_{c_i}^T (-m_i\, g), \qquad \text{equivalently} \qquad \tau_g = \frac{\partial U}{\partial q}, \quad U = -\sum_i m_i\, g \cdot c_i ,
$$

the gradient of the potential energy, which is the virtual-work argument again. For a planar arm in a vertical plane each joint feels only the **horizontal** distances to the weights beyond it:

$$
\tau_i = g \sum_{k \ge i} m_k \,(x_{c_k} - x_{i}) .
$$

So an arm stretched out flat works hardest and an arm pointing straight up rests. A joint with a vertical axis, like the six-axis arm's joint 1, never feels gravity at all.

**Payload capacity.** A payload of mass $m$ adds $m$ times a fixed torque vector, so at each pose there's a largest payload before some joint reaches its limit. The simulation's six-axis arm (link masses 0.2 to 8.4 kg; limits 150 N·m for joints 1–3, 28 N·m for 4–6) reaches out horizontally with the gripper pointing down:

| Reach | $\tau_2$ for the arm alone | Payload it can hold | Set by |
|---|---|---|---|
| 0.30 m | 2.4 N·m | 28.0 kg | joint 3 (elbow) |
| 0.45 m | −12.0 N·m | 28.5 kg | joint 3 |
| 0.55 m | −21.2 N·m | 24.4 kg | joint 2 (shoulder) |
| 0.65 m | −30.2 N·m | 19.1 kg | joint 2 |
| 0.75 m | −39.1 N·m | 15.2 kg | joint 2 |
| 0.83 m | −47.2 N·m | 12.7 kg | joint 2 |

Close in, the elbow sets the limit. From about 0.5 m out the shoulder does, and the payload falls steadily because every kilogram hangs on a longer lever. With the gripper pointing down, the arm can reach no further than 0.84 m. These are **static** numbers. A datasheet's rated payload is lower (this is a 5 kg-class arm) because the motors also need torque to accelerate the load and the arm (Module 5), with a safety margin on top.

That's why a robot's datasheet gives its rated payload together with a **load diagram**: the payload is rated at a certain distance of its centre of mass from the flange and from the base, and drops beyond it. Holding torques also cost energy for as long as they last, which is why many arms have brakes that hold the pose when stopped.

---

## 4. How hard can it push?

Each joint has a torque limit $\tau_{\max,i}$. A force of size $f$ along the unit direction $d$ needs $\lvert (J^T d)_i \rvert f$ at joint $i$, so the largest force in that direction is (exercise 5)

$$
f_{\max}(d) = \min_i \frac{\tau_{\max,i}}{\lvert (J^T d)_i \rvert} .
$$

Over all directions these limits draw a polygon (a polytope in 3D): each joint contributes a strip $\lvert (J^T F)_i\rvert \le \tau_{\max,i}$, and the forces the arm can make are where all the strips overlap. The force ellipse of Lesson 4.2 is the smooth version of the same idea, for a limit on the total torque instead of each joint's. Along a lost direction at a singularity a strip has infinite width, and $f_{\max} = \infty$: the structure takes it, until something bends or breaks.

Gravity uses part of every joint's budget before the tool pushes at all. Holding 5 kg with the gripper pointing down, the simulation's arm can push straight down with 360 N anywhere out to 0.55 m, then less and less: 289 N at 0.83 m.

---

## 5. Sensing force with the motors

Turn $\tau = J^T F$ around and the motors become a force sensor. Motor current is roughly proportional to torque, so from the measured torques, minus the gravity torques, the controller can estimate the tool wrench by least squares (exercise 6):

$$
\hat F = (J^T)^+ \tau .
$$

For a six-joint arm away from singularities that's simply $J^{-T}\tau$. Collaborative arms use this to detect collisions: when the residual torques exceed what the expected loads explain, they stop. It's much less accurate than a wrist force/torque sensor, because friction in the gearboxes adds torques that depend on speed and direction, but it costs nothing.

**Weighing a payload.** A payload of mass $m$ with its centre of mass at $c$ (flange frame) adds the wrench $\big(Rc \times (-mg);\ -mg\big)$ at the flange. That's linear in the four unknowns $(m, mc)$, so the extra torques at several poses, stacked, give a least-squares problem (exercise 9). Robots run this as an automatic "payload identification" routine. The simulation weighs a 2.3 kg payload with its centre of mass at (10, −20, 60) mm, from torques with 0.3 N·m of noise:

| Poses | Mass | Centre of mass (mm) | Error in the centre of mass |
|---|---|---|---|
| 2 | 2.220 kg | (−20, −8, 104) | 54 mm |
| 5 | 2.326 kg | (−1, −31, 59) | 16 mm |
| 20 | 2.282 kg | (10, −26, 56) | 6.8 mm |
| 80 | 2.301 kg | (8, −19, 61) | 2.3 mm |

The mass comes quickly; the centre of mass needs many poses, because its effect is a moment arm of a few centimetres buried in the noise.

There's a catch. If every pose keeps the gripper pointing down, gravity always acts along the tool's own z axis, and moving the payload along that axis doesn't change its moment about anything. The simulation's 20 such poses still get the mass right (2.301 kg), but the least-squares matrix has $1/\kappa = 2 \times 10^{-16}$: the data contain no information at all about $c_z$, and the "answer" of 0 mm is just the minimum-norm guess. The identification routine therefore moves the wrist through very different orientations, and a robot that has been told the wrong payload will hold the pose badly, detect "collisions" that never happened, or miss real ones.

---

## 6. Stiffness: the tool gives way

Gearboxes, shafts and belts twist under load. Model each joint as a torsion spring of stiffness $k_i$ (N·m/rad). A tool force $F$ twists joint $i$ by $\Delta q_i = \tau_i / k_i$, and the tool moves by $\Delta x = J \Delta q$ (exercise 7):

$$
\Delta x = \underbrace{J K^{-1} J^T}_{C} F , \qquad K = \mathrm{diag}(k_i) .
$$

The **compliance matrix** $C$ is symmetric, and its eigenvectors are the directions of greatest and least stiffness. Two consequences:

- The tool generally doesn't move in the direction it's pushed. It slides towards the soft direction. A robot milling or deburring is pushed sideways by the tool and drifts off its path.
- The stiffness depends on the pose, through $J$. Along $d$ it's $k_d = 1/(d^T C d)$ N/m (exercise 8), and along a stretched arm it's infinite.

The simulation gives the six-axis arm joint stiffnesses of $3 \times 10^4$ N·m/rad (shoulder and elbow) down to $6 \times 10^3$ N·m/rad (wrist):

| Pose | A 50 N push along x, y, z moves the flange | Sag under its own weight | Stiffness, softest to stiffest |
|---|---|---|---|
| ready (tucked) | 0.27, 0.34, 0.93 mm | 0.53 mm | 53 to 245 N/mm |
| reaching 0.80 m | 0.44, 1.08, 1.72 mm | 1.57 mm | 29 to 378 N/mm |

Reaching out makes the arm softer overall, three times as much sag, but stiffer in one direction, the one along the nearly stretched arm. A robot that is calibrated or taught in one pose and then works in another sees its tool droop by a different amount; controllers that need sub-millimetre accuracy model this.

These are the gearboxes alone. Real arms also bend in their links and bearings, and serial arms are typically one or two orders of magnitude less stiff than a machine tool, which is one reason robots are used for drilling and milling only with care, and with stiffness models like this one in the controller.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Using $J$ instead of $J^T$ (or $J^{-1}$) for forces | Wrong torques, and wrong shapes when $J$ isn't square | Virtual work: $\tau = J^T F$ |
| Mixing $(f; m)$ with $(\omega; v)$ | Power $V^TF$ meaningless; torques wrong | Order the wrench like the twist: moment first, here |
| Forgetting the moment when moving a force | Sensor readings disagree with the model at the tool tip | $m_A = m_B + r \times f$ |
| The force the world applies to the tool instead of the tool on the world | Every torque with the wrong sign | Pick one, and write it next to every equation |
| One Jacobian for all the link weights | Gravity torques too large | Each link's centre of mass has its own point Jacobian, using only the joints before it |
| Gravity torques with $+mg$ | The arm "holds itself down" | The arm must supply $-m g$: $\tau_g = \partial U / \partial q$ |
| Identifying a payload at one tool orientation | Centre of mass along the tool axis is nonsense | Move the wrist through several orientations |
| Expecting deflection along the push | Surprised by sideways drift | $\Delta x = C F$; $C$ isn't a multiple of $I$ |

---

## Check your understanding

<details>
<summary>1. A planar two-link arm (0.35 m and 0.30 m) is stretched straight out horizontally and holds 10 N straight down at its tip. What are the joint torques? What if the 10 N pulls along the arm instead?</summary>

The moment arms are 0.65 m to the shoulder and 0.30 m to the elbow, so the joints need 6.5 N·m and 3.0 N·m (with the sign that pushes the tip down). Pulling along the arm, the force's line passes through both joints: zero torque at both. The arm is singular, and the force lies along its lost direction.

</details>

<details>
<summary>2. A wrist force/torque sensor reads a pure force of 20 N along its own z axis. The tool tip is 0.15 m further along that axis. What is the wrench about the tool tip?</summary>

$r = p_{\text{sensor}} - p_{\text{tip}}$ points back along the axis, parallel to the force, so $r \times f = 0$: the same pure force of 20 N. If the force were sideways, along the sensor's x axis, the wrench about the tip would gain a moment of $0.15 \times 20 = 3$ N·m.

</details>

<details>
<summary>3. Why can't gravity load joint 1 of the six-axis arm?</summary>

Joint 1 turns about the vertical $z$ axis. Its torque is the moment of the weights about that axis, $z \cdot \sum (c - o) \times m g$, and every weight is parallel to $z$, so each term $(c - o) \times mg$ is horizontal and has no component along $z$. Turning the arm about a vertical axis doesn't raise or lower anything: $\partial U / \partial q_1 = 0$.

</details>

<details>
<summary>4. To push hard on a surface below it, should a robot stretch its arm out or bring the tool close to its base?</summary>

Close in, with the shoulder and elbow bent so that the push passes near their axes: short moment arms mean small torques, and gravity's share of the budget is smaller too. The simulation's downward push falls from 360 N to 289 N as the reach grows from 0.55 to 0.83 m. The exception is a push along a nearly stretched arm, which the links carry, but that's next to a singularity, where the arm can't move or correct its position well.

</details>

<details>
<summary>5. The compliance matrix of an arm at some pose is C = diag(0.02, 0.10) mm/N. A 50 N force pushes the tool at 45° between the two axes. Where does the tool go?</summary>

$F = 50(\cos 45^\circ, \sin 45^\circ) = (35.4, 35.4)$ N, so $\Delta x = (0.71, 3.54)$ mm: 3.6 mm, at $79^\circ$ instead of $45^\circ$, swung towards the soft second axis.

</details>

---

## Your turn

### 1. Run the simulation
The simulation checks τ = Jᵀ F and the gravity torques by virtual work, reaches out horizontally with a payload, weighs an unknown payload from noisy torques, and pushes and loads the arm with springy joints.

```bash
python modules/04-velocity-kinematics/03-statics/sim/static_load_sim.py
```

Predict **before** you run it: which joint runs out of torque first as the arm reaches out? How many poses does it take to weigh a payload to within 1 cm of its centre of mass? Then experiment:

```bash
# a lighter payload reaches further
python modules/04-velocity-kinematics/03-statics/sim/static_load_sim.py --payload 3

# a noisier torque estimate
python modules/04-velocity-kinematics/03-statics/sim/static_load_sim.py --noise 1.0

# just the numbers
python modules/04-velocity-kinematics/03-statics/sim/static_load_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/04-velocity-kinematics/03-statics
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `joint_torques` | $\tau = J^T F$ |
| 2 | `shift_wrench` | $m_A = m_B + r \times f$ |
| 3 | `wrench_to_space` | $F_s = [\mathrm{Ad}_{T^{-1}}]^T F_b$ |
| 4 | `gravity_torques` | $\tau_g = \sum J_{c_i}^T(-m_i g) = \partial U/\partial q$ |
| 5 | `max_force` | The largest push in a direction under joint torque limits |
| 6 | `estimate_wrench` | Tool wrench from joint torques by least squares |
| 7 | `cartesian_compliance` | $C = J K^{-1} J^T$ |
| 8 | `directional_stiffness` | $k_d = 1/(d^T C d)$ |
| 9 | `estimate_payload` | Mass and centre of mass from torques at several poses |

The DH, Jacobian and adjoint helpers of Lessons 2.3, 2.4 and 4.1 are given at the top of the file. Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Sections 3.3.5 (wrenches) and 5.2 (statics of open chains). Free online.
- B. Siciliano, L. Sciavicco, L. Villani and G. Oriolo, *Robotics: Modelling, Planning and Control*, Sections 3.8 (statics and kineto-static duality) and 3.9 (velocity and force manipulability ellipsoids).
- J. J. Craig, *Introduction to Robotics: Mechanics and Control*, Chapter 5 (Jacobians: velocities and static forces).
- C. Dumas, S. Caro, S. Garnier and B. Furet, "Joint stiffness identification of six-revolute industrial serial robots," *Robotics and Computer-Integrated Manufacturing* 27(4), 2011, for how joint stiffnesses are measured.

**Previous:** [4.2 Singularities and the manipulability ellipse](../02-singularities/) · **Next:** [5.1 Rigid-body dynamics refresher: mass, inertia, Newton–Euler](../../05-dynamics/01-rigid-body-dynamics/)
