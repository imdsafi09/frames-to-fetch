# 6.4 Task-space control, impedance and admittance

Lesson 6.3 controlled the arm's joints. But tasks are about the hand: draw a straight line, slide along a table, push a peg into a hole, wipe a window, hand an object to a person. Two things change when we control the hand directly. The controller has to translate between the hand's coordinates and the joints', through the Jacobian. And once the hand touches the world, controlling position alone is no longer enough, nor is it safe: a stiff position controller that is 5 mm off pushes a rigid table as hard as its motors allow.

This lesson first controls where the hand goes, then controls how it reacts to being pushed. **Impedance** and **admittance** control both set a relationship between force and motion, rather than either one alone. They are how robots touch things gently, how collaborative arms let people guide them, and how walking robots absorb the ground.

> **Learning objectives.** By the end of this lesson you can:
> - control the hand directly with a Jacobian-transpose "spring", and prove that it converges
> - compute how heavy the hand feels in each direction, and why it gets heavier near singularities
> - design an operational-space controller that moves the hand along straight lines with chosen error dynamics
> - predict the force an impedance controller presses with, and shape the hand's apparent mass with a force sensor
> - explain admittance control, and when to choose it or impedance for a given robot and environment

---

## 1. Controlling the hand

The arm is Lesson 6.3's two-link arm. Its hand position $\mathbf x = (x, y)$ comes from the forward kinematics (Lesson 2), and the Jacobian (Lesson 4.1) links the speeds and the forces of hand and joints:

$$
\dot{\mathbf x} = J(\mathbf q)\,\dot{\mathbf q}, \qquad \ddot{\mathbf x} = J\ddot{\mathbf q} + \dot J\dot{\mathbf q}, \qquad \boldsymbol\tau = J^T\mathbf f .
$$

The term $\dot J\dot{\mathbf q}$ is the hand's acceleration when the joints spin at constant speed (exercise 1). For the two-link arm it is purely centripetal: each link's tip is pulled towards its joint by $L\omega^2$. The last relation is Lesson 4.3's statics: a force $\mathbf f$ on the hand needs joint torques $J^T\mathbf f$ to resist it, or equally, joint torques $J^T\mathbf f$ push on the world with $\mathbf f$.

With a force $\mathbf f_{ext}$ from the world acting on the hand, the arm's dynamics become

$$
M(\mathbf q)\ddot{\mathbf q} + C(\mathbf q, \dot{\mathbf q})\dot{\mathbf q} + \mathbf g(\mathbf q) = \boldsymbol\tau + J^T\mathbf f_{ext} .
$$

---

## 2. Jacobian-transpose control: a spring at the hand

The simplest task-space controller imagines a spring and a damper between the hand and its target, and makes the motors produce the force they would exert (exercise 2):

$$
\boxed{\boldsymbol\tau = J^T\big(K(\mathbf x_{des} - \mathbf x) - D\,\dot{\mathbf x}\big) + \mathbf g(\mathbf q)}
$$

$K$ (N/m) and $D$ (N·s/m) are a real stiffness and damping at the hand, and may be different in different directions. There is no inverse kinematics and no inverse of $J$ or $M$ anywhere. The controller keeps working at and near singularities: it just loses authority in the lost direction.

It converges for the same reason as PD + gravity compensation in Lesson 6.3. Take $V = \tfrac12\dot{\mathbf q}^T M\dot{\mathbf q} + \tfrac12\mathbf e^T K\mathbf e$ with $\mathbf e = \mathbf x_{des} - \mathbf x$. Skew-symmetry removes the Coriolis terms, and $\dot{\mathbf e} = -J\dot{\mathbf q}$ turns the joint torques into hand forces:

$$
\dot V = \dot{\mathbf q}^T J^T(K\mathbf e - D\dot{\mathbf x}) - \dot{\mathbf x}^T K\mathbf e = -\dot{\mathbf x}^T D\,\dot{\mathbf x} \le 0 .
$$

What it does *not* do is move the hand straight. From $A = (0.30, -0.25)$ to $B = (0.45, 0.20)$ m:

| controller | farthest from the straight line | final error | peak torques |
|---|---|---|---|
| joint PD + gravity, to the IK of B | 142.3 mm | 0 | (77.9, 7.5) N·m |
| Jacobian transpose, $K = 300$ N/m | 65.7 mm | 0.001 mm | (55.4, 30.9) N·m |
| operational space (§4), step to B | 0.2 mm | 0 | (46.5, 7.4) N·m |
| operational space, 1 s straight-line reference | 0.1 mm | 0 | (13.4, 2.6) N·m |

The spring pulls the hand straight towards $B$, but the hand doesn't respond equally in every direction, so it curves. The next section shows why.

---

## 3. How heavy the hand feels

Push on the hand of a resting arm with force $\mathbf f$. The joints accelerate as $\ddot{\mathbf q} = M^{-1}J^T\mathbf f$ and the hand as $\ddot{\mathbf x} = JM^{-1}J^T\mathbf f$. The hand behaves like a body of mass matrix (exercise 3)

$$
\Lambda(\mathbf q) = \left(J M^{-1} J^T\right)^{-1},
$$

the **operational-space mass matrix**. It's symmetric and positive definite, and its eigenvalues are the hand's mass along its principal directions:

| reach (hand on the x axis) | light direction | heavy direction | heavy direction's angle |
|---|---|---|---|
| 0.30 m | 0.64 kg | 4.31 kg | 79.8° |
| 0.50 m | 0.66 kg | 2.92 kg | 53.1° |
| 0.65 m | 0.64 kg | 4.77 kg | 29.3° |
| 0.69 m | 0.62 kg | 16.46 kg | 14.0° |

Pushed one way, the hand feels like 0.6 kg; pushed another, like several kilograms. Near full stretch (reach 0.70 m) the arm can barely move its hand along its own length, and that direction's mass grows without bound. A Jacobian-transpose spring pulls equally in all directions, so the light direction moves first, and the path bends.

---

## 4. Operational-space control

To move the hand exactly as we want, choose its acceleration and solve for the torques. This is computed torque (Lesson 6.3), done in task space (exercise 4):

$$
\mathbf a = \ddot{\mathbf x}_{ref} + K_d(\dot{\mathbf x}_{ref} - \dot{\mathbf x}) + K_p(\mathbf x_{ref} - \mathbf x), \qquad \ddot{\mathbf q} = J^{-1}(\mathbf a - \dot J\dot{\mathbf q}), \qquad \boldsymbol\tau = M\ddot{\mathbf q} + C\dot{\mathbf q} + \mathbf g .
$$

Then $\ddot{\mathbf x} = \mathbf a$ exactly, and the hand's error obeys $\ddot{\mathbf e} + K_d\dot{\mathbf e} + K_p\mathbf e = 0$ in every direction, independent of pose. A step to $B$ goes along the straight line to within 0.2 mm; tracking a quintic straight-line reference does the same with a quarter of the torque.

Khatib's original form writes the same controller as a force at the hand, $\boldsymbol\tau = J^T(\Lambda\mathbf a + \boldsymbol\mu + \mathbf p)$, where $\Lambda$ scales the desired acceleration by the hand's mass and $\boldsymbol\mu$, $\mathbf p$ are the Coriolis and gravity forces seen at the hand. That form extends to arms with more joints than task dimensions, where $J$ isn't square. The price is $J^{-1}$: near a singularity, a modest hand acceleration needs enormous joint accelerations and torques. Practical controllers damp the inverse (Lesson 4.2) or switch to the transpose there.

---

## 5. Impedance control

Position control says *be here*. Force control says *push this hard*. Neither is right for contact: where the surface is, the commanded position is unreachable; where it isn't, a force command has nothing to push against. **Impedance control** (Hogan, 1985) commands the relationship between them instead: *behave like this spring and damper*. The Jacobian-transpose controller is already one. In free space the spring carries the hand to $\mathbf x_{des}$, and in contact it presses with a force set by how far beyond the surface $\mathbf x_{des}$ lies.

### Pressing on a wall

Model the wall as a stiff spring $k_w$ (exercise 5: a wall can push but not pull). If the set-point is $d$ beyond the surface, the controller's spring and the wall's act in series, and at rest (exercise 6)

$$
f = \frac{K\,k_w}{K + k_w}\,d, \qquad \text{penetration} = \frac{f}{k_w} .
$$

Pressing a set-point 5 cm into a 5000 N/m wall:

| $K$ (N/m) | force predicted | force simulated | penetration | impact peak |
|---|---|---|---|---|
| 100 | 4.90 N | 4.90 N | 0.98 mm | 9.51 N |
| 300 | 14.15 N | 14.15 N | 2.83 mm | 14.35 N |
| 1000 | 41.67 N | 41.67 N | 8.33 mm | 42.19 N |

With $K \ll k_w$ the force is simply $Kd$: the robot's stiffness, not the environment's, sets the contact force. A 5 mm uncertainty in where the table is becomes a force uncertainty of only 1.5 N at $K = 300$ N/m. This is why compliant robots tolerate imperfect models of their surroundings, and why they are safer around people.

### Shaping the apparent mass

The Jacobian-transpose spring sets stiffness and damping, but the hand still has its own lopsided mass $\Lambda$. With a force sensor at the wrist we can choose the mass too. Make the hand obey a target mass–spring–damper (exercise 7),

$$
M_d\ddot{\mathbf x} + D_d\dot{\mathbf x} + K_d(\mathbf x - \mathbf x_0) = \mathbf f_{ext},
$$

by computing the hand acceleration this demands, producing it with operational-space control, and cancelling the measured force's own effect on the arm:

$$
\mathbf a = M_d^{-1}\big(\mathbf f_{ext} - D_d\dot{\mathbf x} - K_d(\mathbf x - \mathbf x_0)\big), \qquad \boldsymbol\tau = M J^{-1}(\mathbf a - \dot J\dot{\mathbf q}) + C\dot{\mathbf q} + \mathbf g - J^T\mathbf f_{ext} .
$$

A 5 N push along $x$, against the target $M_d = 1$ kg, $D_d = 20$ N·s/m, $K_d = 100$ N/m:

| controller | final displacement | largest sideways drift | largest gap from the target response |
|---|---|---|---|
| impedance with force sensor, $M_d = 1$ kg | 50.00 mm | 0.02 mm | 0.13 mm |
| impedance with force sensor, $M_d = 0.25$ kg | 50.00 mm | 0.01 mm | 0.21 mm (from its own target) |
| Jacobian transpose, $K = 100$, $D = 20$ | 49.82 mm | 5.21 mm | 2.02 mm |

All three end 5 cm away, as $f/K$ says. With the force sensor the hand answers exactly as the chosen mass–spring–damper and moves straight along the push. The plain spring responds through $\Lambda$, so it drifts sideways and wobbles. Making $M_d$ smaller than the real hand mass makes the arm feel lighter than it is; but the lighter the target, the more the controller relies on a clean, fast force measurement.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Impedance Lab](tool.html) (works on the course website). **Wall**: press the hand into a wall under impedance or admittance control; drag the set-point and the wall, set the stiffnesses and the virtual mass, and watch the contact force settle or chatter. **Push**: pull the hand with the mouse and feel the stiffness you set, in any direction, under a Jacobian-transpose spring or impedance control with a chosen apparent mass. **Paths**: move the hand from A to B under joint-space PD, a Jacobian-transpose spring or operational-space control, with the hand's inertia ellipse along the way.

---

## 6. Admittance control

Impedance control takes motion in and produces force: the motors are commanded torques. Most industrial arms can't do that well. Their gearboxes are stiff and full of friction, and their drives accept position commands. **Admittance control** inverts the causality: measure the force and compute the motion the robot should make (exercise 8),

$$
M_a\ddot{\mathbf x}_c + D_a\dot{\mathbf x}_c + K_a(\mathbf x_c - \mathbf x_0) = \mathbf f_{ext},
$$

then hand $\mathbf x_c(t)$ to a stiff position controller. Friction and gearing don't matter, because the position loop overpowers them.

**Guiding by hand.** With $K_a = 0$ the arm behaves like a mass with friction. Pushed with 5 N for 0.5 s, a virtual $M_a = 2$ kg with $D_a = 20$ N·s/m coasts to a stop 125.0 mm away, exactly the impulse divided by the damping. This is how "lead-through" teaching of industrial and collaborative robots works.

**Touching a wall.** Now let a virtual spring $K_a = 200$ N/m pull the hand towards a point 5 cm past a wall:

| wall stiffness | $M_a$ | mean force (last second) | oscillation | verdict |
|---|---|---|---|---|
| 5000 N/m | 5 kg | 7.78 N | 0.000 N | steady |
| 5000 N/m | 0.05 kg | 7.78 N | 0.000 N | steady |
| 50 000 N/m | 5 kg | 8.00 N | 0.000 N | steady |
| 50 000 N/m | 1 kg | 8.00 N | 0.000 N | steady |
| 50 000 N/m | 0.2 kg | 11.83 N | 39.7 N | chatters |
| 50 000 N/m | 0.05 kg | 14.62 N | 52.5 N | chatters |

(The force settles below $K_a \times 5\text{ cm} = 10$ N because the position loop is itself a stiff spring in series.) On the soft wall every virtual mass works. On the stiff wall a light virtual mass makes the loop bounce: the stiff wall turns a tiny position change into a large force, which the light admittance turns into a large commanded motion, and so on around the loop. An impedance controller on the same stiff wall ($K = 300$ N/m) holds 14.91 N steady.

The two are duals, with complementary strengths:

| | impedance | admittance |
|---|---|---|
| input → output | motion → force (torque commands) | force → motion (position commands) |
| needs | torque-controlled, backdrivable joints | a force sensor and a stiff position loop |
| free space | accuracy limited by friction and model errors | accurate: the position loop overpowers friction |
| stiff environments | stable | can chatter, unless the virtual mass is large |
| typical robots | collaborative arms, legged robots, haptic devices | industrial arms with force sensors, exoskeletons |

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Forgetting gravity compensation in the Jacobian-transpose controller | The hand sags below its set-point by $\mathbf f_{gravity}/K$ | Add $\mathbf g(\mathbf q)$, or the hand-space weight, to the torques |
| Inverting $J$ near a singularity | Huge joint torques and speeds near full stretch | Damped least squares, or the transpose, near singular poses |
| Choosing a stiff impedance for contact tasks | Large forces from small position errors; bouncing on impact | Lower $K$ in the contact direction, raise the damping |
| Expecting the Jacobian-transpose spring to move straight | Curved hand paths | Use operational-space control, or follow a reference trajectory |
| A small admittance mass on a stiff surface | Chattering, hammering contact | Raise $M_a$ and $D_a$, or switch to impedance near contact |
| Forgetting the measured force acts on the arm too | Apparent mass and stiffness differ from the design | Subtract $J^T\mathbf f_{ext}$ in the impedance law |

---

## Check your understanding

<details>
<summary>1. A Jacobian-transpose controller with K = 500 N/m holds the hand at its set-point. Someone hangs a 1 kg bag from the hand. How far does the hand drop, if gravity compensation doesn't know about the bag?</summary>

The bag's weight, 9.81 N, is resisted only by the hand spring, so the hand drops $9.81/500 \approx 2$ cm. This is the task-space version of Lesson 6.3's droop.

</details>

<details>
<summary>2. Why does the Jacobian-transpose controller keep working at a singularity, when operational-space control fails there?</summary>

It only multiplies by $J^T$, which is always defined. At a singularity it simply can't produce force in the lost direction and stops correcting it. Operational-space control needs $J^{-1}$, which blows up: a small commanded hand acceleration in the lost direction needs enormous joint accelerations.

</details>

<details>
<summary>3. An impedance controller with K = 200 N/m pushes its set-point 2 cm into a very stiff table. How hard does it press? And a position controller with an effective stiffness of 50 000 N/m?</summary>

Against a near-rigid table the force is about $Kd$: $200 \times 0.02 = 4$ N for the impedance controller. The stiff position controller, in series with the table, presses with up to $50\,000 \times 0.02 = 1000$ N, or as much as its motors can give. That is why contact tasks use low stiffness in the contact direction.

</details>

<details>
<summary>4. What does a force sensor let an impedance controller do that the plain Jacobian-transpose spring can't?</summary>

Choose the apparent mass. Without sensing the force the hand's inertia is whatever $\Lambda(\mathbf q)$ happens to be: different in every direction and pose, so the hand's response to a push curves and wobbles. With the measured force, the controller can make the hand respond as any chosen $M_d\ddot{\mathbf x} + D_d\dot{\mathbf x} + K_d\mathbf x = \mathbf f$, the same in every direction.

</details>

<details>
<summary>5. An industrial arm with stiff, high-friction gearboxes must polish a soft foam part and also let an operator guide it by hand. Impedance or admittance?</summary>

Admittance. The arm can't produce accurate torques through its gearboxes, but it has an excellent position loop; a wrist force sensor plus an admittance model gives a smooth, accurate response for hand guiding. The foam is soft, so admittance's weakness, stiff contact, doesn't arise.

</details>

---

## Your turn

### 1. Run the simulation
The simulation moves the hand three ways, maps the task-space mass, presses on walls with impedance control, shapes the hand's apparent mass with a force sensor, and guides and presses the arm with admittance control.

```bash
python modules/06-control/04-task-space-impedance/sim/impedance_sim.py
```

Predict **before** you run it: how hard does a 300 N/m impedance press with its set-point 5 cm into a 5000 N/m wall? Which virtual masses will chatter on a 50 000 N/m wall? Then experiment:

```bash
# a stiffer impedance
python modules/06-control/04-task-space-impedance/sim/impedance_sim.py --K 1000

# a stiffer wall for act 3
python modules/06-control/04-task-space-impedance/sim/impedance_sim.py --kwall 50000

# try another admittance mass on both walls
python modules/06-control/04-task-space-impedance/sim/impedance_sim.py --Ma 0.1

# just the numbers
python modules/06-control/04-task-space-impedance/sim/impedance_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/06-control/04-task-space-impedance
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `jdot_qdot` | The hand's centripetal acceleration, J̇ q̇ |
| 2 | `jt_control` | A spring and damper at the hand, through Jᵀ |
| 3 | `task_space_mass` | Λ = (J M⁻¹ Jᵀ)⁻¹, how heavy the hand feels |
| 4 | `operational_space_torque` | Task-space inverse dynamics: ẍ = a |
| 5 | `wall_force` | A wall that pushes but can't pull |
| 6 | `contact_equilibrium` | Two springs in series: the contact force |
| 7 | `impedance_torque` | A chosen mass–spring–damper at the hand, with a force sensor |
| 8 | `admittance_step` | Force in, commanded motion out |
| 9 | `simulate_task` | The arm with a wall, a push and a sampled force sensor |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- N. Hogan, "Impedance control: an approach to manipulation", *ASME Journal of Dynamic Systems, Measurement and Control*, 1985: the three-part paper that started it.
- O. Khatib, "A unified approach for motion and force control of robot manipulators: the operational space formulation", *IEEE Journal of Robotics and Automation*, 1987.
- K. M. Lynch and F. C. Park, *Modern Robotics*, Cambridge University Press (free online): Chapter 11.5–11.6 on force control, hybrid motion–force control and impedance.
- B. Siciliano and L. Villani, *Robot Force Control*, Springer: impedance, admittance and their stability in contact.
- C. Ott, *Cartesian Impedance Control of Redundant and Flexible-Joint Robots*, Springer: the theory behind collaborative arms such as the DLR/KUKA LWR.

**Previous:** [6.3 Joint-space control](../03-joint-space-control/) · **Next:** [7.1 Point-to-point: cubic and quintic polynomials](../../07-trajectory/01-polynomials/)
