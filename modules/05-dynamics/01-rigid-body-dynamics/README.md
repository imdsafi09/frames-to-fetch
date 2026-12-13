# 5.1 Rigid-body dynamics refresher: mass, inertia, Newton–Euler

Modules 1 to 4 described where the robot is and how fast it moves, never what it costs. From here on, forces and torques cause the motion. Lesson 4.3 already met statics, where nothing accelerates. This lesson adds acceleration: the mass and the **inertia** of each body, and the two laws that turn forces into motion, Newton's for translation and Euler's for rotation.

Most of it you have seen in a mechanics course, for bodies that turn about a fixed axis. Robots need the full 3D version: an inertia **tensor** instead of a single number, and Euler's gyroscopic term $\omega \times I\omega$, which makes a spinning body do surprising things. The lesson ends by putting the laws to work link by link, the recursive Newton–Euler method every robot controller uses to compute the torques a motion needs.

> **Learning objectives.** By the end of this lesson you can:
> - find the mass, centre of mass and inertia tensor of a body built from simple parts
> - move an inertia tensor to another point (parallel-axis theorem) and another frame, and find its principal axes
> - write Euler's equations, and explain why a spin about the intermediate principal axis is unstable
> - compute the force and moment a body needs for a given motion (Newton–Euler)
> - compute the joint torques of a planar arm with the recursive Newton–Euler algorithm, and split them into gravity, inertia and velocity terms

---

## 1. Mass and centre of mass

A rigid body of mass $m$ has a **centre of mass** $c = \frac{1}{m}\int p\,dm$. For a body made of parts (exercise 1),

$$
m = \sum_i m_i, \qquad c = \frac{1}{m}\sum_i m_i c_i .
$$

Newton's second law holds for the centre of mass as if all the mass and every external force were concentrated there:

$$
\sum f = m\, a_c .
$$

How the body is turning makes no difference to that. A hammer thrown spinning moves its centre of mass along a clean parabola, while the rest of it tumbles around that point.

---

## 2. The inertia tensor

Turning is harder to describe. A body spinning at angular velocity $\omega$ has an **angular momentum** about its centre of mass

$$
L = I\,\omega , \qquad I = \int \big(\lVert r\rVert^2 \mathbf{1} - r\,r^T\big)\,dm ,
$$

where $r$ is measured from the centre of mass and $I$ is the $3 \times 3$ **inertia tensor**. Written out,

$$
I = \begin{bmatrix} \int (y^2 + z^2)\,dm & -\int xy\,dm & -\int xz\,dm \\ -\int xy\,dm & \int (x^2 + z^2)\,dm & -\int yz\,dm \\ -\int xz\,dm & -\int yz\,dm & \int (x^2 + y^2)\,dm \end{bmatrix} .
$$

Each diagonal entry is the familiar moment of inertia about one axis, the mass times the squared distance **from that axis**. The off-diagonal **products of inertia** measure how lopsided the body is. Two consequences matter:

- $L$ is generally **not parallel** to $\omega$. Spin a body about an axis that isn't a symmetry axis and its angular momentum points somewhere else; keeping the axis fixed then needs a moment from the bearings (Section 5).
- The rotational kinetic energy is $\tfrac12 \omega^T I \omega$, so $I$ is symmetric and positive definite.

For a solid box of sides $a, b, c$ along its own axes (exercise 2), and a few other shapes about their centres of mass:

| Body | $I_{xx}$ | $I_{yy}$ | $I_{zz}$ |
|---|---|---|---|
| Box, sides $a, b, c$ | $\frac{m}{12}(b^2 + c^2)$ | $\frac{m}{12}(a^2 + c^2)$ | $\frac{m}{12}(a^2 + b^2)$ |
| Solid cylinder, radius $r$, length $h$ along $z$ | $\frac{m}{12}(3r^2 + h^2)$ | $\frac{m}{12}(3r^2 + h^2)$ | $\frac{m}{2}r^2$ |
| Solid sphere, radius $r$ | $\frac{2}{5}mr^2$ | $\frac{2}{5}mr^2$ | $\frac{2}{5}mr^2$ |
| Thin rod, length $\ell$ along $x$ | $0$ | $\frac{m}{12}\ell^2$ | $\frac{m}{12}\ell^2$ |

Real robot links come from CAD, which integrates the tensor over the solid model. The rules below are what CAD does, and what you use to combine a gripper, a tool and a part.

---

## 3. Moving, turning and combining inertias

**Another point: the parallel-axis theorem.** About a point $A$ displaced by $d$ from the centre of mass, with the same axes (exercise 3),

$$
\boxed{\ I_A = I_c + m\big(\lVert d\rVert^2 \mathbf{1} - d\,d^T\big)\ }
$$

The extra term is the inertia of a point mass at $d$. It's never negative: a body has its smallest inertia about its own centre of mass.

**Other axes.** If $R$ turns the body's axes into another frame, the same tensor in that frame is (exercise 4)

$$
I' = R\, I\, R^T .
$$

**Principal axes.** Because $I$ is symmetric, it has three orthogonal eigenvectors, the **principal axes**, and three eigenvalues, the **principal moments** $I_1 \le I_2 \le I_3$ (exercise 5). In principal axes the tensor is diagonal. Symmetry planes of a body contain principal axes, which is why the box above is diagonal in its own axes.

**Combining parts.** Turn each part's tensor into a common frame, then move it to the combined centre of mass, and add (exercise 6):

$$
I = \sum_i \Big[ R_i I_i R_i^T + m_i\big(\lVert d_i \rVert^2 \mathbf{1} - d_i d_i^T\big) \Big], \qquad d_i = c_i - c .
$$

**Example: what the payload settings ask for.** A robot controller wants the mass, centre of mass and inertia of whatever hangs on its flange (Lesson 4.3 estimated the first two from torques). The simulation builds a gripper (0.90 kg) with two fingers and a 1.2 kg part held tilted by 30°, all from boxes:

$$
m = 2.22 \text{ kg}, \qquad c = (0, 0, 92.4) \text{ mm}, \qquad I_c = \begin{bmatrix} 0.00852 & 0 & -0.00162 \\ 0 & 0.01020 & 0 \\ -0.00162 & 0 & 0.00316 \end{bmatrix} \text{kg·m}^2 .
$$

Brute-force integration over 108,000 points agrees to 0.06%. The tilted part creates the product of inertia $I_{xz}$, and the axis of least inertia leans $15.6^\circ$ away from the flange axis. About the flange instead of the centre of mass, $I_{xx}$ more than triples, from 0.00852 to 0.02749 kg·m²: the parallel-axis term $m\lVert d\rVert^2$ is usually the largest part of a payload's inertia, so getting the centre of mass right matters more than the exact shape.

---

## 4. Euler's equations

Newton's law for rotation says the angular momentum changes at the rate of the applied moment, $\dot L = \tau$, in a frame that isn't turning. The trouble is that $I$ is constant only in the **body's** frame: in the world frame, $I_{\text{world}} = R I_b R^T$ changes as the body turns. Differentiating $L = R I_b \omega_b$ and writing everything in body coordinates gives **Euler's equations** (exercise 7):

$$
\boxed{\ I\,\dot\omega + \omega \times (I\,\omega) = \tau\ }
$$

With $I = \mathrm{diag}(I_1, I_2, I_3)$ in principal axes, component by component:

$$
I_1 \dot\omega_1 = (I_2 - I_3)\,\omega_2\omega_3 + \tau_1, \quad I_2 \dot\omega_2 = (I_3 - I_1)\,\omega_3\omega_1 + \tau_2, \quad I_3 \dot\omega_3 = (I_1 - I_2)\,\omega_1\omega_2 + \tau_3 .
$$

The gyroscopic term $\omega \times I\omega$ means the angular velocity can change with **no torque at all**. What can't change without torque are the world-frame angular momentum and the kinetic energy.

**The tennis-racket theorem.** Spin a body about a principal axis and $\omega \times I\omega = 0$: it keeps spinning. But is the spin stable? Linearise the equations for a small wobble about axis 1: the wobble grows if $(I_1 - I_2)(I_1 - I_3) < 0$, which happens exactly when $I_1$ is the **intermediate** moment. Spins about the largest and the smallest axes are stable; the intermediate one flips.

The simulation throws a 75 × 150 × 10 mm phone (0.2 kg) spinning at 2 rev/s about each axis, with a 1% wobble, and integrates Euler's equations with RK4 for 8 s:

| Spin about | $I$ (kg·m²) | spin axis wanders up to | the spin reverses |
|---|---|---|---|
| the long side (smallest) | $9.5 \times 10^{-5}$ | $7.3^\circ$ | never |
| across the screen (intermediate) | $3.8 \times 10^{-4}$ | $179.9^\circ$ | 6 times, every 1.30 s |
| through the screen (largest) | $4.7 \times 10^{-4}$ | $0.8^\circ$ | never |

Throughout, energy and angular momentum stay constant to $10^{-9}$. Toss your phone across its short axis and you'll see the flip; in orbit, a spinning wing nut does it forever (the Dzhanibekov effect). Satellites are designed to spin about their **largest** axis, because energy lost to flexing moves the spin there.

---

## 5. Newton–Euler for one body

Put the two laws together. For a body to move with centre-of-mass acceleration $a_c$, angular velocity $\omega$ and angular acceleration $\alpha$, the force and the moment about its centre of mass that must act on it, besides its weight, are (exercise 8)

$$
\boxed{\ f = m\,(a_c - g), \qquad n = I\,\alpha + \omega \times (I\,\omega)\ }
$$

with all vectors and $I$ in the same frame. Holding still, $f = -mg$ supports the weight. Spinning steadily about a non-principal axis, $\alpha = 0$ but $n = \omega \times I\omega \ne 0$: an unbalanced wheel shakes its bearings. That's why car wheels get balancing weights, and why a robot's spindle tool is balanced.

**A swinging link.** A link turning about a fixed joint at distance $d$ from its centre of mass, in a vertical plane, needs the joint torque

$$
\tau = (I_c + m d^2)\,\ddot\theta + m g d \cos\theta ,
$$

the inertia about the joint by the parallel-axis theorem, times the acceleration, plus the moment of the weight. It's the physical pendulum, and the one-link case of exercise 9.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Inertia Lab](tool.html) (works on the course website). **Inertia**: drag point masses around a flat body and watch its centre of mass, inertia ellipse and principal axes move; drag the pivot and swing it as a pendulum, with the inertia about the pivot from the parallel-axis theorem. **Tumbling**: spin a box about each principal axis and watch the intermediate one flip, with the angular momentum fixed in space. **Arm torques**: run the same move of a two-link arm faster and faster and watch the inertia and velocity torques overtake gravity.

---

## 6. Recursive Newton–Euler: the torques of an arm

For an arm, apply Newton–Euler to every link. Each link is pushed and twisted by the links on either side through its joints. The **recursive Newton–Euler algorithm** (RNE) untangles this in two passes (exercise 9, for a planar arm):

1. **Outward, base to tip:** each link's angular velocity and acceleration are those of the link before plus its own joint's contribution. The acceleration of each joint and centre of mass follows from the previous joint's: $a_c = a_{\text{joint}} + \alpha \times r_c + \omega \times (\omega \times r_c)$.
2. **Inward, tip to base:** the last link needs $m(a_c - g)$ and $I\alpha + \omega \times I\omega$; that's what its joint must transmit. Each link before must supply its own needs **plus** what it passes on, moved to its joint with $r \times f$ (Lesson 4.3's wrench shift). The joint torque is the moment about the joint axis.

The cost grows linearly with the number of joints, which is why controllers can run it thousands of times a second. Calling it with some inputs set to zero splits the torque into its parts:

$$
\tau = \underbrace{M(q)\,\ddot q}_{\text{inertia}} + \underbrace{c(q, \dot q)}_{\text{velocity}} + \underbrace{g(q)}_{\text{gravity}} ,
$$

the form [Lesson 5.2](../02-lagrangian-dynamics/) derives with Lagrange's method. The simulation moves a two-link arm (0.4 m, 3 kg and 0.3 m, 2 kg) through 120° at both joints with a smooth profile, in a vertical plane:

| Duration | Peak shoulder torque | Gravity | Inertia | Velocity | Point-mass model's error |
|---|---|---|---|---|---|
| 2.0 s | 16.0 N·m | 15.5 N·m | 1.7 N·m | 0.3 N·m | 0.9% |
| 1.0 s | 19.1 N·m | 15.5 N·m | 6.9 N·m | 1.2 N·m | 3.2% |
| 0.5 s | 37.0 N·m | 15.5 N·m | 27.6 N·m | 4.6 N·m | 6.5% |

Gravity doesn't care how fast the arm moves. The inertia and velocity torques grow **four times** each time the move is twice as fast, because accelerations go as $1/T^2$. Slow robots can almost ignore dynamics; fast ones can't. Treating the links as point masses (leaving out $I_c$) is fine when slow and increasingly wrong when fast. The simulation also checks every torque by energy: the work $\int \tau \cdot \dot q\,dt$ equals the change in kinetic plus potential energy to $10^{-10}$ J.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Moment of inertia about the wrong point | Torques too small when accelerating a payload | Parallel-axis theorem from the centre of mass to the joint |
| Applying the parallel-axis theorem between two arbitrary points | Wrong inertia, sometimes smaller than $I_c$ | Always go through the centre of mass |
| $R^T I R$ instead of $R I R^T$ | Products of inertia with the wrong sign or on the wrong axes | Columns of $R$ are the body axes in the new frame: $I' = R I R^T$ |
| Using a world-frame $I$ in Euler's equations as if constant | Energy not conserved in your simulation | Integrate in body coordinates, where $I$ is constant |
| Dropping $\omega \times I\omega$ | No tennis-racket flip; wrong bearing loads | It's there whenever $\omega$ isn't along a principal axis |
| Forgetting $-g$ in $f = m(a_c - g)$ | Torques that don't hold the arm up | Gravity enters as an upward acceleration of the base |
| Products of inertia with the wrong sign | Principal axes off by a reflection | $I_{xy} = -\int xy\,dm$ |

---

## Check your understanding

<details>
<summary>1. A 2 kg rod 0.6 m long turns about one end. What is its moment of inertia about that end, and about its centre?</summary>

About the centre, $m\ell^2/12 = 2 \times 0.36 / 12 = 0.06$ kg·m². About the end, add $m d^2 = 2 \times 0.3^2 = 0.18$: $0.24$ kg·m², which is $m\ell^2/3$. Four times as much, which is why moving a load closer to a joint makes it so much easier to accelerate.

</details>

<details>
<summary>2. Why can a spinning body's angular velocity change when no torque acts on it?</summary>

What a torque-free body must conserve is its angular momentum $L = I\omega$ in a frame that isn't turning. As the body turns, its inertia, seen from that frame, changes ($R I_b R^T$), so $\omega = I_{\text{world}}^{-1} L$ changes too. In body coordinates this shows up as the term $\omega \times I\omega$ in Euler's equations.

</details>

<details>
<summary>3. A book is 30 × 20 × 4 cm. About which axes does a tossed book spin cleanly, and about which does it flip?</summary>

The smallest moment is about the long 30 cm axis, the largest about the axis through the cover, and the intermediate one about the 20 cm axis across the cover. Spins about the long axis and through the cover are stable; a toss about the 20 cm axis flips the book over (try it with a rubber band around it).

</details>

<details>
<summary>4. A move takes 1.0 s. To save time it's run in 0.7 s. By how much do the inertia torques grow? And gravity?</summary>

Accelerations scale as $1/T^2$, so inertia torques grow by $(1/0.7)^2 \approx 2.04$, and velocity-product torques by the same factor. Gravity torques depend only on the poses visited, which are the same, so they don't change. That's why the peak torque of a fast move can be dominated by acceleration.

</details>

<details>
<summary>5. Why does RNE need an outward pass before the inward one?</summary>

A link's required force and moment depend on its acceleration, and its acceleration depends on the motion of every joint between it and the base. So the kinematics (velocities, accelerations) must be propagated out from the base first. The forces then propagate back in, because each joint carries everything beyond it.

</details>

---

## Your turn

### 1. Run the simulation
The simulation builds a gripper's inertia from boxes and checks it by integration, throws a spinning phone about its three principal axes, and computes the torques of a two-link arm's move at three speeds.

```bash
python modules/05-dynamics/01-rigid-body-dynamics/sim/rigid_body_sim.py
```

Predict **before** you run it: which spin of the phone flips? If the move runs twice as fast, how much larger is the shoulder's peak torque, and why isn't it four times larger? Then experiment:

```bash
# a faster spin flips faster
python modules/05-dynamics/01-rigid-body-dynamics/sim/rigid_body_sim.py --spin 6

# a smaller wobble: the flip takes longer to start
python modules/05-dynamics/01-rigid-body-dynamics/sim/rigid_body_sim.py --kick 0.001

# just the numbers
python modules/05-dynamics/01-rigid-body-dynamics/sim/rigid_body_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/05-dynamics/01-rigid-body-dynamics
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `composite_com` | Total mass and centre of mass |
| 2 | `box_inertia` | The inertia tensor of a box |
| 3 | `parallel_axis` | $I_A = I_c + m(\lVert d\rVert^2 \mathbf 1 - dd^T)$ |
| 4 | `rotate_inertia` | $I' = R I R^T$ |
| 5 | `principal_axes` | Eigenvalues and eigenvectors of $I$ |
| 6 | `composite_inertia` | Combining parts |
| 7 | `euler_equations` | $I\dot\omega + \omega \times I\omega = \tau$ |
| 8 | `newton_euler_wrench` | $f = m(a_c - g)$, $n = I\alpha + \omega \times I\omega$ |
| 9 | `rne_planar` | Recursive Newton–Euler for a planar arm |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Sections 8.2 (dynamics of a single rigid body) and 8.3 (Newton–Euler inverse dynamics). Free online.
- R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008: the recursive algorithms in their efficient spatial-vector form.
- J. J. Craig, *Introduction to Robotics: Mechanics and Control*, Chapter 6 (mass distribution, Newton–Euler, iterative dynamics).
- M. S. Ashbaugh, C. C. Chicone and R. H. Cushman, "The twisting tennis racket," *Journal of Dynamics and Differential Equations* 3(1), 1991, on the intermediate-axis flip.

**Previous:** [4.3 Statics: mapping forces to joint torques](../../04-velocity-kinematics/03-statics/) · **Next:** [5.2 Lagrangian dynamics of a pendulum and a 2-link arm](../02-lagrangian-dynamics/)
