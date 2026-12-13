# 5.2 Lagrangian dynamics of a pendulum and a 2-link arm

Lesson 5.1 computed an arm's torques link by link with Newton–Euler: every force on every body, including the forces the joints exert on each other. This lesson gets the same answer from **energy** alone. Write down the kinetic and potential energy in terms of the joint angles, differentiate, and the equations of motion come out, with the joint reaction forces never appearing.

That's **Lagrange's method**. It gives the equations of motion in the form every controller and simulator uses,

$$
M(q)\,\ddot q + C(q, \dot q)\,\dot q + g(q) = \tau ,
$$

and it shows the structure behind them: a mass matrix that's symmetric and positive definite, velocity terms built from that mass matrix, and gravity terms from the potential energy. The lesson works it out for a pendulum, then for a two-link arm, and then switches off the motors. The arm becomes a double pendulum, one of the simplest systems that is **chaotic**.

> **Learning objectives.** By the end of this lesson you can:
> - write the Lagrangian $\mathcal{L} = T - V$ of a pendulum and of a planar two-link arm in joint coordinates
> - derive the equations of motion with the Euler–Lagrange equation, and explain why the joint reaction forces drop out
> - compute $M(q)$, $C(q, \dot q)$ and $g(q)$ for a two-link arm, and $C$ for any arm from its mass matrix through the Christoffel symbols
> - use the properties of $M$ and $C$: symmetry, positive definiteness, and the skew-symmetry of $\dot M - 2C$
> - simulate an arm (forward dynamics with RK4) and use energy to check the simulation
> - explain what makes a double pendulum chaotic, and what that means for prediction

---

## 1. Energy instead of forces

Newton's laws track vectors: forces, accelerations, and the reaction forces at every joint, which then have to be eliminated. Lagrange's method uses two scalars instead. Choose **generalized coordinates** $q$ that describe the configuration completely, here the joint angles, and write

$$
\mathcal{L}(q, \dot q) = T(q, \dot q) - V(q) ,
$$

the kinetic minus the potential energy. The equations of motion are the **Euler–Lagrange equations**, one per coordinate:

$$
\boxed{\ \frac{d}{dt}\frac{\partial \mathcal{L}}{\partial \dot q_i} - \frac{\partial \mathcal{L}}{\partial q_i} = \tau_i\ }
$$

where $\tau_i$ is the **generalized force** that does work on $q_i$: a motor torque at a revolute joint, minus any friction torque. Forces that do no work, like the pin force holding a joint together, never enter. That is the method's great saving: a joint angle can only change in the directions the joint allows, so the constraint forces, which act at right angles to those directions, do no work.

The equations come from the principle of least action (the motion makes $\int \mathcal{L}\,dt$ stationary). For our purposes, it is enough that they are equivalent to Newton's laws for any rigid mechanism, which the simulation confirms numerically.

---

## 2. The pendulum

A rigid pendulum of mass $m$ swings about a fixed pivot, its centre of mass a distance $\ell_c$ from the pivot and its inertia $I_c$ about the centre of mass. Measure the angle $\theta$ from straight down. The centre of mass is at height $-\ell_c \cos\theta$ and the body turns about the pivot (exercise 1):

$$
T = \tfrac12 (I_c + m\ell_c^2)\,\dot\theta^2, \qquad V = -m g \ell_c \cos\theta .
$$

Then $\partial\mathcal{L}/\partial\dot\theta = (I_c + m\ell_c^2)\dot\theta$, its time derivative is $(I_c + m\ell_c^2)\ddot\theta$, and $\partial\mathcal{L}/\partial\theta = -m g \ell_c \sin\theta$. With a motor torque $\tau$ and viscous friction $b\dot\theta$ (exercise 2):

$$
(I_c + m\ell_c^2)\,\ddot\theta + b\,\dot\theta + m g \ell_c \sin\theta = \tau .
$$

That's the physical pendulum of Lesson 5.1, with no free-body diagram and no pin force. The inertia about the pivot, $I_c + m\ell_c^2$, came out of the kinetic energy by itself.

**Big swings are slower.** For small angles $\sin\theta \approx \theta$ and the pendulum is a harmonic oscillator with period $2\pi\sqrt{(I_c + m\ell_c^2)/(m g \ell_c)}$, which for a point mass on a 1 m rod is 2.006 s. Larger swings spend longer near the top, where the restoring torque is weak. The simulation releases a 1 m pendulum from rest and times the swing, and checks it against the exact period (an elliptic integral):

| Released at | Period | × small-angle period |
|---|---|---|
| 10° | 2.010 s | 1.002 |
| 45° | 2.086 s | 1.040 |
| 90° | 2.368 s | 1.180 |
| 135° | 3.065 s | 1.528 |
| 170° | 4.894 s | 2.439 |

The simulated periods match the exact ones to 4 decimals. Near 180° the period grows without limit: a pendulum balanced upside down never falls.

---

## 3. The two-link arm

Use the arm of Lesson 5.1 in a vertical plane, with gravity along $-y$. Joint 1 turns link 1 by $q_1$ from the $x$ axis, and joint 2 turns link 2 by $q_2$ relative to link 1, so hanging straight down is $q = (-\pi/2, 0)$. Link $i$ has length $L_i$, mass $m_i$, centre of mass $\ell_{ci}$ from its joint, and inertia $I_{ci}$ about its centre of mass.

**Kinetic energy.** Each link contributes the energy of its centre of mass moving plus that of its turning (exercise 6):

$$
T = \sum_i \tfrac12 m_i \lVert v_{ci}\rVert^2 + \tfrac12 I_{ci}\,\omega_i^2, \qquad \omega_1 = \dot q_1, \quad \omega_2 = \dot q_1 + \dot q_2 .
$$

Link 1's centre of mass moves at $\ell_{c1}\dot q_1$. Link 2's centre of mass is carried along by the elbow, at speed $L_1\dot q_1$, and also moves at $\ell_{c2}(\dot q_1 + \dot q_2)$ relative to the elbow. Those two velocities are at an angle $q_2$ to each other, so

$$
\lVert v_{c2}\rVert^2 = L_1^2\dot q_1^2 + \ell_{c2}^2(\dot q_1 + \dot q_2)^2 + 2L_1\ell_{c2}\cos q_2\;\dot q_1(\dot q_1 + \dot q_2) .
$$

Collecting terms, the kinetic energy is a quadratic form in the joint velocities, $T = \tfrac12 \dot q^T M(q)\,\dot q$, with the **mass matrix** (exercise 3)

$$
M(q) = \begin{bmatrix} I_{c1} + I_{c2} + m_1\ell_{c1}^2 + m_2(L_1^2 + \ell_{c2}^2 + 2L_1\ell_{c2}\cos q_2) & I_{c2} + m_2(\ell_{c2}^2 + L_1\ell_{c2}\cos q_2) \\ I_{c2} + m_2(\ell_{c2}^2 + L_1\ell_{c2}\cos q_2) & I_{c2} + m_2\ell_{c2}^2 \end{bmatrix} .
$$

$M_{11}$ is the inertia the shoulder feels with the elbow locked, and it depends on how far the arm reaches. For the 0.4 m, 3 kg plus 0.3 m, 2 kg arm, $M_{11}$ is 0.750 kg·m² straight out and 0.313 kg·m² folded to 162°, 2.4 times less. That's why robots fold their arms before a fast turn at the base. $M_{12}$ couples the joints: accelerating one pushes on the other.

**Potential energy and gravity.** With heights $y_{c1} = \ell_{c1}\sin q_1$ and $y_{c2} = L_1 \sin q_1 + \ell_{c2}\sin(q_1 + q_2)$, $V = g(m_1 y_{c1} + m_2 y_{c2})$, and its gradient is the gravity torque vector (exercise 5):

$$
g(q) = \frac{\partial V}{\partial q} = \begin{bmatrix} (m_1\ell_{c1} + m_2 L_1)\,g\cos q_1 + m_2\ell_{c2}\,g\cos(q_1 + q_2) \\ m_2\ell_{c2}\,g\cos(q_1 + q_2) \end{bmatrix} .
$$

These are Lesson 4.3's holding torques, now as a derivative of energy.

**The equations of motion.** Substituting $\mathcal{L} = \tfrac12\dot q^T M \dot q - V$ into the Euler–Lagrange equations,

$$
\frac{d}{dt}\big(M\dot q\big)_i - \tfrac12\,\dot q^T\frac{\partial M}{\partial q_i}\dot q + \frac{\partial V}{\partial q_i} = \tau_i ,
$$

and expanding $\frac{d}{dt}(M\dot q) = M\ddot q + \dot M\dot q$ gives the standard form

$$
\boxed{\ M(q)\,\ddot q + C(q, \dot q)\,\dot q + g(q) = \tau\ }
$$

For the two-link arm, with $h = -m_2 L_1 \ell_{c2}\sin q_2$ (exercise 4):

$$
C(q, \dot q) = \begin{bmatrix} h\,\dot q_2 & h(\dot q_1 + \dot q_2) \\ -h\,\dot q_1 & 0 \end{bmatrix}, \qquad C\dot q = \begin{bmatrix} h(2\dot q_1\dot q_2 + \dot q_2^2) \\ -h\,\dot q_1^2 \end{bmatrix} .
$$

The $\dot q_1^2$ and $\dot q_2^2$ terms are **centripetal**: spin the shoulder and link 2 is flung outward, which the elbow must resist. The $\dot q_1\dot q_2$ term is the **Coriolis** term. Both vanish with the arm straight or folded flat, where $\sin q_2 = 0$.

---

## 4. The structure of the equations

**Velocity terms come from the mass matrix.** For any arm, not just this one, the entries of $C$ follow from the derivatives of $M$ through the **Christoffel symbols** (exercise 7):

$$
c_{ijk} = \tfrac12\left(\frac{\partial M_{ij}}{\partial q_k} + \frac{\partial M_{ik}}{\partial q_j} - \frac{\partial M_{jk}}{\partial q_i}\right), \qquad C_{ij} = \sum_k c_{ijk}\,\dot q_k .
$$

So a mechanism's dynamics are fixed by two functions: $M(q)$ and $V(q)$. Exercise 7 builds $C$ for any mass matrix by numerical differentiation; the tests check it on a two-link and a three-link arm.

**Three properties controllers rely on:**

1. **$M(q)$ is symmetric and positive definite** for every $q$, because $\tfrac12\dot q^T M\dot q$ is a kinetic energy, which is positive whenever anything moves. So $M$ can always be inverted.
2. **$\dot M - 2C$ is skew-symmetric** with the Christoffel choice of $C$. Then $\dot q^T(\dot M - 2C)\dot q = 0$, and the rate of change of the total energy $E = T + V$ is exactly
   $$
   \dot E = \dot q^T \tau .
   $$
   Power in through the motors equals the rate of change of the energy. With $\tau = 0$ the energy is constant. Lesson 6.3 uses this property to prove that PD control with gravity compensation is stable.
3. **The equations are linear in the mass parameters** (masses, $m_i\ell_{ci}$, inertias), which is what lets a robot identify its own dynamics from measured torques, as Lesson 4.3 did for a payload.

**Lagrange and Newton–Euler agree.** At 1000 random positions, velocities and accelerations of the two-link arm, the simulation compares $M\ddot q + C\dot q + g$ against Lesson 5.1's recursive Newton–Euler: the largest difference is $7 \times 10^{-15}$ N·m, rounding error. $\tfrac12\dot q^T M\dot q$ matches the links' kinetic energy to $10^{-14}$ J, and $\dot M - 2C$ is skew-symmetric to the accuracy of the numerical derivative.

---

## 5. Forward dynamics: simulating the arm

Inverse dynamics asks what torques a motion needs. **Forward dynamics** asks what motion given torques produce. Because $M$ is invertible (exercise 8):

$$
\ddot q = M(q)^{-1}\big(\tau - C(q, \dot q)\,\dot q - g(q)\big) .
$$

This is a differential equation for the state $x = (q, \dot q)$, with $\dot x = (\dot q, \ddot q)$. To simulate, integrate it numerically. Exercise 9 uses the classic fourth-order **Runge–Kutta** method (RK4): take four evaluations of $\dot x$ per step, at the start, twice at the midpoint and once at the end, and combine them. [Lesson 5.3](../03-numerical-integration/) compares integrators properly.

**Energy is the check.** With no motors and no friction, $E = T + V$ must stay constant. A simulation whose energy drifts has too large a time step, a bug, or a poor integrator. With RK4 at a 1 ms step, the double pendulum below keeps its energy to between $10^{-12}$ and $10^{-8}$ of its value over 20 s.

---

## 6. The double pendulum: chaos

Switch off both motors ($\tau = 0$), make the links two 1 kg masses on light 1 m rods, and the arm becomes a **double pendulum**. Its equations are exactly the ones above; nothing about them is random. Yet for large swings, its motion can't be predicted for long.

The simulation releases it from rest with both rods at the same angle from the vertical, twice. The second release starts **one billionth of a radian** further round at the elbow. It then measures how far apart the two motions get in 20 s:

| Released at | Energy above hanging | Largest separation | Apart by 0.1 rad after | Separation doubles every | Lower rod goes over the top |
|---|---|---|---|---|---|
| 10° | 0.4 J | $1.0 \times 10^{-9}$ rad | never | – | 0 times |
| 30° | 3.9 J | $1.9 \times 10^{-9}$ rad | never | – | 0 |
| 60° | 14.7 J | $2.6 \times 10^{-9}$ rad | never | – | 0 |
| 90° | 29.4 J | $9.3 \times 10^{-4}$ rad | never | 0.59 s | 4 |
| 120° | 44.1 J | 4.3 rad | 14.1 s | 0.49 s | 9 |
| 150° | 54.9 J | 4.4 rad | 15.1 s | 0.63 s | 12 |

Small swings are nearly linear: the two motions stay a billionth of a radian apart. Large swings are **chaotic**: the separation grows **exponentially**, doubling about every half second, until the two pendulums are doing completely different things. Fourteen seconds turn $10^{-9}$ rad into a tenth of a radian. That growth rate is the system's **Lyapunov exponent**, about $1.4\ \text{s}^{-1}$ here.

Exponential growth makes better starting data a poor bargain. A thousand times better (from $10^{-6}$ to $10^{-9}$ rad) buys only about 5 more seconds of prediction: the simulation's `--delta 1e-6` run parts company at 9.9 s instead of 14.1 s. No real measurement is good to $10^{-9}$, so a real double pendulum is unpredictable after a few seconds. The weather is unpredictable beyond a week or two for the same reason.

Through all of this, energy is conserved. At 120°, energy flows back and forth between the rods: the lower rod's energy ranges from 8.3 to 44.1 J and the upper rod's from 0 to 35.8 J, while their sum stays at 44.145 J to the last digit printed. Chaos is not a failure of the equations or of energy conservation. It's a property of the equations themselves.

**For robots,** chaos rarely matters directly, because motors and feedback hold the arm on its path (Module 6). It matters for passive or underactuated motion, like a robot falling, a swinging cable or a walking robot's free leg, and it is why simulations of such motion are compared statistically, not trajectory by trajectory.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Lagrange Lab](tool.html) (works on the course website). **Pendulum**: drag the bob to set the release angle and watch kinetic and potential energy trade places, with the motion traced on the phase portrait and the period growing with amplitude. **Double pendulum**: drag both bobs and release two copies a tiny angle apart; watch the energy slosh between the rods while the total stays flat, and the separation climb exponentially on a log plot until they part company. **Arm**: drag a two-link arm and read its $M(q)$, $C\dot q$ and $g(q)$; turn the motors off and it falls as a double pendulum.

---

## 7. Lagrange or Newton–Euler?

Both give the same torques; they suit different jobs.

| | Lagrange | Newton–Euler (recursive) |
|---|---|---|
| Starts from | Energies $T$ and $V$ | Forces and moments on each link |
| Produces | Closed-form $M(q)$, $C$, $g(q)$ | Numbers: $\tau$ for one $(q, \dot q, \ddot q)$ |
| Joint reaction forces | Never appear | Computed along the way |
| Best for | Analysis, control design, proofs, small arms | Fast inverse dynamics of arms with many joints |
| Cost for $n$ joints | Grows quickly if expanded symbolically | Linear in $n$ |

In practice, controllers call RNE (or its relatives) for numbers and use the Lagrangian structure, the properties of $M$ and $C$, to design and prove things. You can even get $M(q)$ from RNE, one column per call with a unit acceleration, as the tests do.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Speed of link 2's centre of mass as $\ell_{c2}\dot q_2$ | $M$ has no $\cos q_2$ terms; torques wrong when moving | It's carried by the elbow too: add $L_1\dot q_1$ and the cross term |
| $\omega_2 = \dot q_2$ instead of $\dot q_1 + \dot q_2$ | Wrong $I_{c2}$ terms in $M_{11}$, $M_{12}$ | With relative joint angles, absolute rates add up |
| Forgetting the $\dot M\dot q$ part of $\frac{d}{dt}(M\dot q)$ | Missing Coriolis terms; energy drifts in simulation | $M$ depends on $q$, which changes with time |
| Sign of $V$ (height measured downward) | Pendulum falls up; unstable "hanging" | $V = m g \times$ height, height up |
| A $C$ that gives the right $C\dot q$ but isn't the Christoffel one | $\dot M - 2C$ not skew; stability proofs fail | Use $c_{ijk}$; many $C$ give the same $C\dot q$, only one is skew |
| Checking a simulation only by eye | Slow energy drift goes unnoticed | Plot $T + V$ for an unforced run |
| Expecting a chaotic trajectory to match between two simulators | Long runs disagree completely | Compare short runs, or statistics; differences grow exponentially |

---

## Check your understanding

<details>
<summary>1. Why don't the pin forces at the joints appear in Lagrange's equations?</summary>

They do no work. A pin force acts in a direction the joint doesn't let it move, while the generalized coordinates only describe motions the joints allow. Only forces that do work on some $q_i$ enter, as generalized forces $\tau_i$.

</details>

<details>
<summary>2. The mass matrix of the two-link arm doesn't depend on q₁. Why not, physically?</summary>

Turning the whole arm about the shoulder doesn't change the shape of the arm, so it doesn't change how hard the arm is to accelerate. Only the elbow angle changes the shape. Gravity does depend on $q_1$, because turning the arm changes the heights.

</details>

<details>
<summary>3. A robot's elbow is held still by its motor while the shoulder spins at a constant rate. Which term of the equations does the elbow motor fight, and what is its sign?</summary>

The centripetal term $-h\,\dot q_1^2 = m_2 L_1 \ell_{c2}\sin q_2\,\dot q_1^2$ in the elbow's equation (plus gravity). Spinning the shoulder flings link 2 outward, toward straight; with the elbow bent ($\sin q_2 > 0$) the elbow motor must push back with that torque to stay bent.

</details>

<details>
<summary>4. Your simulation of an unforced arm shows the energy slowly rising. What could be wrong?</summary>

Most likely the integration: too large a step, or a low-order method such as explicit Euler, which adds energy every step on oscillating systems (Lesson 5.3). Otherwise a bug in the equations: missing Coriolis terms, an inconsistent $C$, or $\tau$ not zero. The energy check catches all of these.

</details>

<details>
<summary>5. If the double pendulum's equations are deterministic, why can't we predict it?</summary>

Because errors grow exponentially, doubling about every half second for a large swing. Any uncertainty in the starting state, however small, becomes as large as the motion itself after a few tens of doublings. Halving the error only adds one doubling time of prediction. The equations are exact; it's the initial conditions we can never know exactly.

</details>

---

## Your turn

### 1. Run the simulation
The simulation times a pendulum's swing at five amplitudes, checks the two-link arm's Lagrangian against Newton–Euler, and races pairs of double pendulums released a billionth of a radian apart.

```bash
python modules/05-dynamics/02-lagrangian-dynamics/sim/double_pendulum_sim.py
```

Predict **before** you run it: which release angles stay together? If the two pendulums start a thousand times further apart, how much sooner do they part company? Then experiment:

```bash
# start a million times further apart
python modules/05-dynamics/02-lagrangian-dynamics/sim/double_pendulum_sim.py --delta 1e-3

# animate the 150° release instead
python modules/05-dynamics/02-lagrangian-dynamics/sim/double_pendulum_sim.py --angle 150

# just the numbers
python modules/05-dynamics/02-lagrangian-dynamics/sim/double_pendulum_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/05-dynamics/02-lagrangian-dynamics
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `pendulum_energy` | $T$ and $V$ of a pendulum |
| 2 | `pendulum_accel` | The Euler–Lagrange equation for one joint |
| 3 | `mass_matrix_2r` | $M(q)$ from $T = \tfrac12\dot q^T M\dot q$ |
| 4 | `coriolis_2r` | $C(q, \dot q)$ for the two-link arm |
| 5 | `gravity_2r` | $g(q) = \partial V/\partial q$ |
| 6 | `energy_2r` | $T$ and $V$ from the links' motion |
| 7 | `christoffel_C` | $C$ for any arm from its mass matrix |
| 8 | `forward_dynamics_2r` | $\ddot q = M^{-1}(\tau - C\dot q - g)$ |
| 9 | `simulate_2r` | RK4 simulation of the arm or a double pendulum |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Section 8.1 (Lagrangian formulation, the two-link example, the properties of $M$ and $C$). Free online.
- M. W. Spong, S. Hutchinson and M. Vidyasagar, *Robot Modeling and Control*, Chapter 7 (Euler–Lagrange equations, Christoffel symbols, skew-symmetry and passivity).
- J. R. Taylor, *Classical Mechanics*, Chapters 7 (Lagrange's equations) and 12 (nonlinear mechanics and chaos).
- S. H. Strogatz, *Nonlinear Dynamics and Chaos*, Chapter 9 (chaos and Lyapunov exponents).

**Previous:** [5.1 Rigid-body dynamics refresher: mass, inertia, Newton–Euler](../01-rigid-body-dynamics/) · **Next:** [5.3 Numerical integration: Euler, semi-implicit Euler, RK4, energy drift](../03-numerical-integration/)
