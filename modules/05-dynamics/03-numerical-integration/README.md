# 5.3 Numerical integration: Euler, semi-implicit Euler, RK4, energy drift

Lesson 5.2 ended with the equations of motion, $\ddot q = M(q)^{-1}(\tau - C\dot q - g)$, and a simulation that used RK4 without asking why. Every robot simulator, physics engine and model-based controller has to turn accelerations into motion step by step, because equations like these almost never have a closed-form solution. How you take those steps decides whether the simulated robot keeps its energy, slowly gains it until it flies apart, or loses it and comes to a halt.

This lesson compares the integrators you'll meet in practice, from the simplest (explicit Euler) to the workhorse (RK4) and to the ones physics engines rely on (semi-implicit and implicit Euler). It measures each one's **accuracy** (how fast its error shrinks with the step), its **energy behaviour** on an oscillator, and its **stability** on a stiff contact.

> **Learning objectives.** By the end of this lesson you can:
> - implement explicit Euler, semi-implicit Euler, the midpoint method, RK4, velocity Verlet and implicit Euler
> - define the order of a method, and measure it from a simulation
> - explain why explicit Euler gains energy, implicit Euler loses it, and symplectic methods keep it bounded
> - find a method's stability limit, and explain why stiff contacts force a small step or an implicit method
> - control the step size automatically from an error estimate
> - choose an integrator for a simulation, a physics engine or a controller

---

## 1. Taking steps

Write any system of ordinary differential equations in first-order form, $\dot x = f(t, x)$. For a mechanism, the state stacks positions and velocities, $x = (q, \dot q)$, and $f = (\dot q, \ddot q)$ with $\ddot q$ from the forward dynamics. A **one-step method** advances the state from $x_k$ at time $t_k$ to $x_{k+1}$ at $t_k + h$, using only evaluations of $f$.

Two kinds of error matter:

- the **local error**, made in one step, starting from the exact state;
- the **global error**, after many steps, at a fixed final time. Covering a time $T$ takes $T/h$ steps, so if each step makes an error of order $h^{p+1}$, the global error is of order $h^p$.

$p$ is the method's **order**. Halve the step and a first-order method's error halves, while a fourth-order method's falls 16-fold. Cost is counted in evaluations of $f$, because for a robot each one is a forward-dynamics call.

---

## 2. Explicit Euler

The simplest method follows the slope at the start of the step (exercise 1):

$$
x_{k+1} = x_k + h\, f(t_k, x_k) .
$$

It is first order: the tangent line leaves the true curve by $\tfrac12 h^2 \ddot x$ per step.

**On an oscillator it gains energy every step.** Take $\ddot q = -\omega^2 q$ with $x = (q, v)$. One Euler step is a linear map, $x_{k+1} = A x_k$, with (exercise 7)

$$
A = \begin{bmatrix} 1 & h \\ -\omega^2 h & 1 \end{bmatrix}, \qquad |\lambda(A)| = \sqrt{1 + h^2\omega^2} > 1 .
$$

Every step multiplies the amplitude by more than one, whatever the step size. The pendulum race in the simulation shows it: released at 90° and integrated for 20 s with a 50 ms step (47 steps per swing), explicit Euler's pendulum has gained 479% of its energy and is spinning over the top.

---

## 3. Symplectic methods: semi-implicit Euler and Verlet

A small change fixes this. Update the velocity first, then move with the **new** velocity (exercise 2):

$$
v_{k+1} = v_k + h\, a(t_k, q_k, v_k), \qquad q_{k+1} = q_k + h\, v_{k+1} .
$$

This **semi-implicit** (or symplectic) Euler costs exactly the same as explicit Euler and is still first order. But its step matrix for the oscillator has $\det A = 1$: it preserves areas in the phase plane, the defining property of **symplectic** methods. Its eigenvalues have modulus exactly 1 while $h\omega < 2$, so the energy error stays **bounded**: it wobbles around the true value instead of drifting.

**Velocity Verlet** (exercise 5) is the second-order symplectic method, for accelerations that depend on position only:

$$
q_{k+1} = q_k + h v_k + \tfrac12 h^2 a_k, \qquad v_{k+1} = v_k + \tfrac12 h\,(a_k + a_{k+1}) .
$$

It needs one new acceleration per step, because $a_{k+1}$ is reused as the next step's $a_k$. Molecular dynamics codes have run on it for decades.

The race, with the same 50 ms step:

| Method | Evaluations of $f$ per step | Energy after 20 s | Worst energy error | Angle error after 20 s |
|---|---|---|---|---|
| explicit Euler | 1 | +479% | 513% | 130° |
| semi-implicit Euler | 1 | +3.1% | 7.2% | 1.8° |
| midpoint (RK2) | 2 | +2.8% | 2.8% | 0.2° |
| velocity Verlet | 1 | −0.0% | 0.51% | 0.9° |
| RK4 | 4 | −0.0% | 0.00% | 0.0° |
| implicit Euler | ~3 (Newton) | −100% | 100% | 85° |

Semi-implicit Euler's energy oscillates by up to 7% but comes back; after 20 s it is within 3%. Implicit Euler (Section 5) drained the swing completely: its pendulum is hanging still.

**A caveat.** The bounded-energy guarantee holds when the method is applied to positions and **momenta** of a system whose kinetic energy doesn't depend on position. For an arm, $T = \tfrac12 \dot q^T M(q)\dot q$ does depend on $q$, and semi-implicit Euler on $(q, \dot q)$ is no longer exactly symplectic. On the double pendulum of Lesson 5.2 over 60 s, its energy error reaches 19% with a 1 ms step, while RK4's stays at $3.5 \times 10^{-9}$:

| Method | Energy error, $h$ = 1 ms | Energy error, $h$ = 5 ms |
|---|---|---|
| explicit Euler | 28% | 340% |
| semi-implicit Euler | 19% | 74% |
| midpoint (RK2) | $6.5 \times 10^{-5}$ | $2.0 \times 10^{-3}$ |
| RK4 | $3.5 \times 10^{-9}$ | $1.4 \times 10^{-5}$ |

---

## 4. Runge–Kutta methods

Runge–Kutta methods sample the slope at several points inside the step and combine them so that the errors cancel. The **midpoint method** takes a half step with Euler, then uses the slope found there for the whole step (exercise 3):

$$
k_1 = f(t, x), \qquad k_2 = f\big(t + \tfrac h2,\ x + \tfrac h2 k_1\big), \qquad x_{k+1} = x + h\,k_2 .
$$

It is second order, for two evaluations. The classic **fourth-order Runge–Kutta** method uses four (exercise 4):

$$
\begin{aligned}
k_1 &= f(t, x), & k_2 &= f\big(t + \tfrac h2,\ x + \tfrac h2 k_1\big), \\
k_3 &= f\big(t + \tfrac h2,\ x + \tfrac h2 k_2\big), & k_4 &= f(t + h,\ x + h\,k_3), \\
x_{k+1} &= x + \tfrac h6\,(k_1 + 2k_2 + 2k_3 + k_4) .
\end{aligned}
$$

For $\dot x = f(t)$ alone it is Simpson's rule. Its step matrix for the oscillator has $|\lambda| = \sqrt{1 - z^6/72 + z^8/576}$ with $z = h\omega$: very slightly less than 1, so RK4 loses energy, but only a fraction of about $z^6/72$ per step.

**Measuring the order.** The simulation integrates the pendulum to $t = 2$ s with steps from 100 ms down to 1 ms, and fits the slope of $\log(\text{error})$ against $\log h$ (exercise 6):

| Method | Measured order | Error at $h$ = 10 ms | Evaluations of $f$ for an error of $10^{-6}$ |
|---|---|---|---|
| explicit Euler | 1.02 | $1.4 \times 10^{-1}$ | 24 million |
| semi-implicit Euler | 1.00 | $1.7 \times 10^{-2}$ | 3.5 million |
| midpoint (RK2) | 1.99 | $7.6 \times 10^{-4}$ | 11,000 |
| velocity Verlet | 2.00 | $3.1 \times 10^{-4}$ | 3,500 |
| RK4 | 3.98 | $3.3 \times 10^{-8}$ | 340 |
| implicit Euler | 0.99 | $1.3 \times 10^{-1}$ | 93 million |

Four evaluations per step look expensive until you see the last column: RK4 reaches $10^{-6}$ with 340 evaluations, explicit Euler needs 70,000 times as many. For smooth problems at useful accuracy, higher order wins.

---

## 5. Stability and stiffness

Accuracy is one question; whether the numbers stay bounded at all is another. Apply a method to the **test equation** $\dot x = \lambda x$, with $\lambda$ a complex number (an eigenvalue of the linearised system: negative real part for decay, imaginary for oscillation). Every method in this lesson then gives $x_{k+1} = R(z)\,x_k$ with $z = h\lambda$:

| Method | Amplification $R(z)$ | Stable when |
|---|---|---|
| explicit Euler | $1 + z$ | $\lvert 1 + z\rvert \le 1$: a disc of radius 1 around $-1$ |
| midpoint (RK2) | $1 + z + \tfrac12 z^2$ | a slightly larger region; never on the imaginary axis |
| RK4 | $1 + z + \tfrac12 z^2 + \tfrac16 z^3 + \tfrac1{24} z^4$ | out to $-2.79$ on the real axis, $\pm 2.83i$ on the imaginary axis |
| implicit Euler | $1/(1 - z)$ | everywhere outside a disc of radius 1 around $+1$: the whole left half-plane |

The method is stable when $|R(z)| \le 1$. For an undamped oscillator $\lambda = \pm i\omega$ lies on the imaginary axis, which explicit Euler's disc only touches at 0: it's unstable for any step. That's the energy growth of Section 2 again.

**Stiffness.** A system is **stiff** when it has some very fast, strongly damped or stiff modes alongside the slow motion you care about. Contact is the classic case. Physics engines model a foot on the floor or a gripper on a part as a stiff spring and damper, and the step must keep $h\lambda$ inside the stability region for the **fastest** mode, even though nothing interesting happens at that speed.

The simulation drops a 1 kg ball from 0.5 m onto ground modelled as a spring ($k = 10^5$ N/m, so $\omega = 316$ rad/s during contact) with 5% of critical damping. The true first bounce reaches 0.364 m:

| Method | 0.1 ms | 1 ms | 3 ms | 6 ms | 10 ms | Stability limit |
|---|---|---|---|---|---|---|
| explicit Euler | 0.402 m | 0.982 m | blows up | blows up | blows up | 0.32 ms |
| semi-implicit Euler | 0.364 m | 0.362 m | 0.303 m | 0.101 m | blows up | 6.0 ms |
| midpoint (RK2) | 0.364 m | 0.368 m | 0.417 m | 2.82 m | blows up | 2.5 ms |
| RK4 | 0.364 m | 0.364 m | 0.351 m | 0.248 m | 1.32 m | 9.2 ms |
| implicit Euler | 0.329 m | 0.131 m | 0.024 m | 0.002 m | 0.000 m | none |

The limits are all a few times $1/\omega$ = 3.2 ms, and making the ground ten times stiffer makes them $\sqrt{10}$ times smaller (try `--stiffness 1e6`). Past its limit, a method gains energy during each contact; the midpoint method at 6 ms throws the ball to 2.8 m.

**Implicit Euler** evaluates the slope at the **end** of the step (exercise 9):

$$
x_{k+1} = x_k + h\, f(t_{k+1}, x_{k+1}) ,
$$

an equation for $x_{k+1}$, solved with Newton's method using the Jacobian $\partial f/\partial x$. It's stable for any step, so it never blows up. The price is **numerical damping**: its step matrix has $|\lambda| = 1/\sqrt{1 + h^2\omega^2} < 1$ on an oscillator. With a 3 ms step its ball barely bounces (0.024 m), and in the pendulum race it stopped the swing. For contact that damping is often welcome, which is why physics engines (Lesson 5.4) use semi-implicit Euler for the motion and implicit formulations for the contacts, accepting a little energy loss in exchange for never exploding.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Integrator Lab](tool.html) (works on the course website). **Phase portrait**: integrate a pendulum or a spring with any combination of the six methods and any step; watch explicit Euler spiral out, implicit Euler spiral in and the symplectic methods stay on their orbit, with the energy of each over time. **Stability**: drag $z = h\lambda$ around the complex plane over each method's stability region and see how the test solution grows or decays. **Convergence**: error against step size on log–log axes, the slope giving each method's order, and error against cost.

---

## 6. Adaptive step size

A fixed step must be small enough for the hardest moment of the whole run. For the bouncing ball, that's the few milliseconds of contact; in flight, a step of 100 ms would do. An **adaptive** integrator estimates its own error and changes the step to match.

**Step doubling** (exercise 8) takes one RK4 step of $h$ and two of $h/2$. Both have errors proportional to $h^5$, the two half steps' about $2^{-4}$ times the single step's, so their difference estimates the error of the better one:

$$
\varepsilon \approx \frac{\lVert x_{h/2} - x_h \rVert}{15} .
$$

If $\varepsilon$ is below the tolerance, the step is accepted, and adding $(x_{h/2} - x_h)/15$ makes it fifth order. Either way the next step is scaled by $0.9\,(\text{tol}/\varepsilon)^{1/5}$, limited to between 0.1 and 4 times. Production codes use embedded pairs such as Dormand–Prince (`scipy.integrate.solve_ivp`'s default `RK45`), which get the error estimate with fewer evaluations, but the idea is the same.

On the bouncing ball with a tolerance of $10^{-7}$, adaptive RK4 takes 131 steps in 1.2 s: up to 190 ms long in flight and about 0.4 ms in contact. Half of its steps go to the 2% of the time the ball touches the ground, and it gets the bounce right (0.362 m). Fixed-step RK4 needs 1200 steps of 1 ms for the same answer. The weak point is the instant of touchdown, where the force switches on discontinuously and the integrator has to find it by trial and error. Serious codes locate such **events** explicitly.

Adaptive steps suit offline simulation. Controllers and real-time simulators use a **fixed** step, because they must deliver a result every millisecond, no matter what.

---

## 7. Choosing an integrator

| Situation | Good choice | Why |
|---|---|---|
| Offline simulation of smooth dynamics | RK4, or adaptive RK45 | Most accuracy per evaluation |
| Long runs of conservative systems (orbits, molecules) | Velocity Verlet or another symplectic method | Energy error stays bounded forever |
| Real-time physics engine with contacts | Semi-implicit Euler with implicit contact handling | Cheap, robust, a little damping |
| Very stiff systems (stiff springs, chemistry, circuits) | Implicit methods (implicit Euler, BDF) | Stable at large steps |
| A controller predicting a few steps ahead | RK4 or semi-implicit Euler at the control rate | Fixed, predictable cost |
| Never | Explicit Euler on an oscillating system | Gains energy at every step size |

Whatever you choose, check it: run an unforced, frictionless case and plot the energy, and halve the step to see whether the answer changes.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Explicit Euler for a mechanical system | Swings grow, simulation explodes | Semi-implicit Euler at the same cost, or RK4 |
| Semi-implicit Euler with the velocity updated **after** the position | It's explicit Euler again | Update $v$ first, then move $q$ with the new $v$ |
| Evaluating RK4's stages all at time $t$ | Wrong answer for time-dependent inputs | Stages 2 and 3 at $t + h/2$, stage 4 at $t + h$ |
| A step chosen for the slow motion when a contact is stiff | Blow-up on first contact | $h$ a few times smaller than $1/\omega$ of the stiffest contact, or implicit |
| Trusting implicit Euler's smooth results | Motions die out that shouldn't | It adds damping; check energy on a frictionless case |
| Judging accuracy from one run | Hidden step-size dependence | Halve the step; the change estimates the error |
| Adaptive steps in a real-time loop | Missed deadlines | Fixed step at the control or simulation rate |

---

## Check your understanding

<details>
<summary>1. With a step of 10 ms a first-order method's error is 2 mm. What step gives 0.1 mm? And for a fourth-order method with the same error at 10 ms?</summary>

First order: the error scales with $h$, so you need $h = 10 \times 0.1/2 = 0.5$ ms, 20 times more steps. Fourth order: the error scales with $h^4$, so $h = 10 \times (0.05)^{1/4} \approx 4.7$ ms, only about twice as many steps.

</details>

<details>
<summary>2. Why does explicit Euler add energy to an oscillator, and what does swapping the two updates (semi-implicit Euler) change?</summary>

Explicit Euler's step matrix has eigenvalues of modulus $\sqrt{1 + h^2\omega^2} > 1$, so every step scales the amplitude up, whatever $h$ is. In semi-implicit Euler the position moves with the already-updated velocity, which makes the determinant of the step matrix exactly 1: phase-space area is preserved, the eigenvalues lie on the unit circle while $h\omega < 2$, and the energy error stays bounded.

</details>

<details>
<summary>3. A robot's gripper pads are modelled as springs of 10⁶ N/m holding a 0.5 kg part. Roughly what step does an explicit simulator need?</summary>

$\omega = \sqrt{k/m} = \sqrt{2 \times 10^6} \approx 1400$ rad/s, so $1/\omega \approx 0.7$ ms. Semi-implicit Euler needs $h < 2/\omega \approx 1.4$ ms just to be stable, and much smaller to be accurate: a fraction of a millisecond. That's why physics engines often soften contacts, or treat them implicitly.

</details>

<details>
<summary>4. Implicit Euler is stable for any step. Why not always use it?</summary>

Each step needs a nonlinear solve (Newton iterations with a Jacobian), which costs more than an explicit step, and it is only first order. Above all, it damps oscillations: a frictionless pendulum slowly stops. That's acceptable or even welcome for stiff contact, but wrong for a lightly damped arm or a long orbit.

</details>

<details>
<summary>5. In step doubling, why is the error estimate divided by 15?</summary>

A step of RK4 has a local error $C h^5$. Two half steps make an error of about $2C(h/2)^5 = Ch^5/16$. The difference between the two results is therefore $Ch^5(1 - 1/16) = 15 \times (Ch^5/16)$: fifteen times the error of the two-half-step result.

</details>

---

## Your turn

### 1. Run the simulation
The simulation races six integrators on a pendulum, measures their orders and costs, runs the double pendulum of Lesson 5.2 for a minute, and drops a ball on stiff ground.

```bash
python modules/05-dynamics/03-numerical-integration/sim/integrators_sim.py
```

Predict **before** you run it: which methods keep the pendulum swinging for 20 s with a 50 ms step? Which bounces the ball highest with a 3 ms step, and why is that wrong? Then experiment:

```bash
# a smaller step for the race: who catches up?
python modules/05-dynamics/03-numerical-integration/sim/integrators_sim.py --h 0.01

# ten times stiffer ground: every explicit limit shrinks by √10
python modules/05-dynamics/03-numerical-integration/sim/integrators_sim.py --stiffness 1e6

# just the numbers
python modules/05-dynamics/03-numerical-integration/sim/integrators_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/05-dynamics/03-numerical-integration
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `euler_step` | Explicit Euler |
| 2 | `semi_implicit_euler_step` | Symplectic Euler: velocity first |
| 3 | `midpoint_step` | Second-order Runge–Kutta |
| 4 | `rk4_step` | Classic fourth-order Runge–Kutta |
| 5 | `velocity_verlet_step` | Second-order symplectic, one evaluation per step |
| 6 | `convergence_order` | Measuring the order from errors |
| 7 | `oscillator_step_matrix` | What one step does to an oscillator |
| 8 | `rk4_adaptive_step` | Step doubling and step-size control |
| 9 | `implicit_euler_step` | Newton's method for a stiff step |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- E. Hairer, S. P. Nørsett and G. Wanner, *Solving Ordinary Differential Equations I: Nonstiff Problems*, Springer: order, Runge–Kutta methods, step-size control.
- E. Hairer, C. Lubich and G. Wanner, "Geometric numerical integration illustrated by the Störmer–Verlet method," *Acta Numerica* 12, 2003: why symplectic methods keep energy bounded.
- U. M. Ascher and L. R. Petzold, *Computer Methods for Ordinary Differential Equations and Differential-Algebraic Equations*, SIAM, 1998: stiffness and implicit methods.
- D. Baraff and A. Witkin, "Physically Based Modeling," SIGGRAPH course notes: integrators as physics engines use them.

**Previous:** [5.2 Lagrangian dynamics of a pendulum and a 2-link arm](../02-lagrangian-dynamics/) · **Next:** [5.4 Physics engines: PyBullet / MuJoCo basics](../04-physics-engines/)
