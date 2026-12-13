# 6.2 State space, stability, LQR

PID handles one input and one output at a time. Many robots don't decompose so neatly. A cart can't hold a pole upright by watching the angle alone: to keep the pole up it has to move, and to stop drifting off the end of the track it has to move back, all with one force. Balancing robots, quadrotors and walking machines all have this flavour: more states than inputs, coupled through the dynamics.

This lesson gives the tools for such systems. **State space** describes any linear system as a matrix equation; its eigenvalues decide stability; **controllability** says whether the inputs can steer every state; and **state feedback** with gains from pole placement or from the **linear quadratic regulator (LQR)** stabilises all of it at once. The running example is the classic inverted pendulum on a cart.

> **Learning objectives.** By the end of this lesson you can:
> - write a robot's dynamics in state-space form and linearise them about an equilibrium, by hand and numerically
> - judge stability from eigenvalues, in continuous and in discrete time
> - test controllability, and explain what an uncontrollable system can't do
> - place closed-loop poles with state feedback, and see what fast poles cost
> - design an LQR controller and use Q and R to trade performance against effort
> - discretise a system and design a digital LQR for the sample rate you actually have

---

## 1. State space

A **state** is the smallest set of numbers that, with the future inputs, determines the future. For the cart-pole it's four numbers: the cart's position and velocity and the pole's angle and angular velocity,

$$
\mathbf s = (x,\ \dot x,\ \theta,\ \dot\theta), \qquad \theta \text{ measured from upright.}
$$

The cart has mass $M = 1$ kg, the pole a mass $m = 0.2$ kg at $l = 0.5$ m above the pivot, and a force $u$ pushes the cart. Lagrange's equations (Lesson 5.2) give, with $b$ the cart's friction (exercise 1):

$$
\begin{aligned}
(M + m)\,\ddot x + m l\cos\theta\,\ddot\theta &= u - b\dot x + m l\,\dot\theta^2\sin\theta \\
m l\cos\theta\,\ddot x + m l^2\,\ddot\theta &= m g l\sin\theta
\end{aligned}
$$

Every system of ODEs can be written as first-order equations in its state, $\dot{\mathbf s} = f(\mathbf s, u)$. Near an equilibrium (here upright and at rest, $\mathbf s = 0$, $u = 0$) the dynamics are nearly linear:

$$
\dot{\mathbf s} \approx A\,\mathbf s + B\,u, \qquad A = \frac{\partial f}{\partial \mathbf s}\Big|_0,\quad B = \frac{\partial f}{\partial u}\Big|_0 .
$$

You can compute the Jacobians numerically by central differences (exercise 2), or by hand with $\sin\theta \approx \theta$, $\cos\theta \approx 1$, $\dot\theta^2 \approx 0$ (exercise 3):

$$
A = \begin{bmatrix} 0 & 1 & 0 & 0 \\ 0 & -\tfrac{b}{M} & -\tfrac{m g}{M} & 0 \\ 0 & 0 & 0 & 1 \\ 0 & \tfrac{b}{M l} & \tfrac{(M+m) g}{M l} & 0 \end{bmatrix}
= \begin{bmatrix} 0 & 1 & 0 & 0 \\ 0 & -0.1 & -1.962 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0.2 & 23.54 & 0 \end{bmatrix},
\qquad
B = \begin{bmatrix} 0 \\ \tfrac{1}{M} \\ 0 \\ -\tfrac{1}{M l} \end{bmatrix}.
$$

In the simulation the two agree to $9 \times 10^{-12}$. Numerical linearisation is how you'd do it for a model too big to differentiate by hand, such as one from a physics engine (Lesson 5.4).

---

## 2. Stability from eigenvalues

The solution of $\dot{\mathbf s} = A\mathbf s$ is a sum of modes $e^{\lambda_i t}\mathbf v_i$, one per eigenvalue $\lambda_i$ of $A$. A mode decays if $\text{Re}\,\lambda_i < 0$ and grows if $\text{Re}\,\lambda_i > 0$; complex eigenvalues oscillate. So the system is **asymptotically stable** exactly when every eigenvalue has a negative real part (exercise 4).

The cart-pole's eigenvalues are −4.861, −0.083, 0 and **+4.844**. That last one is the pole falling: released 1° from upright, it passes 45° after 0.94 s. The linear model's $e^{4.84t}$ predicts 0.79 s; the difference is the nonlinear terms, which matter once the angle is large.

A **discrete-time** system $\mathbf s_{k+1} = A_d\,\mathbf s_k$ multiplies the state by $A_d$ every step, so its modes grow as $\lambda_i^k$: it's stable when every eigenvalue lies inside the unit circle, $|\lambda_i| < 1$. The two pictures are linked by $\lambda_d = e^{\lambda\,\Delta t}$: the left half-plane maps into the unit circle.

---

## 3. Controllability

Before designing a controller, ask whether the input can influence every state. The system is **controllable** (any state can be driven to any other in finite time) exactly when the **controllability matrix** has full rank $n$ (exercise 5):

$$
\mathcal C = \begin{bmatrix} B & AB & A^2B & \cdots & A^{n-1}B \end{bmatrix} .
$$

Intuitively, $B$ is the directions the input pushes directly, $AB$ the directions the dynamics carry that push into a moment later, and so on. The cart-pole's $\mathcal C$ has rank 4: one force on the cart can balance the pole and bring the cart back.

A striking counterexample: put **two** poles side by side on one cart. With different lengths (0.5 m and 0.3 m), $\mathcal C$ has rank 6 of 6, and you can balance both at once. With equal lengths, the rank drops to 4: the cart pushes both poles identically, so nothing it does can change the difference between their angles. If they start out of step, no controller can fix that. Rank deficiency is a statement about physics, not about clever enough control.

---

## 4. State feedback and pole placement

**State feedback** computes the input from the whole state:

$$
u = -K\,\mathbf s \quad\Longrightarrow\quad \dot{\mathbf s} = (A - BK)\,\mathbf s .
$$

The closed-loop behaviour is set by the eigenvalues of $A - BK$, and if the system is controllable, **any** set of closed-loop poles can be achieved by a suitable $K$. For a single input, **Ackermann's formula** gives it directly (exercise 6):

$$
K = \begin{bmatrix} 0 & \cdots & 0 & 1 \end{bmatrix} \mathcal C^{-1}\, \phi(A), \qquad \phi(s) = \prod_i (s - p_i) .
$$

Placing the poles at −2, −3, −4, −5 balances the pole. But where should they go? Faster poles mean faster recovery and bigger gains, and bigger gains mean bigger forces. Recovering from a 10° tilt:

| Closed-loop poles | Gains $K$ | Peak force | Cart travel |
|---|---|---|---|
| −2, −3, −4, −5 | (−6.1, −7.9, −50.3, −10.9) | 8.8 N | 0.24 m |
| −4, −6, −8, −10 | (−97.9, −62.9, −202.7, −45.4) | 35.4 N | 0.16 m |
| −6, −9, −12, −15 | (−495, −212, −579, −127) | 101 N | 0.18 m |

Twice as fast costs four times the force, three times as fast eleven times. Real motors saturate, and sensors are noisy, so picking poles by hand for a four-state system is guesswork. LQR replaces the guess with a cost function.

Notice the signs: the gain on $\theta$ is negative, so $u = -K\mathbf s$ pushes the cart **towards** the side the pole leans, moving the pivot back under the mass, as you would balancing a broom on your hand.

---

## 5. LQR: the linear quadratic regulator

Instead of choosing poles, choose what you care about. LQR finds the $K$ that minimises

$$
J = \int_0^\infty \left( \mathbf s^\mathsf T Q\, \mathbf s + u^\mathsf T R\, u \right) dt ,
$$

where $Q \succeq 0$ weights the state errors and $R \succ 0$ weights the effort. The optimal controller is linear state feedback, $u = -K\mathbf s$ with

$$
K = R^{-1}B^\mathsf T P, \qquad A^\mathsf T P + P A - P B R^{-1} B^\mathsf T P + Q = 0 ,
$$

the **algebraic Riccati equation** for the symmetric matrix $P$. (The cost from any starting state is $\mathbf s_0^\mathsf T P\,\mathbf s_0$.) Exercise 7 solves it the classical way, from the eigenvectors of the Hamiltonian matrix $\begin{bmatrix} A & -BR^{-1}B^\mathsf T \\ -Q & -A^\mathsf T\end{bmatrix}$, with nothing but numpy.

With $Q = \text{diag}(1, 0, 10, 0)$, penalising cart position and pole angle, and four values of $R$:

| $R$ | Gains $K$ | Slowest closed-loop pole | Peak force | Cart travel | Settles |
|---|---|---|---|---|---|
| 0.01 | (−10.0, −10.9, −69.4, −13.4) | −1.28 | 12.1 N | 0.21 m | 2.3 s |
| 0.1 | (−3.2, −4.4, −40.5, −8.4) | −1.03 | 7.1 N | 0.31 m | 4.4 s |
| 1 | (−1.0, −2.1, −31.1, −6.5) | −0.64 | 5.4 N | 0.48 m | 8.0 s |
| 10 | (−0.3, −1.1, −27.4, −5.7) | −0.37 | 4.8 N | 0.74 m | over 8 s |

A small $R$ says force is cheap: big gains, a quick, tight recovery. A large $R$ saves force and pays with a slower, wider one. Every row is stable: as long as the system is controllable (strictly, stabilisable) and the state cost "sees" the unstable modes, LQR always returns a stabilising gain, with good robustness margins built in. Tuning becomes a matter of saying what matters, not where poles go. A common starting point (Bryson's rule) is $Q_{ii} = 1/(\text{largest acceptable } s_i)^2$ and $R = 1/(\text{largest acceptable } u)^2$.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the LQR Lab](tool.html) (works on the course website). **Balance**: a live cart-pole under LQR; tune Q and R, set a force limit, and knock the pole with a push or by dragging it. **Poles**: the open-loop and closed-loop poles as R sweeps from cheap to expensive effort, against pole placement at any speed you choose. **Stability**: any 2 × 2 system $\dot{\mathbf s} = A\mathbf s$ as a phase portrait, with its eigenvalues and eigenvectors: nodes, spirals, saddles and centres.

---

## 6. The real plant: nonlinearity and limits

LQR was designed on the linear model. On the real, nonlinear cart-pole, with a motor that can only push so hard, it works near upright and fails far from it. The largest initial tilt the $R = 0.1$ controller recovers from:

| Force limit | Largest recoverable tilt |
|---|---|
| ±5 N | 20.4° |
| ±10 N | 35.8° |
| ±20 N | 52.3° |
| ±50 N | 62.6° |

This **region of attraction** is something linear analysis can't tell you: you have to simulate the nonlinear system (or use more advanced tools). Swinging a pole up from hanging needs a different, energy-based or optimisation-based controller, with LQR taking over near the top.

---

## 7. Digital LQR

A computer applies the force at samples, holding it in between. Over one sample of length $\Delta t$ the linear system moves exactly as

$$
\mathbf s_{k+1} = A_d\,\mathbf s_k + B_d\,u_k, \qquad A_d = e^{A\Delta t}, \quad B_d = \int_0^{\Delta t} e^{A\tau}\,d\tau\;B ,
$$

the **zero-order-hold discretisation** (exercise 8, which computes the matrix exponential by scaling and squaring). The discrete LQR then minimises $\sum (\mathbf s_k^\mathsf T Q\,\mathbf s_k + u_k^\mathsf T R\,u_k)$, and its Riccati equation can be solved by simply running the **Riccati recursion** backwards in time until it stops changing (exercise 9). This is dynamic programming: $P$ is the cost-to-go, improved one step at a time.

$$
K = (R + B_d^\mathsf T P B_d)^{-1} B_d^\mathsf T P A_d, \qquad P \leftarrow Q + A_d^\mathsf T P\,(A_d - B_d K) .
$$

Does it matter? Sampled every $\Delta t$, from a 5° tilt:

| Sample period | Continuous-time $K$, sampled | Discrete LQR |
|---|---|---|
| 10 ms | $\lvert\lambda\rvert_{\max}$ = 0.990, balances | 0.990, balances |
| 100 ms | 0.905, balances | 0.902, balances |
| 150 ms | 0.862, balances | 0.857, balances |
| 200 ms | **1.578, falls** | 0.814, balances |
| 300 ms | **4.793, falls** | 0.735, balances |

At fast rates the two are the same. At slow rates the continuous gains, which assume the force reacts instantly, overcorrect through each held sample and the loop goes unstable, while the discrete design accounts for the hold and keeps balancing. Fast sampling is still better (the pole is caught sooner), but when the rate is limited by a camera or a network, design in discrete time.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Sign convention of θ or u differs between model and robot | The controller pushes the wrong way and the pole falls instantly | Check one case by hand: leaning forward, the cart must accelerate forward |
| Linearising about the wrong point | Gains that work in simulation from rest but fail on the robot | Linearise about the operating point you control around |
| $Q$ and $R$ in mixed units | Weights that seem arbitrary; tuning by trial and error | Scale with Bryson's rule: $1/(\text{acceptable value})^2$ |
| Forgetting the force limit | A design that needs 100 N on a 10 N motor | Simulate with saturation; raise $R$ until the peak force fits |
| Using continuous gains at a slow sample rate | Oscillation or a fall that the continuous analysis didn't predict | Discretise and use dlqr, or sample faster |
| Assuming the whole state is measured | Noisy differentiated velocities, or no velocity at all | Estimate the state with an observer or Kalman filter (Module 9) |
| Trusting the linear design far from equilibrium | Fails on large disturbances | Simulate the nonlinear model; find the region of attraction |

---

## Check your understanding

<details>
<summary>1. A system has eigenvalues −2, −0.5 ± 3j and 0. Is it asymptotically stable? What does each eigenvalue contribute?</summary>

No: the eigenvalue at 0 is a mode that neither grows nor decays (a constant offset or a drift), so the system is at best marginally stable. −2 is a fast decaying mode; −0.5 ± 3j is an oscillation at 3 rad/s that decays with time constant 2 s.

</details>

<details>
<summary>2. Why can a single force on the cart control four states, but not two equal-length poles?</summary>

For one pole, the dynamics couple the cart and pole so that pushing the cart reaches every direction of the state over time ($B$, $AB$, $A^2B$, $A^3B$ are independent). For two identical poles the force acts on them identically, so the difference between their states evolves on its own, unaffected by the input: the controllability matrix loses rank in exactly that direction.

</details>

<details>
<summary>3. In LQR, what happens to the gains and the closed-loop poles as R → 0? As R → ∞?</summary>

As $R \to 0$ force is free: the gains grow without bound and some closed-loop poles go far into the left half-plane (fast, violent control). As $R \to \infty$ force is very expensive: the controller does the least it can that still stabilises the system, and the closed-loop poles approach the stable open-loop poles and the mirror images (in the imaginary axis) of the unstable ones. For the cart-pole, the unstable pole at +4.84 moves to about −4.84.

</details>

<details>
<summary>4. The pole-placement gain on θ for poles at −2, −3, −4, −5 is −50.3 N/rad. What force does the controller apply, at first, to a 10° tilt with everything else at rest?</summary>

$u = -K\mathbf s = 50.3 \times 0.175 \approx 8.8$ N, pushing the cart towards the side the pole leans. It matches the peak force in the table: the largest push comes right at the start.

</details>

<details>
<summary>5. Why does the discrete LQR balance at 300 ms when the continuous gains fail?</summary>

The continuous design assumes the force changes continuously with the state. Held constant for 300 ms while the pole falls (its unstable time constant is about 0.2 s), that force is computed from a state that's long out of date, so it overcorrects more each sample. The discrete design optimises over exactly the held-force dynamics $A_d$, $B_d$, so it picks gains that are right for one push every 300 ms.

</details>

---

## Your turn

### 1. Run the simulation
The simulation linearises the cart-pole, tests controllability, places poles, sweeps the LQR weights, finds how far over the pole can start and still be caught, and compares continuous and discrete designs at slow sample rates.

```bash
python modules/06-control/02-state-space-lqr/sim/cartpole_lqr_sim.py
```

Predict **before** you run it: which way does the cart move first when the pole leans right? From how far over can a 20 N motor catch it? Then experiment:

```bash
# expensive effort: gentler, slower, wider
python modules/06-control/02-state-space-lqr/sim/cartpole_lqr_sim.py --R 1

# a big tilt with a weak motor
python modules/06-control/02-state-space-lqr/sim/cartpole_lqr_sim.py --tilt 30 --umax 10

# just the numbers
python modules/06-control/02-state-space-lqr/sim/cartpole_lqr_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/06-control/02-state-space-lqr
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `cartpole_dynamics` | The nonlinear cart-pole as ṡ = f(s, u) |
| 2 | `linearize` | Jacobians A and B by central differences |
| 3 | `cartpole_AB` | The linearisation about upright, by hand |
| 4 | `is_stable` | Eigenvalues: left half-plane, or inside the unit circle |
| 5 | `controllability_matrix` | [B, AB, …, Aⁿ⁻¹B] and its rank |
| 6 | `place_poles` | Ackermann's formula |
| 7 | `lqr` | The Riccati equation via the Hamiltonian matrix |
| 8 | `discretize` | Zero-order hold with a hand-made matrix exponential |
| 9 | `dlqr` | Discrete LQR by Riccati recursion |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. J. Åström and R. M. Murray, *Feedback Systems*, Princeton University Press (free online): Chapters 5–7 on state space, stability, reachability and state feedback.
- B. D. O. Anderson and J. B. Moore, *Optimal Control: Linear Quadratic Methods*, Dover: LQR in depth.
- R. Tedrake, *Underactuated Robotics*, MIT course notes (free online): the cart-pole, LQR and swing-up, and regions of attraction.
- G. F. Franklin, J. D. Powell and M. Workman, *Digital Control of Dynamic Systems*: discretisation and discrete-time design.

**Previous:** [6.1 Feedback and PID](../01-feedback-pid/) · **Next:** [6.3 Joint-space control: PD + gravity compensation, computed torque](../03-joint-space-control/)
