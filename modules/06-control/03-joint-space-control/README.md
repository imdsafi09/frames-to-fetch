# 6.3 Joint-space control: PD + gravity compensation, computed torque

Lesson 6.1 controlled one joint, and treated gravity as a disturbance for the integral to fight. A real arm has several joints, and they push on each other: when the shoulder accelerates, the elbow feels it; how heavy the shoulder's load looks depends on whether the elbow is stretched or folded; and gravity's pull changes with every pose. Lesson 5.2 wrote all of that down as one equation,

$$
M(\mathbf q)\,\ddot{\mathbf q} + C(\mathbf q, \dot{\mathbf q})\,\dot{\mathbf q} + \mathbf g(\mathbf q) = \boldsymbol\tau .
$$

This lesson uses that equation to control the arm. It starts with what most hobby servos do, a PD loop per joint that knows nothing of the model, and adds the model piece by piece: first gravity, then the whole inverse dynamics. Each step buys accuracy, and each depends more on knowing the robot.

> **Learning objectives.** By the end of this lesson you can:
> - predict how far a PD-controlled arm droops under gravity, and remove the droop with gravity compensation
> - prove with a Lyapunov function that PD + gravity compensation brings the arm to any set-point
> - explain why set-point controllers lag a moving reference, and fix it with model feed-forward
> - design a computed-torque controller and choose its gains from a natural frequency and damping ratio
> - judge how model errors, such as an unknown payload, and torque limits degrade model-based control

---

## 1. The arm and the control problem

The arm is Lesson 5.2's: two links of 0.4 m and 0.3 m, weighing 3 kg and 2 kg, moving in a vertical plane. $q_1$ is the upper arm's angle from horizontal, $q_2$ the forearm's angle relative to the upper arm, and hanging straight down is $\mathbf q = (-90°, 0)$. The task throughout: lift the arm to $\mathbf q_{goal} = (0°, 90°)$, upper arm level and forearm pointing up, and hold it there.

At the goal, the mass matrix and the gravity torques are

$$
M(\mathbf q_{goal}) = \begin{bmatrix} 0.526 & 0.059 \\ 0.059 & 0.059 \end{bmatrix} \text{ kg·m}^2, \qquad \mathbf g(\mathbf q_{goal}) = \begin{bmatrix} 13.15 \\ 0 \end{bmatrix} \text{ N·m}.
$$

The shoulder carries nearly 9 times the elbow's inertia, and holds 13 N·m of weight that the elbow, pointing straight up, doesn't feel at all. Stretch the arm out and the shoulder's inertia rises to 0.750 kg·m²; fold it and it falls to 0.334. A controller with fixed gains therefore sees a different plant in every pose.

All controllers here run digitally at 1 kHz: read the joint angles and speeds, compute torques, hold them for 1 ms (exercise 9). The motors' torque is what we command; Lesson 6.1's joint-level details (encoder resolution, derivative filtering) are assumed taken care of.

---

## 2. PD alone, and the droop

The simplest controller puts a spring and a damper on each joint (exercise 1):

$$
\boldsymbol\tau = K_p(\mathbf q_{des} - \mathbf q) - K_d\,\dot{\mathbf q}, \qquad K_p = \operatorname{diag}(60, 15)\ \text{N·m/rad}, \quad K_d = \operatorname{diag}(8, 1.5)\ \text{N·m·s/rad}.
$$

When the arm comes to rest, $\ddot{\mathbf q} = \dot{\mathbf q} = 0$ and the equation of motion leaves only the springs against gravity:

$$
K_p(\mathbf q_{des} - \mathbf q^*) = \mathbf g(\mathbf q^*).
$$

The arm stops short by just enough angle for the springs to hold its weight. This is nonlinear in $\mathbf q^*$, so it's solved with Newton's method (exercise 2); a first guess is $e \approx g/K_p = 13.15/60 = 0.22$ rad $\approx 12.6°$.

| $K_p$ (N·m/rad) | droop predicted | droop simulated |
|---|---|---|
| (30, 7.5) | (25.90°, 13.25°) | (25.90°, 13.25°) |
| (60, 15) | (12.95°, 2.86°) | (12.95°, 2.86°) |
| (150, 37.5) | (5.10°, 0.40°) | (5.10°, 0.40°) |

Doubling the gains halves the droop but never removes it, and stiff gains cost: they amplify sensor noise, excite the arm's structural resonances, and need a fast sample rate (Lesson 6.1, act 6). Lesson 6.1 removed the droop with an integral term. With a model there is a better way.

---

## 3. PD + gravity compensation

We know $\mathbf g(\mathbf q)$: it's a few lines of trigonometry (Lesson 5.2). Add it to the PD and the springs no longer have to carry the weight (exercise 3):

$$
\boxed{\boldsymbol\tau = K_p(\mathbf q_{des} - \mathbf q) - K_d\,\dot{\mathbf q} + \mathbf g(\mathbf q)}
$$

At rest the equation now reads $K_p(\mathbf q_{des} - \mathbf q^*) = 0$, so the arm stops exactly at the target. In the simulation the error after 3 s is below $10^{-6}$ degrees.

### Why it always converges: a Lyapunov function

Is that rest point actually reached, from anywhere, with any positive gains? The closed loop is a nonlinear, coupled system, so eigenvalues won't answer it. Energy will. Take the arm's kinetic energy plus the energy stored in the PD "springs" (exercise 4):

$$
V = \tfrac12\,\dot{\mathbf q}^T M(\mathbf q)\,\dot{\mathbf q} + \tfrac12\,\mathbf e^T K_p\,\mathbf e, \qquad \mathbf e = \mathbf q_{des} - \mathbf q .
$$

$V$ is positive except at the target at rest, where it's zero. Differentiate it along the motion, using $M\ddot{\mathbf q} = \boldsymbol\tau - C\dot{\mathbf q} - \mathbf g$ and $\dot{\mathbf e} = -\dot{\mathbf q}$:

$$
\dot V = \dot{\mathbf q}^T(\boldsymbol\tau - \mathbf g) + \tfrac12\,\dot{\mathbf q}^T(\dot M - 2C)\,\dot{\mathbf q} - \dot{\mathbf q}^T K_p\,\mathbf e .
$$

The middle term vanishes because $\dot M - 2C$ is skew-symmetric (Lesson 5.2), a statement that the Coriolis forces do no work. Substituting the controller,

$$
\dot V = \dot{\mathbf q}^T(K_p\mathbf e - K_d\dot{\mathbf q}) - \dot{\mathbf q}^T K_p\,\mathbf e = -\dot{\mathbf q}^T K_d\,\dot{\mathbf q} \;\le\; 0 .
$$

The damper only ever removes energy. $V$ can stop falling only when $\dot{\mathbf q} = 0$, and the only place the arm can stay with $\dot{\mathbf q} = 0$ is where the springs exert no torque, $\mathbf e = 0$ (LaSalle's invariance principle). So the arm reaches the target from any start, for any positive-definite $K_p$ and $K_d$, however the links are coupled. In the simulation, $V$ falls from 92.5 J to $10^{-15}$ J; the largest rise in a single step is $7\times10^{-8}$ J, an artefact of holding the torque for 1 ms.

Two things the proof needs: the gravity model must be right (a wrong $\mathbf g$ leaves a droop again, section 6), and the target must be fixed. The next section is about moving targets.

---

## 4. Tracking a moving reference

Robots rarely jump to a set-point: they follow a smooth trajectory $\mathbf q_{ref}(t)$, with velocity $\dot{\mathbf q}_{ref}$ and acceleration $\ddot{\mathbf q}_{ref}$. Here the reference is a quintic polynomial from hanging to the goal in $T$ seconds, starting and ending at rest (Lesson 7.1 derives it).

Feeding $\mathbf q_{ref}(t)$ into PD + gravity compensation works, but badly. To accelerate the arm the controller needs torque $M\ddot{\mathbf q}_{ref}$, and a PD only produces torque from error, so the arm must fall behind before it moves. Worse, $-K_d\dot{\mathbf q}$ damps the motion itself and brakes the arm even when it is exactly on the reference.

The fix is to compute what the reference needs and supply it directly: **feed-forward** (exercise 7):

$$
\boldsymbol\tau = \underbrace{M(\mathbf q_{ref})\ddot{\mathbf q}_{ref} + C(\mathbf q_{ref}, \dot{\mathbf q}_{ref})\dot{\mathbf q}_{ref} + \mathbf g(\mathbf q_{ref})}_{\text{inverse dynamics of the reference}} + K_p(\mathbf q_{ref} - \mathbf q) + K_d(\dot{\mathbf q}_{ref} - \dot{\mathbf q}).
$$

If the arm is on the reference, the feed-forward is exactly the torque the move needs, and the PD has nothing to do. The PD only corrects deviations, and the damper now acts on the velocity *error*. Because the model is evaluated on the reference, not the measured state, the feed-forward torques can be computed ahead of time, before the move even starts.

| move time $T$ | PD + gravity | PD + feed-forward | computed torque (§5) | peak torque needed |
|---|---|---|---|---|
| 0.5 s | 47.6° | 0.100° | 0.169° | (35.3, 9.2) N·m |
| 1.0 s | 25.4° | 0.034° | 0.063° | (13.2, 3.7) N·m |
| 2.0 s | 11.6° | 0.012° | 0.034° | (13.1, 2.9) N·m |

The table shows the largest tracking error over the move. Feed-forward is about a thousand times better than PD + gravity, with the same feedback gains. The error that remains comes from the 1 ms hold.

---

## 5. Computed torque

Feed-forward trusts the reference. **Computed torque**, also called inverse-dynamics control, goes further: it uses the model at the *measured* state to cancel the arm's dynamics entirely. Choose the acceleration you want, $\mathbf v$, and ask the inverse dynamics for the torque that produces it (exercise 6):

$$
\boxed{\boldsymbol\tau = M(\mathbf q)\,\mathbf v + C(\mathbf q, \dot{\mathbf q})\,\dot{\mathbf q} + \mathbf g(\mathbf q), \qquad \mathbf v = \ddot{\mathbf q}_{ref} + K_d(\dot{\mathbf q}_{ref} - \dot{\mathbf q}) + K_p(\mathbf q_{ref} - \mathbf q).}
$$

Substitute into $M\ddot{\mathbf q} + C\dot{\mathbf q} + \mathbf g = \boldsymbol\tau$: the $C$ and $\mathbf g$ terms cancel, $M$ is invertible, and what is left is

$$
\ddot{\mathbf q} = \mathbf v \quad\Longrightarrow\quad \ddot{\mathbf e} + K_d\,\dot{\mathbf e} + K_p\,\mathbf e = 0 .
$$

The nonlinear, coupled arm has become two independent double integrators, $\ddot q_i = v_i$, and each joint's error obeys the same linear second-order equation in every pose. This is **feedback linearisation**. The gains are now accelerations, not torques, and come straight from Lesson 6.1's formulas (exercise 5):

$$
K_p = \omega_n^2, \qquad K_d = 2\zeta\omega_n .
$$

With $\omega_n = 10$ rad/s and $\zeta = 1$ (critically damped), $K_p = 100$ s⁻² and $K_d = 20$ s⁻¹ for both joints. $M(\mathbf q)$ scales the result into torques, larger for the heavy shoulder and smaller for the light elbow, and differently in every pose.

The payoff shows when the same 10° error on both joints is corrected with the arm stretched and with it folded:

| pose | controller | time to settle within 0.2° (joint 1 / 2) | overshoot |
|---|---|---|---|
| stretched, $q_2 = 0$ | PD + gravity | 0.975 s / 0.992 s | 1.46° / 2.00° |
| stretched | computed torque | 0.583 s / 0.583 s | 0 |
| folded, $q_2 = 150°$ | PD + gravity | 0.360 s / 0.403 s | 0.01° / 0 |
| folded | computed torque | 0.582 s / 0.581 s | 0 |

PD + gravity's fixed torque gains act on a heavier shoulder when the arm is stretched, so the response is slower and overshoots. Computed torque gives the same critically damped $e(t) = e_0(1 + \omega_n t)e^{-\omega_n t}$ on both joints, in both poses, as designed.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Arm Control Lab](tool.html) (works on the course website). **Track**: the arm follows a smooth move to wherever you drag the target, under PD, PD + gravity, PD + feed-forward or computed torque; add a payload the controller doesn't know about and limit the motor torque, and watch the error and torques. **Energy**: PD with and without gravity compensation holding any pose you choose; the droop, and the Lyapunov function draining away. **Decoupling**: a 10° error corrected in any pose, with the shoulder's effective inertia, PD + gravity against computed torque.

---

## 6. When the model is wrong, and when the motors can't keep up

Computed torque cancels the arm's dynamics only as well as $M$, $C$ and $\mathbf g$ match the real arm. Suppose the arm picks up a 1 kg part at its tip and nobody tells the controller (exercise 8 adds the payload to the model). The 1 s move then goes like this:

| controller | largest error | error at rest |
|---|---|---|
| PD + gravity (nominal model) | (31.8°, 36.9°) | (+3.99°, +0.98°) |
| computed torque (nominal model) | (5.2°, 42.2°) | (+4.81°, −3.66°) |
| computed torque (true model) | (0.02°, 0.06°) | 0 |
| computed torque, $\omega_n = 30$ (nominal) | (1.0°, 7.1°) | (+0.54°, −0.53°) |

The error at rest is a droop again: the controller's gravity model is short by the payload's weight, and only the feedback gains can make up the difference. Computed torque suffers in particular at the elbow, because there $M_{22}$ is small, so $K_p = 100$ s⁻² becomes a stiffness of only about 6 N·m/rad. The ways out:

- **Stiffer gains.** $\omega_n = 30$ cuts the errors ninefold, but the sample rate, sensor noise and the arm's structural resonances limit how far this can go.
- **Integral action.** It removes the steady error (Lesson 6.1), at the cost of windup and slower recovery.
- **A better model.** Identify the payload, or estimate it online. **Adaptive control** (Slotine and Li) updates the mass parameters as the arm moves, because the dynamics are linear in them, $M\ddot{\mathbf q} + C\dot{\mathbf q} + \mathbf g = Y(\mathbf q, \dot{\mathbf q}, \ddot{\mathbf q})\,\boldsymbol\pi$.
- **Robust control**, which designs for the worst case within known bounds on the error.

The second limit is the motors. The inertial part of the torque scales as $1/T^2$, so halving the move time quadruples it; gravity doesn't scale at all. With the motors limited to ±15 N·m:

| move time $T$ | peak torque needed | largest error, unlimited | largest error, ±15 N·m |
|---|---|---|---|
| 0.3 s | (94.5, 24.2) N·m | 0.48° | 90.2° |
| 0.5 s | (35.3, 9.2) N·m | 0.17° | 60.6° |
| 1.0 s | (13.2, 3.7) N·m | 0.06° | 0.06° |

A saturated computed-torque controller no longer produces $\ddot{\mathbf q} = \mathbf v$, and the clean error dynamics are gone. The remedy is to plan trajectories the motors can actually follow, which is the subject of Module 7: the velocity and acceleration limits of Lesson 7.2's profiles are the simplest form of it, and checking the torques along a plan is a few lines with the inverse dynamics.

| | PD | PD + gravity | PD + feed-forward | computed torque |
|---|---|---|---|---|
| model needed | none | $\mathbf g(\mathbf q)$ | full, on the reference | full, at the measured state |
| set-point error | droop | none | none | none |
| tracking | poor | poor | excellent | excellent |
| same response in every pose | no | no | nearly | yes |
| computed online | trivial | cheap | can be precomputed | full dynamics every cycle |

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Using a stale or wrong mass for a link or the payload | Steady droop, or overshoot, that the simulation didn't show | Identify the arm's parameters; update the model when a payload is picked up |
| Damping $\dot{\mathbf q}$ instead of $\dot{\mathbf q}_{ref} - \dot{\mathbf q}$ while tracking | The arm brakes against its own motion and lags | Use the velocity error, and feed forward the reference |
| Choosing computed-torque gains in torque units | The response far too slow or violent | Its gains are accelerations: $K_p = \omega_n^2$, $K_d = 2\zeta\omega_n$ |
| Forgetting that $M(\mathbf q)$ changes with pose | PD gains tuned stretched out ring when folded | Use computed torque, or tune at the worst pose |
| Planning moves that need more torque than the motors have | Saturation; large errors on fast moves | Check $\boldsymbol\tau = M\ddot{\mathbf q}_{ref} + \ldots$ along the plan before running it |
| Writing $C$ in a form where $\dot M - 2C$ isn't skew-symmetric | Passivity-based proofs and controllers fail | Use the Christoffel-symbol form (Lesson 5.2) |

---

## Check your understanding

<details>
<summary>1. A single joint holds a horizontal link with a gravity torque of 10 N·m under PD with Kp = 200 N·m/rad. Roughly how far does it droop? What Kp gives a 0.5° droop?</summary>

The droop is about $g/K_p = 10/200 = 0.05$ rad, or 2.9°. A 0.5° droop (0.0087 rad) needs $K_p \approx 10/0.0087 \approx 1150$ N·m/rad, nearly six times stiffer. Gravity compensation gets zero droop without raising the gains.

</details>

<details>
<summary>2. In the Lyapunov proof, which property of the arm's dynamics makes the Coriolis terms disappear, and what does it mean physically?</summary>

The skew-symmetry of $\dot M - 2C$ (with $C$ in the Christoffel form), so $\dot{\mathbf q}^T(\dot M - 2C)\dot{\mathbf q} = 0$. Physically, Coriolis and centripetal forces only redirect motion and do no work, so they can't change the arm's energy. Only the motors, gravity and the damping do.

</details>

<details>
<summary>3. PD + gravity compensation converges to any set-point. Why does it lag so badly when tracking a 1 s move?</summary>

To accelerate the arm along the move it needs torque $M\ddot{\mathbf q}_{ref}$, which a PD can only produce from error, so the arm has to fall behind first. And $-K_d\dot{\mathbf q}$ resists the motion itself, even on the reference. Feed-forward supplies the needed torque directly and damps only the velocity error.

</details>

<details>
<summary>4. With computed torque, Kp = 100 s⁻² and Kd = 20 s⁻¹. What are the error dynamics' natural frequency and damping ratio, and how long does a 10° error take to get under 0.2°?</summary>

$\omega_n = \sqrt{100} = 10$ rad/s and $\zeta = 20/(2\cdot10) = 1$, critically damped. The error is $e_0(1 + 10t)e^{-10t}$; solving $(1 + 10t)e^{-10t} = 0.02$ gives $t \approx 0.58$ s, matching the table in every pose.

</details>

<details>
<summary>5. An unknown 1 kg payload leaves computed torque with a 3.7° steady error at the elbow but PD + gravity with only 1°, although computed torque is "better". Why?</summary>

At rest, both controllers fight the unmodelled payload weight with their stiffness alone. PD + gravity's elbow stiffness is $K_p = 15$ N·m/rad. Computed torque's is $M_{22}K_p \approx 0.06 \times 100 = 6$ N·m/rad (plus coupling through $M_{12}$), so it's softer and droops more. Computed torque's advantage depends on its model; when the model is wrong, the real stiffness matters.

</details>

---

## Your turn

### 1. Run the simulation
The simulation runs the arm under PD, PD + gravity compensation, PD + feed-forward and computed torque: it holds a pose, tracks a move, recovers from an error in two poses, carries an unknown payload, and runs into torque limits.

```bash
python modules/06-control/03-joint-space-control/sim/arm_control_sim.py
```

Predict **before** you run it: how far does PD with $K_p = (60, 15)$ droop at the shoulder? Which controller is hurt most by an unknown payload? Then experiment:

```bash
# a faster move
python modules/06-control/03-joint-space-control/sim/arm_control_sim.py --T 0.5

# a heavier surprise
python modules/06-control/03-joint-space-control/sim/arm_control_sim.py --payload 2

# weaker motors
python modules/06-control/03-joint-space-control/sim/arm_control_sim.py --taumax 10

# just the numbers
python modules/06-control/03-joint-space-control/sim/arm_control_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/06-control/03-joint-space-control
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `pd_torque` | A spring and a damper on each joint |
| 2 | `pd_droop` | Where PD comes to rest under gravity (Newton's method) |
| 3 | `pd_gravity_torque` | Cancelling gravity with the model |
| 4 | `lyapunov_V` | Kinetic plus spring energy, never increasing |
| 5 | `ct_gains` | Kp, Kd from a natural frequency and damping ratio |
| 6 | `computed_torque` | Inverse-dynamics control: q̈ = v |
| 7 | `feedforward_torque` | Model torques along the reference, plus PD |
| 8 | `add_payload` | A point mass at the tip, with the parallel-axis theorem |
| 9 | `simulate_control` | A 1 kHz digital controller with torque limits, RK4 |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Cambridge University Press (free online): Chapter 11.4 on motion control with torque inputs.
- B. Siciliano, L. Sciavicco, L. Villani and G. Oriolo, *Robotics: Modelling, Planning and Control*, Springer: Chapter 8, on PD with gravity compensation, inverse-dynamics control and robust and adaptive control.
- J.-J. E. Slotine and W. Li, *Applied Nonlinear Control*, Prentice Hall: Lyapunov methods, and the adaptive arm controller.
- M. W. Spong, S. Hutchinson and M. Vidyasagar, *Robot Modeling and Control*, Wiley: Chapters 8–9, independent-joint and multivariable control.

**Previous:** [6.2 State space, stability, LQR](../02-state-space-lqr/) · **Next:** [6.4 Task-space control, impedance and admittance](../04-task-space-impedance/)
