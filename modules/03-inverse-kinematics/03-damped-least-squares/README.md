# 3.3 Damped least squares, joint limits and redundancy

Lesson 3.2 ended with three problems. Near a singularity the Newton step $J^+e$ divides by a tiny singular value and throws the arm thousands of radians. For a target out of reach it wanders without settling. And on a redundant arm it uses only the smallest joint motion, ignoring the spare freedom that could keep the joints away from their limits.

This lesson fixes all three. **Damped least squares** trades a little accuracy for steps that stay bounded at and through singularities. The **null-space projector** turns a redundant arm's spare joints into a tool for secondary goals. **Joint limits** are handled three ways: softly, by pushing away from them in the null space, and firmly, by locking a joint at its limit and solving with the rest. The simulation puts everything on a seven-joint arm, the kind used for work next to people, where the spare joint matters most.

> **Learning objectives.** By the end of this lesson you can:
> - derive the damped least-squares step and bound its size
> - explain what damping does to each singular direction, and choose λ, fixed or adaptive
> - build the null-space projector and use it for self-motion and secondary tasks
> - solve IK that respects joint limits, and compare clamping, null-space avoidance and locking
> - predict how a seven-joint arm behaves near the edge of its workspace and at its limits

---

## 1. Why the pseudo-inverse blows up

Newton's step solves $J\Delta q = e$ as well as possible and, among all solutions, picks the smallest. With the singular value decomposition $J = \sum_i \sigma_i u_i v_i^\top$ (Lesson 3.2), the step is

$$
\Delta q = J^+ e = \sum_i \frac{1}{\sigma_i}\,(u_i^\top e)\, v_i .
$$

Each part of the error along a task direction $u_i$ is divided by $\sigma_i$. When the arm is almost straight, the direction "straight out from the base" has $\sigma \approx 0$. Reaching along it needs enormous joint motion, and the step obliges. For the 2R arm reaching for $(0.42, -0.18)$ from $\theta_2 = 10^{-4}$, the first step is **13 163 rad**.

The linear model is not wrong. The tip really would move that way for an infinitesimal step. But no step is infinitesimal: a robot joint has a speed limit, and Newton's next linearisation will be somewhere else entirely.

---

## 2. Damped least squares

Ask for something more modest. Instead of solving $J\Delta q = e$ exactly, minimise the error **plus** a penalty on the size of the step:

$$
\min_{\Delta q}\ \lvert J\Delta q - e\rvert^2 + \lambda^2 \lvert\Delta q\rvert^2 .
$$

Setting the gradient to zero gives $(J^\top J + \lambda^2 I)\Delta q = J^\top e$, and the same step can be written with the smaller $m \times m$ matrix (exercise 1):

$$
\boxed{\ \Delta q = J^\top \big(J J^\top + \lambda^2 I\big)^{-1} e\ }
$$

This is the **damped least-squares** (DLS) step, also called Levenberg–Marquardt. The matrix $JJ^\top + \lambda^2 I$ is always invertible for $\lambda > 0$, whatever the arm's configuration. With $\lambda = 0$ it is the pseudo-inverse step again.

**What it does to each direction.** In terms of the SVD,

$$
\Delta q = \sum_i \frac{\sigma_i}{\sigma_i^2 + \lambda^2}\,(u_i^\top e)\, v_i .
$$

The factor $1/\sigma$ becomes $\sigma/(\sigma^2 + \lambda^2)$ (exercise 2). For $\sigma \gg \lambda$ the two are the same. For $\sigma \ll \lambda$ the damped gain goes to **zero** instead of infinity: DLS gives up on directions the arm can barely move in. Between them the gain peaks at $\sigma = \lambda$, at $1/(2\lambda)$. With $\lambda = 0.05$:

| $\sigma$ | 1 | 0.1 | 0.05 | 0.01 | 0.001 | 0 |
|---|---|---|---|---|---|---|
| Pseudo-inverse $1/\sigma$ | 1 | 10 | 20 | 100 | 1000 | $\infty$ |
| Damped $\sigma/(\sigma^2+\lambda^2)$ | 0.998 | 8.0 | 10 | 3.8 | 0.40 | 0 |

That peak bounds the step: $\lvert\Delta q\rvert \le \lvert e\rvert / (2\lambda)$, whatever the configuration. The 2R arm near straight, with $\lambda = 0.05$:

| $\theta_2$ at the start | $\sigma_{\min}(J)$ | Pseudo-inverse $\lvert\Delta q\rvert$ | DLS $\lvert\Delta q\rvert$ | Bound $\lvert e\rvert/2\lambda$ |
|---|---|---|---|---|
| 0.5 rad | $7 \times 10^{-2}$ | 2.6 rad | 1.79 rad | 2.1 rad |
| 0.1 | $1.5 \times 10^{-2}$ | 13 rad | 1.04 rad | 1.9 rad |
| $10^{-2}$ | $1.5 \times 10^{-3}$ | 132 rad | 0.11 rad | 1.9 rad |
| $10^{-4}$ | $1.5 \times 10^{-5}$ | 13 163 rad | 0.003 rad | 1.9 rad |

> **Example.** From that last start the pseudo-inverse does reach the target, after 9 steps, at $\theta_1 = -316\,144^\circ$: the elbow-down answer plus 878 full turns. A real arm would have hit a joint limit, a speed limit and probably the table on the way.

---

## 3. Choosing λ

Damping is a trade-off. It also slows convergence where nothing was wrong, because the bias towards small steps never goes away. The 2R arm from $(-40^\circ, 60^\circ)$ to $(0.42, -0.18)$, error below $10^{-10}$ m (exercise 4):

| $\lambda$ | 0 (Newton) | 0.01 | 0.05 | 0.1 | 0.2 |
|---|---|---|---|---|---|
| Steps | 4 | 5 | 8 | 13 | 30 |

All five reach the same answer, but the larger $\lambda$, the closer to linear the convergence. In resolved-rate control, where the controller runs one step per cycle along a path (Section 6), the same bias shows up as a **tracking error** that never quite goes to zero.

**Adaptive damping.** The cure is to damp only where it is needed. Watch the smallest singular value and switch damping on when it falls below a threshold $\varepsilon$ (exercise 3):

$$
\lambda^2 = \begin{cases} 0 & \sigma_{\min} \ge \varepsilon \\[2pt] \big(1 - (\sigma_{\min}/\varepsilon)^2\big)\,\lambda_{\max}^2 & \sigma_{\min} < \varepsilon \end{cases}
$$

Far from singularities this is Newton, with its quadratic convergence. Near one, $\lambda$ rises smoothly to $\lambda_{\max}$.

**Out of reach.** For a target beyond reach there is no solution, only a closest point: the arm stretched straight towards the target. What DLS does there depends on $\lambda$. For the 2R arm and $(0.8, 0)$, which is at best 0.150 m away:

- $\lambda = 0.05$: the error still chatters between 0.154 and 0.249 m after 100 steps. The stretched arm is singular, and with light damping each step overshoots.
- $\lambda = 0.1$ or more: it settles at 0.150 m and stays there.

Newton, with no damping at all, wandered between 0.155 and 1.4 m. Damping can't create a solution, but it makes the arm do the sensible thing: point at the target and wait.

**Singularities are sticky.** Damping has a price at the singularity itself. Started at $\theta_2 = 10^{-4}$, DLS with $\lambda = 0.05$ takes steps of 0.003 rad, and the error stays at 0.193 m for four steps before the elbow has bent enough for the reaching direction to come back. The arm crawls out. Section 6 shows the same effect on the seven-joint arm, and how big it gets.

<!-- tool: tool.html height=760 -->
> **Interactive:** [Open the Redundancy Lab](tool.html) (works on the course website). **Damping**: drag the target past the 2R arm's reach and change λ. Watch the gain curve, the step and the joint speed, with adaptive damping on or off. **Null space**: hold a 4R arm's tip still and slide along its self-motion, or give it a secondary task, avoiding its joint limits or a draggable obstacle. **Joint limits**: drag a target behind the shoulder and compare ignoring the limits, clamping, the null-space push and clamp-and-lock.

---

## 4. Redundancy: the null space

A 4R planar arm reaching a point has a $2 \times 4$ Jacobian: two task coordinates and four joints. Two directions of joint motion move the tip; the other two, the **null space**, don't move it at all. The projector onto them is (exercise 5)

$$
\boxed{\ N = I - J^+ J\ }
$$

It is symmetric, $N^2 = N$ (projecting twice changes nothing), $JN = 0$ (nothing projected moves the tip), and its trace is the null space's dimension, $n - m$. Any joint motion $z$ can be split into a part the task sees and a part it doesn't, $z = J^+Jz + Nz$.

> **Example.** The 3R arm of Lesson 3.2 (0.4, 0.3, 0.2 m) at $(20^\circ, 40^\circ, -30^\circ)$ has a one-dimensional null space along $(-0.31, 0.17, 0.94)$. Its projector is that direction's outer product, $N = nn^\top$, and $N_{33} = 0.88$: joint 3 does most of the self-motion.

**Self-motion.** Move only along the null space and the tip stays put while the arm reconfigures (exercise 9). Because $N$ is only exact to first order, each small null-space step is followed by one Newton correction back onto the original tip position. The 4R arm (0.3, 0.25, 0.2, 0.15 m) from $(10^\circ, 30^\circ, 30^\circ, 30^\circ)$ makes 200 steps of 0.02 rad, which sends joint 1 from $10^\circ$ to $93^\circ$, and its tip stays within $3 \times 10^{-9}$ m. A 2R arm reaching a point has no null space, and can't move at all without moving its tip.

**Secondary tasks.** Since null-space motion is invisible to the task, any wish can be added to the IK step for free (exercise 7):

$$
\boxed{\ \Delta q = J^{\sharp} e + N z\ }
$$

where $J^\sharp$ is the pseudo-inverse or the damped version. The primary task (reach the target) is solved first, and $z$ is pursued only as far as it doesn't disturb it. A common choice is to move downhill on a cost $H(q)$: $z = -k\,\nabla H$. This is **gradient projection**, and $H$ can be anything that is differentiable: distance to an obstacle, manipulability, distance from a comfortable posture, or how close the joints are to their limits.

---

## 5. Joint limits

Every real joint has a range: $\pm 100^\circ$ for the 4R arm's last three joints, $\pm 150^\circ$ for the first. IK that ignores them returns answers the arm can't reach. Behind the shoulder, at $(-0.35, 0.15)$, plain pseudo-inverse IK from $(10^\circ, 30^\circ, 30^\circ, 30^\circ)$ finds

$$
q = (-121^\circ, 228^\circ, -23^\circ, 109^\circ),
$$

which puts the tip on the target and two joints past their limits. There are three standard ways to keep within them.

**1. Clamp.** After each step, set any joint that went past a limit back to the limit. Simple, and it does respect the limits, but the step was computed as if every joint could move. Clamped joints spoil the step for the others, and the iteration can stall with the arm pressed against a limit, short of the target.

**2. Push away in the null space.** Use the secondary task of Section 4 with a cost that grows towards the limits (exercise 6):

$$
H(q) = \tfrac12 \sum_i \left(\frac{q_i - c_i}{q_{i,\max} - q_{i,\min}}\right)^2, \qquad \nabla H = \frac{q - c}{(q_{\max} - q_{\min})^2},
$$

where $c_i$ is the middle of joint $i$'s range. Dividing by the range squared treats a short-range joint as more urgent. This keeps joints centred when there's freedom to do it, but it is a **soft** constraint: if the target needs a joint at its limit, the push can't stop it going past.

**3. Clamp and lock.** Solve, and if any joint would overshoot, move it exactly to its limit and **remove it** from the problem: solve again with the remaining columns of $J$, for the error left after the locked joints' motion. Repeat until no free joint overshoots (exercise 8). Combined with the null-space push, the free joints keep their distance from the limits, and the locked ones hold the line. The step also needs a length limit: clamping the error to a few centimetres stops one huge early step from slamming every joint into a limit at once.

On the behind-the-shoulder target, clamp-and-lock with the push reaches $(69.8^\circ, 82.1^\circ, 63.7^\circ, 26.4^\circ)$ in 103 steps, all within the limits. Without the push it needs 22 steps but ends at $(61.2^\circ, 95.4^\circ, 49.8^\circ, 28.7^\circ)$, with joint 2 within $5^\circ$ of its limit.

This is still a local method. From one fixed start, about 1 random target in 150 jams against a limit where a different arrangement of the arm would have worked. A planner or a few restarts handle those.

---

## 6. A seven-joint arm

The simulation's arm has seven revolute joints: a spherical shoulder (joints 1–3, axes meeting at 0.36 m), an elbow (joint 4, 0.42 m further), a spherical wrist (joints 5–7, 0.40 m further) and a 0.126 m tool. Fully stretched it reaches 0.946 m from the shoulder. Its limits are $\pm 170^\circ$ and $\pm 120^\circ$ in turn, $\pm 175^\circ$ for the last joint. Six joints would be enough to place the tool; the seventh is spare.

**Driving past the edge.** Resolved-rate control of the tool position, $\dot q = J^\sharp(\dot p_d + k_p e)$ at 500 Hz, along a path that runs out from 0.62 m to 0.99 m from the shoulder, 44 mm out of reach, and back in 4 s:

| Controller | Peak joint speed | Max error, way out | At the far end | Max error, way back |
|---|---|---|---|---|
| Pseudo-inverse | 33 651 °/s | 0.05 mm | 51.5 mm, thrashing | 2.5 mm |
| DLS, $\lambda = 0.04$ | 299 °/s | 1.6 mm | 44.0 mm | 15 mm |
| Adaptive DLS | 682 °/s | 0.05 mm | 44.0 mm | 37 mm |

The errors "way out" and "way back" are measured only while the target is at least 2 cm inside the reach. Here is what the table shows:

- The pseudo-inverse is perfect inside and violent at the edge. Ten thousand degrees per second is not a speed any motor makes. A real controller would fault.
- Both damped controllers keep the speeds plausible. Out of reach, both sit at exactly the best possible error, 44.0 mm, stretched towards the target.
- Fixed damping pays a small tracking error everywhere. Adaptive damping tracks like the pseudo-inverse until the singularity is near.
- On the way back, the damped arms are **stuck** in the singularity for a moment (Section 3): a straight arm can't start to fold from a radial error alone. Adaptive damping, which is heavier right at the singularity, lags the most.

Industrial controllers deal with this by never letting the arm get fully straight. Common ways are a reach margin, or a null-space term that keeps the elbow bent.

**Random poses against the limits.** Pose IK (Lesson 3.2's body twist error, DLS with $\lambda = 0.01$ and a clamped error) for 300 random tool poses, every one reachable within the limits, all solved from the same ready configuration:

| Method | Reached | Reached within the limits | Median steps | Median margin |
|---|---|---|---|---|
| Ignore the limits | 99.0 % | 75.3 % | 25 | 0.090 |
| Clamp after each step | 88.7 % | 88.7 % | 28 | 0.080 |
| Null-space push only | 98.7 % | 83.0 % | 93 | 0.104 |
| Clamp and lock | 92.7 % | 92.7 % | 27 | 0.078 |
| Lock + null-space push | 93.0 % | 93.0 % | 91 | 0.093 |

The margin is the distance from the nearest limit as a fraction of that joint's range; 0.5 would be dead centre. Ignoring the limits gives answers a quarter of the time that the arm can't use. Clamping keeps within the limits but stalls on 11 % of the poses. The push alone lowers the violations without removing them, as soft constraints do. Locking reaches the most poses, and adding the push keeps the joints further from their limits for the next move. The push costs iterations, because the arm keeps reconfiguring as it converges.

**Self-motion.** With the tool held at the ready pose (pointing straight down at $(0.547, 0, 0.321)$ m), the arm moves along its one-dimensional null space. The elbow **swivels** round the line from shoulder to wrist, through $244^\circ$, until joint 6 reaches its limit at either end. The tool doesn't move: its drift over the whole sweep is $7 \times 10^{-13}$ mm. Joint 4, the elbow, doesn't move either. Its angle is fixed by the shoulder–wrist distance, which the tool pose fixes. The other six share the swivel.

This swivel angle (also called the arm angle) is what a seven-joint arm's controller exposes as an extra parameter. An operator, or the null-space term, uses it to keep the elbow away from a person, a fixture or a joint limit while the tool carries on.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| $\lambda$ in the wrong units, or not squared | No visible effect, or crawling convergence everywhere | $JJ^\top + \lambda^2 I$; $\lambda$ has the units of $J$ (m/rad for position) |
| Large fixed $\lambda$ everywhere | Slow convergence, a permanent tracking error | Adaptive damping, $\lambda = 0$ away from singularities |
| Small $\lambda$ for an out-of-reach target | The arm chatters at full stretch | More damping near $\sigma_{\min} \to 0$, or clamp the error |
| Projector built from a damped inverse | The secondary task moves the tip | $N = I - J^+J$ with the true pseudo-inverse |
| Null-space gain too high | Converges slowly, or the tip wobbles | $N$ is first-order: keep $k\lvert\nabla H\rvert$ small, correct the tip every step |
| Clamping without locking | The arm stalls against a limit, short of a reachable target | Remove locked joints and re-solve with the rest |
| Unlimited step sizes with limits | Every joint slams into a limit on step 1 | Clamp the error to a few cm (or a few degrees) per step |
| Treating the null-space push as a hard limit | Rare but real limit violations | Lock joints at the limit; use the push to stay clear of it |

---

## Check your understanding

<details>
<summary>1. Show that the damped step can never be longer than |e|/(2λ).</summary>

Along singular direction $i$ the step's component is $\frac{\sigma_i}{\sigma_i^2 + \lambda^2}(u_i^\top e)$. The function $\sigma/(\sigma^2 + \lambda^2)$ peaks at $\sigma = \lambda$ with value $1/(2\lambda)$. So every component is at most $\lvert u_i^\top e\rvert/(2\lambda)$, and since the $v_i$ are orthonormal and the $u_i^\top e$ are the components of $e$, $\lvert\Delta q\rvert \le \lvert e\rvert/(2\lambda)$.

</details>

<details>
<summary>2. Why does DLS converge more slowly than Newton even far from a singularity, and how does adaptive damping avoid that?</summary>

With $\lambda > 0$ every gain is $\sigma/(\sigma^2 + \lambda^2) < 1/\sigma$, so every step falls a little short, and the error shrinks by a fixed fraction instead of being squared. Convergence becomes linear. Adaptive damping sets $\lambda = 0$ while $\sigma_{\min}$ is above a threshold, which gives back exact Newton steps and quadratic convergence.

</details>

<details>
<summary>3. A 7-joint arm tracks a 6-D tool pose. What is the dimension of its null space, and what physical motion is it?</summary>

$7 - 6 = 1$, as long as $J$ has full rank. It is the elbow swivelling round the shoulder–wrist line with the tool held still. The elbow joint itself doesn't move during it.

</details>

<details>
<summary>4. Why is N = I − J⁺J built with the pseudo-inverse and not the damped inverse?</summary>

$J^+J$ is the exact projector onto the row space of $J$, so $JN = 0$ exactly and null-space motion can't move the tip. The damped version $J^\top(JJ^\top + \lambda^2 I)^{-1}J$ isn't a projector, so $I$ minus it leaks into the task directions, and the secondary task disturbs the tip.

</details>

<details>
<summary>5. The null-space push keeps joints away from their limits. Why isn't it enough on its own?</summary>

It acts only within the null space, after the primary task has been satisfied. If the target can only be reached with a joint at or past its limit, the task takes priority and the push can't prevent it. In the simulation it reached 98.7 % of the poses, but 15.7 % of all poses ended outside the limits. A hard method, clamp-and-lock, is needed to guarantee them.

</details>

---

## Your turn

### 1. Run the simulation
The simulation drives a seven-joint arm past the edge of its workspace with three controllers, solves 300 random poses with five ways of handling joint limits, and swings the elbow with the tool held still.

```bash
python modules/03-inverse-kinematics/03-damped-least-squares/sim/seven_dof_limits_sim.py
```

Predict **before** you run it: which joint moves the least while the elbow swivels? How fast does the pseudo-inverse want the joints to go at the edge of the workspace? Then experiment:

```bash
# more poses, a different random draw
python modules/03-inverse-kinematics/03-damped-least-squares/sim/seven_dof_limits_sim.py --poses 1000 --seed 5

# save the animation
python modules/03-inverse-kinematics/03-damped-least-squares/sim/seven_dof_limits_sim.py --save seven_dof.gif

# just the numbers
python modules/03-inverse-kinematics/03-damped-least-squares/sim/seven_dof_limits_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/03-inverse-kinematics/03-damped-least-squares
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `dls_step` | The damped least-squares step |
| 2 | `damped_gains` | What damping does to each singular value |
| 3 | `adaptive_damping` | Damping only near a singularity |
| 4 | `ik_dls` | IK by damped least squares |
| 5 | `nullspace_projector` | $N = I - J^+J$ |
| 6 | `joint_limit_gradient` | A cost that grows towards the limits |
| 7 | `redundant_step` | Primary task plus a null-space secondary task |
| 8 | `ik_with_limits` | Clamp-and-lock with a null-space push |
| 9 | `self_motion` | Moving the joints without moving the tip |

The planar arm's FK and Jacobian from Lesson 3.2 are given at the top of the file. Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- S. R. Buss, "Introduction to inverse kinematics with Jacobian transpose, pseudoinverse and damped least squares methods", technical report, UC San Diego, 2004. Damping, error clamping and how to choose λ.
- C. W. Wampler, "Manipulator inverse kinematic solutions based on vector formulations and damped least-squares methods", *IEEE Transactions on Systems, Man, and Cybernetics*, 1986. The original DLS paper for robot arms.
- A. A. Maciejewski and C. A. Klein, "Obstacle avoidance for kinematically redundant manipulators in dynamically varying environments", *International Journal of Robotics Research*, 1985. Null-space secondary tasks.
- B. Siciliano, L. Sciavicco, L. Villani and G. Oriolo, *Robotics: Modelling, Planning and Control*, Section 3.5 (redundancy and kinematic singularities) and Section 3.7 (inverse kinematics algorithms).
- K. M. Lynch and F. C. Park, *Modern Robotics*, Section 6.3 (inverse velocity kinematics and redundancy). Free online.

**Previous:** [3.2 Newton–Raphson and the Jacobian pseudo-inverse](../02-newton-raphson/) · **Next:** [4.1 The manipulator Jacobian](../../04-velocity-kinematics/01-manipulator-jacobian/)
