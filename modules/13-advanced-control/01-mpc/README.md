# 13.1 Model Predictive Control

Lesson 6.2 balanced a cart-pole with LQR: a fixed gain $K$, optimal for a quadratic cost, computed once. Real machines have limits that LQR never sees. A motor can only push so hard, a track is only so long, and a mobile robot must not drive into things. Clipping LQR's output handles the first kind of limit, roughly. It does nothing for the others, because they constrain where the system goes, not what you command.

**Model Predictive Control** (MPC) puts the limits into the optimization. At every sample it uses the model to predict the next few seconds, chooses the inputs that minimize the cost **while respecting every constraint over that horizon**, applies only the first input, and then starts again from the new measurement. This lesson builds MPC on the cart-pole of 6.2 and then on a wheeled robot among obstacles.

> **Learning objectives.** By the end of this lesson you can:
> - explain the receding-horizon principle, and write the MPC problem as a quadratic program (QP)
> - show that unconstrained MPC with LQR's terminal cost *is* LQR, and why a short horizon without it can be unstable
> - solve the QP by accelerated projected gradient, ADMM or an interior-point method, and see why conditioning matters
> - use pre-stabilized predictions to keep the QP well conditioned for an unstable plant
> - handle input and state constraints, and soften constraints that a disturbance can force you to break
> - apply MPC to a nonlinear robot by linearizing along the last plan, with obstacles as half-planes

---

## 1. The receding horizon

Take a discrete-time model $x_{k+1} = A x_k + B u_k$ (Lesson 6.2 shows how to get it from a continuous one) and a horizon of $N$ steps. At every sample:

1. measure the state $x_0$;
2. find the inputs $u_0, \dots, u_{N-1}$ that minimize
$$
J = \sum_{k=0}^{N-1} \bigl( x_k^\top Q x_k + u_k^\top R u_k \bigr) + x_N^\top P x_N
$$
subject to the model and to the constraints, for example $|u_k| \le u_{\max}$ and $|x_{1,k}| \le x_{\max}$;
3. apply $u_0$ only, and throw the rest of the plan away.

Throwing the plan away looks wasteful, but it is what makes MPC a feedback controller. The next measurement includes every disturbance and modelling error since the last one, and the new plan starts from it. The horizon slides forward with time, hence **receding horizon**. $P$ is the **terminal cost**: it stands for everything after the horizon.

## 2. The prediction and the QP

Stack the decisions $U = (u_0, \dots, u_{N-1})$ and the predicted states $X = (x_1, \dots, x_N)$. Each predicted state is linear in $x_0$ and $U$:

$$
X = \Phi x_0 + \Gamma U, \qquad
\Phi = \begin{bmatrix} A \\ A^2 \\ \vdots \\ A^N \end{bmatrix}, \qquad
\Gamma = \begin{bmatrix} B & & & \\ AB & B & & \\ \vdots & & \ddots & \\ A^{N-1}B & \cdots & AB & B \end{bmatrix}.
$$

With $\bar Q = \mathrm{blockdiag}(Q, \dots, Q, P)$ and $\bar R = \mathrm{blockdiag}(R, \dots, R)$, the cost becomes a quadratic in $U$:

$$
J = \tfrac12 U^\top H U + (F x_0)^\top U + \text{const}, \qquad H = 2(\Gamma^\top \bar Q\, \Gamma + \bar R), \qquad F = 2\,\Gamma^\top \bar Q\, \Phi.
$$

The constraints are linear in $U$ too. An input bound is a bound on $U$ itself. A state bound $x_{\min} \le C x_k \le x_{\max}$ becomes $x_{\min} - C\Phi_k x_0 \le C\Gamma_k U \le x_{\max} - C\Phi_k x_0$: the free response $\Phi x_0$ shifts the limits. So MPC is a **quadratic program** to solve every sample:

$$
\min_U\ \tfrac12 U^\top H U + f^\top U \quad \text{subject to} \quad l \le G U \le h.
$$

**Without constraints** the answer is $U^\star = -H^{-1}F x_0$, which is linear in $x_0$, so MPC is a fixed gain. Which gain? The simulation uses the cart-pole of 6.2 ($Q = \mathrm{diag}(1, 0, 10, 0)$, $R = 0.1$) sampled every 50 ms:

| Horizon | With $P$ = LQR's: $\lVert K_\text{mpc} - K_\text{lqr} \rVert / \lVert K_\text{lqr} \rVert$ | With $P = Q$: the same | With $P = Q$: closed-loop $\max\lvert\lambda\rvert$ |
|---|---|---|---|
| 1 | 0 | 0.993 | 1.270, unstable |
| 3 | $9 \times 10^{-11}$ | 0.922 | 1.225, unstable |
| 5 | $2 \times 10^{-10}$ | 0.748 | 1.103, unstable |
| 10 | $2 \times 10^{-10}$ | 0.347 | 1.019, unstable |
| 20 | $3 \times 10^{-10}$ | 0.238 | 0.990 |
| 40 | $1 \times 10^{-8}$ | 0.013 | 0.953 |

With LQR's Riccati matrix as the terminal cost, **every** horizon gives exactly the LQR gain, even $N = 1$. That is Bellman's principle: $x_N^\top P x_N$ is already the optimal cost-to-go from $x_N$, so optimizing the first $N$ steps and adding it gives the infinite-horizon answer. The Riccati recursion of 6.2, run backwards for $N$ steps from $P$, computes the same gains by dynamic programming (exercise 4).

Leave the terminal cost out ($P = Q$), and a short horizon is **unstable**. Within a quarter of a second the falling pole hardly costs anything, so the plan doesn't fight it hard enough. The horizon has to be about a second before the loop is stable. A terminal cost is not a detail.

## 3. Solving the QP, and why conditioning matters

Three ways to solve the QP, each an exercise:

- **Projected gradient, accelerated (FISTA).** Step down the gradient $HU + f$ by $1/L$ ($L$ the largest eigenvalue of $H$), clip back into the box, and extrapolate with Nesterov's momentum. Simple, but it handles only box constraints, and the number of steps grows with the condition number of $H$.
- **ADMM**, the method of the OSQP solver. Split the constraint $l \le GU \le h$ into a copy $w = GU$, alternate a linear solve for $U$ (one factorization, reused every iteration) with a clip of $w$, and update the multipliers. It handles any linear constraints and warm-starts well.
- **Interior point.** Newton steps on the optimality conditions with a barrier keeping the iterates inside the constraints. It takes 10–20 iterations almost regardless of the problem, at the price of a new factorization each one.

The cart-pole is unstable: one sample multiplies the unstable mode by 1.27. Predictions over $N$ steps grow like $1.27^N$, and $H$ inherits the spread. For the pole 20° over with a ±5 N limit:

| Horizon | cond($H$), condensed | cond($H$), pre-stabilized | Accelerated gradient | ADMM, condensed | Interior point, pre-stabilized |
|---|---|---|---|---|---|
| 10 | $3.0 \times 10^2$ | 1.0 | 1201 it, error $2 \times 10^{-6}$ N | 150 it, $7 \times 10^{-6}$ N | 10 it, 1.3 ms |
| 30 | $5.6 \times 10^6$ | 1.0 | gave up at 20 000, error 0.07 N | 250 it, $2 \times 10^{-9}$ N | 10 it, 1.5 ms |
| 60 | $1.2 \times 10^{13}$ | 1.0 | gave up, error 4.7 N | gave up, error 0.007 N | 10 it, 2.2 ms |

The fix is to predict on a stable system. Write the input as LQR plus a correction, $u_k = -K x_k + c_k$, and decide the corrections $c_k$ instead. The predictions now run on $A - BK$, whose eigenvalues are inside the unit circle. With $K$ and $P$ from LQR, something nice happens: the cost becomes

$$
J = x_0^\top P x_0 + \sum_{k=0}^{N-1} c_k^\top (R + B^\top P B)\, c_k,
$$

so $H = 2(R + B^\top P B)\,I$, perfectly conditioned, and $f = 0$. The unconstrained answer is $c = 0$, plain LQR. **MPC becomes LQR plus the smallest correction that satisfies the constraints.** The constraints on $u_k = -Kx_k + c_k$ are no longer a simple box in $c$, so this form needs a general QP solver; the rest of the simulation uses the interior-point method on it.

A real controller also **warm-starts**: the plan from the last sample, shifted one step, is nearly right for this one. Exercise 6 checks that ADMM, started from the answer, stops almost at once.

## 4. Input constraints: MPC against clipping

With only a force limit, LQR has an obvious fix: compute $u = -Kx$ and clip it. On the nonlinear cart-pole, the largest starting tilt each controller recovers from:

| Force limit | LQR, clipped | MPC, $N = 30$ | Tilt where full force can't even stop the fall |
|---|---|---|---|
| ±5 N | 20.0° | 20.6° | 23.0° |
| ±10 N | 35.6° | 35.6° | 40.3° |
| ±20 N | 51.2° | 51.2° | 59.5° |

They are nearly the same. The last column is a physical bound: past that tilt, pushing as hard as possible still can't stop the pole from falling further. Both controllers fall a few degrees short of it, because stopping the fall is not enough: the cart, by then moving fast, must also be brought back without letting the pole go again. For this system, saturating LQR is already a decent answer to a force limit. That isn't always true (with several inputs, clipping each one can point the total effort in the wrong direction), but it shows that MPC's real advantage lies elsewhere.

## 5. State constraints: what clipping can't express

Now shorten the track to 40 cm ($|x| \le 0.2$ m) with ±10 N. The track is a limit on the **state**. No clipping of the force can respect it, because the force that would keep the cart inside depends on where the cart will be in a second.

| Start | Controller | Cart travel | Peak force | Recovers |
|---|---|---|---|---|
| 6° | LQR, clipped | 0.181 m | 3.5 N | yes |
| 6° | LQR retuned ($Q_x = 30$), clipped | 0.122 m | 5.5 N | yes |
| 6° | MPC, track limit | 0.181 m | 3.5 N | yes |
| 10° | LQR, clipped | **0.305 m** | 5.9 N | yes, off the track |
| 10° | LQR retuned, clipped | **0.207 m** | 9.2 N | yes, off the track |
| 10° | MPC, track limit | 0.200 m | 8.4 N | yes |
| 12° | LQR, clipped | **0.369 m** | 7.1 N | yes, off the track |
| 12° | LQR retuned, clipped | **0.257 m** | 10.0 N | yes, off the track |
| 12° | MPC, track limit | 0.200 m | 10.0 N | yes |
| 14° | MPC, track limit | 0.269 m | 10.0 N | **no**: no plan exists |

LQR trades force for travel the same way at every tilt. At 6° the track is far away, the constraint is inactive, and MPC does exactly what LQR does. At 10° and 12° MPC sees the end of the track coming and pushes harder, only as much as it must, so it stops at 0.200 m. Retuning LQR to travel less makes it harsher at every tilt, and it still leaves the track. At 14° no plan stays on the track: the QP has no solution, and MPC, left following its last plan, drops the pole. A constraint that can't be met is a real possibility, and section 7 deals with it.

Each MPC step took about 1 ms in plain NumPy, against a 50 ms sample period.

## 6. Horizon, terminal cost and feasibility

The horizon must be long enough to see a problem in time to act on it. For the 12° start on the 40 cm track:

| Horizon | $P$ = LQR's: travel | Recovers | $P = Q$: travel | Recovers |
|---|---|---|---|---|
| 5 (0.25 s) | 0.210 m | no | 0.208 m | no |
| 10 (0.5 s) | 0.209 m | no | 0.207 m | no |
| 20 (1 s) | 0.200 m | yes | 0.296 m | no |
| 40 (2 s) | 0.200 m | yes | 0.200 m | yes |

With a short horizon every QP has a solution, and the pole falls anyway. The plan pins the cart at the end of the track; the consequence, the pole falling, comes after the horizon ends, where the plan doesn't look. A problem that is **feasible now** can lead to a state where nothing is feasible later. MPC theory closes this gap with three ingredients: a terminal cost (LQR's $P$), a **terminal constraint set** (states from which LQR itself respects every constraint), and a horizon long enough to reach that set. Together they guarantee **recursive feasibility** (a solvable problem now means a solvable problem next step) and stability. In practice, a terminal cost and a generous horizon get most of the way; here, LQR's terminal cost halves the horizon needed.

## 7. Soft constraints

Some constraints are physics: the motor can't exceed ±10 N whatever the controller wants. Others are wishes that a disturbance can override. Balance the cart at $x = 0.3$ m on a 1 m track, and at $t = 1$ s shove it towards the end:

| Shove | Constraint | Steps with no plan | Worst $\lvert x \rvert$ | Past the end | Recovers |
|---|---|---|---|---|---|
| 2.0 m/s | hard | 0 | 0.500 m | 0 | yes |
| 2.0 m/s | soft | 0 | 0.501 m | 1 mm | yes |
| 2.2 m/s | hard | 20 | 0.600 m | 100 mm | **no** |
| 2.2 m/s | soft | 0 | 0.517 m | 17 mm | yes |
| 2.4 m/s | hard | 19 | 0.641 m | 141 mm | **no** |
| 2.4 m/s | soft | 0 | 0.565 m | 65 mm | yes |

After a big enough shove, no plan keeps the cart on the track. The hard-constrained QP has no solution, the controller has no command, and here (following its last plan) it loses the pole. A **soft constraint** adds a slack variable $s_k \ge 0$ to each bound, $|x_k| \le x_{\max} + s_k$, and charges for it in the cost, $w_1 s_k + w_2 s_k^2$. A plan always exists. When the hard problem is feasible the slack stays at zero, provided the linear weight $w_1$ is larger than the constraint's Lagrange multiplier (an **exact penalty**). When it isn't, the controller breaks the constraint as little as it can and recovers. Constraints that the world can push you across must be soft. Input limits, which no disturbance can break, can stay hard.

## 8. Nonlinear MPC: a robot among obstacles

A wheeled robot (the unicycle model of Lesson 8.1) has state $(x, y, \theta)$, inputs $(v, \omega)$, and nonlinear dynamics: $x_{k+1} = x_k + \Delta t\, v_k \cos\theta_k$, and so on. MPC needs linear predictions, so **linearize along a guessed trajectory**: the last plan, shifted one step. At each guessed point $(\bar x_k, \bar u_k)$,

$$
\begin{aligned}
x_{k+1} &\approx A_k x_k + B_k u_k + c_k, \qquad A_k = \frac{\partial f}{\partial x}, \quad B_k = \frac{\partial f}{\partial u}, \\
c_k &= f(\bar x_k, \bar u_k) - A_k \bar x_k - B_k \bar u_k,
\end{aligned}
$$

and chain these time-varying models into $X = \Phi x_0 + \Gamma U + w$ (exercises 9 and 10). One QP per sample, with the model re-linearized each time, is the **real-time iteration** scheme of nonlinear MPC.

"Stay outside the circle" is not a linear constraint. Near a guessed position $\bar p_k$, replace it by the **half-plane** on the robot's side of the tangent: $a^\top p_k \ge a^\top c + r$, with $a$ the unit vector from the centre $c$ towards $\bar p_k$ (exercise 11). The robot (radius 0.25 m) follows the $x$ axis at 1 m/s past two obstacles, the first right on its path, with $N = 20$ (2 s), $0 \le v \le 1.5$ m/s and $|\omega| \le 1.2$ rad/s:

| Version | Closest clearance | Widest swerve | Steps with no plan | Reached the end |
|---|---|---|---|---|
| Tracking only (no obstacle constraints) | **−850 mm** | 0 | 0 | yes, through the obstacle |
| Tangent half-planes, hard | +50 mm | 0 | 0 | **no**: waits in front |
| Sideways rule, hard | +50 mm | 0.01 m | 103 | **no**: stalls |
| Sideways rule, soft | +50 mm | 0.90 m | 0 | yes |

(The clearance is measured from the robot's edge; the half-planes keep 5 cm extra.) Three lessons sit in this table:

- **A half-plane is only as good as its guess.** The first plan runs straight through the obstacle, so the tangent half-plane faces the robot head-on. The best plan that respects it is to wait, and the robot stops in front of the obstacle forever. A guess that runs through the circle needs a half-plane facing **sideways**, across the direction of travel, on the side the guess already leans to.
- **One infeasible step can be fatal.** Facing sideways points the way round, but while the robot is still close, a hard sideways constraint can be impossible to satisfy in time. The robot brakes (the safe fallback). Then the guess is a robot at rest, and there the linearized model can't see that turning and driving would get round, since $\partial x / \partial \theta = -\Delta t\, v \sin\theta = 0$ at $v = 0$. Every later problem is infeasible too.
- **Soft obstacle constraints** keep a plan available, and the robot swings round both obstacles with the full 5 cm margin. Each step takes about 3 ms in NumPy.

Production nonlinear MPC uses the same ingredients with better engineering: sparse QP formulations, exact Hessians, and solvers such as acados, CasADi with IPOPT, OSQP or qpOASES.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the MPC Lab](tool.html) (works on the course website). **Horizon**: a block on a rail driven to a target next to a wall, with the plan redrawn every step; change the horizon, the force and speed limits and the terminal cost, and step through the receding horizon. **Cart-pole**: clipped LQR and MPC side by side on a short track; set the tilt, the force limit and the track length, shove the carts, and switch the track constraint between hard and soft. **Obstacles**: a wheeled robot among obstacles you can drag, with its plan and half-planes; switch the sideways rule and soft constraints on and off.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Applying the whole planned sequence open loop | Drift; disturbances never corrected | Apply only $u_0$ and re-plan from the next measurement |
| A short horizon with no terminal cost | Unstable, or the constraint is hit too late | Use LQR's $P$ as the terminal cost; lengthen $N$ until the plan reaches a safe state |
| Condensing an unstable model over a long horizon | The solver stalls or returns wrong answers | Pre-stabilize ($u = -Kx + c$), or keep the states as variables (the sparse form) |
| Hard state constraints in a world with disturbances | Infeasible QPs, no command at the worst moment | Soften them with slack variables and an exact penalty; keep only physical input limits hard |
| No plan for a failed solve | Undefined behaviour | A safe fallback: the tail of the last plan, braking, or an LQR backup |
| Cold-starting and solving to full accuracy every step | Too slow for the sample rate | Warm-start from the shifted plan; a few iterations are often enough |
| Linearizing a nonlinear robot once, around the reference | Wrong predictions as soon as it deviates | Re-linearize along the last plan every step |
| Trusting that constraints hold because the model says so | Small violations on the real system | Leave a margin, or tighten the constraints (robust MPC) |

---

## Check your understanding

<details>
<summary>1. Why does unconstrained MPC with LQR's P as the terminal cost give exactly the LQR gain, even with N = 1?</summary>

$x^\top P x$ is the optimal infinite-horizon cost from $x$ (that is what the Riccati equation says). Minimizing $\sum_{k<N} (\ldots) + x_N^\top P x_N$ is therefore minimizing the whole infinite-horizon cost, split into the first $N$ steps and an exactly known remainder. By Bellman's principle of optimality its first move is the infinite-horizon optimal move, which is LQR's.

</details>

<details>
<summary>2. Why does clipped LQR do almost as well as MPC with a force limit, but not with a track limit?</summary>

A force limit constrains the input, which the controller sets directly; clipping gives a command that respects it, and for this single-input system the clipped command is close to what MPC would choose. A track limit constrains the state, which the controller can only influence through the dynamics, over time. Keeping the cart inside needs braking *before* the end is reached, so it needs prediction. Clipping a force can't express "don't be at 0.2 m in 0.4 s".

</details>

<details>
<summary>3. The cart-pole's unstable mode grows by 1.27 per sample. Roughly how badly conditioned is the condensed H at N = 30, and what does pre-stabilizing do?</summary>

The last predicted states depend on early inputs through $A^{29} B$, with entries growing like $1.27^{29} \approx 10^3$, and $H$ contains products of these, so its eigenvalues spread over roughly $10^6$ (the simulation measures $5.6 \times 10^6$). Gradient methods need iterations in proportion to it. Pre-stabilizing predicts on $A - BK$, whose eigenvalues are inside the unit circle, so nothing grows. With LQR's $K$ and $P$ the cost in the corrections is $\sum c_k^\top (R + B^\top P B) c_k$: $H$ is a multiple of the identity.

</details>

<details>
<summary>4. After a shove, the hard-constrained QP has no solution. What are the options, and why are soft constraints usually the answer?</summary>

The options: hold the last command, follow the tail of the last plan, switch to a backup controller, or brake; all are guesses made without the optimization. A soft constraint keeps the problem always solvable: the slack pays for any violation, so the controller breaks the constraint as little as possible and keeps balancing. With a linear penalty weight larger than the constraint's multiplier (an exact penalty), the soft problem gives the same answer as the hard one whenever the hard one is feasible.

</details>

<details>
<summary>5. Why must the unicycle be re-linearized along the last plan, and why could the hard-constrained version never restart once it stopped?</summary>

The model is only accurate near the trajectory it was linearized about. The robot swerves up to 0.9 m off the reference, so a model linearized around the reference would predict the wrong positions, and the obstacle half-planes would be built from the wrong guesses. Once stopped, the guess is a robot at rest, and there $\partial x_{k+1} / \partial \theta_k = -\Delta t\, v \sin\theta = 0$: the linear model says that turning can't change where the robot goes. So no plan can get round, every QP is infeasible, and the fallback keeps it stopped.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/13-advanced-control/01-mpc/sim/mpc_sim.py
```

It prints all seven acts (about ten seconds) and then animates:

- the cart-pole starting 12° over on the 40 cm track, under MPC (with its plan drawn faintly ahead) and under clipped LQR, which runs off the end
- the force each one uses, with the ±10 N limit
- the wheeled robot swinging round the obstacles, with its 2 s plan

Try:

```bash
# just the numbers
python modules/13-advanced-control/01-mpc/sim/mpc_sim.py --headless

# the obstacles moved
python modules/13-advanced-control/01-mpc/sim/mpc_sim.py --seed 2

# save the animation
python modules/13-advanced-control/01-mpc/sim/mpc_sim.py --save mpc.gif
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/13-advanced-control/01-mpc
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `prediction_matrices` | $X = \Phi x_0 + \Gamma U$ |
| 2 | `mpc_cost_matrices` | $H$ and $F$ |
| 3 | `unconstrained_mpc_gain` | MPC without constraints is a gain |
| 4 | `riccati_gains` | The same by dynamic programming |
| 5 | `box_qp` | Accelerated projected gradient |
| 6 | `qp_admm` | ADMM for general constraints |
| 7 | `state_constraints` | State limits as rows in $U$ |
| 8 | `mpc_step` | One full MPC solve |
| 9 | `unicycle_jacobians` | Linearizing along a trajectory |
| 10 | `ltv_prediction` | Time-varying predictions |
| 11 | `obstacle_halfplane` | A circle as a half-plane |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- J. B. Rawlings, D. Q. Mayne and M. M. Diehl, *Model Predictive Control: Theory, Computation, and Design*, 2nd ed., Nob Hill, 2017 (free online).
- D. Q. Mayne, J. B. Rawlings, C. V. Rao and P. O. M. Scokaert, "Constrained model predictive control: stability and optimality", *Automatica*, 36(6), 2000.
- F. Borrelli, A. Bemporad and M. Morari, *Predictive Control for Linear and Hybrid Systems*, Cambridge University Press, 2017.
- J. A. Rossiter, *Model-Based Predictive Control: A Practical Approach*, CRC Press, 2003 (the pre-stabilized "closed-loop paradigm").
- B. Stellato, G. Banjac, P. Goulart, A. Bemporad and S. Boyd, "OSQP: an operator splitting solver for quadratic programs", *Mathematical Programming Computation*, 12, 2020.
- M. Diehl, H. G. Bock and J. P. Schlöder, "A real-time iteration scheme for nonlinear optimization in optimal feedback control", *SIAM Journal on Control and Optimization*, 43(5), 2005.

**Previous:** [12.4 Depth sensing and point clouds](../../12-perception/04-depth-point-clouds/) · **Next:** [13.2 Reinforcement learning for robot control](../02-reinforcement-learning/)
