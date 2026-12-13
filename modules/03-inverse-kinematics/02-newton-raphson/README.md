# 3.2 Numerical IK: Newton–Raphson and the Jacobian pseudo-inverse

Lesson 3.1 solved the two-link arm with a formula. Formulas exist for a few more arms, such as the SCARA and six-axis arms with special geometry (three wrist axes meeting in a point, or, as on the six-axis arm of Lessons 2.3 and 2.4, three parallel axes), but only for their **datasheet** geometry. Lesson 2.4 calibrated the six-axis arm and found joint 3 tilted by $0.1^\circ$. On the calibrated model joints 2, 3 and 4 are no longer exactly parallel, and the closed-form solution no longer applies. An arm with seven joints, or an odd geometry, never had one.

What every arm does have is forward kinematics, and FK can be differentiated. That is enough. Start from a guess, ask which small joint motion would move the tool towards the target, take that step, and repeat. This is **Newton–Raphson**, the method inside nearly every robot controller's IK, and in this lesson it is built from scratch: the Jacobian, the pseudo-inverse, the pose error as a twist, and the ways it can fail.

> **Learning objectives.** By the end of this lesson you can:
> - compute a planar arm's Jacobian exactly, and check it with finite differences
> - solve IK by Newton–Raphson, and explain why it converges quadratically
> - use the SVD pseudo-inverse for redundant arms and near singularities
> - measure a pose error with the SE(3) logarithm and solve full-pose IK on a six-axis arm
> - predict which solution Newton will find, and recognise its failure modes

---

## 1. The idea: linearise and solve

Write forward kinematics as a function $x = f(q)$ from joint angles to the tool's position. IK asks for $q$ with $f(q) = x_d$. Near a guess $q_k$, $f$ is almost linear:

$$
f(q_k + \Delta q) \approx f(q_k) + J(q_k)\,\Delta q, \qquad J = \frac{\partial f}{\partial q}.
$$

Ask the linear model to hit the target, $f(q_k) + J\Delta q = x_d$, and solve for the step:

$$
\boxed{\ J(q_k)\,\Delta q = e_k, \quad e_k = x_d - f(q_k), \qquad q_{k+1} = q_k + \Delta q\ }
$$

The model is not exact, so $q_{k+1}$ misses a little. Repeat. In one dimension this is the Newton–Raphson method from calculus, $x_{k+1} = x_k - g(x_k)/g'(x_k)$, which follows the tangent line down to zero. Here the tangent line is a tangent *plane*, and dividing by $g'$ becomes solving with $J$.

---

## 2. The Jacobian of a planar arm

$J$ has one column per joint: how the tip moves when that joint turns at 1 rad/s and the others hold still. Turning joint $i$ swings everything beyond it rigidly about joint $i$. A point at offset $r$ from a rotation centre moves at velocity $\omega \times r$, which in the plane is $r$ turned by $90^\circ$. So with $r_i = (r_x, r_y)$ the vector from joint $i$ to the tip (exercise 2),

$$
\boxed{\ J_{:,i} = \begin{bmatrix} -r_{y} \\ \phantom{-}r_{x} \end{bmatrix}\ }, \qquad
J_{2R} = \begin{bmatrix} -l_1 s_1 - l_2 s_{12} & -l_2 s_{12} \\ \phantom{-}l_1 c_1 + l_2 c_{12} & \phantom{-}l_2 c_{12} \end{bmatrix}.
$$

> **Example.** The SCARA's 2R arm ($l_1 = 0.35$, $l_2 = 0.30$ m) at $q = (-40^\circ, 60^\circ)$ has its tip at $(0.550, -0.122)$ and
> $J = \begin{bmatrix} 0.122 & -0.103 \\ 0.550 & 0.282 \end{bmatrix}$ m/rad.
> The first column is the tip's position turned by $90^\circ$: joint 1 swings the tip around the base.

**Check it numerically.** For any FK, the central difference $\big(f(q + h e_i) - f(q - h e_i)\big)/2h$ approximates column $i$ with an error of order $h^2$ (exercise 3). Too large an $h$ and the curvature spoils it; too small and round-off does. For this arm the worst entry is off by $9 \times 10^{-6}$ at $h = 10^{-2}$, $4 \times 10^{-11}$ at $h = 10^{-6}$, and $3 \times 10^{-7}$ at $h = 10^{-10}$. A numerical Jacobian is slower and less accurate than the exact one, but it works for any arm and catches sign errors in hand-derived ones.

---

## 3. Newton–Raphson on the 2R arm

Lesson 3.1's part at $(0.42, -0.18)$, from the guess $(-40^\circ, 60^\circ)$ (exercise 5):

| Step | $\theta_1$ | $\theta_2$ | Error $\lvert e\rvert$ (m) |
|---|---|---|---|
| 0 | $-40.000^\circ$ | $60.000^\circ$ | $1.4 \times 10^{-1}$ |
| 1 | $-66.822^\circ$ | $100.618^\circ$ | $4.1 \times 10^{-2}$ |
| 2 | $-64.591^\circ$ | $91.380^\circ$ | $2.2 \times 10^{-3}$ |
| 3 | $-64.227^\circ$ | $91.011^\circ$ | $7.1 \times 10^{-6}$ |
| 4 | $-64.227^\circ$ | $91.010^\circ$ | $8.3 \times 10^{-11}$ |
| 5 | | | $6 \times 10^{-17}$ |

That's the elbow-down answer of Lesson 3.1, $(-64.227^\circ, 91.010^\circ)$, to the last digit.

**Quadratic convergence.** Look at the exponents: $-3$, $-6$, $-11$, then machine precision. The number of correct digits roughly **doubles** each step. The reason is in the linearisation: what it leaves out is of second order, so if the current error is $\varepsilon$, the next is about $C\varepsilon^2$. Writing $e_{k+1} \approx C e_k^p$, the order $p$ can be estimated from three consecutive errors (exercise 7): here $p = 2.37, 1.97, 1.97$. That speed only appears close to a solution. Far away, the linear model is poor and the first steps can go anywhere (Section 6).

**When to stop.** Stop when the error is below a tolerance (here $10^{-10}$ m, far below any arm's repeatability), and give up after a maximum number of steps. Newton does not always converge, and a controller must never loop forever.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Newton Lab](tool.html) (works on the course website). **Newton steps**: step the method by hand and compare the linear prediction with where the tip really goes; try a near-singular start, a 2-cycle and an out-of-reach target, or switch to the Jacobian transpose. **Basins**: see which solution every starting configuration leads to, and click to replay any run. **Pseudo-inverse**: on a redundant arm, compare the minimum-norm step with steps that add null-space motion.

---

## 4. When J isn't square: the pseudo-inverse

A 2R arm reaching for a point has a square $2 \times 2$ Jacobian. A 3R arm reaching for a point has a $2 \times 3$ one: three joints, two things to control. Then $J\Delta q = e$ has infinitely many solutions, because any motion in $J$'s **null space** (joint motions that don't move the tip) can be added. A sensible choice is the **smallest** step, the one that moves the joints least. That's what the **Moore–Penrose pseudo-inverse** gives:

$$
\Delta q = J^{+} e .
$$

Compute it from the singular value decomposition $J = U \Sigma V^\top$, where the columns of $U$ and $V$ are orthonormal and $\Sigma$ holds the singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge 0$ (exercise 4):

$$
\boxed{\ J^{+} = V\,\Sigma^{+} U^\top, \qquad \Sigma^{+} = \operatorname{diag}\!\Big(\frac{1}{\sigma_1}, \dots, \frac{1}{\sigma_r}, 0, \dots, 0\Big)\ }
$$

where only the singular values above a small cutoff are inverted. The SVD explains everything $J^+$ does:

- **Wide $J$ (redundant arm):** $J^+ e$ solves $J\Delta q = e$ exactly and has no null-space component, so it is the minimum-norm step. For full row rank, $J^+ = J^\top (JJ^\top)^{-1}$.
- **Tall $J$ (fewer joints than the task needs):** no exact solution; $J^+ e$ is the least-squares step, the best the joints can do.
- **Square and invertible:** $J^+ = J^{-1}$.
- **Singular:** some $\sigma_i = 0$. The direction $u_i$ in task space can't be produced at all, and $J^+$ ignores that part of the error instead of dividing by zero.

> **Example.** A 3R arm (0.4, 0.3, 0.2 m) at $(20^\circ, 40^\circ, -30^\circ)$ must move its tip 1 cm along $x$. The pseudo-inverse step is $(1.6^\circ, -4.2^\circ, 1.3^\circ)$. Its singular values are 1.00 and 0.097; the null space, the self-motion that leaves the tip where it is, is the direction $(-0.31, 0.17, 0.94)$. Lesson 3.3 puts that spare freedom to work.

**Near a singularity** a singular value is small but not zero, and $1/\sigma$ is huge. The 2R arm, almost straight, reaching for $(0.42, -0.18)$:

| $\theta_2$ at the start | $\sigma_{\min}(J)$ | First step $\lvert\Delta q\rvert$ |
|---|---|---|
| $0.5$ rad | $7 \times 10^{-2}$ | 2.6 rad |
| $0.1$ | $1.5 \times 10^{-2}$ | 13 rad |
| $10^{-2}$ | $1.5 \times 10^{-3}$ | 132 rad |
| $10^{-4}$ | $1.5 \times 10^{-5}$ | 13 163 rad |

A step of thousands of radians puts the arm anywhere. The linearisation is still mathematically right, but only for an infinitesimal step, which is useless. Lesson 3.3 fixes this with **damping**.

---

## 5. A full pose: the error is a twist

A six-axis arm must reach a position *and* an orientation. What is the "error" between two poses $T(q)$ and $T_d$? Subtracting matrices is meaningless (the difference of two rotations isn't a rotation), and Euler angles have the singularities of Lesson 1.3. The right measure is the motion that carries one pose to the other. Seen from the tool, that's $T(q)^{-1} T_d$, and the twist that produces it in unit time is its matrix logarithm (exercise 8, and Lesson 1.5):

$$
\mathcal V_b = \log\big(T(q)^{-1} T_d\big) = (\omega\theta,\ v\theta) \in \mathbb R^6 .
$$

Lesson 2.4 gave the joint axes at any configuration, the columns of the space Jacobian $J_s(q)$. The same twists seen from the tool form the **body Jacobian** $J_b = [\mathrm{Ad}_{T^{-1}}] J_s$. Newton–Raphson for a pose is then exactly the algorithm of Section 1 (exercise 9):

$$
\boxed{\ q_{k+1} = q_k + J_b(q_k)^{+}\, \log\big(T(q_k)^{-1} T_d\big)\ }
$$

stopping when both $\lvert\omega\theta\rvert$ and $\lvert v\theta\rvert$ are small. One run on the six-axis arm, starting about $0.3$ rad from a solution in every joint:

| Step | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Orientation error (rad) | $0.43$ | $0.14$ | $1.0 \times 10^{-2}$ | $4.8 \times 10^{-5}$ | $< 10^{-16}$ | $< 10^{-16}$ |
| Position error (m) | $0.22$ | $0.047$ | $3.4 \times 10^{-3}$ | $1.3 \times 10^{-5}$ | $4.0 \times 10^{-10}$ | $3.4 \times 10^{-16}$ |

The same doubling of digits: estimated order 2.2, 2.0, 2.2.

---

## 6. Which solution, and when it fails

The six-axis arm has up to eight solutions for a pose, the 2R arm two. Newton finds **one of them**, and which one depends on the starting guess. The simulation solves 400 random poses from guesses at increasing distances $\sigma$ from a known solution:

| Guess off by ($\sigma$, per joint) | Converged | Median steps | Found a different solution |
|---|---|---|---|
| 0.05 rad | 100 % | 4 | 2 % |
| 0.2 rad | 98.5 % | 5 | 11 % |
| 0.5 rad | 95 % | 7 | 33 % |
| 1 rad | 92 % | 11 | 67 % |
| 2 rad | 88 % | 15 | 81 % |

Close guesses converge fast to the nearby solution. Distant ones converge more slowly, often to another solution, and sometimes not at all.

**Basins of attraction.** For the 2R arm the whole picture fits in the $(\theta_1, \theta_2)$ square. Colour each starting point by where Newton ends up, for the target $(0.42, -0.18)$: 43 % of starts reach elbow down, 43 % elbow up. The two big regions around the solutions are smooth, but near $\theta_2 = 0$ and $\pm 180^\circ$ (the singular configurations, where the steps explode) the boundary is a **fractal** tangle. There, a tiny change of starting angle changes the answer. Only 56 % of starts end at the solution *nearest* to them.

**Cycles.** 13.6 % of starts never converge. They fall into a **2-cycle**: from $(117.6^\circ, -90.9^\circ)$ the Newton step lands exactly on $(117.6^\circ, 135.5^\circ)$, and from there exactly back, forever, 0.70 m from the target. Each linearisation overshoots onto the other. This is why every implementation needs a step limit.

**Out of reach.** For a target beyond reach there is nothing to converge to. Newton's error for $(0.8, 0)$ wanders between 0.155 and 1.4 m without settling, although the best the arm can do, stretched straight towards it, is 0.150 m.

How real systems cope:

- **Track from the current configuration.** When IK runs every few milliseconds along a path, the previous answer is an excellent guess, and Newton converges in one or two steps to the nearby solution. This is how linear moves of Lesson 3.1 are done on arms without a formula.
- **Seed with an approximate answer.** A closed-form solution of a simplified model, then a few Newton steps on the real one (Section 7).
- **Restart** from several random guesses when the solution must be found from scratch, and keep the best.
- **Limit and damp the step** near singularities and far from the solution (Lesson 3.3).

---

## 7. Accuracy compensation

Back to the calibrated arm. The controller solves IK for 60 task poses over a table, tool pointing down, two ways:

- **On the datasheet model** (the closed-form answer, in effect), then sends those angles to the real arm. The tool misses by **1.17 mm** on average and **3.58 mm** at worst.
- **On the calibrated model**, by Newton, seeded with the datasheet answer. It needs **2 extra steps** on average, and the real arm lands within $7 \times 10^{-11}$ m of the target.

The second number is the solver's precision. What's left in practice is the calibrated model's own error, about the 0.02 mm of Lesson 2.4's tracker. Measure the arm (2.4), then solve IK on the model you measured (3.2): this pairing is what robot makers sell as an "absolute accuracy" option.

---

## 8. The Jacobian transpose

Newton needs $J^+$, a matrix decomposition every step. A cheaper idea: minimise $\tfrac12\lvert e\rvert^2$ by walking downhill. Its gradient with respect to $q$ is $-J^\top e$, so gradient descent is (exercise 6)

$$
q_{k+1} = q_k + \alpha\, J^\top e_k .
$$

No inversion, no trouble at singularities (nothing is divided by $\sigma$), and with a small enough step $\alpha$ the error never increases. But it converges **linearly**, gaining a fixed fraction each step, and slowly where the arm is stiff in one direction and soft in another. On a 3R arm, reaching an error below 1 µm took Newton **5 steps** and the transpose **381**. ($J^\top$ also maps tip forces to joint torques, which is why it reappears in Module 4's statics and in force control.)

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| A wrong sign in one Jacobian column | Newton converges slowly or not at all, though FK is right | Compare with `numerical_jacobian` |
| Absolute instead of relative link angles in $J$ | Right for joint 1, wrong for the rest | Column $i$ uses the vector from joint $i$ to the tip |
| `np.linalg.inv(J)` on a non-square or singular $J$ | An exception, or steps of $10^{15}$ | The pseudo-inverse, with a cutoff on $\sigma$ |
| Pose error as $T_d - T$, or a difference of Euler angles | Wrong directions, or no convergence near some poses | $\log(T^{-1}T_d)$ with the body Jacobian |
| Body error with the space Jacobian (or the reverse) | Converges only near home | $J_b = [\mathrm{Ad}_{T^{-1}}]J_s$ goes with $\log(T^{-1}T_d)$ |
| No iteration limit | The controller hangs on a 2-cycle or an unreachable target | Stop after a fixed number of steps and report failure |
| A random starting guess while tracking a path | The arm jumps to another solution mid-move | Start from the current configuration |
| Trusting "converged" without checking | A tiny error from a bad tolerance on the wrong quantity | Check FK of the answer against the target |

---

## Check your understanding

<details>
<summary>1. Why does column i of the planar Jacobian depend only on the links after joint i?</summary>

Turning joint $i$ moves only the links beyond it, rigidly about joint $i$. The tip's velocity is that rotation applied to the vector from joint $i$ to the tip, which is built from links $i$ to $n$. Earlier links decide where joint $i$ is, but the tip's position relative to it depends only on the later ones.

</details>

<details>
<summary>2. Newton's error went 10⁻², 10⁻⁴, 10⁻⁸. What will the next one roughly be, and what if the method converged linearly instead?</summary>

About $10^{-16}$: quadratic convergence squares the error (up to a constant), doubling the digits. With linear convergence and the same ratio as the first step it would be $10^{-10}$, then $10^{-12}$: two digits per step, forever.

</details>

<details>
<summary>3. A 7-joint arm must reach a 6-D pose. How many solutions does J Δq = e have, and which does the pseudo-inverse pick?</summary>

$J$ is $6 \times 7$. If it has full rank, its null space is one-dimensional and there is a whole line of solutions. $J^+e$ picks the one with no null-space component, the smallest joint motion. The null-space direction is the arm's self-motion: the elbow swinging while the hand stays still.

</details>

<details>
<summary>4. Why measure the pose error with log(T⁻¹T_d) and not with T_d − T?</summary>

The difference of two rotation matrices isn't a rotation, and its entries don't correspond to any motion the joints can produce. $\log(T^{-1}T_d)$ is the twist that carries the current pose to the target, a 6-vector in exactly the space where the body Jacobian's columns live. So $J_b\Delta q = \mathcal V_b$ compares like with like.

</details>

<details>
<summary>5. Newton started near θ₂ = 0 jumped to a strange configuration. What happened, and what are two fixes?</summary>

At $\theta_2 \approx 0$ the arm is almost straight, $J$ is almost singular, and the step $J^+e$ has a component of size $1/\sigma_{\min}$: hundreds of radians. Fixes: cap the step length, or damp the inversion (Lesson 3.3's damped least squares). Starting from a bent elbow also avoids it.

</details>

---

## Your turn

### 1. Run the simulation
The simulation solves IK on the six-axis arm from guesses near and far, compensates the calibrated arm's errors, maps the 2R arm's basins of attraction, and races Newton against the Jacobian transpose.

```bash
python modules/03-inverse-kinematics/02-newton-raphson/sim/newton_ik_sim.py
```

Predict **before** you run it: from a guess 1 rad off in every joint, how often does Newton find the solution you started near? How many extra steps does the calibrated model need? Then experiment:

```bash
# more targets, a different random draw
python modules/03-inverse-kinematics/02-newton-raphson/sim/newton_ik_sim.py --targets 1000 --seed 4

# a finer basin map
python modules/03-inverse-kinematics/02-newton-raphson/sim/newton_ik_sim.py --grid 400

# just the numbers
python modules/03-inverse-kinematics/02-newton-raphson/sim/newton_ik_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/03-inverse-kinematics/02-newton-raphson
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `fk_planar` | FK of a planar arm with any number of links |
| 2 | `jacobian_planar` | The exact Jacobian: each column is a rotation about a joint |
| 3 | `numerical_jacobian` | Central differences, for any FK |
| 4 | `pinv_svd` | The pseudo-inverse from the SVD |
| 5 | `ik_newton` | Newton–Raphson for position |
| 6 | `ik_transpose` | Gradient descent with $J^\top$ |
| 7 | `convergence_order` | Measuring quadratic convergence |
| 8 | `se3_log` | The pose error as a twist |
| 9 | `ik_pose` | Full-pose IK with the body Jacobian |

The product-of-exponentials helpers from Lesson 2.4 (`exp_twist`, `fk_space`, `adjoint`, `space_jacobian`) are given at the top of the file. Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- K. M. Lynch and F. C. Park, *Modern Robotics*, Section 6.2 (numerical inverse kinematics with the body twist). Free online.
- S. R. Buss, "Introduction to inverse kinematics with Jacobian transpose, pseudoinverse and damped least squares methods", technical report, UC San Diego, 2004. A short, practical comparison of the three methods.
- B. Siciliano, L. Sciavicco, L. Villani and G. Oriolo, *Robotics: Modelling, Planning and Control*, Chapter 3 (differential kinematics and inverse kinematics algorithms).
- J. Nocedal and S. J. Wright, *Numerical Optimization*, Chapters 10 and 11, for Newton's method, its convergence, and Gauss–Newton.

**Previous:** [3.1 Analytic IK of a 2-link arm](../01-analytic-ik/) · **Next:** [3.3 Damped least squares and redundancy](../03-damped-least-squares/)
