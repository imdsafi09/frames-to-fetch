# 3.1 Analytic IK of a 2-link arm

Module 2 answered one question: given the joint angles, where is the tool? Robots are usually asked the opposite. A camera reports that a part lies at $(0.42, -0.18)$ m: what angles put the suction cup there? A weld seam is a straight line: what angles keep the torch on it? That is **inverse kinematics** (IK).

Lesson 2.2 showed why it matters. Its SCARA replayed a taught program by interpolating joint angles, and the cup swept a curve that hit a camera post beside the straight path. To move in a straight line, the controller must turn points on the line into joint angles, many times a second. For the two-link arm it can do that with a formula.

IK is harder than FK. FK always has exactly one answer. IK can have none (the point is out of reach), one, two, or infinitely many, and for most arms there is no formula at all (Lessons 3.2 and 3.3 solve those numerically). The planar 2R arm is the case where everything can be seen and computed by hand, and its geometry comes back in every arm after it.

> **Learning objectives.** By the end of this lesson you can:
> - derive the 2R arm's IK from the law of cosines and solve it with `atan2`
> - find the workspace and explain why it has two solutions, one, or none
> - explain why joint speeds blow up near the edge of the workspace
> - solve position-and-orientation IK for a 3R arm and a SCARA with the wrist-point trick
> - choose between solutions using joint limits and continuity, and use IK to make straight-line moves

---

## 1. The problem

The planar 2R arm of Lesson 2.2 has its shoulder at the origin, links $l_1$ and $l_2$, and **relative** joint angles. Its tip is at

$$
x = l_1\cos\theta_1 + l_2\cos(\theta_1 + \theta_2), \qquad
y = l_1\sin\theta_1 + l_2\sin(\theta_1 + \theta_2).
$$

IK means solving these two equations for $\theta_1$ and $\theta_2$, given $(x, y)$. They are nonlinear, and $\theta_1$ and $\theta_2$ are tangled together inside the cosines. The trick is to find a quantity that depends on only one of them.

---

## 2. The elbow: the law of cosines

The distance from the shoulder to the tip doesn't depend on $\theta_1$: turning the shoulder swings the whole arm around without changing its shape. Square both equations and add them. The cross terms combine with $\cos\theta_1\cos(\theta_1+\theta_2) + \sin\theta_1\sin(\theta_1+\theta_2) = \cos\theta_2$:

$$
r^2 = x^2 + y^2 = l_1^2 + l_2^2 + 2 l_1 l_2 \cos\theta_2 .
$$

That's the law of cosines for the triangle shoulder–elbow–tip. Solve for the elbow (exercise 1):

$$
\boxed{\ c_2 = \cos\theta_2 = \frac{x^2 + y^2 - l_1^2 - l_2^2}{2 l_1 l_2}\ }
$$

A cosine must lie in $[-1, 1]$. So the target is reachable exactly when

$$
|l_1 - l_2| \;\le\; r \;\le\; l_1 + l_2 ,
$$

an **annulus**: a disc of radius $l_1 + l_2$ (arm straight, $c_2 = 1$) with a hole of radius $|l_1 - l_2|$ (arm folded back, $c_2 = -1$). For the SCARA, $l_1 = 0.35$ m and $l_2 = 0.30$ m, so it reaches from 0.05 m to 0.65 m.

> **Example.** The part at $(0.42, -0.18)$: $r = 0.4569$ m, and $c_2 = (0.2088 - 0.2125)/0.21 = -0.0176$. The elbow must be bent by $91.0^\circ$, one way or the other.

---

## 3. Two solutions, and why `atan2`

$c_2$ fixes the elbow's bend but not its direction: $\theta_2$ and $-\theta_2$ have the same cosine. Write both with the sine, $s_2 = \pm\sqrt{1 - c_2^2}$, and

$$
\boxed{\ \theta_2 = \operatorname{atan2}(s_2,\ c_2), \qquad s_2 = \pm\sqrt{1 - c_2^2}\ }
$$

Now the shoulder. Look at the triangle again. The line from the shoulder to the target is at angle $\gamma = \operatorname{atan2}(y, x)$. Link 1 is off that line by the angle $\beta$ at the shoulder, which is the direction of the tip seen from link 1's own frame: the tip is at $(l_1 + l_2 c_2,\ l_2 s_2)$ there. So (exercise 2)

$$
\boxed{\ \theta_1 = \operatorname{atan2}(y,\ x) \;-\; \operatorname{atan2}(l_2 s_2,\ l_1 + l_2 c_2)\ }
$$

Each sign of $s_2$ gives one complete solution. The two arms are mirror images of each other in the line from the shoulder to the target. For an arm reaching to the right, $\theta_2 > 0$ puts the elbow below that line and $\theta_2 < 0$ above it, which is why they're called **elbow down** and **elbow up** (exercise 3).

> **Example.** For the part at $(0.42, -0.18)$: $\gamma = -23.20^\circ$ and $\beta = 41.03^\circ$.
> - Elbow down: $\theta = (-23.20^\circ - 41.03^\circ,\ 91.01^\circ) = (-64.23^\circ,\ 91.01^\circ)$, elbow at $(0.152, -0.315)$.
> - Elbow up: $\theta = (-23.20^\circ + 41.03^\circ,\ -91.01^\circ) = (17.83^\circ,\ -91.01^\circ)$, elbow at $(0.333, 0.107)$.
>
> Put either back into the FK and you get $(0.42, -0.18)$.

**Why `atan2`.** The textbook shortcut $\theta_1 = \arctan(y/x) - \dots$ only knows the ratio $y/x$, so it can't tell $(0.4, 0.3)$ from $(-0.4, -0.3)$: half the plane comes out pointing the wrong way. $\operatorname{atan2}(y, x)$ looks at both signs and returns the angle in the right quadrant. For $\theta_2$ alone $\pm\arccos c_2$ would be correct, but writing it as $\operatorname{atan2}(s_2, c_2)$ keeps the branch choice explicit in $s_2$, and the same $s_2$ must then be used in $\theta_1$. Mixing the sign of one branch's $s_2$ into the other's $\theta_1$ puts the tip at a different point.

**Rounding at the edge.** A point the arm reaches with its elbow perfectly straight should give $c_2 = 1$. In floating point it can come out as $1.0000000000000002$, and then $\sqrt{1 - c_2^2}$ and $\arccos$ return NaN. Treat $c_2$ within a small tolerance of $\pm 1$ as reachable and clip it.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the IK Lab](tool.html) (works on the course website). **Two solutions**: drag the target and watch both elbows follow it; the unreachable region is shaded and the triangle shows the law of cosines. **Tracking a line**: run a straight-line move by solving IK at every step, and watch the joint speeds spike near the edge. **Wrist & orientation**: add a third link and a required heading, and find the wrist point first.

---

## 4. The edge of the workspace

On the outer circle $r = l_1 + l_2$ the arm is straight, $s_2 = 0$, and the two solutions become one. On the inner circle it is folded, and again they merge. Inside, there are always two. Outside, none (exercise 3 counts them).

Near the edge the arm becomes hard to control. Differentiate $r^2 = l_1^2 + l_2^2 + 2l_1l_2\cos\theta_2$ in time: $2r\dot r = -2 l_1 l_2 \sin\theta_2\,\dot\theta_2$, so for the tip moving straight away from the shoulder (exercise 9)

$$
|\dot\theta_2| = \frac{r\,|\dot r|}{l_1 l_2\, |\sin\theta_2|}.
$$

As the arm straightens, $\sin\theta_2 \to 0$ and the elbow speed needed for the same tip speed goes to infinity. How fast? Let $\varepsilon = l_1 + l_2 - r$ be the distance from full reach. Near the edge $1 - \cos\theta_2 \approx r\varepsilon / (l_1 l_2)$, and $\sin\theta_2 \approx \sqrt{2(1 - \cos\theta_2)}$, so

$$
|\dot\theta_2| \approx |\dot r|\,\sqrt{\frac{l_1 + l_2}{2\, l_1 l_2\, \varepsilon}} \quad\propto\quad \frac{1}{\sqrt{\varepsilon}} .
$$

Halving the distance to the edge multiplies the elbow speed by $\sqrt 2$. Points *on* the boundary are reachable, but the arm can't move away from them in every direction: at full stretch it can't push the tip any further out, whatever the joints do. Such a configuration is a **singularity**. Module 4 defines it properly through the Jacobian, and this is its simplest example.

---

## 5. Orientation too: the wrist point

A real tool has a heading as well as a position. Add a third link $l_3$ (the SCARA's suction cup, 6 cm off its wrist axis) and ask for the tip at $(x, y)$ pointing along $\varphi = \theta_1 + \theta_2 + \theta_3$. Three equations, three unknowns.

The trick is to work backwards from the tip. If the last link points along $\varphi$, the wrist joint must be at

$$
w = (x, y) - l_3(\cos\varphi,\ \sin\varphi).
$$

That's a 2R problem for $\theta_1, \theta_2$ with target $w$. Then $\theta_3 = \varphi - \theta_1 - \theta_2$ (exercise 4). Splitting a problem into "where must the wrist be" and "how must the wrist turn" is called **decoupling**. The same idea solves six-axis arms whose last three axes meet in a point (a spherical wrist) in closed form: find the wrist centre from the tool pose, solve the first three joints for it, then the last three for the orientation (Pieper, 1968).

> **Example.** The cup at $(0.45, 0.20)$, pointing along $-y$ ($\varphi = -90^\circ$). The wrist must be at $(0.45, 0.26)$. Its two 2R solutions give $\theta = (-3.70^\circ,\ 74.08^\circ,\ -160.38^\circ)$ and $(63.74^\circ,\ -74.08^\circ,\ -79.66^\circ)$.

Asking for a heading shrinks the workspace. The wrist must be inside the 2R annulus, so the tip can reach a point **with any heading** only if a whole circle of radius $l_3$ around it fits in the annulus. The set of such points, $r + l_3 \le l_1 + l_2$ and $|r - l_3| \ge |l_1 - l_2|$, is the **dexterous workspace**. For the SCARA's cup it ends at $0.59$ m, $6$ cm short of the full reach.

**The SCARA.** The real SCARA of Lessons 2.2 and 2.3 adds a vertical axis, and its IK decouples completely (exercise 5):

- $\theta_1, \theta_2$: the 2R solution for the tool's $(x, y)$ (the tool sits on joint 4's axis);
- $d_3$: from the height, $z = 0.40 - d_3 - 0.10$;
- $\theta_4$: from the heading. Joint 4's axis points down, so the heading is $\theta_1 + \theta_2 - \theta_4$.

Lesson 2.3's answer, the tool at $(0.381, 0.465, 0.150)$ with heading $55^\circ$, comes back as $(30^\circ, 45^\circ, 0.15\text{ m}, 20^\circ)$, the angles it came from. The other elbow gives $(71.35^\circ, -45^\circ, 0.15\text{ m}, -28.65^\circ)$, which puts the tool in exactly the same place.

---

## 6. Choosing a solution

The controller must return *one* set of angles. How it chooses matters as much as the formula.

**Joint limits.** Real joints can't turn all the way round. The SCARA's are $\pm 130^\circ$, $\pm 145^\circ$ and $\pm 360^\circ$. A solution outside them doesn't count.

**Closeness.** Among the legal solutions, take the one nearest the arm's current angles (exercise 7). Measure each joint's difference the short way round the circle: $179^\circ$ and $-179^\circ$ are $2^\circ$ apart, not $358^\circ$.

**Continuity along a path.** When IK is solved many times along a path, stay on the **same branch**, and keep $\theta_1$ continuous instead of wrapping it back into $(-180^\circ, 180^\circ]$ (exercises 6 and 8). Otherwise $\theta_1$ can jump from $179^\circ$ to $-179^\circ$ between two steps, and the motor spins a full turn the wrong way. Switching branches mid-move is no better: elbow up and elbow down are only joined through the straight arm ($\theta_2 = 0$), at the edge of the workspace. Anywhere else, switching means swinging the whole arm over.

The simulation recovers every station of Lesson 2.2's taught program from its cup pose alone. IK on the $\theta_2 > 0$ branch returns the taught angles to $4 \times 10^{-16}$ rad. Five of the six stations also have a legal elbow-up solution. **Bin C does not**: its other solution needs $\theta_1 = 137.6^\circ$, past the $130^\circ$ limit.

---

## 7. Straight-line moves

A **linear move** (MoveL) is IK applied to many points: split the line into small steps, interpolate the position and heading, solve IK at each step on one branch, and send the joints there. The simulation does that for Lesson 2.2's SCARA.

**The camera post.** Pick 1 → bin A, 0.881 m apart. The joint-interpolated move of Lesson 2.2 passes 61.7 mm from the post's centre and hits it (radius 82 mm). The linear move strays $3 \times 10^{-16}$ m from the line and passes 144 mm from the centre. At 0.5 m/s its fastest joint, the elbow, turns at $141^\circ$/s.

**Conveyor tracking.** The cup rides a part on a belt at a steady 0.5 m/s, heading fixed, towards the far edge of its reach. The elbow speed grows exactly as Section 4 predicts:

| Wrist's distance from full reach | 80 mm | 40 mm | 20 mm | 10 mm | 5 mm | 2 mm | 1 mm |
|---|---|---|---|---|---|---|---|
| Elbow speed (°/s) | 88 | 147 | 219 | 316 | **451** | 717 | 1017 |

The elbow's motor is rated at $400^\circ$/s. It saturates 6.3 mm from full reach, 10 mm of belt before the edge, so the pick must be finished before then. Real controllers check this and stop the robot with a "speed limit" or "near singularity" error.

**Near the base.** A line from $(0.30, -0.30)$ to $(0.05, 0.30)$, heading $90^\circ$. The arm could reach every point in principle (the hole is only 5 cm), but folding the elbow past its $145^\circ$ limit is not allowed, and that forbids wrist points closer than 201 mm to the base. On the elbow-down branch 45 % of the line is illegal; on the elbow-up branch 52 %. No branch can do 45 % of it, so the controller must **refuse the move** before it starts, not discover the problem halfway along. The fix is the planner's job: split the move, or go round.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| $\arctan(y/x)$ instead of $\operatorname{atan2}(y, x)$ | Right for $x > 0$, pointing the opposite way for $x < 0$ | Always $\operatorname{atan2}(y, x)$ |
| $\arccos$ of a $c_2$ just above 1 | NaN for points the arm can just reach | Clip $c_2$ to $[-1, 1]$ when it's within a tolerance |
| $s_2$ of one branch with $\theta_1$ of the other | The tip lands at a different point | Compute $s_2$ once and use it in both formulas |
| Absolute angles instead of relative ones | Right only when $\theta_1 = 0$ | $x = l_1 c_1 + l_2 c_{12}$: $\theta_2$ is measured from link 1 |
| Picking the solution by the raw angle difference | Chooses the far solution across $\pm 180^\circ$ | Wrap each difference into $(-\pi, \pi]$ first |
| Wrapping $\theta_1$ at every step of a path | The base spins a full turn mid-move | Unwrap to the nearest turn of the previous step |
| Switching branches mid-path | The arm swings over | Stay on one branch; plan the switch at the workspace edge |
| Ignoring the joint limits | A "solution" the robot can't reach | Filter by the limits before choosing |
| Moving at constant speed near full reach | Joint speed limits exceeded | Slow down, or keep the path away from the edge |

---

## Check your understanding

<details>
<summary>1. Why can the elbow angle be found without knowing θ₁?</summary>

The distance from the shoulder to the tip depends only on the shape of the arm, not on how it's turned. Turning joint 1 swings the whole arm around the shoulder without changing that distance. So $r^2 = l_1^2 + l_2^2 + 2l_1l_2\cos\theta_2$ involves $\theta_2$ alone.

</details>

<details>
<summary>2. An arm has l₁ = 0.4 m, l₂ = 0.4 m. How many solutions does it have for a target at the shoulder itself?</summary>

Infinitely many. With equal links the hole has radius 0, and folding the arm back ($\theta_2 = 180^\circ$) puts the tip at the shoulder for *every* $\theta_1$. The formula breaks down too: $\operatorname{atan2}(0, 0)$ is undefined. It's a singularity of a different kind from the outer edge.

</details>

<details>
<summary>3. Why does θ₁ = atan2(y, x) − atan2(l₂s₂, l₁ + l₂c₂) use s₂ with its sign?</summary>

In link 1's own frame the tip is at $(l_1 + l_2 c_2,\ l_2 s_2)$. The second atan2 is the angle of that point, so it tells how far link 1 must be turned away from the target direction, and to which side. The sign of $s_2$ says which side the elbow is bent to, so it decides whether link 1 goes below or above the line to the target.

</details>

<details>
<summary>4. The tool moves straight out from the shoulder at constant speed. What happens to the elbow speed as the arm straightens?</summary>

It grows like $1/\sqrt{\varepsilon}$, where $\varepsilon$ is the distance left to full reach, and becomes infinite at full stretch. Near the edge almost all of the joints' motion goes into turning the tip sideways, and very little into moving it outward.

</details>

<details>
<summary>5. Why does solving for the wrist point first make the 3R problem easy?</summary>

The heading fixes the direction of the last link, and the last link's length is known, so the wrist position follows directly from the tip. What's left is the 2R problem for the wrist, which has a formula, and $\theta_3$ is whatever angle gives the requested heading.

</details>

---

## Your turn

### 1. Run the simulation
The simulation teaches the SCARA of Lesson 2.2 to move in straight lines. It recovers the taught stations by IK, replays pick 1 → bin A as a linear move, tracks a conveyor towards the edge of reach, and tries a move too close to the base.

```bash
python modules/03-inverse-kinematics/01-analytic-ik/sim/scara_linear_move_sim.py
```

Predict **before** you run it: does the linear move clear the camera post? When the belt speed is halved, how much closer to full reach can the pick be made? Then experiment:

```bash
# a slower belt: where does the elbow saturate now?
python modules/03-inverse-kinematics/01-analytic-ik/sim/scara_linear_move_sim.py --speed 0.25

# stop tracking 20 mm from full reach instead of 5 mm
python modules/03-inverse-kinematics/01-analytic-ik/sim/scara_linear_move_sim.py --margin 20

# just the numbers
python modules/03-inverse-kinematics/01-analytic-ik/sim/scara_linear_move_sim.py --headless
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/03-inverse-kinematics/01-analytic-ik
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `elbow_cosine` | The law of cosines; the workspace |
| 2 | `ik_2r` | One solution, with `atan2` |
| 3 | `ik_2r_all` | Two, one or no solutions |
| 4 | `ik_3r` | Position and heading: the wrist point |
| 5 | `ik_scara` | A decoupled 4-axis arm |
| 6 | `wrap_to_nearest` | Unwrapping angles |
| 7 | `choose_solution` | Joint limits and the nearest solution |
| 8 | `track_line` | A straight-line move by IK |
| 9 | `radial_elbow_rate` | Speed blow-up near full reach |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- J. J. Craig, *Introduction to Robotics: Mechanics and Control*, Chapter 4 (inverse manipulator kinematics). The planar arms worked by algebra and by geometry.
- K. M. Lynch and F. C. Park, *Modern Robotics*, Chapter 6 (inverse kinematics), Section 6.1 on analytic solutions. Free online.
- M. W. Spong, S. Hutchinson and M. Vidyasagar, *Robot Modeling and Control*, the inverse kinematics chapter, for kinematic decoupling.
- D. L. Pieper, *The Kinematics of Manipulators under Computer Control*, PhD thesis, Stanford University, 1968. The closed-form solution for arms whose last three axes meet in a point.

**Previous:** [2.4 Product of exponentials](../../02-forward-kinematics/04-product-of-exponentials/) · **Next:** [3.2 Numerical IK: Newton–Raphson](../02-newton-raphson/)
