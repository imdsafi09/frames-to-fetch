# 11.4 Potential fields and local minima

The planners in Lessons 11.2 and 11.3 search: they build a grid, a graph or a tree, and hand back a whole path before the robot moves. **Potential fields** don't search at all. Imagine the goal as the bottom of a bowl and every obstacle as a hill. The robot looks only at the slope where it stands, and moves downhill. One force evaluation per step, and the obstacles can move between steps.

It is the simplest motion planner there is, and the fastest, and it was invented for real-time obstacle avoidance (Khatib, 1986). It has one fundamental flaw: a bowl with hills in it can have more than one bottom. This lesson builds the field, uses it, and then traps the robot in it.

> **Learning objectives.** By the end of this lesson you can:
> - build attractive and repulsive potentials and derive their forces as minus the gradient
> - move a robot by gradient descent on the field and choose its parameters
> - explain why goals near obstacles, narrow gaps and concave obstacles defeat it
> - escape local minima with random walks, or remove them with a wavefront navigation function
> - use a potential field as a reactive controller around moving obstacles
> - apply workspace forces to an arm through $J^\top$

---

## 1. The attractive potential

The goal pulls. The simplest pull is a spring, $U = \tfrac12 \zeta d^2$ with $d = \lVert q - q_{\text{goal}} \rVert$, but its force $-\zeta (q - q_{\text{goal}})$ grows without limit with distance. Far from the goal it would swamp every obstacle. So the usual attractive potential is quadratic near the goal and **conic** (growing linearly) beyond a distance $d^*$:

$$
U_{\text{att}}(q) = \begin{cases} \tfrac12 \zeta d^2 & d \le d^* \\ d^* \zeta\, d - \tfrac12 \zeta (d^*)^2 & d > d^* \end{cases}
$$

$$
F_{\text{att}} = -\nabla U_{\text{att}} = \begin{cases} -\zeta\,(q - q_{\text{goal}}) & d \le d^* \\ -d^* \zeta\, \dfrac{q - q_{\text{goal}}}{d} & d > d^* \end{cases}
$$

The two pieces meet with the same value and slope at $d^*$. Far away the pull has constant magnitude $d^* \zeta$, and it fades smoothly to zero at the goal, so the robot settles there instead of overshooting.

## 2. The repulsive potential

Each obstacle pushes, but only within a range $\rho_0$. Let $\rho(q)$ be the distance from $q$ to the obstacle's closest point $p$:

$$
U_{\text{rep}}(q) = \begin{cases} \tfrac12 \eta \left( \dfrac1\rho - \dfrac1{\rho_0} \right)^2 & \rho \le \rho_0 \\ 0 & \rho > \rho_0 \end{cases}
$$

$$
F_{\text{rep}} = \eta \left( \frac1\rho - \frac1{\rho_0} \right) \frac1{\rho^2}\, \frac{q - p}{\rho}
$$

It is zero beyond $\rho_0$, so distant obstacles cost nothing, and it grows to infinity at the surface. The force points straight away from the closest point, because $\nabla \rho = (q - p)/\rho$. For a convex obstacle the closest point is easy to find: project onto a circle, or clip the coordinates into a rectangle. Sum one repulsive term per obstacle and add the attraction:

$$
U = U_{\text{att}} + \sum_i U_{\text{rep},i}, \qquad F = -\nabla U
$$

The robot takes steps of fixed length along $F$: $q \leftarrow q + \delta\, F / \lVert F \rVert$. Fixed steps make the speed independent of the gains.

## 3. The simulation: it works

In a 10 × 10 m field of four posts and a block, with $\zeta = 1$, $d^* = 2$ m, $\eta = 1$, $\rho_0 = 1$ m and 5 cm steps, a robot goes from (1, 1) to (9, 9):

| | |
|---|---|
| Outcome | reaches the goal in 249 steps |
| Path | 12.45 m, 1.10 × the straight line |
| Closest approach | 0.59 m |
| Work per step | one force evaluation: 0.2 ms here in NumPy, microseconds in compiled code |

No grid, no graph, no tree. The path bends smoothly round the posts, keeping its distance.

## 4. Parameters, unreachable goals and closed gaps

**The range $\rho_0$** sets the clearance. Here $\eta$ is scaled so the push at 0.2 m is the same in every row:

| $\rho_0$ | Closest approach | Path | Reversals |
|---|---|---|---|
| 0.25 m | 0.20 m | 16.75 m | 124 |
| 0.5 m | 0.42 m | 12.75 m | 12 |
| 1 m | 0.59 m | 12.45 m | 0 |
| 2 m | 0.67 m | 12.50 m | 0 |

With a short range each obstacle becomes a steep wall that the robot only feels when nearly touching it. It bounces off, turning straight back (124 reversals of direction), and chatters along the obstacle. A longer range gives a gentle slope and a smooth path. With fixed steps the same chatter appears whenever a step is large compared with how fast the force turns: in a narrow corridor the robot zig-zags from wall to wall.

**Goals near obstacles.** Put the goal 0.5 m in front of a wall ($\rho_0 = 1$ m). The goal is then inside the wall's repulsion, so the minimum of $U$ is not at the goal:

| $\eta$ | 0.02 | 0.2 | 1 | 5 |
|---|---|---|---|---|
| Stops short of the goal by | arrives (0.05 m) | 0.18 m | 0.33 m | 0.43 m |

At the minimum the pull $\zeta e$ balances the push. A stronger push moves the minimum further from the goal. Ge and Cui (2000) called these "goals non-reachable with obstacles nearby", and fixed them by multiplying the repulsion by a power of the distance to the goal, so it vanishes there.

**Narrow gaps.** Two posts (radius 1 m) with a gap between them, straight in the robot's way:

| Gap | 0.4 m | 0.6 m | 1.0 m | 1.5 m | 2.5 m |
|---|---|---|---|---|---|
| $\rho_0$ = 1 m | stuck | stuck | through | through | through |
| $\rho_0$ = 0.5 m | stuck | stuck | through | through | through |

A point robot fits through a 0.4 m gap easily, but as it approaches, both posts push it back, and their sum beats the attraction. The gap acts as a wall.

## 5. Local minima

Now the field has a cup: three walls, opening away from the goal at (9, 5). Robots start from every free point of a 25 cm grid, 1536 in all:

| | |
|---|---|
| Reach the goal | 1200 |
| Stuck | 336 (22 %) |
| Where | all within 0.04 m of (4.41, 5.00), inside the cup, 4.6 m from the goal |

The attraction pulls straight towards the goal, and inside the cup the back wall is in the way. The robot settles where the wall's push balances the pull: a **local minimum** of $U$. Its basin of attraction reaches well outside the cup. Any robot that starts in the band behind the cup's mouth slides in. In the tool's **Minima** tab you can see this basin as a coloured map.

No choice of gains removes the minimum: the sum of a bowl and some hills just has more than one bottom.

Concave obstacles are the classic trap, but not the only one. With the same starts:

| Only this in the way | Stuck |
|---|---|
| A long wall, 0.4 × 5 m | 41 % |
| A round post, radius 1.6 m | 0 % |

Both are convex. Behind the flat wall the push is straight back, with no sideways part, so the pull's sideways part slides the robot to the middle of the wall and holds it there: a minimum. Behind a round post the push fans outwards, away from the line through the goal. The point behind the post is only a **saddle**: a robot exactly on that line stops, but nudged off it, it slides away round the post.

Local minima are the reason potential fields aren't complete planners. The configuration space of an arm in a cluttered cell is full of concave regions.

## 6. Escapes

From 20 stuck starts (seed 1):

| Remedy | Reaches the goal | Cost |
|---|---|---|
| Random walks of 100 steps × 0.1 m, then descend again (≤ 40 walks) | 0 of 20 | |
| Random walks of 200 steps × 0.2 m | 19 of 20 | median 7 walks; 296 m of path |
| Wavefront navigation function (10 cm grid) | 20 of 20 | 98 ms to build; median path 11.2 m |

**Random walks.** Barraquand and Latombe's randomized potential field planner (1991) does a random walk whenever descent stalls, then descends again. A walk of $n$ steps of length $s$ spreads about $s\sqrt n$. Spread 1 m and the robot never leaves the basin: it slides back into the same minimum every time. Spread 2.8 m and it usually escapes, after a few tries, along a path that is mostly wandering. Random walks keep potential fields in the game for high-dimensional problems. The randomized planner was one of the first to plan for arms with many joints, but it is slow and messy.

**Navigation functions** remove the problem at its root: a potential with exactly one minimum. Rimon and Koditschek (1992) built analytic ones for "sphere worlds" (round obstacles). The practical version is numerical: a **wavefront**. Run breadth-first search outward from the goal over a grid (Lesson 11.2) and use the number of moves to the goal as the potential. Every free cell except the goal has a neighbour one move closer, so descent can't get stuck: it always reaches the goal, by a shortest path on the grid. But it is a grid. In the high-dimensional C-spaces where potential fields would be most useful, we're back to Lesson 11.2's problem.

## 7. Reactive control around moving obstacles

The field is a function of the robot's current position and the obstacles' current positions, so it can be recomputed every control cycle. A post of radius 0.6 m crosses the robot's route at 0.5 m/s while the robot drives at 1 m/s:

| | Closest approach |
|---|---|
| Driving straight at the goal | −0.42 m (collision) |
| Following the field, recomputed every step | +0.59 m, reaches the goal after 9.00 m |

This was Khatib's motivation: a potential field is a controller, not a planner. In practice the two are combined. A global planner (A\*, RRT) provides a path that avoids the traps, and a reactive local method follows it and dodges what the map didn't show. Lesson 11.5's Dynamic Window Approach is one such local method.

## 8. Arms: forces on links, torques at joints

For an arm, the potential lives in the workspace while the robot moves in joint space. Khatib's answer is to apply forces to points on the arm and map them to joint torques with the transpose of each point's Jacobian (Lesson 4.3):

$$
\tau = \sum_k J_{p_k}(q)^\top F_k
$$

The tip gets the attractive force. Each link gets a repulsive force at its point closest to each obstacle. Here the joints move along $\tau$, again in fixed steps.

A 3-link arm (1.0, 0.8 and 0.6 m) starts pointing right, with a post at (1.5, 1.5):

| Goal | Result |
|---|---|
| A (−0.3, 1.9) | reaches it in 342 steps; the arm swings up and round the post, never closer than 0.21 m |
| B (0.9, 2.0), just beyond the post | stuck after 104 steps, 1.26 m short |

The tip's pull towards B points straight through the post, so the links press into its repulsion and the arm stalls in a local minimum of its own. These minima live in joint space, where the post's shape is distorted (Lesson 11.1), so they are hard to predict.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Potential Field Lab](tool.html) (works on the course website). **Field**: the potential as a heat map with force arrows; drag the goal and the obstacles, tune $\zeta$, $\eta$ and $\rho_0$, and click anywhere to drop a robot. **Minima**: map the basin of every start behind a cup, a wall or a post, and turn on random walks or the wavefront. **Arm**: drag the goal and the post and watch $J^\top F$ swing a 3-link arm, or stall it.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| A purely quadratic attraction | Far away the pull overwhelms every obstacle | Conic beyond $d^*$ |
| Repulsion with no cut-off range | Every obstacle in the world pushes on the robot | $\rho_0$: zero beyond it |
| Steps proportional to $\lVert F \rVert$ | Huge jumps near obstacles, crawling near the goal | Fixed step length along $F / \lVert F \rVert$ (or clamp it) |
| A step large next to $\rho_0$ | Chatter, zig-zagging in corridors | Smaller steps, or a longer range |
| Repelling only from the tip, or only from joints | Links swing through obstacles | Repel from each link's closest point |
| Treating "stopped" as "arrived" | The robot parks in a local minimum and reports success | Check the distance to the goal; detect stalls |
| Using the field as the whole planner | Trapped by concave obstacles, or even a flat wall | A global planner for the route, the field for reacting |

---

## Check your understanding

<details>
<summary>1. Why is the attractive potential made conic far from the goal?</summary>

A quadratic potential's force grows linearly with distance. Far from the goal it would overpower any repulsion, and the robot would plough into obstacles. Beyond $d^*$ the conic potential has a constant-magnitude force $d^* \zeta$, so the balance with the repulsion doesn't depend on how far away the goal is. Near the goal the quadratic part makes the force fade smoothly to zero.

</details>

<details>
<summary>2. The force from an obstacle points away from its closest point. Why?</summary>

The repulsive potential depends on $q$ only through $\rho(q)$, the distance to the obstacle. By the chain rule, $\nabla U_{\text{rep}} = U'(\rho)\, \nabla \rho$, and the gradient of the distance to a convex set is the unit vector from the closest point $p$ to $q$: $(q - p)/\rho$. The force is minus that times $U'(\rho)$, which is negative, so it points away from $p$.

</details>

<details>
<summary>3. A robot stops 0.3 m in front of its goal, next to a wall. What happened, and what would you change?</summary>

The goal lies inside the wall's repulsion range, so the minimum of the total potential is offset from the goal, where the pull $\zeta e$ balances the push. Shorten $\rho_0$ or weaken $\eta$ near the goal. Or use a repulsion that vanishes at the goal: Ge and Cui's modification multiplies it by a power of the distance to the goal.

</details>

<details>
<summary>4. Why can't better gains remove the local minimum in the cup?</summary>

The minimum comes from geometry, not tuning. Inside a concave obstacle, the straight-line pull towards the goal points into a wall. Scaling $\eta$ or $\zeta$ moves the balance point but doesn't remove it. Only a potential built from the shape of the free space can avoid it: a navigation function such as the wavefront.

</details>

<details>
<summary>5. If the wavefront has no local minima, why not always use it?</summary>

Because it is a grid over the configuration space, with the same cost as Lesson 11.2's search: exponential in the number of dimensions. For a mobile robot in the plane it is a fine planner. For a 7-joint arm it is impossible, and that is where sampling planners (Lesson 11.3) or randomized potential fields take over.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/11-motion-planning/04-potential-fields/sim/potential_sim.py
```

It prints all six acts (about 40 s) and animates three panels:

- the potential as a heat map and the robot sliding down it
- the cup: which starts arrive and which get stuck, with a stuck robot, its random-walk escape and the wavefront's path
- the 3-link arm reaching goal A and stalling at goal B

Try:

```bash
# just the numbers
python modules/11-motion-planning/04-potential-fields/sim/potential_sim.py --headless

# other random walks in act 4
python modules/11-motion-planning/04-potential-fields/sim/potential_sim.py --seed 2
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/11-motion-planning/04-potential-fields
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `closest_point` | Distance to a circle or rectangle |
| 2 | `attractive_potential` | Quadratic, then conic |
| 3 | `attractive_force` | Its negative gradient |
| 4 | `repulsive_potential` | Infinite at the surface, zero beyond $\rho_0$ |
| 5 | `repulsive_force` | Away from the closest point |
| 6 | `potential` | The sum |
| 7 | `total_force` | The sum of forces |
| 8 | `descend` | Fixed steps downhill; detect arrival and stalls |
| 9 | `wavefront` | Breadth-first distances from the goal |
| 10 | `descend_grid` | Descent that can't get stuck |
| 11 | `randomized_descent` | Random walks out of minima |
| 12 | `arm_joints` | Planar forward kinematics |
| 13 | `point_force_torques` | $\tau = J(p)^\top F$ |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- O. Khatib, "Real-time obstacle avoidance for manipulators and mobile robots", *International Journal of Robotics Research*, 1986.
- J. Barraquand and J.-C. Latombe, "Robot motion planning: a distributed representation approach", *International Journal of Robotics Research*, 1991.
- E. Rimon and D. E. Koditschek, "Exact robot navigation using artificial potential functions", *IEEE Trans. Robotics and Automation*, 1992.
- S. S. Ge and Y. J. Cui, "New potential functions for mobile robot path planning", *IEEE Trans. Robotics and Automation*, 2000.
- H. Choset et al., *Principles of Robot Motion*, MIT Press, 2005, chapter 4.

**Previous:** [11.3 PRM, RRT, RRT*](../03-sampling-planners/) · **Next:** [11.5 Local planning: the Dynamic Window Approach](../05-dynamic-window/)
