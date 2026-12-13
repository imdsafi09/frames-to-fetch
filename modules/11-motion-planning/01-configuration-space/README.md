# 11.1 Configuration space

Module 10 answered *where am I, and what is around me?* Module 11 asks the next question: **how do I get there without hitting anything?**

The question sounds geometric, about a robot body moving among obstacle shapes. The key idea of motion planning (Lozano-Pérez, 1983) is to turn it into a question about a single **point**. Collect every way the robot can be placed into one space, the **configuration space**, and mark the placements where it touches something. Planning then means finding a path for a point through the unmarked region. Every planner in this module works in that space:

- grid search (11.2)
- sampling (11.3)
- potential fields (11.4)
- local planners (11.5)

> **Learning objectives.** By the end of this lesson you can:
> - define a robot's configuration, its configuration space, and its dimension
> - recognise the topology of common C-spaces: the plane, the circle, the torus, SE(2)
> - compute C-obstacles: by sampling for an arm, by Minkowski sums for a translating robot
> - explain what a grid of C-space gets wrong, and how fine a motion must be checked
> - explain why grids stop working beyond three or four dimensions

---

## 1. Configurations

A **configuration** $q$ is a complete specification of where every point of the robot is. The **configuration space** $\mathcal{C}$ is the set of all configurations. Its dimension is the robot's number of degrees of freedom (Lesson 2.1).

| Robot | Configuration | $\mathcal{C}$ | Dimension |
|---|---|---|---|
| A point or a disk in the plane | $(x, y)$ | $\mathbb{R}^2$ | 2 |
| A polygon that only translates | $(x, y)$ | $\mathbb{R}^2$ | 2 |
| A mobile robot in the plane | $(x, y, \theta)$ | $\mathbb{R}^2 \times S^1 = SE(2)$ | 3 |
| A planar 2-link arm | $(\theta_1, \theta_2)$ | $S^1 \times S^1 = T^2$, a torus | 2 |
| A 6-joint arm | $(\theta_1, \dots, \theta_6)$ | $T^6$ (or a box, with joint limits) | 6 |
| A drone | position and orientation | $\mathbb{R}^3 \times SO(3)$ | 6 |

A disk needs no angle: rotating it changes nothing. The **workspace** is the physical space the robot moves in, here the plane. It is a different space from $\mathcal{C}$, even when both are two-dimensional.

### Angles wrap

A joint angle lives on a circle $S^1$: $\theta = \pi$ and $\theta = -\pi$ are the same configuration. A 2-link arm's C-space is the square $[-\pi, \pi)^2$ with its opposite edges glued together, which is a torus. This has two practical consequences:

- **Differences and distances must wrap.** The distance from 3.0 rad to −3.0 rad is 0.28 rad, not 6.0. Exercise 1 does this.
- **Paths may cross the seam.** A planner that treats ±π as a wall misses those paths.

## 2. C-obstacles and free space

The **C-obstacle** of a workspace obstacle $O$ is the set of configurations where the robot $\mathcal{A}(q)$ touches it:

$$\mathcal{C}_{\text{obs}} = \{\, q \in \mathcal{C} : \mathcal{A}(q) \cap O \neq \emptyset \,\}, \qquad \mathcal{C}_{\text{free}} = \mathcal{C} \setminus \mathcal{C}_{\text{obs}}.$$

A collision-free motion is a continuous path in $\mathcal{C}_{\text{free}}$. For most robots the C-obstacle has no closed form. You test configurations one at a time with a **collision checker**: forward kinematics (Lesson 2.2) places the links, and a geometric test checks them against the obstacles. For a link modelled as a capsule (a segment with half-width $w$) and a round obstacle, the test is one distance comparison:

$$\operatorname{dist}(c,\ \text{segment}) < r + w.$$

## 3. The simulation: a 2-link arm

The arm has links of 1.0 m and 0.8 m and a half-width of 5 cm. It reaches among four round obstacles. Testing the configuration at the centre of every 2° cell (180 × 180 = 32 400 checks, 37 ms with NumPy) gives the C-space: **25.3 %** of it is C-obstacle.

C-obstacles look nothing like the obstacles. A round obstacle becomes a curved band, and the same obstacle casts a much bigger shadow the closer it is to the base:

| Obstacle (radius 0.15 m) at distance | Share of C-space |
|---|---|
| 0.4 m | 18.6 % |
| 0.8 m | 11.0 % |
| 1.2 m | 4.8 % |
| 1.6 m | 1.7 % |

Near the base, link 1 hits the obstacle *whatever θ2 is*, so it blocks a full band of θ1. In the simulation, the obstacle at (−0.9, 1.0) sits at the end of link 1's reach. It cuts a thin wall straight across C-space at θ1 ≈ 2.3 rad. Far from the base, only some elbow angles reach an obstacle.

### Resolution

Each cell was tested at its centre only. A free cell therefore *claims* that every configuration in it is free, on the strength of one test:

| Cells | Cell size | In collision | Free cells partly in collision | Start → goal |
|---|---|---|---|---|
| 12² | 30° | 27.1 % | 35.2 % | **no path** |
| 24² | 15° | 25.2 % | 19.7 % | path |
| 90² | 4° | 25.8 % | 4.5 % | path |
| 360² | 1° | 25.5 % | 1.1 % | path |

Coarse cells get it wrong both ways:

- **They claim free space that isn't.** A third of the free cells at 30° are partly in collision.
- **They close passages that exist.** At 30° the start and goal are no longer connected.

The error shrinks only with the cell size. For a guaranteed-safe grid, mark a cell blocked if *any* part of it might collide, using the clearance bound in Section 5. You then accept that some narrow passages close.

## 4. Topology: a path that only exists on the torus

The task is to move from $q_s = (2.48, 1.92)$ to $q_g = (-2.20, 0.10)$:

| Motion | Length | Result |
|---|---|---|
| Straight line in joint space, the long way (θ1 through 0) | 5.02 rad | collides over 46 % of it |
| Straight line in joint space, the short way (θ1 through ±π) | 2.43 rad | collides over 58 % of it |
| Grid search on the torus (4° cells) | 2.79 rad | free; 0 collisions when re-checked at 0.3° steps |
| Grid search with walls at ±π | | **no path** |

On the torus the free space is a single connected region. Cut it open at ±π and it falls into **3 separate components**: the thin wall at θ1 ≈ 2.3 and the cut together isolate the goal from the start.

The planned path rotates the base through ±π, swinging the arm round behind its base. In the workspace this is an ordinary motion. In the square picture of C-space, the path leaves at the right edge and comes back at the left.

The search used here is breadth-first search on the grid. Lesson 11.2 does it properly: Dijkstra's algorithm and A*.

## 5. Checking a motion, not just its ends

A planner connects configurations with straight segments in $\mathcal{C}$. Two free ends don't make a free segment. The simulation draws 2468 random pairs of free configurations up to 0.8 rad apart; 63 of the segments pass through an obstacle.

| Check spacing | Checks per segment | Colliding segments missed |
|---|---|---|
| Ends only | 2 | 63 of 63 |
| 0.4 rad | 2.6 | 7 |
| 0.15 rad | 4.3 | 1 |
| 0.05 rad | 10.1 | 0 |

Sampling more finely only makes a miss less likely; it never rules one out. Bounding how far the robot can move does. When the joints change by $\Delta q$, no point of this arm moves further than

$$\| \Delta p \| \le (l_1 + l_2)\, |\Delta\theta_1| + l_2\, |\Delta\theta_2|.$$

So if the clearance (the distance to the nearest obstacle) at a checked configuration exceeds that bound, everything up to the next check is safe. Collision libraries use this kind of **conservative advancement** to check motions exactly.

## 6. Mobile robots: Minkowski sums

For a robot that only **translates**, the C-obstacle has a closed form. Fix a reference point on the robot $R$. The robot at position $p$ hits $O$ exactly when

$$p \in O \oplus (-R) = \{\, o - r : o \in O,\ r \in R \,\},$$

the **Minkowski sum** of the obstacle and the robot reflected through its reference point. For convex shapes, it is the convex hull of all the differences of vertices (Exercises 8 and 9).

- **A disk robot** of radius $r$: every obstacle grows by $r$, with rounded corners. In the simulation's 6 × 4 m room, 47.4 % of the floor is free for the centre of a 0.3 m disk. Growing the obstacles as boxes is a common shortcut. It leaves 46.7 %: a little free space is lost at every corner, but the result is never unsafe. This is what a costmap's *inflation layer* does (Lesson 10.1's grid, grown by the robot's radius).
- **A translating triangle** against a 1.4 × 0.4 m bar: the C-obstacle is a hexagon of 1.475 m². At 8000 random positions, an exact polygon–polygon test and "is the reference point inside the hexagon?" agree every time.
- **A triangle that also rotates**: C-space becomes $(x, y, \theta)$. Every heading has its own slice of C-obstacle:

| θ | 0° | 30° | 60° | 90° | 120° | 150° | 180° |
|---|---|---|---|---|---|---|---|
| Area | 1.475 m² | 1.849 | 2.123 | 2.075 | 2.123 | 1.849 | 1.475 |

The C-obstacle is a twisted three-dimensional solid. That is why a long robot can turn in a corridor at one heading but not another, and why a disk-shaped robot needs only a 2D map.

## 7. The curse of dimensionality

| Joints | Cells (64 per joint) | Time to fill at 10 µs per check |
|---|---|---|
| 2 | 4 096 | 0.04 s |
| 3 | 262 144 | 2.6 s |
| 4 | 16.8 million | 3 minutes |
| 6 | 68.7 billion | 8 days |
| 7 | 4.4 trillion | 1.4 years |

Every extra joint multiplies the work by 64, and 64 cells per joint (5.6°) is still coarse. Grids are for two- or three-dimensional C-spaces: a mobile robot's $(x, y)$ or $(x, y, \theta)$, which Lesson 11.2 searches. A 7-joint arm needs a planner that never builds the C-space at all. Instead it *samples* configurations and asks the collision checker about each one. That is Lesson 11.3.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the C-Space Explorer](tool.html) (works on the course website). **Arm**: drag the arm or the obstacles in the workspace and watch the C-obstacles redraw; click anywhere in C-space to put the arm there. **Path**: set a start and a goal, see the straight joint-space line collide, and plan on the torus or with walls at ±π. **Minkowski**: drag a triangle robot around an obstacle, rotate it, and watch the C-obstacle change with its heading.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Subtracting angles without wrapping | A 0.3 rad move treated as 6 rad; paths that never cross ±π | Wrap differences to (−π, π] |
| Thinking C-obstacles look like obstacles | Surprise at how much a small obstacle near the base blocks | Build the C-space and look at it |
| Checking only a segment's ends | The robot clips a corner between two free configurations | Check along it, finely enough for the clearance |
| A grid too coarse for the clearances | Passages that don't exist, or that do but vanish | Smaller cells, or conservative cells (blocked if any part may collide) |
| Inflating by the robot's radius when it isn't round | Collisions at the corners of a long robot | Use its true shape, including heading: (x, y, θ) |
| Gridding a 6-D C-space | Days of collision checks | Sampling-based planning (11.3) |

---

## Check your understanding

<details>
<summary>1. What is the C-space of a car-like robot on a flat floor, and its dimension?</summary>

$(x, y, \theta)$: $\mathbb{R}^2 \times S^1$, three-dimensional. It can't move sideways, but that limits its velocities, not its configurations. Every $(x, y, \theta)$ is reachable, just not along every path. That is the subject of nonholonomic planning (Lesson 8.1's constraints).

</details>

<details>
<summary>2. Why is a 2-link arm's C-space a torus and not a square?</summary>

Each joint angle lives on a circle: θ = π and θ = −π are the same configuration. Gluing the square's left edge to its right edge makes a cylinder. Gluing the top to the bottom as well makes a torus. If the elbow had joint limits (|θ2| < 2.8 rad, say), θ2 would be an interval and the C-space a cylinder.

</details>

<details>
<summary>3. A small obstacle 0.4 m from the base blocks 18.6 % of C-space; the same one 1.6 m out blocks 1.7 %. Why?</summary>

At 0.4 m, link 1 passes over the obstacle whenever θ1 points at it, whatever θ2 is: that blocks a full band of θ1. At 1.6 m only the end of link 2 can reach it, and only for a narrow set of both angles.

</details>

<details>
<summary>4. Why is the C-obstacle of a translating robot the Minkowski sum with the robot <i>reflected</i>?</summary>

The robot at $p$ occupies $p + R$. It hits $O$ when some $p + r = o$, that is, when $p = o - r$ for some $o \in O$ and $r \in R$. The set of such $p$ is $O \oplus (-R)$. Without the reflection, an asymmetric robot's C-obstacle would point the wrong way.

</details>

<details>
<summary>5. A grid with 30° cells says there is no path; one with 15° cells finds one. Which is right?</summary>

Neither grid proves anything on its own. The 15° path must be re-checked along its length, and a coarse grid's "no path" may just mean a passage was narrower than a cell. In this example the 15° path checks out free, so the 30° grid was wrong. Grid planners are **resolution-complete**: they find a path if one exists and the resolution is fine enough.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/11-motion-planning/01-configuration-space/sim/cspace_sim.py
```

It prints all six acts and animates three panels:

- the arm following the planned path in the workspace
- the same path as a point moving through C-space, crossing the ±π seam
- a translating triangle sliding around an obstacle while its reference point traces the C-obstacle

Try:

```bash
# just the numbers
python modules/11-motion-planning/01-configuration-space/sim/cspace_sim.py --headless

# other random motions in act 4
python modules/11-motion-planning/01-configuration-space/sim/cspace_sim.py --seed 2
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/11-motion-planning/01-configuration-space
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `angle_diff` | Angles wrap |
| 2 | `torus_distance` | Distance on the torus |
| 3 | `fk_2link` | Placing the links |
| 4 | `segment_point_distance` | The core geometric test |
| 5 | `arm_in_collision` | A collision checker |
| 6 | `cspace_grid` | The C-space, cell by cell |
| 7 | `point_rect_distance` | A disk robot: inflated obstacles |
| 8 | `convex_hull` | Andrew's monotone chain |
| 9 | `c_obstacle` | The Minkowski sum |
| 10 | `free_components` | Connectivity, with and without wrap |
| 11 | `motion_collision_free` | Checking a motion |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- T. Lozano-Pérez, "Spatial planning: a configuration space approach", *IEEE Transactions on Computers*, 1983.
- S. M. LaValle, *Planning Algorithms*, Cambridge University Press, 2006, chapters 4–5 (free online).
- K. M. Lynch and F. C. Park, *Modern Robotics*, Cambridge University Press, 2017, chapter 10.
- H. Choset et al., *Principles of Robot Motion*, MIT Press, 2005, chapter 3.
- M. de Berg et al., *Computational Geometry*, Springer, 2008, chapter 13 (Minkowski sums).

**Previous:** [10.4 Pose-graph SLAM](../../10-mapping-slam/04-pose-graph-slam/) · **Next:** [11.2 Graph search: Dijkstra, A*](../02-graph-search/)
