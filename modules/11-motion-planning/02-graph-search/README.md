# 11.2 Graph search: BFS, Dijkstra, A*

Lesson 11.1 turned motion planning into finding a path for a point through free C-space. For a mobile robot that C-space is the map with its obstacles grown by the robot's radius. Lay a grid over it and every free cell becomes a node of a graph, with edges to its neighbours. Planning is then **shortest-path search**, one of the oldest problems in computer science, with algorithms that are exact, fast and simple.

This lesson builds the family from one loop:

- **BFS**, which ignores edge lengths
- **Dijkstra**, which respects them
- **A\***, which also aims at the goal

It then asks what makes A* correct, and how its answers change when you trade optimality for speed, change the grid, or price clearance from walls. The robot plans across Lesson 10.1's building, the map Module 10 learned to build.

> **Learning objectives.** By the end of this lesson you can:
> - turn an occupancy grid into a graph, with 4- or 8-connected moves
> - implement BFS, Dijkstra and A* from one priority-queue loop, and reconstruct the path
> - explain admissibility and consistency, and choose a heuristic for a grid
> - use weighted A* and state the bound on its answer
> - build a costmap (inflation plus a soft cost near walls) and explain what it does to the path
> - explain why a grid path zigzags, and smooth it by line of sight

---

## 1. A grid is a graph

Each free cell is a node. In an **8-connected** grid, a cell joins its 8 neighbours: straight moves cost 1 cell and diagonals √2. A diagonal is allowed only if both cells it squeezes between are free, so the path never cuts a corner. A **4-connected** grid uses the straight moves only.

The map comes from Lesson 10.1: the 14 × 9 m building as 140 × 90 cells of 10 cm. Every wall is grown by the robot's radius (0.25 m) using the distance to the nearest obstacle. That leaves 9204 free cells, and the robot can be treated as a point (Lesson 11.1).

## 2. One loop, three algorithms

Keep a **frontier** of cells waiting to be expanded, with the best known cost $g(n)$ from the start to each. Repeat:

1. Take the best cell $n$ off the frontier. If it is the goal, stop.
2. For each neighbour $m$: if $g(n) + c(n, m) < g(m)$, set $g(m)$ and $\text{parent}(m) = n$, and put $m$ on the frontier.

Then follow the parents back from the goal. What "best" means picks the algorithm:

| Algorithm | Frontier ordered by | Finds |
|---|---|---|
| Breadth-first search | first in, first out (a queue) | the fewest **moves** |
| Dijkstra (1959) | $g(n)$ (a priority queue) | the shortest path |
| A* (Hart, Nilsson and Raphael, 1968) | $f(n) = g(n) + h(n)$ | the shortest path, if $h$ is admissible |
| Greedy best-first | $h(n)$ alone | *a* path, fast |

Dijkstra expands cells in order of their distance from the start, a wave spreading equally in every direction. A* adds $h(n)$, an estimate of the remaining cost to the goal. The wave then leans towards the goal: a cell far from it has a large $f$ and waits.

## 3. The simulation: across the building

The robot starts in the upper-left room at (1.0, 8.2) m. The goal is in the upper-right room at (12.8, 6.0) m. The wall between the rooms has a single doorway near the middle, so the path drops down to the doorway and climbs back up.

| Algorithm | Length | Expanded | Of the free cells | Time |
|---|---|---|---|---|
| BFS | 13.33 m | 8655 | 94 % | 60 ms |
| Dijkstra | 13.33 m | 8224 | 89 % | 75 ms |
| A*, Euclidean | 13.33 m | 1676 | 18 % | 15 ms |
| A*, octile | **13.33 m** | **1108** | **12 %** | **11 ms** |
| A*, Manhattan | 13.33 m | 781 | 8.5 % | 10 ms |
| Greedy best-first | 13.57 m (+1.8 %) | 145 | 1.6 % | 2 ms |

Dijkstra floods almost the whole building. A* with the octile heuristic finds the same path while expanding 7 times fewer cells. Greedy best-first does almost no work, but its path is longer. On this query Manhattan looks best of all, which is misleading: Section 4 shows why.

## 4. Heuristics: admissible and consistent

A heuristic is **admissible** if it never overestimates: $h(n) \le h^*(n)$, the true cost to the goal. Then A* returns an optimal path. When the goal comes off the frontier at cost $g$, every cell still on the frontier has $f \ge g$, so no unexplored path can be cheaper.

A heuristic is **consistent** if $h(n) \le c(n, m) + h(m)$ for every edge (a triangle inequality). Then each cell's first expansion is already at its final cost, and no cell needs expanding twice. Consistent implies admissible.

For 8-connected moves, with $\Delta_r, \Delta_c$ the row and column distances to the goal:

| Heuristic | Formula | Admissible? |
|---|---|---|
| zero | 0 | yes (A* becomes Dijkstra) |
| Euclidean | $\sqrt{\Delta_r^2 + \Delta_c^2}$ | yes |
| octile | $\max(\Delta_r, \Delta_c) + (\sqrt2 - 1)\min(\Delta_r, \Delta_c)$ | yes, and exact on an empty grid |
| Manhattan | $\Delta_r + \Delta_c$ | **no**: a diagonal move costs √2, Manhattan says 2 |

The simulation checks this against the true cost-to-go $h^*$ at every free cell. $h^*$ comes from Dijkstra run *backwards* from the goal, without stopping early.

| Heuristic | Cells where $h > h^*$ | Largest overestimate | Mean $h / h^*$ |
|---|---|---|---|
| Euclidean | 0 % | 0 | 0.81 |
| octile | 0 % | 0 | 0.86 |
| Manhattan | 67.6 % | 3.28 m | 1.00 |

The closer $h$ is to $h^*$ without going over, the fewer cells A* expands. Octile is the tightest admissible choice here. Over 100 random queries:

| Method | Longer than optimal | Worst excess | Mean expanded |
|---|---|---|---|
| BFS | 0 of 100 | 0 | 5602 |
| A*, Manhattan | 6 of 100 | +8.6 % | 336 |
| A*, octile | 0 of 100 | 0 | 531 |
| Weighted A*, w = 2 | 37 of 100 | +17.5 % | 208 |
| Greedy best-first | 46 of 100 | +29.4 % | 164 |

Only the admissible heuristic *guarantees* the optimum. BFS guarantees only the fewest moves: here that happened to be the shortest path every time, but on other random queries (`--seed 2`) it is longer in 6 of 100, by up to 11 %.

## 5. Weighted A*

Ordering the frontier by $f = g + w\,h$ with $w > 1$ makes A* lean harder towards the goal. With an admissible $h$, the path found is never longer than **$w$ times the optimum**:

| w | Length | vs optimal | Expanded | Bound |
|---|---|---|---|---|
| 1.0 | 13.33 m | 0 | 1108 | 13.33 m |
| 1.5 | 13.33 m | 0 | 276 | 20.0 m |
| 2.0 | 13.33 m | 0 | 182 | 26.7 m |
| 5.0 | 13.45 m | +0.9 % | 159 | 66.7 m |

In practice the path is usually far better than the bound. Anytime planners (ARA*) use this: start with a large $w$ to get a path at once, then lower $w$ and improve it while there is time.

## 6. Moves and smoothing

A grid path can only move in 4 or 8 directions:

| Path | Length | Turns | Waypoints |
|---|---|---|---|
| 4-connected | 15.50 m | 14 | 156 |
| 8-connected | 13.33 m | 12 | 119 |
| 8-connected, then line-of-sight shortcuts | 12.84 m | 2 | 4 |

A 4-connected path can be up to √2 (41 %) longer than the straight line between its ends. An 8-connected path can be up to 8 % longer. **Shortcutting** fixes most of this cheaply: from each kept waypoint, jump to the farthest later waypoint that is in plain view. Any-angle planners (Theta*) build the shortcuts into the search itself. Lattice planners use moves a car can actually drive.

## 7. Costmaps

The shortest path through the inflated map touches the inflated walls wherever it turns a corner. Shortest means hugging.

| Planner | Length | Smallest clearance | Mean clearance | Cells where the robot hits a wall |
|---|---|---|---|---|
| Point robot, no inflation | 13.17 m | 0.10 m | 0.73 m | 9 |
| Inflated by the radius (Lesson 11.1) | 13.33 m | 0.30 m | 0.75 m | 0 |
| Inflated, plus a soft cost near walls | 15.41 m | 0.50 m | 1.11 m | 0 |

Clearance is measured from the robot's centre; its edge is 0.25 m closer. Without inflation, the planner happily routes the robot's body through walls. Inflation alone is safe on paper, with no margin for the controller's tracking error (Lesson 8.4) or the localisation error (Module 9).

A **costmap** adds a soft cost. Each cell costs

$$1 + 10\, e^{-(d - r)/0.3\,\text{m}}$$

to enter, where $d$ is its distance to the nearest wall and $r$ is the robot's radius. This keeps the path away from walls wherever there is room, here for 16 % more length. Every cell still costs at least 1, so the octile heuristic stays admissible. This is the layered costmap of ROS navigation: obstacles, inflation, and a decaying cost around them.

## 8. Resolution

| Cell | Grid | Free cells | Dijkstra expanded | A* expanded | Path |
|---|---|---|---|---|---|
| 20 cm | 70 × 45 | 2298 | 2078 (19 ms) | 361 (4 ms) | 13.46 m |
| 10 cm | 140 × 90 | 9204 | 8224 (75 ms) | 1108 (13 ms) | 13.33 m |
| 5 cm | 280 × 180 | 35148 | 31470 (318 ms) | 5339 (59 ms) | 13.35 m |

Halving the cell size quadruples the cells in 2D, and multiplies them by 8 in 3D: Lesson 11.1's curse of dimensionality again. Grid search is the right tool for $(x, y)$ and $(x, y, \theta)$. Beyond that, Lesson 11.3 samples instead.

When the map changes while the robot drives (a door closes, a person steps in), **D\* Lite** and other incremental planners repair the previous search instead of starting again.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Search Lab](tool.html) (works on the course website). **Search**: draw and erase walls, drag the start and goal, and watch BFS, Dijkstra, A* or greedy best-first expand the grid, step by step or all at once, with the heuristic weight on a slider. **Heuristics**: colour every cell by its true cost-to-go, by a heuristic, or by how much the heuristic overestimates. **Costmap**: grow the walls by the robot's radius, add a soft cost near them, and see the path move away from the walls.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Stopping when the goal is *pushed* onto the frontier | Paths that aren't shortest | Stop when the goal is *popped* |
| Not skipping stale heap entries | The same cell expanded many times; slow | Skip a popped cell that is already closed |
| Manhattan distance with diagonal moves | Occasionally longer paths | Octile (or Euclidean) for 8-connected grids |
| Letting diagonals cut corners | Paths that clip wall corners | Allow a diagonal only if both cells beside it are free |
| Planning on the raw map | Paths through walls for a robot with a body | Inflate by the robot's radius (Lesson 11.1) |
| Inflation only | Paths that graze every corner | A soft cost that decays away from walls |
| Cell costs below 1 with an unscaled heuristic | A* no longer optimal | Keep every cost ≥ 1, or scale h by the minimum cost |

---

## Check your understanding

<details>
<summary>1. Why must A* stop when the goal is popped, not when it is first reached?</summary>

When the goal is first reached, it is through some parent. A cheaper route may still be waiting on the frontier. Once the goal is popped, every frontier cell has $f \ge g(\text{goal})$, and with an admissible $h$ no path through them can be cheaper.

</details>

<details>
<summary>2. A* with h = 0 is Dijkstra. What is A* with g ignored?</summary>

Greedy best-first search: it always expands the cell that looks closest to the goal, regardless of how far it has come. It is fast and usually finds a path, but it can be much longer than optimal (up to +29 % in the random queries here), and it can wander deep into dead ends.

</details>

<details>
<summary>3. Why is Manhattan distance inadmissible on an 8-connected grid but admissible on a 4-connected one?</summary>

On a 4-connected grid, every path to a cell $\Delta_r$ rows and $\Delta_c$ columns away needs at least $\Delta_r + \Delta_c$ moves of cost 1, so Manhattan never overestimates. With diagonals, one move of cost √2 covers a row and a column, so the true cost can be as low as the octile distance, which is less than Manhattan.

</details>

<details>
<summary>4. Weighted A* with w = 2 found the optimal path here. Does that make the bound pointless?</summary>

No. The bound is a guarantee for every query; the optimum on one query is luck. Over 100 random queries, 37 of the w = 2 paths were longer than optimal, by up to 17.5 %, which is still well inside the factor of 2.

</details>

<details>
<summary>5. The soft cost made the path 16 % longer. Why might a real robot still reach the goal sooner?</summary>

Away from the walls it can drive faster. Speed limits in a local planner (Lesson 11.5) depend on clearance, and tracking and localisation errors there don't bring it to a stop. A path that grazes corners forces it to crawl.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/11-motion-planning/02-graph-search/sim/search_sim.py
```

It prints all six acts and animates Dijkstra, A* and greedy best-first expanding the building side by side, coloured by expansion order, and then draws each path.

Try:

```bash
# just the numbers
python modules/11-motion-planning/02-graph-search/sim/search_sim.py --headless

# other random queries in act 3
python modules/11-motion-planning/02-graph-search/sim/search_sim.py --seed 2
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/11-motion-planning/02-graph-search
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `neighbors` | A grid as a graph, without cutting corners |
| 2 | `reconstruct_path` | Following the parents back |
| 3 | `bfs` | The fewest moves |
| 4 | `heuristic` | Zero, Manhattan, Euclidean, octile |
| 5 | `astar` | One loop for Dijkstra, A* and weighted A* |
| 6 | `path_cost` | What a path costs |
| 7 | `dijkstra_graph` | The same algorithm on any graph |
| 8 | `cost_to_go` | Dijkstra backwards from the goal |
| 9 | `max_overestimate` | Testing admissibility |
| 10 | `obstacle_distance` | The brushfire distance transform |
| 11 | `costmap` | Inflation plus a soft cost |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- E. W. Dijkstra, "A note on two problems in connexion with graphs", *Numerische Mathematik*, 1959.
- P. E. Hart, N. J. Nilsson and B. Raphael, "A formal basis for the heuristic determination of minimum cost paths", *IEEE Trans. Systems Science and Cybernetics*, 1968.
- S. Koenig and M. Likhachev, "D* Lite", AAAI 2002.
- M. Likhachev, G. Gordon and S. Thrun, "ARA*: anytime A* with provable bounds on sub-optimality", NIPS 2003.
- A. Nash, K. Daniel, S. Koenig and A. Felner, "Theta*: any-angle path planning on grids", AAAI 2007.
- S. M. LaValle, *Planning Algorithms*, Cambridge University Press, 2006, chapter 2.

**Previous:** [11.1 Configuration space](../01-configuration-space/) · **Next:** [11.3 PRM, RRT, RRT*](../03-sampling-planners/)
