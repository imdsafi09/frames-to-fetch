# 11.3 Sampling-based planning: PRM, RRT, RRT*

Lesson 11.1 ended with a wall: a grid over the C-space of a 7-joint arm would need 4.4 trillion cells. Lesson 11.2's grid search is exact and fast in two or three dimensions, and hopeless beyond that.

**Sampling-based planners** never build the C-space. They draw random configurations, ask the collision checker about each one, and connect the free ones into a graph or a tree. The collision checker is the only thing that knows about obstacles. The planners work the same in 2 dimensions or 20, and they are what plans the motion of almost every robot arm today (OMPL, MoveIt).

The price is that the guarantees become probabilistic. These planners find a path, if one exists, with probability approaching 1 as they keep sampling. Their paths are jagged unless you smooth them, or use the variant that keeps improving them.

> **Learning objectives.** By the end of this lesson you can:
> - implement RRT (sample, nearest, steer, check the edge) and explain why it explores so fast
> - build a probabilistic roadmap once and use it for many queries
> - explain the effect of step size, goal bias and narrow passages
> - explain what RRT* adds (choose a parent, rewire) and why that makes it asymptotically optimal
> - smooth a sampled path by shortcutting
> - plan for a 7-joint arm, where no grid could

---

## 1. RRT: a tree that rushes into empty space

A **rapidly-exploring random tree** (LaValle, 1998) grows from the start:

1. **Sample** a random configuration $q_{\text{rand}}$ in the C-space box. With a small probability (the **goal bias**), use the goal instead.
2. **Nearest:** find the tree node $q_{\text{near}}$ closest to it.
3. **Steer:** move from $q_{\text{near}}$ towards $q_{\text{rand}}$ by at most one **step**, giving $q_{\text{new}}$.
4. **Check** the edge $q_{\text{near}} \to q_{\text{new}}$ at a fine resolution (Lesson 11.1, act 4). If it is free, add $q_{\text{new}}$ with parent $q_{\text{near}}$.
5. Stop when a new node can see the goal.

Why does it explore so fast? A node's chance of being the nearest one is proportional to its **Voronoi region**: the part of the space closer to it than to any other node. Nodes on the frontier of the tree, facing large unexplored areas, have huge Voronoi regions, so they are extended most often. The tree is pulled into empty space.

## 2. The simulation: a field of walls and posts

A point robot crosses a 10 × 10 m field with three walls and six posts, from (1, 1) to (9, 9). Every edge is checked every 5 cm. As a reference, A* on a 5 cm grid followed by line-of-sight shortcuts (Lesson 11.2) gives a 15.44 m path, close to the true optimum.

With RRT (step 0.5 m, goal bias 5 %), one run takes 622 iterations, 262 nodes and 165 ms. Its path is 19.26 m. Over 30 runs:

| | |
|---|---|
| Succeeded within 5000 iterations | 30 of 30 |
| Iterations | median 489 (271–703) |
| Time | median 136 ms |
| Path length / reference | median 1.43, worst 1.67 |
| After shortcutting | median 1.047, worst 1.093 |

RRT is fast and reliable, and its raw paths are about 40 % too long: a random walk of half-metre steps. **Shortcutting** fixes most of that. Pick two random points along the path; if the straight segment between them is free, replace everything in between with it; repeat. After 200 tries the paths are within about 5 % of the optimum.

## 3. The two knobs: step size and goal bias

Median iterations to a path, over 10 runs:

| Step \ goal bias | 0 | 0.05 | 0.2 | 0.5 |
|---|---|---|---|---|
| 0.25 m | 1334 | 923 | 952 | 1949 |
| 0.5 m | 514 | 464 | 530 | 856 |
| 1.0 m | 225 | 267 | 314 | 577 |
| 2.0 m | 240 | 266 | 254 | 471 |

- **Longer steps** cross open space in fewer iterations, but beyond about 1 m the gain stops: long extensions keep running into obstacles. Each long edge also costs more to check. In a cluttered space, or for an arm whose links sweep a lot of space per radian, the step must stay small.
- **Goal bias** helps a little when the steps are small. Too much makes RRT greedy (Lesson 11.2): with a bias of 0.5 it keeps trying to drive straight at the goal and into the same wall. Only the random samples pull it round.

## 4. Narrow passages

The same field with a single wall across it at x = 5, and one gap:

| Gap | Share of the field | Median iterations | Failures (10 000 iterations) |
|---|---|---|---|
| 2 m | 0.8 % | 120 | 0 of 10 |
| 1 m | 0.4 % | 130 | 0 of 10 |
| 0.5 m | 0.2 % | 232 | 0 of 10 |
| 0.25 m | 0.1 % | 538 | 0 of 10 |
| 0.1 m | 0.04 % | 1901 | 3 of 10 |

To get through, the tree must grow into the passage, and uniform samples rarely land there. The work grows steeply as the passage shrinks. For an arm reaching into a shelf or threading a tool through a gap, narrow passages are the rule, not the exception. Remedies sample more densely where it matters: near obstacles (Gaussian sampling), in the middle of narrow gaps (bridge test), or in a band around the obstacles.

## 5. PRM: build once, query many times

A **probabilistic roadmap** (Kavraki et al., 1996) separates the two jobs:

- **Build:** sample $n$ free configurations and join each to its $k$ nearest neighbours wherever the edge is free.
- **Query:** connect the start and goal to the roadmap, then run Dijkstra or A* over it (Lesson 11.2).

Building 1000 samples into a roadmap takes 754 ms. After that, each of 25 random queries takes about 6 ms, against 53 ms for running RRT from scratch each time. A robot working in a fixed cell (a factory arm, a warehouse floor) builds once and answers thousands of queries.

The roadmap is only as good as its samples. On the narrow-passage field (0.25 m gap), with 20 queries from one side of the wall to the other:

| Samples | Components | Queries answered |
|---|---|---|
| 100 | 2 | 0 of 20 |
| 300 | 1 | 20 of 20 |
| 3000 | 1 | 20 of 20 |

With 100 samples, nothing landed near the gap, and the roadmap is two islands.

## 6. RRT*: paths that keep improving

RRT's path is fixed once found, and more iterations never shorten it. **RRT\*** (Karaman and Frazzoli, 2011) changes two things whenever it adds $q_{\text{new}}$:

1. **Choose the parent:** among all nodes within a radius $r$, connect $q_{\text{new}}$ to the one that gives it the cheapest path from the start, not just to the nearest.
2. **Rewire:** for each of those neighbours, if going through $q_{\text{new}}$ is cheaper than its current path, make $q_{\text{new}}$ its parent, and update the costs of everything below it.

The radius shrinks as the tree grows, $r = \min\big(\eta,\ \gamma\, (\log n / n)^{1/d}\big)$. That is just large enough for the tree to keep improving. RRT* is **asymptotically optimal**: its path converges to the shortest one as the iterations go to infinity. Path length relative to the reference (median of 5 runs):

| Iterations | 500 | 1000 | 2000 | 4000 |
|---|---|---|---|---|
| RRT* | 1.24 | 1.18 | 1.09 | 1.04 |
| RRT (any number) | 1.43 | | | |
| RRT + shortcutting | 1.047 | | | |

4000 iterations take 1.6 s here, ten times longer than RRT plus shortcutting, which gets almost as close. Shortcutting can only straighten the path RRT happened to find. It can't move the path to the other side of an obstacle, into a different **homotopy class**; RRT* can. Informed RRT* and BIT* speed up the improvement by sampling only where a shorter path could be.

## 7. Seven joints

A planar arm of seven links (0.25 m each) reaches from the left to a spot threaded between two posts on the right. Moving every joint straight to its goal angle collides.

| Planner | Result |
|---|---|
| RRT (goal bias 10 %) | no path within 5000 iterations (3509 nodes, 1.8 s) |
| **RRT-Connect** | path after 529 iterations, 287 nodes, 0.22 s |
| ... then shortcutting | 14.35 rad → 6.82 rad of joint motion; free when re-checked at 0.005 rad |

**RRT-Connect** (Kuffner and LaValle, 2000) grows a tree from each end. Each iteration extends one tree towards a random sample, then pulls the other tree towards the new node, step after step, until the two meet or the pull is blocked. It is greedy where the space is open and random where it isn't, and it is the default planner in MoveIt.

Here the two trees together held 287 nodes. Lesson 11.1's grid, at 64 cells per joint, would have needed 64⁷ = 4 398 046 511 104.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the RRT Lab](tool.html) (works on the course website). **RRT**: watch the tree grow live, with the step size and goal bias on sliders; drag the start and goal, and draw obstacles. **RRT\***: watch the path shorten as the tree rewires, with the cost against iterations plotted beside it. **PRM**: sample a roadmap, then drag the start and goal and see each query answered instantly, or not, when the roadmap is too sparse to cross a narrow gap.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Checking only the new node, not the edge to it | Paths through thin walls | Check every edge, finely enough for the clearance |
| A step much larger than the obstacles | Most extensions fail; the tree barely grows | A step of the order of the clearances |
| Too much goal bias | The tree keeps hitting the same obstacle | 5–10 %; RRT-Connect for greediness done right |
| Using RRT's raw path | Jerky, much too long motions | Shortcut it, then smooth or time-parameterise it |
| Expecting RRT to improve with time | The same long path, however long it runs | RRT* (or shortcutting, which stays in one homotopy class) |
| Euclidean distance on joint angles that wrap | A 6 rad move where 0.28 rad would do | Wrap angle differences (Lesson 11.1), or respect joint limits |
| Concluding "no path" from a failed run | A real passage missed by too few samples | Sampling planners can't prove that no path exists |

---

## Check your understanding

<details>
<summary>1. Why does RRT grow towards unexplored space instead of thickening around the start?</summary>

A random sample is attached to its nearest node, so each node is picked with probability proportional to its Voronoi region. Nodes on the edge of the tree face large empty regions, so their Voronoi regions are large, and they get extended most. Interior nodes are crowded by their neighbours and rarely win.

</details>

<details>
<summary>2. RRT reports no path after 10 000 iterations. Does that mean none exists?</summary>

No. Sampling-based planners are **probabilistically complete**: if a path exists, the probability of finding it goes to 1 as the samples go to infinity. A finite run proves nothing, especially through a narrow passage: here a 0.1 m gap defeated 3 of 10 runs. Only a complete method (a fine enough grid, exact cell decomposition) can prove that no path exists.

</details>

<details>
<summary>3. When would you choose PRM over RRT?</summary>

When the environment stays the same and you will plan many times: a fixed work cell, a warehouse map. The roadmap's building cost is paid once and each query is then a fast graph search. For a single query in a changing environment, RRT (or RRT-Connect) is cheaper, because it grows only as much tree as that query needs.

</details>

<details>
<summary>4. Why does shortcutting get within 5 % of the optimum, yet RRT* is still worth having?</summary>

Shortcutting only straightens the path RRT found, keeping it on the same side of every obstacle. If RRT went the long way round a post, the shortcut path still goes round it that way. RRT* keeps rewiring the whole tree, so it can switch to the other side when that is shorter. Over infinite time, it converges to the optimum.

</details>

<details>
<summary>5. Why did plain RRT fail on the 7-joint arm while RRT-Connect succeeded easily?</summary>

In 7 dimensions, the goal is a tiny target. A tree from the start reaches it only by luck or by goal bias, and goal bias keeps driving the arm into the posts it has to thread between. RRT-Connect grows a second tree out of the goal's own neighbourhood and greedily joins the two through open space. Each tree only has to get partway.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/11-motion-planning/03-sampling-planners/sim/sampling_sim.py
```

It prints all six acts (about a minute; acts 2 and 3 repeat RRT many times) and animates three panels:

- RRT growing across the field, then its path and its shortcut
- RRT*'s rewired tree after 4000 iterations, with its path beside the reference
- the 7-joint arm following its RRT-Connect path

Try:

```bash
# just the numbers
python modules/11-motion-planning/03-sampling-planners/sim/sampling_sim.py --headless

# other random runs in acts 1, 4 and 6
python modules/11-motion-planning/03-sampling-planners/sim/sampling_sim.py --seed 2
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/11-motion-planning/03-sampling-planners
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `sample_free` | Rejection sampling |
| 2 | `nearest` | The nearest node |
| 3 | `steer` | One step towards the sample |
| 4 | `segment_free` | Checking an edge |
| 5 | `extract_path` | Following the parents |
| 6 | `path_length` | What a path costs |
| 7 | `rrt` | The whole RRT loop |
| 8 | `prm_build` | A roadmap |
| 9 | `prm_query` | Connecting to it and searching it |
| 10 | `rrt_star` | Choose a parent, rewire, update descendants |
| 11 | `shortcut` | Random shortcuts |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- S. M. LaValle, "Rapidly-exploring random trees: a new tool for path planning", Technical report TR 98-11, Iowa State University, 1998.
- L. E. Kavraki, P. Švestka, J.-C. Latombe and M. H. Overmars, "Probabilistic roadmaps for path planning in high-dimensional configuration spaces", *IEEE Trans. Robotics and Automation*, 1996.
- J. J. Kuffner and S. M. LaValle, "RRT-Connect: an efficient approach to single-query path planning", ICRA 2000.
- S. Karaman and E. Frazzoli, "Sampling-based algorithms for optimal motion planning", *International Journal of Robotics Research*, 2011.
- J. D. Gammell, S. S. Srinivasa and T. D. Barfoot, "Informed RRT*", IROS 2014.
- I. A. Şucan, M. Moll and L. E. Kavraki, "The Open Motion Planning Library", *IEEE Robotics & Automation Magazine*, 2012.

**Previous:** [11.2 Graph search: BFS, Dijkstra, A*](../02-graph-search/) · **Next:** [11.4 Potential fields](../04-potential-fields/)
