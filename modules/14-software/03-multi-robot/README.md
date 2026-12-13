# 14.3 Multi-robot systems

One robot needs to know where it is, where to go and how to get there. A team of robots also has to settle questions that never come up for one:
- **who does which job;**
- **how to agree on anything** when there is no leader and each robot can only talk to a few others;
- **how to keep out of each other's way,** both moment to moment and when planning routes through a shared space.

This lesson takes each of these in turn, with the standard tool for each and a measurement of what it buys. Everything is plain NumPy, and the same functions run in the simulation, the exercises and the tool.

> **Learning objectives.** By the end of this lesson you can:
> - assign robots to tasks greedily, by auction and optimally, and say what each costs
> - describe who can talk to whom as a graph, and read its Laplacian
> - run consensus and formation control, and predict their speed from the graph's algebraic connectivity
> - compute the time to collision between two moving robots, and choose velocities with velocity obstacles and reciprocal velocity obstacles
> - plan paths for several robots in space and time, one after another (prioritized planning)
> - say what lost messages and limited radio range do to all of the above

---

## 1. Who does which job

Eight robots, eight tasks at random spots in a yard, and the cost of robot $i$ doing task $j$ is the distance $C_{ij}$ between them. An **assignment** gives each robot a different task. The goal is to minimize the total distance.

Three ways to do it:
- **Greedy:** take the cheapest remaining robot–task pair, again and again. Simple, and short-sighted: grabbing the cheapest pair early can leave robots with only expensive leftovers.
- **Optimal:** the Hungarian algorithm solves it exactly in $O(n^3)$, but it needs all the costs in one place.
- **Auction** (Bertsekas): every task has a price, starting at zero. A robot without a task looks at the value $-C_{ij} - p_j$ of every task, bids for the best one, and raises its price by the gap to the second-best value plus a small $\varepsilon$. Whoever held that task is outbid and bids again. Each robot needs only its own costs and the current prices, so this runs over a network with no central planner. It ends within $n\varepsilon$ of the optimum.

Over 200 random yards (seed 0):

| Method | Total distance (mean) | Above optimal: mean | Worst | Longest single trip |
|---|---|---|---|---|
| Greedy, cheapest pair first | 24.74 m | 10.0 % | 38.1 % | 7.93 m |
| Auction, $\varepsilon$ = 0.01 m | 22.50 m | 0.0 % | 0.1 % | 5.71 m |
| Optimal | 22.50 m | – | – | 5.70 m |

The auction needed 47 bids on average for 8 robots. Note the last column: minimizing the *total* distance is not the same as minimizing the *longest* trip, and the longest trip sets when the whole job is finished. Which one you want depends on the job.

---

## 2. Agreeing without a leader

Who can talk to whom is a **graph**: robots are nodes, and an edge joins two that can exchange messages. Write it as an adjacency matrix $A$, with $A_{ij} = 1$ for an edge, and let $D$ be the diagonal matrix of each robot's number of neighbours. The **graph Laplacian** is

$$L = D - A, \qquad (L x)_i = \sum_j A_{ij} (x_i - x_j).$$

**Consensus** is the simplest distributed algorithm there is. Each robot holds a number (a temperature reading, an estimate of a target's position) and repeatedly moves it towards its neighbours':

$$x \leftarrow x - \varepsilon L x .$$

Because $L$'s rows and columns sum to zero, the sum of the $x_i$ never changes. On a connected graph, with $\varepsilon$ below one over the largest degree, everyone converges to the exact **average** of the starting values, although nobody ever sees more than their neighbours.

How fast depends on $\lambda_2$, the second-smallest eigenvalue of $L$, called the **algebraic connectivity**. It is zero exactly when the graph falls apart into pieces, and the larger it is, the faster information mixes. For 10 robots, with $\varepsilon = 1/(2 \cdot \text{max degree})$:

| Graph | Links | $\lambda_2$ | Steps until everyone is within 1 % of the average |
|---|---|---|---|
| A line | 9 | 0.098 | 59 |
| A ring | 10 | 0.382 | 24 |
| A ring plus chords | 20 | 3.000 | 7 |
| Everyone to everyone | 45 | 10.000 | 6 |

Closing a line into a ring adds one link, quadruples $\lambda_2$, and here more than halves the time. A few long-range links (the chords) do as much as connecting everyone.

**Rendezvous** is consensus on positions: each robot moves towards its neighbours, and they meet. But real radios have a range, so the graph is a **disk graph**, an edge wherever two robots are within range $r$, and it changes as they move. Twelve robots scattered over 20 m × 20 m:

| Radio range | Connected at the start | Groups at the end | Largest group |
|---|---|---|---|
| 4 m | no | 10 | 2 |
| 6 m | no | 5 | 6 |
| 9 m | no | 2 | 9 |
| 14 m | yes | 1 | 12 |

A robot only moves towards those it can hear, so groups that start out of range of each other meet separately and never find each other. For a team, connectivity is not a detail: it decides whether the algorithm works at all.

---

## 3. Formations

To hold a shape instead of meeting at a point, give each robot a desired offset $d_i$ (a corner of a hexagon, a place in a line) and run consensus on $x_i - d_i$:

$$x_i \leftarrow x_i + \varepsilon \sum_j A_{ij} \big( (x_j - x_i) - (d_j - d_i) \big).$$

Each robot only corrects its offset from its neighbours. Six robots from random starts form a hexagon of radius 2 m:

| Graph | Steps until the shape is within 1 cm | Centre of the hexagon | Average of the starts |
|---|---|---|---|
| Ring | 43 | (−3.52, −1.04) | (−3.52, −1.04) |
| Everyone to everyone | 18 | (−3.52, −1.04) | (−3.52, −1.04) |

The shape comes from the offsets. *Where* it ends up comes from the starts, because the average is conserved, just as in consensus. To steer the formation, one robot (the leader) ignores the rule and moves, and the rest follow it through the graph.

---

## 4. Getting out of each other's way

Planning around obstacles (Module 11) assumes the obstacles stand still. Other robots don't. The basic question is when two robots will collide if both keep their velocities. With $p$ the other robot's position relative to this one, $v$ this robot's velocity relative to the other's, and $R$ the sum of their radii, the **time to collision** is the smallest $t \ge 0$ with

$$\lVert p - v t \rVert = R,$$

a quadratic in $t$. If it has no non-negative root, they never meet.

The set of this robot's velocities that lead to a collision within a time horizon $\tau$ is the **velocity obstacle**: a cone in velocity space, pointing at the other robot. Avoiding collisions means choosing a velocity outside every neighbour's cone, as close as possible to the one you want (straight at the goal).

That works against obstacles that keep their velocity, but two robots both doing it oscillate. Each assumes the other will keep coming, so both swerve. In the next step each sees that the other has swerved and the way is clear, so both swing back, and so on. **Reciprocal velocity obstacles** (van den Berg et al.) fix this by assuming the other robot does half the avoiding: a candidate velocity $v$ is tested as if it were $2v - v_\text{current}$. Each robot then only moves halfway out of the cone, and between them the two clear it.

Eight robots of radius 0.3 m on a circle of radius 4 m swap to the opposite side. All of them meet in the middle. Each picks a velocity from 129 candidates (32 directions at 4 speeds, plus stopping), with $\tau$ = 2 s:

| Method | Collisions | Closest pair | All arrived | Path / straight line | Heading wiggle |
|---|---|---|---|---|---|
| None (straight at the goal) | 28 | 0.00 m | 8.3 s | 0.99 | 0° |
| Velocity obstacles | 15 | 0.10 m | 11.3 s | 1.08 | 2 292° |
| Reciprocal velocity obstacles | 0 | 0.61 m | 11.8 s | 1.04 | 546° |

"Heading wiggle" adds up every change of heading over the run, averaged per robot. Velocity obstacles turn back and forth so much that robots swing *into* each other: 15 collisions, even though every step's choice was collision-free *if the others kept their velocity*. Reciprocal velocity obstacles leave a quarter of the wiggle and no collisions, keeping 0.61 m apart (the combined radius is 0.6 m). Nobody communicated: each robot only needs to see the others' positions and velocities.

Some wiggle remains, because eight robots meeting in one spot is a real crowd and the candidate velocities are coarse. ORCA, the production version, solves for the best velocity exactly with a small linear program, and is what most multi-robot and crowd simulators use.

---

## 5. Planning routes together

In a warehouse the paths are known in advance and the aisles are narrow, so reacting at the last moment is too late. Plan in **space and time** instead: a robot's state is (cell, time step), it may move to a neighbouring cell or *wait*, and a cell is blocked at a time if another robot is there at that time.

**Prioritized planning** plans the robots one at a time, in some order. Each robot runs A* in space and time around the earlier robots' paths, which it treats as moving obstacles. It must also avoid two robots swapping cells in one step (passing through each other), and it may only stop at its goal if nobody is scheduled to pass through later.

A 24 × 12 warehouse with three rows of shelves. Robots start at the dock and go to random pick points, 20 runs each:

| Robots | Independent shortest paths: collisions per run | Prioritized: solved | Makespan | Sum of path lengths, vs ignoring each other |
|---|---|---|---|---|
| 4 | 0.6 | 20 of 20 | 17.7 steps | +1.7 % |
| 8 | 11.0 | 20 of 20 | 19.1 steps | +9.9 % |
| 11 | 17.0 | 20 of 20 | 22.1 steps | +7.4 % |

Each robot's own shortest path ignores the others: with 8 robots that's 11 collisions per run. Prioritized planning removes them all, for up to 10 % more steps in total (a wait counts as a step).

Prioritized planning is neither optimal nor **complete**. An early robot can park on the only way through for a later one, and then no path exists for that order. The fix is to try another order. Optimal multi-robot planners (conflict-based search, CBS) exist, but their cost grows quickly with the number of robots. Prioritized planning is what most warehouses actually start from.

---

## 6. When messages get lost

Radio links drop packets. Run the ring-plus-chords consensus again, losing each message with probability $p$. Here a link either works both ways in a step or not at all, and the true average is 1:

| Messages lost | Steps until within 1 % | Average when done |
|---|---|---|
| 0 % | 7 | 1.000000 |
| 30 % | 10 | 1.000000 |
| 60 % | 21 | 1.000000 |
| 90 % | 68 | 1.000000 |

Losses slow consensus down but don't bias it, as long as two conditions hold:
- **every exchange is symmetric:** both robots update with each other's value, or neither does, so the sum is still conserved;
- **the graph is connected over time:** not necessarily at every instant.

If only one side updates, the sum drifts and the team agrees, confidently, on the wrong value. That is why distributed algorithms are designed around what happens to every message, not just the ones that arrive.

---

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Swarm Lab](tool.html) (works on the course website). **Consensus**: drag robots around, set the radio range, and watch the communication graph, $\lambda_2$ and the robots rendezvous or form a shape. **Avoidance**: robots swap across a circle with nothing, velocity obstacles or reciprocal velocity obstacles; click a robot to see its velocity obstacle cones. **Warehouse**: independent paths against prioritized planning, step by step, with conflicts marked.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---|---|---|
| Greedy task allocation | 10 % more travel on average, sometimes 40 % | An auction (distributed) or the Hungarian algorithm (central) |
| Minimizing total cost when time matters | One robot gets a very long trip and the job takes longest | Minimize the largest cost instead (a bottleneck assignment) |
| Consensus step $\varepsilon$ too large | Values oscillate and grow | $\varepsilon < 1/\text{max degree}$ |
| Assuming the graph stays connected | The team splits into groups that never meet | Check $\lambda_2 > 0$; add a constraint that keeps links |
| Plain velocity obstacles between robots that all avoid | Oscillation, and collisions while swinging back | Reciprocal velocity obstacles or ORCA |
| Planning each robot alone | Collisions in narrow aisles | Plan in space and time around the others |
| Forgetting swaps in space-time planning | Two robots pass through each other | Forbid moving into a cell that the other robot is leaving towards you |
| One-sided updates over lossy links | Consensus converges to the wrong value | Symmetric exchanges, or algorithms designed for asymmetry (push-sum) |

---

## Check your understanding

<details>
<summary>1. Greedy assignment found 1 + 100 = 101 for the costs [[1, 2], [2, 100]]. What is the optimum, and how does an auction find it?</summary>

The optimum is 2 + 2 = 4: robot 0 takes task 1 and robot 1 takes task 0. Greedy takes the cheapest pair, robot 0 → task 0 at 1, which leaves robot 1 with the 100. In the auction, robot 0 bids first for task 0 and raises its price by the gap to its second choice, 1 + ε. Robot 1 then values task 0 at −2 − 1 − ε and task 1 at −100, so it outbids robot 0 for task 0. Robot 0 bids again and takes task 1, still priced at 0, whose value −2 now beats task 0's. The prices carry the information that task 0 is worth much more to robot 1 than to robot 0.

</details>

<details>
<summary>2. Why does consensus end at the exact average, and why is a line of 10 robots so much slower than everyone-to-everyone?</summary>

Each column of $L$ sums to zero, so $\mathbf{1}^\top x$ (the sum) is the same after every step. On a connected graph the only fixed points have all values equal, and with the sum fixed that value must be the average. In the long run the slowest pattern of disagreement shrinks by a factor $1 - \varepsilon\lambda_2$ per step. On a line, $\lambda_2 \approx 0.1$: the two ends hear about each other only through eight robots in between, and a difference between the two halves of the line fades slowly. With everyone connected, $\lambda_2 = n = 10$ and every disagreement fades fast. (The table's step counts differ by less than the $\lambda_2$ values do, because the starting values aren't all in the slowest pattern.)

</details>

<details>
<summary>3. Two robots 10 m apart drive straight at each other at 1 m/s each. Their combined radius is 1 m. When do they touch?</summary>

The relative speed is 2 m/s and they touch when the gap is 1 m, so after $(10 - 1)/2 = 4.5$ s. In the formula, $\lVert p - v t \rVert = R$ with $p = (10, 0)$, $v = (2, 0)$ and $R = 1$ gives $10 - 2t = 1$.

</details>

<details>
<summary>4. Why do two robots using plain velocity obstacles oscillate, and how do reciprocal velocity obstacles stop it?</summary>

Each robot assumes the other keeps its current velocity. Both see a collision coming and both swerve fully. In the next step, each sees that the other has swerved, so its own preferred velocity (straight at the goal) is safe again, and both swing back into a collision course. Reciprocal velocity obstacles assume the other robot will do half the avoiding: robot A picks $v$ so that $2v - v_\text{current}$ is outside the cone, which means it only moves halfway out. B does the same, and together they leave the cone exactly once, with no reason to swing back.

</details>

<details>
<summary>5. Prioritized planning solved every warehouse here. Construct a case where it fails for one order but works for another.</summary>

A dead-end corridor with two robots. Robot A starts deep inside and wants to leave; robot B starts outside and wants to go to the end of the corridor. If B is planned first, its path goes in and it stays at the end; A, planned second, can't get past B in a one-cell-wide corridor. Planned the other way round, A leaves first and B goes in afterwards. Prioritized planning can't fix the first order by itself, because B's plan is fixed by the time A is planned.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/14-software/03-multi-robot/sim/multi_sim.py
```

It prints all six acts (about 10 s) and then animates the circle swap with velocity obstacles and reciprocal velocity obstacles side by side, and the robots in the warehouse.

Try:

```bash
# just the numbers
python modules/14-software/03-multi-robot/sim/multi_sim.py --headless

# other yards, robots and warehouses
python modules/14-software/03-multi-robot/sim/multi_sim.py --seed 2

# save the animation
python modules/14-software/03-multi-robot/sim/multi_sim.py --save multi.gif
```

Then change the radio ranges, the time horizon `2.0` passed to `choose_velocity`, or the number of robots in the warehouse, and run it again.

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/14-software/03-multi-robot
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `disk_graph` | Who can talk to whom |
| 2 | `graph_laplacian` | The graph as a matrix |
| 3 | `algebraic_connectivity` | How well connected |
| 4 | `consensus_step` | Agreeing with your neighbours |
| 5 | `formation_step` | Holding a shape |
| 6 | `greedy_assignment` | Cheapest pair first |
| 7 | `auction_assignment` | Robots bidding for tasks |
| 8 | `time_to_collision` | When two robots meet |
| 9 | `choose_velocity` | Velocity obstacles, plain and reciprocal |
| 10 | `space_time_astar` | Planning around other robots' paths |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- D. P. Bertsekas, "The auction algorithm: a distributed relaxation method for the assignment problem", *Annals of Operations Research*, 14, 1988.
- R. Olfati-Saber, J. A. Fax and R. M. Murray, "Consensus and cooperation in networked multi-agent systems", *Proceedings of the IEEE*, 95(1), 2007.
- F. Bullo, J. Cortés and S. Martínez, *Distributed Control of Robotic Networks*, Princeton University Press, 2009 (free online).
- J. van den Berg, M. Lin and D. Manocha, "Reciprocal velocity obstacles for real-time multi-agent navigation", ICRA 2008; and J. van den Berg, S. J. Guy, M. Lin and D. Manocha, "Reciprocal n-body collision avoidance" (ORCA), ISRR 2009.
- D. Silver, "Cooperative pathfinding", AIIDE 2005 (prioritized planning in space and time); G. Sharon et al., "Conflict-based search for optimal multi-agent pathfinding", *Artificial Intelligence*, 219, 2015.

**Previous:** [14.2 Moving the course's algorithms into ROS 2 nodes](../02-ros2-nodes/) · **Next:** [15.1 Capstone: an autonomous mobile manipulator](../../15-capstone/01-mobile-manipulator/)
