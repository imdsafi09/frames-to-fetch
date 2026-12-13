# 11.5 Local planning: the Dynamic Window Approach

Lesson 11.4's potential field turns obstacles into forces and moves the robot downhill. It ignores something every real mobile robot has: **dynamics**. A wheeled robot driving at 1 m/s can't stop on the spot or turn on a dime, so a direction that is free now may still lead into a wall. The force also says which way to go, but not how fast.

The **Dynamic Window Approach** (Fox, Burgard and Thrun, 1997) chooses velocities instead of directions. Ten times a second it asks: of the velocities the motors can reach in the next 0.1 s, which one would I like to drive, given where it takes me in the next 2 s? It tries them all, drops those it couldn't stop in time for, scores the rest, and drives the best. It is still one of the most used local planners: the ROS navigation stack shipped a DWA local planner for years, and its successors still roll out and score velocities the same way.

> **Learning objectives.** By the end of this lesson you can:
> - predict a differential-drive robot's motion under constant $(v, \omega)$ as an exact arc
> - build the dynamic window from the acceleration limits
> - decide whether a velocity is admissible: can the robot still stop before the obstacle?
> - score candidate velocities by heading, distance and speed, and choose the weights
> - recognise DWA's deadlocks and fix them by following a global path
> - avoid moving obstacles by predicting them in the rollouts

---

## 1. Arcs in velocity space

A differential-drive robot (Lesson 8.1) is commanded with a forward speed $v$ and a turn rate $\omega$. Its pose is $(x, y, \theta)$. If both stay constant for a time $\Delta t$, it drives an arc of radius $v/\omega$, and the motion can be computed exactly:

$$
\begin{aligned}
x' &= x + \frac{v}{\omega} \big( \sin(\theta + \omega \Delta t) - \sin\theta \big) \\
y' &= y - \frac{v}{\omega} \big( \cos(\theta + \omega \Delta t) - \cos\theta \big) \\
\theta' &= \theta + \omega \Delta t
\end{aligned}
$$

For $\omega = 0$ it is the straight line $x' = x + v \Delta t \cos\theta$, $y' = y + v \Delta t \sin\theta$. Repeating the step for $T$ seconds gives a **rollout**: the path the robot would follow if it kept $(v, \omega)$ that long.

So every point of the **velocity space**, the $(v, \omega)$ plane, is a whole arc in the world. DWA searches that plane, which has two dimensions whatever the clutter, instead of the space of paths.

## 2. The dynamic window

The motors limit the velocities themselves, $0 \le v \le v_{\max}$ and $|\omega| \le \omega_{\max}$. Here we don't drive backwards. They also limit how fast velocities change: $|\dot v| \le a_v$ and $|\dot\omega| \le a_\omega$. In one control period $\Delta t$, from the current $(v_c, \omega_c)$, the only reachable velocities are

$$
V_d = [\, v_c - a_v \Delta t,\; v_c + a_v \Delta t \,] \times [\, \omega_c - a_\omega \Delta t,\; \omega_c + a_\omega \Delta t \,]
$$

intersected with the limits. This small rectangle is the **dynamic window**. It moves with the robot through velocity space. With our robot ($a_v = 1$ m/s², $a_\omega = 3$ rad/s², $\Delta t = 0.1$ s) it is only 0.2 m/s by 0.6 rad/s. DWA samples it on a grid, here 7 speeds × 15 turn rates, and evaluates each sample.

The window isn't only an efficiency trick. A velocity outside it can't be reached in the next period, so the arc that was checked for it is not the arc the robot will drive.

## 3. Admissible velocities

Each rollout is checked against the obstacles. Inflate the robot to a circle of radius $r$, which here is 0.2 m plus a 0.1 m safety margin, and walk along the rollout. $\text{dist}(v, \omega)$ is the arc length to the last pose before the circle first touches an obstacle, or infinity if it never does within $T$.

At speed $v$, braking at $a_v$ takes $v^2 / (2 a_v)$ metres. The robot also keeps its current command for one more period before the next decision. So a velocity is **admissible** only if

$$
v\, \Delta t + \frac{v^2}{2 a_v} \le \text{dist}(v, \omega)
$$

Choose only admissible velocities and the robot can always stop before hitting anything: this is DWA's safety guarantee. $v = 0$ always passes the test, so there is always something to choose.

## 4. The objective

Among the admissible velocities in the window, DWA maximises

$$
G(v, \omega) = \alpha\, \frac{\text{heading}}{\pi} + \beta\, \frac{\min(\text{dist}, d_{\text{cap}})}{d_{\text{cap}}} + \gamma\, \frac{v}{v_{\max}}
$$

- **heading** $= \pi - |\text{bearing error}|$ at the end of the rollout: how directly the arc ends up facing the goal.
- **dist**, capped at $d_{\text{cap}}$: how much room the arc leaves before an obstacle. Without the cap, every arc into open space would win by an arbitrary margin.
- **speed**: progress.

Each term is scaled to $[0, 1]$, so the weights compare like with like. Fox et al. also smooth each term over neighbouring velocities. Here $\alpha = 0.5$, $\beta = 2$, $\gamma = 1$, $d_{\text{cap}} = 2$ m. Then the chosen command goes to the motors, the robot moves for 0.1 s, and the whole thing runs again.

## 5. The simulation: it works

In a 10 × 10 m field of 8 posts, a robot (radius 0.2 m; $v_{\max} = 1$ m/s, $\omega_{\max} = 2$ rad/s) starts at (1, 1) facing east, with the goal at (9, 9):

| | |
|---|---|
| Outcome | reaches the goal in 15.0 s |
| Path | 12.15 m, 1.07 × the straight line |
| Speed | top 1.00 m/s, mean 0.81 m/s |
| Largest accelerations | 1.00 m/s² and 3.00 rad/s², exactly at the limits and never beyond |
| Closest approach | 0.10 m: the safety margin, as planned |
| Work per decision | 105 rollouts of 21 poses: 1.0 ms here in NumPy, against a 100 ms period |

Unlike the potential field, the robot drives a path its motors can follow. Its speed and turn rate change only as fast as the limits allow.

## 6. Why the window and the braking check

The same robot in 20 random fields of 12 posts, from (1, 1) to (9, 9), with parts of DWA switched off. "Stuck" means it stood still for 5 s:

| Variant | Goal | Collision | Stuck | Median time | Commands it couldn't follow |
|---|---|---|---|---|---|
| Full DWA | 20 | 0 | 0 | 14.4 s | 0 % |
| No braking check | 20 | 0 | 0 | 14.4 s | 0 % |
| No dist term ($\beta = 0$) | 2 | 0 | 18 | 14.2 s | 1 % |
| No dist term and no braking check | 1 | **19** | 0 | 14.2 s | 0 % |
| No window (any velocity, reachable or not) | 0 | 2 | 18 | – | **44 %** |

The dist term and the braking check overlap. With the dist term the robot avoids tight arcs anyway, so switching off the check changes nothing here. Without the dist term the check still prevents every collision, but the robot only turns away when it must brake, so it drives up to posts and stalls in front of them. Switch off both and 19 of 20 runs end in a post. The check is the guarantee; the dist term makes the guarantee rarely needed.

Without the window, DWA scores velocities the robot can't reach. 44 % of its commands were out of reach of the motors. The robot drove something else, so the arc that was checked was not the arc it followed. In these runs it never reached the goal.

## 7. The weights

The same 20 fields:

| $\alpha$ heading | $\beta$ dist | $\gamma$ speed | Goal | Collision | Stuck | Median time |
|---|---|---|---|---|---|---|
| 0.5 | 2 | 1 | 20 | 0 | 0 | 14.4 s |
| 1 | 1 | 0.5 | 4 | 0 | 16 | 14.8 s |
| 1 | 2 | 1 | 11 | 0 | 9 | 14.6 s |
| 0.5 | 2 | 0.5 | 11 | 0 | 9 | 14.6 s |
| 0.5 | 2 | 2 | 19 | 0 | 1 | 12.3 s |
| 0.5 | 0 | 1 | 2 | 0 | 18 | 14.2 s |

No row has a collision: the braking check is what prevents collisions, not the weights. The weights decide whether the robot gets anywhere. Heading pulls it straight at the goal. With too much of it the robot drives up to any post near the straight line and sits in front of it, because every turn away lowers the heading score more than it gains. Dist makes it turn early, towards open space, and speed keeps it moving. The weights have to be tuned for each robot and environment, which is the usual complaint about DWA.

## 8. Deadlocks, and a global path

Even well tuned, DWA is a local method, and it has local minima much like the potential field's (Lesson 11.4). The robot starts at (1, 5), facing east:

| Trap | DWA alone | DWA following an A* path |
|---|---|---|
| A cup opening towards the robot, goal (9, 5) behind it | stuck at (5.6, 5.0), inside the cup | goal after 21.2 s |
| A 3 × 3 m room with its door at the back, goal (6.5, 5) inside | stuck at (4.6, 5.0), against the outside wall | goal after 22.0 s |

Inside the cup, every forward speed fails the braking check, and every turn lowers the heading score. Standing still scores best, so the robot stands still.

The standard fix is the one Lesson 11.4 ended with: **a global planner for the route, a local planner for the driving**. Plan a path with A* (Lesson 11.2) on a 10 cm grid, with the obstacles inflated by the robot's radius. Then give DWA a moving **carrot** instead of the goal: the point 1 m further along the path than the robot's projection onto it. Now the heading term pulls along the route, round the outside of the cup and in through the door.

Guidance has a price where there is no trap. On the 20 random fields, DWA following A* reaches the goal 19 times out of 20, with no collisions, but takes a median 26.7 s instead of 14.4 s. The grid path hugs the inflated obstacles while DWA's dist term keeps pulling away from them. Real navigation stacks blend the two with a path-following term in $G$, and replan the global path every second or so.

## 9. Moving obstacles

Six people (radius 0.3 m) walk up and down across the robot's route at 0.4–0.8 m/s. The robot drives from (1, 5) to (9, 5), 20 crowds (seed 1):

| Obstacles in the rollouts | Goal | Collision | Median time | Median closest approach |
|---|---|---|---|---|
| Frozen where they are now | 5 | **15** | 12.6 s | 0.13 m |
| Moved at their current velocity | 20 | 0 | 10.8 s | 0.10 m |

With seeds 2 and 3 (other crowds) the frozen version collides 15 and 11 times, the predicted one 0 and 2 times.

DWA's guarantee assumes the world holds still for the next 2 s. With people, it doesn't: an arc that passes just behind someone now passes right through them two seconds later. Predict each person at constant velocity, $p(t) = p_0 + u\,t$, and check the rollout pose at time $t$ against the person at time $t$. That removes most collisions, but not all. The braking check now assumes the people keep walking, and a robot that brakes still has someone walking into it. Real people also change their minds. So real systems use better predictions, add margins that grow with time, and replan every period. The realistic guarantee is **passive safety**: if a collision can't be avoided, the robot is standing still when it happens.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the DWA Lab](tool.html) (works on the course website). **Window**: the robot's rollouts beside its velocity space, showing the reachable window, the velocities it couldn't stop in time for and the scores; tune $\alpha$, $\beta$, $\gamma$ and drag the goal and the posts. **Deadlock**: a cup and a room trap DWA; switch on the A* path and its carrot. **Crowd**: people crossing, frozen or predicted in the rollouts.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Sampling the whole velocity space, not the window | The robot can't follow the chosen command; the checked arc isn't the one driven | Sample only the dynamic window |
| Forgetting the braking distance | Arcs that "end just before the wall" lead into it | Admissible: $v\,\Delta t + v^2 / 2a_v \le \text{dist}$ |
| Measuring dist to the colliding pose, not the last free one | Occasional scrapes at speed | Stop at the last pose before contact |
| Unscaled terms in $G$ | Weights that mean nothing; one term swamps the others | Scale each term to $[0, 1]$, cap dist |
| Too much heading | Stops in front of posts on the straight line | Lower $\alpha$, raise $\beta$ |
| Integrating with a forward Euler step and a big $\Delta t$ | Rollouts drift off the true arcs | Use the exact arc, or small substeps |
| Using DWA as the whole planner | Stuck in cups and in front of rooms | Follow a carrot on a global path |
| Treating people as static | Collisions with crossing pedestrians | Move them along their velocity in the rollouts |

---

## Check your understanding

<details>
<summary>1. Why does DWA search over velocities rather than over paths or directions?</summary>

The velocity space has two dimensions however cluttered the world is, and every point of it is an arc the robot can actually drive. Searching it directly bakes the robot's kinematics in: there is no path to smooth or track afterwards. Limiting the search to the dynamic window bakes in the dynamics too.

</details>

<details>
<summary>2. The robot drives at 0.8 m/s with $a_v = 1$ m/s² and $\Delta t = 0.1$ s. The rollout at its current velocity hits an obstacle after 0.35 m. Is the velocity admissible?</summary>

No. It needs $0.8 \times 0.1 + 0.8^2 / 2 = 0.08 + 0.32 = 0.40$ m to stop, and only has 0.35 m. The robot must pick a slower velocity or one that turns away. Slowing to the bottom of the window, 0.7 m/s, needs $0.07 + 0.245 = 0.315$ m, which fits if that arc hits no sooner.

</details>

<details>
<summary>3. In Section 6, switching off the braking check changed nothing. Why keep it?</summary>

Because the dist term only makes collisions unlikely, while the braking check makes them impossible (in a static world, with a correct model). The dist term is a preference that can be outweighed by heading and speed: with $\beta = 0$ and no check, 19 of 20 runs crashed. The check is a hard constraint that no weighting can override.

</details>

<details>
<summary>4. Why does DWA stall inside a cup, and why does a carrot on an A* path fix it?</summary>

To leave the cup the robot must turn away from the goal for a while. Every such turn lowers the heading term, and every arc towards the goal fails the braking check against the back wall, so $v = 0$ scores best. DWA only looks 2 s ahead, so it can't see that leaving pays off later. A global planner sees the whole map. Its path leads out of the cup first, and a carrot on that path makes "facing the carrot" score best, so the heading term pulls the robot along the route instead.

</details>

<details>
<summary>5. Even with people predicted, two of seed 3's runs ended in a collision. How can that happen when every chosen velocity passed the braking check?</summary>

The braking check proves the robot can stop before it reaches an obstacle. A person can still walk into a robot that has stopped. Also, the check is only as good as the prediction: a person who passes off the edge of the field and reappears on the other side, as in the sim, or who simply changes direction, isn't where the rollout expected. Against moving obstacles, DWA's guarantee weakens to "the robot won't drive into anything it predicted", and some collisions can only be avoided by moving out of the way, not by stopping.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/11-motion-planning/05-dynamic-window/sim/dwa_sim.py
```

It prints all five acts (about 1.5 minutes) and animates three panels:

- the robot crossing the field of posts, with its fan of rollouts: admissible, inadmissible and chosen
- the room: DWA alone stalls at the wall, DWA following A* drives round and in through the door
- people crossing, with their motion predicted in every rollout

Try:

```bash
# just the numbers
python modules/11-motion-planning/05-dynamic-window/sim/dwa_sim.py --headless

# other crowds in act 5
python modules/11-motion-planning/05-dynamic-window/sim/dwa_sim.py --seed 2
```

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/11-motion-planning/05-dynamic-window
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `motion_step` | One exact arc of the unicycle |
| 2 | `rollout` | Constant $(v, \omega)$ for $T$ seconds |
| 3 | `dynamic_window` | Velocities reachable in one period |
| 4 | `clearance` | Smallest gap between a path and the obstacles |
| 5 | `distance_to_collision` | Arc length to the last free pose |
| 6 | `heading_score` | $\pi$ minus the bearing error |
| 7 | `admissible` | Can it still stop in time? |
| 8 | `dwa_control` | Sample, check, score, choose |
| 9 | `run_dwa` | The control loop, with acceleration limits |
| 10 | `lookahead_goal` | A carrot on a global path |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- D. Fox, W. Burgard and S. Thrun, "The dynamic window approach to collision avoidance", *IEEE Robotics & Automation Magazine*, 1997.
- O. Brock and O. Khatib, "High-speed navigation using the global dynamic window approach", *IEEE ICRA*, 1999.
- M. Seder and I. Petrović, "Dynamic window based approach to mobile robot motion control in the presence of moving obstacles", *IEEE ICRA*, 2007.
- E. Marder-Eppstein et al., "The Office Marathon: robust navigation in an indoor office environment", *IEEE ICRA*, 2010.
- R. Siegwart, I. Nourbakhsh and D. Scaramuzza, *Introduction to Autonomous Mobile Robots*, 2nd ed., MIT Press, 2011, chapter 6.

**Previous:** [11.4 Potential fields and local minima](../04-potential-fields/) · **Next:** [12.1 The pinhole camera model and projection](../../12-perception/01-pinhole-camera/)
