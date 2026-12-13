# 15.1 Capstone: an autonomous mobile manipulator

Everything in this course comes together in one mission. A robot with wheels, a lidar, a camera on a mast and a three-joint arm is switched on in a flat it has never seen. It has to:

1. **explore and map the flat** with its lidar, keeping track of where it is as it goes;
2. **spot an object** on a table with its camera, on the way;
3. **return to its dock**;
4. **fetch the object**: plan to a spot beside the table, drive there, look again and reach for the object with its arm;
5. **report its transform tree**, the chain of frames that connects every measurement it made.

No step is new. What is new is that they all have to work *together*, and that the errors of each step become the inputs of the next. This lesson builds the whole system, then measures where the errors come from and what stops them adding up.

> **Learning objectives.** By the end of this lesson you can:
> - put mapping, localization, exploration, planning, control, perception and manipulation together into one mission
> - keep a map and a pose consistent by matching each scan against the map built so far
> - explore an unknown space by driving to frontiers
> - turn a camera detection into a 3D point in any frame through the transform tree
> - choose where a mobile base should stand so that its arm can reach, and plan the arm's move
> - work out an error budget, and design the system so that errors don't add up
> - test a whole system against the things that go wrong in practice

---

## 1. The robot and the mission

| Part | What it is | Lesson |
|---|---|---|
| Base | Differential drive, radius 0.2 m, wheel encoders | 8.1, 8.3 |
| Lidar | 120 beams all round, 6 m range, 1 cm noise, 0.2 m above the floor | 9.1 |
| Camera | 640 × 480 with depth, on a 1 m mast, pitched down 25° | 12.1, 12.4 |
| Arm | A yaw joint and two pitch joints, links of 0.35 m, at 0.4 m on the front of the base | 2.2, 3.1 |
| Map | Log-odds occupancy grid, 5 cm cells | 10.1 |
| Localization | Odometry corrected by matching each scan against the map | 8.3, 10.2 |
| Exploration | Drive to the nearest frontier, found by breadth-first search | 11.2 |
| Path following | Pure pursuit | 8.4 |
| Arm control | Analytic inverse kinematics, quintic joint moves | 3.1, 7.1 |
| Frames | A transform tree: map, odom, base_link, sensors and arm | 1.5, 14.1 |

The wheels are slightly different from what the software assumes: the left wheel is 0.4 % bigger and the track is 1 % wider, as on a real robot that hasn't been calibrated (Lesson 8.3). The wheels also slip a little. When the base touches something, its bumper stops the motors.

The flat is two rooms joined by two doors. Six pieces of furniture stand in it, and the object sits on a table in the right-hand room. The robot starts at its dock in the left-hand room. Here is seed 0, phase by phase:

| Phase | Ends at | What happened |
|---|---|---|
| Explore | 41.1 s | 13.5 m driven; 98 % of the floor mapped, 0.5 % of wall cells misplaced. The object was first seen at 12.5 s; 19 sightings place it 31 mm from the truth |
| Back to the dock | 56.5 s | Localization was 2.6 cm and 0.22° off at the end of exploration |
| Drive to the standoff | 75.8 s | 5.53 m in 19.3 s to (5.64, 3.35), facing −30° |
| Look again, then reach | 79.3 s | $q$ = (−3.0°, 78.1°, −93.2°); the gripper ends **1.6 mm** from the object |

---

## 2. Mapping while localizing

A map needs poses: each scan is drawn into the grid from where the robot was (Lesson 10.1). Poses from odometry alone drift, and every scan drawn from a wrong pose puts walls in the wrong place. A map built that way is smeared and doubled, and planning on it fails.

The fix is to use the map itself. Before a new scan goes into the map, it is first **matched against the map built so far**. Take the pose that odometry predicts, try poses around it, and keep the one where the scan's points land best on walls already in the map:

$$\hat x = \arg\max_{x \in \text{window}} \sum_k F\big(T(x)\, p_k\big),$$

with $p_k$ the scan's points in the robot's frame, $T(x)$ the robot's pose, and $F$ a **likelihood field**: 1 on occupied cells, falling off to zero a couple of cells away. The falloff gives the search a slope to climb when a pose is almost right. This is **correlative scan matching**: a brute-force search over a small window, here ±10 cm and ±2° in steps of 2.5 cm and 0.5°. It is simple, robust, and fast enough when vectorized. Lesson 10.2's ICP would do the same job with a local optimization.

Then the scan goes into the map from the corrected pose. With 6 runs:

| Localization | Pose error after exploring (median, worst) | Floor mapped | Wall cells misplaced |
|---|---|---|---|
| Scan matching | 4.3 cm, 4.6 cm | 98 % | 1.5 % |
| Odometry only | 23.5 cm, 81.4 cm | 92 % | 58.4 % |

With odometry alone more than half the wall cells end up in the wrong place. Mapping and localization depend on each other, which is why the combination is called SLAM. Matching against your own map is the simplest way to do both. It has no loop closure (Lesson 10.4), so over a much bigger building its small errors would still add up.

---

## 3. Exploring

The robot has no map to plan on at the start, so it needs a rule for where to go next. A **frontier** is a free cell next to an unknown one: the edge of what has been seen. Driving to a frontier always reveals something new.

Every 2 s the robot plans again:
1. make a coarser planning grid (10 cm). A cell is occupied if anything in it is, free if all of it is known free, and unknown otherwise;
2. **inflate** the occupied cells by 0.35 m: the robot's radius plus a margin (Lesson 11.1's configuration space);
3. breadth-first search from the robot over the free, uninflated cells (Lesson 11.2). The first frontier the search reaches with at least two frontier neighbours is the nearest one worth visiting;
4. shorten the path by line-of-sight shortcuts and follow it with pure pursuit (Lesson 8.4).

When no frontier is left, the flat is explored. Here that takes 30–60 s.

Two details mattered more than expected while building this:
- **Pure pursuit must aim at a point along the path, not at a vertex.** The first version picked "the first vertex at least a lookahead away", which can be the vertex just behind the robot. The robot then spun on the spot for minutes.
- **The bumper must stop the wheels.** In the first version the wheels kept spinning against an obstacle. Odometry counted motion that never happened, scan matching was dragged off by 50°, and the map was ruined within a minute. Now a bump stops the motors, the robot backs off 8 cm, and it plans again.

Neither shows up in a test of one component on its own. Both show up at once in the whole system.

---

## 4. Seeing the object, and the transform tree

The detector gives the object's pixel $(u, v)$ and its depth $z$. Back-projecting through the camera's intrinsics (Lesson 12.1) gives the point in the camera's optical frame:

$$p_\text{cam} = z\, K^{-1} \begin{bmatrix} u \\ v \\ 1 \end{bmatrix}.$$

To put it in the map, chain the transforms from the camera up to the map (Lessons 1.5 and 14.1):

$$p_\text{map} = T_\text{map,odom}\; T_\text{odom,base}\; T_\text{base,camera}\; p_\text{cam}.$$

Each link comes from a different source. Here is the whole tree at the grasp, each frame relative to its parent:

```
map
└─ odom                  (-0.975, +1.452, 0)     -19.5° about z     scan matching
    └─ base_link         (+5.602, +4.035, 0)     -12.4° about z     wheel odometry
        └─ laser         (+0.100,  0,    +0.200)                    static
        └─ camera_link   (-0.050,  0,    +1.000)  +25.0° about y    static (calibration)
            └─ camera_optical    120° about (-1,1,-1)/√3                    static (REP 103)
        └─ arm_base      (+0.150,  0,    +0.400)                    static
            └─ shoulder                             -3.0° about z    joint q1
                └─ upper_arm                       -78.1° about y    joint q2
                    └─ forearm   (+0.350, 0, 0)    +93.2° about y    joint q3
                        └─ gripper (+0.350, 0, 0)                    static
└─ object                (+6.118, +3.075, +0.652)                   detected
```

The `map → odom` link is 1.75 m and 20° long. That is how far the odometry frame has drifted in 79 s of wheel slip and wrong wheel sizes, and scan matching has been correcting it all along. In the robot's own belief, the gripper and the object are 3.8 mm apart. In truth the gap is 1.6 mm, for a reason the next sections explain.

---

## 5. Where to stand, and how to reach

The base must stop somewhere its arm can reach from. The software tries 24 places on a circle around the object, each facing it. It keeps those that are free in the inflated map and picks the one breadth-first search reaches first. The radius of that circle is a design decision:

| Distance from the object | Free places of 24 | Reach needed | Reachable | Object in the image |
|---|---|---|---|---|
| 0.35 m | 0 | 0.32 m | yes | yes (row 385 of 480) |
| 0.45 m | 1 | 0.39 m | yes | yes (row 328) |
| **0.55 m** | **5** | **0.47 m** | **yes** | **yes (row 286)** |
| 0.70 m | 9 | 0.60 m | yes | yes (row 240) |
| 0.85 m | 16 | 0.74 m | no | yes (row 207) |

Too close and the base doesn't fit beside the table. Too far and the arm, 0.70 m long, can't reach the point 8 cm above the object that it approaches from. 0.55 m leaves a choice of places and a comfortable reach.

The arm's inverse kinematics is Lesson 3.1's two-link solution, turned to face the target by the yaw joint:

$$q_1 = \operatorname{atan2}(y, x), \qquad r = \sqrt{x^2 + y^2}, \qquad \cos q_3 = \frac{r^2 + z^2 - l_1^2 - l_2^2}{2 l_1 l_2},$$
$$q_2 = \operatorname{atan2}(z, r) - \operatorname{atan2}(l_2 \sin q_3,\; l_1 + l_2 \cos q_3),$$

taking $q_3 \le 0$ so that the elbow points up, away from the table. The arm moves from its stowed pose to 8 cm above the object in 2 s, then down onto it in 1 s. Each move is a quintic (Lesson 7.1), $q(t) = q_0 + (q_1 - q_0)(10\tau^3 - 15\tau^4 + 6\tau^5)$ with $\tau = t/T$, so it starts and stops with no jerk on the payload.

---

## 6. The error budget

The arm needs the object's position in **its own** frame. There are three ways to get it at the standoff, each with a different chain of transforms:

| Object in the arm's frame from | Chain | Error: median | Worst | Grasped (within 2 cm) |
|---|---|---|---|---|
| Odometry pose + map estimate | map → odom pose⁻¹ → base | 477.9 mm | 619.0 mm | 0 of 6 |
| Scan-matched pose + map estimate | map → estimated pose⁻¹ → base | 14.9 mm | 30.7 mm | 4 of 6 |
| Look again from the standoff | base → camera → object | **2.2 mm** | **5.2 mm** | **6 of 6** |

Going through the map collects every error on the way:
- the error of the pose the robot had *when it saw the object*. A heading error $\delta\theta$ at a distance $d$ moves the object sideways by $d\,\delta\theta$: 0.3° at 2 m is 1 cm;
- the camera's depth error at that distance, which grows like $z^2$ (Lesson 12.4);
- the error of the pose the robot has *now*.

Looking again from the standoff replaces all of that with two static transforms and a short-range measurement. The localization error drops out completely, because the object is measured relative to the robot. This is the most important design rule in the lesson: **measure the target relative to the thing that acts on it, as late and as close as you can.** The map is for getting there. It is not for the last centimetre.

---

## 7. Robustness

The whole mission, 6 runs for each of five conditions:

| Condition | Missions completed | Grasped | Grasp error (median) | Time (median) | Replans |
|---|---|---|---|---|---|
| Nominal | 6 of 6 | 6 | 2.2 mm | 76 s | 0 |
| No scan matching | 1 of 6 | 1 | 2.5 mm | 81 s | 5 |
| Camera mount 2° off its calibration | 6 of 6 | **0** | **24.6 mm** | 76 s | 0 |
| Object moved 20 cm after it was seen | 6 of 6 | 6 | 1.4 mm | 76 s | 0 |
| A door closed after the robot planned through it | 6 of 6 | 6 | 2.2 mm | 82 s | 6 |

- **A camera mount 2° off** is the dangerous one. Every mission "completes", and every grasp misses by about 2.5 cm, because the second look trusts $T_\text{base,camera}$, which is now wrong. No other check catches it. That is why camera-to-base calibration (Lessons 1.5 and 12.2) is part of building a robot, not an optional extra.
- **A moved object** is found again by the second look, and the arm's yaw joint reaches it without moving the base.
- **A closed door** is seen by the lidar on the way. The map flips those cells to occupied after a few scans (the clamped log-odds of Lesson 10.1 at work). The path check finds the plan blocked, and the planner goes round by the other door.
- **Without scan matching**, the map smears and the robot's belief drifts away from the truth. It completes the mission only when it is lucky. When it does get there, the second look still grasps accurately, which is the error budget's point again.

---

## 8. Building it for real

The parts map onto standard ROS 2 packages:

| Here | ROS 2 |
|---|---|
| Log-odds mapping with correlative scan matching | `slam_toolbox` (which adds loop closure and a pose graph, Lesson 10.4) |
| Frontier exploration | `explore_lite` / `m-explore` |
| Inflated grid, BFS, pure pursuit | Nav2: costmaps, the Smac or NavFn planner, the Regulated Pure Pursuit controller |
| Detector + depth back-projection | A detector node and `depth_image_proc` |
| The transform tree | `tf2`, `robot_state_publisher` with a URDF of the base and arm |
| Arm IK and quintic moves | MoveIt 2 (numerical IK, collision checking, time-parameterized trajectories) |
| Mission logic | A behaviour tree (Nav2's) or a small state machine node |

Lesson 14.2 showed how to wrap algorithms like these in nodes. This lesson's simulation keeps them in one Python file so the whole system fits on a page. It also leaves out some things a real system needs:
- **arm collision checking:** the elbow-up solution and the pre-grasp point keep the arm clear of the table here, but in general that has to be checked;
- **a gripper and grasp planning;**
- **loop closure;**
- **recovering from a failed grasp.**

---

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Mission Lab](tool.html) (works on the course website). **Mission**: the whole mission live in the flat: the map growing scan by scan, frontiers, the object's sightings, the drive to the standoff and the reach. Switch scan matching off, put the camera mount off its calibration, move the object or close a door. **Reach**: drag the base around the table and see the arm's inverse kinematics, the reach limit and the error from aiming through the map. **Tree**: the transform tree; pick any two frames to see the chain between them and the transform it multiplies out to.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---|---|---|
| Building the map from raw odometry | Doubled, smeared walls; plans through walls | Match each scan against the map first |
| Wheels that keep spinning against an obstacle | Odometry and scan matching dragged away; the map ruined | Stall on bump, back off, replan |
| Pure pursuit aiming at path vertices | The robot spins in place near a corner | Aim at a point a lookahead further along the path |
| Too little inflation | Bumps on door frames and table corners | Robot radius plus a margin for control error |
| Aiming the arm through the map | Grasp errors of centimetres | Look again from the standoff; measure relative to the arm |
| Trusting the camera's extrinsic calibration blindly | The mission "succeeds" and the gripper misses every time | Calibrate camera to base; check with a known target |
| Standing too close or too far | No free place to stand, or an unreachable target | Choose the standoff from the arm's workspace and the inflated map |
| Testing components only one at a time | Everything passes its tests; the mission fails | Run the whole mission, many times, with things going wrong |

---

## Check your understanding

<details>
<summary>1. Why does matching each scan against the map built so far keep the map consistent, when the scans themselves are only as good as the poses they are drawn from?</summary>

Each scan's walls must line up with walls the robot has already seen. If odometry has drifted a few centimetres, the scan's points land beside the walls in the map and score lower. The pose that puts them back on the walls scores best. So each pose is corrected relative to the map before the scan is added, and the map grows consistently with itself. What it can't fix is slow drift over a long loop, where the robot comes back to an area mapped long ago with a pose error bigger than the search window. That needs loop closure.

</details>

<details>
<summary>2. The robot saw the object from 2 m with a heading error of 0.3°. How far off is the object's position in the map from that alone, and why does that matter less after looking again?</summary>

About $2 \times 0.3 \times \pi/180 = 0.010$ m, so 1 cm sideways. Looking again from 0.55 m measures the object relative to the camera, and so to the arm, through static transforms only. The robot's heading error no longer enters at all, and the depth error is also smaller at the shorter range.

</details>

<details>
<summary>3. Write the chain of transforms that takes the detected point from the camera into the arm's frame at the standoff. Which of them can change while the robot is running?</summary>

$p_\text{arm} = T_\text{arm,base}\, T_\text{base,camera}\, p_\text{cam}$, with $T_\text{arm,base} = T_\text{base,arm}^{-1}$. Both are static: they come from the robot's design and calibration. None of the transforms that change while the robot runs (map → odom, odom → base_link) appear in it, which is exactly why this route is so accurate. Through the map the chain would be $T_\text{arm,base}\, T_\text{base,map}\, T_\text{map,base}^\text{then}\, T_\text{base,camera}\, p_\text{cam}$, which uses the robot's pose twice: now and when it saw the object.

</details>

<details>
<summary>4. With the camera mount 2° off, every mission completed and every grasp missed. How could the robot have noticed?</summary>

Several ways:
- Compare the second look with the map estimate. A consistent offset in the same direction run after run points at a calibration error, not at noise.
- Touch the table with the gripper at a point whose height is known, and compare it with where the camera says the table is.
- Look at a calibration target fixed to the base or the arm (hand–eye calibration).
- Check that the floor, seen in the depth image, comes out flat and at height zero in base_link. A pitch error tilts it by exactly the error.

</details>

<details>
<summary>5. Exploration picks the nearest frontier. What could go wrong with that rule in a bigger building, and what would you change?</summary>

The nearest frontier is often small: a corner behind a chair, a gap under a shelf. The robot can zigzag between small frontiers on opposite sides of itself, or keep returning to one it can't actually reach. Better rules weigh a frontier's size, which approximates the information gained, against the travel cost to reach it. They also blacklist frontiers that keep failing (the simulation does this too), and stop when the remaining frontiers are too small to matter.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/15-capstone/01-mobile-manipulator/sim/mission_sim.py
```

It prints all five acts (about a minute) and then animates the mission: the map growing, the true and estimated paths, the planned path, and a side view of the arm reaching onto the table.

Try:

```bash
# just the numbers
python modules/15-capstone/01-mobile-manipulator/sim/mission_sim.py --headless

# another seed, and fewer runs per condition (faster)
python modules/15-capstone/01-mobile-manipulator/sim/mission_sim.py --seed 2 --runs 3

# save the animation
python modules/15-capstone/01-mobile-manipulator/sim/mission_sim.py --save mission.gif
```

Then make it your own:
- move the table or the object;
- add a third room;
- give the lidar fewer beams;
- make the wheels worse;
- choose the standoff by the arm's manipulability (Lesson 4.2) instead of by distance;
- add loop closure.

Every one of these changes something downstream. That is the point.

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/15-capstone/01-mobile-manipulator
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `ray_cells` | The cells a lidar beam passes through |
| 2 | `update_log_odds` | One scan into the map |
| 3 | `match_score` | How well a scan fits the map |
| 4 | `correlative_match` | Correcting odometry with the map |
| 5 | `frontier_mask` | Where to explore next |
| 6 | `backproject` | A pixel and its depth back into 3D |
| 7 | `pose_matrix` | A transform from a position and roll, pitch, yaw |
| 8 | `standoff_candidates` | Where the base could stop |
| 9 | `arm_fk` | Where the gripper is |
| 10 | `arm_ik` | How to put it on the object |
| 11 | `quintic` | A smooth joint move |

Reference implementations are in [`solutions.py`](solutions.py).

---

## Further reading

- S. Thrun, W. Burgard and D. Fox, *Probabilistic Robotics*, MIT Press, 2005: chapters 6 (the beam and likelihood-field models), 9 (occupancy grids) and 17 (exploration).
- E. Olson, "Real-time correlative scan matching", ICRA 2009.
- B. Yamauchi, "A frontier-based approach for autonomous exploration", CIRA 1997.
- S. Macenski and I. Jambrecic, "SLAM Toolbox: SLAM for the dynamic world", *Journal of Open Source Software*, 6(61), 2021; and the Nav2 and MoveIt 2 documentation (docs.nav2.org, moveit.picknik.ai).
- K. M. Lynch and F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Cambridge University Press, 2017, chapter 13 (wheeled mobile robots and mobile manipulation).

**Previous:** [14.3 Multi-robot systems](../../14-software/03-multi-robot/) · **Next:** that's the course. Go back to the [syllabus](../../../SYLLABUS.md) and pick something to build.
