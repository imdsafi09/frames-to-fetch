# 14.2 Moving the course's algorithms into ROS 2 nodes

Lesson 14.1 showed how ROS 2 connects programs. This lesson builds the programs: a real ROS 2 package, `robocourse`, in [`ros2_ws/src/robocourse`](https://github.com/imdsafi09/robotics-course/tree/main/modules/14-software/02-ros2-nodes/ros2_ws/src/robocourse). It turns algorithms from earlier lessons into nodes:
- wheel odometry from Lesson 8.3;
- A* from Lesson 11.2 on an occupancy grid;
- pure pursuit from Lesson 8.4.

A small simulator node stands in for the robot. A launch file starts the lot, a map file describes the room, and RViz's "2D Goal Pose" tool sends it somewhere.

Two things make this possible without ROS 2 on the machine:
- **The algorithms live in `core.py`, which imports no ROS at all.** It is tested with plain pytest like every other lesson.
- **The nodes run unchanged against [`sim/fake_ros.py`](sim/fake_ros.py).** This is a stand-in for the parts of `rclpy`, the message packages and `tf2_ros` that the nodes use, driven by simulated time. The simulation loads the package's real node files through it.

The package is written for ROS 2 Humble or newer and is meant to be built with `colcon` and run as it is. It has **not** been built or run with ROS 2 here: the machine this course was developed on doesn't have it. What has been run is every line of the nodes, against the stand-in, and the core's tests.

> **Learning objectives.** By the end of this lesson you can:
> - lay out a ROS 2 Python package: package.xml, setup.py, entry points, launch files and data files
> - separate an algorithm from its node, and say what belongs in each
> - convert between ROS messages and the course's numbers: quaternions, time stamps, occupancy grids, laser scans
> - write a node that subscribes, computes, publishes and broadcasts transforms, with the right time stamps
> - configure nodes with parameters and launch files
> - find integration bugs, and use recorded bags for testing and calibration

---

## 1. The package

```
ros2_ws/src/robocourse/
├── package.xml              name, version, dependencies (rclpy, nav_msgs, tf2_ros, ...)
├── setup.py                 the Python package, its data files, a console script per node
├── setup.cfg                where colcon installs the scripts
├── resource/robocourse      an empty marker that lets ROS find the package
├── launch/robot.launch.py   starts all the nodes, with arguments
├── maps/room.txt            the room, drawn in text
├── robocourse/
│   ├── core.py              the algorithms: no ROS
│   ├── sim_node.py          the robot: /cmd_vel in; /joint_states, /scan, /ground_truth out
│   ├── map_node.py          /map, once, for everyone
│   ├── odometry_node.py     /joint_states in; /odom and odom -> base_link out
│   ├── planner_node.py      /map, /goal_pose and TF in; /plan out
│   └── follower_node.py     /plan and TF in; /cmd_vel out
└── test/test_core.py        pytest on the core
```

`setup.py`'s `entry_points` turn each node's `main()` into an executable (`sim_node = robocourse.sim_node:main`). Its `data_files` copy the launch file, the map and `package.xml` to where ROS looks for them (`share/robocourse/...`). That is what lets `ros2 run robocourse planner_node` and `ros2 launch robocourse robot.launch.py` find them.

The simulation starts the system the way the launch file does, and sends three goals:

| Node | Subscribes to | Publishes |
|---|---|---|
| `sim` | /cmd_vel | /joint_states, /scan, /ground_truth |
| `map_server` | – | /map |
| `odometry` | /joint_states | /odom, /tf |
| `planner` | /goal_pose, /map, /tf | /plan |
| `follower` | /plan, /tf | /cmd_vel |

| Goal | Planned path | Time to reach | Off the goal: per odometry | In truth |
|---|---|---|---|---|
| (5.0, 1.0) | 6.36 m | 15.9 s | 9.8 cm | 3.5 cm |
| (5.6, 2.2) | 1.47 m | 4.2 s | 9.7 cm | 6.1 cm |
| (1.0, 3.4) | 6.14 m | 17.9 s | 9.4 cm | 16.9 cm |

The robot stops within the follower's 10 cm tolerance as odometry sees it. In truth the error grows from goal to goal. The simulated robot's wheels are not quite the size the software assumes (section 6), and with `map → odom` a fixed transform nothing corrects the drift. A localizer, as in Lessons 9 and 10, would publish `map → odom` and fix it.

## 2. Algorithms in the core, adapters in the nodes

| File | Lines of code | What it holds |
|---|---|---|
| `core.py` | 79 | the algorithms |
| `sim_node.py` | 97 | parameters, subscriptions, message conversion, calls into the core |
| `map_node.py` | 42 | the same |
| `odometry_node.py` | 53 | the same |
| `planner_node.py` | 62 | the same |
| `follower_node.py` | 48 | the same |

The nodes are mostly glue, and that is the point. Everything that can be wrong about the robot's behaviour is in `core.py`, which takes and returns plain numbers and arrays. It can be unit-tested in milliseconds, reused in a notebook, or moved to another framework. A node does three things: declare its parameters, translate messages to and from the core's numbers, and decide *when* to compute (on a message, or on a timer). The odometry node is the whole pattern in one callback:

```python
def on_joints(self, msg):                       # sensor_msgs/JointState
    t = core.stamp_to_sec(msg.header.stamp.sec, msg.header.stamp.nanosec)
    il, ir = msg.name.index("left_wheel_joint"), msg.name.index("right_wheel_joint")
    vl, vr = msg.velocity[il] * self.wr, msg.velocity[ir] * self.wr
    if self.last is not None and t > self.last:
        self.pose = core.diff_drive_odometry(self.pose, vl, vr, self.wb, t - self.last)
    self.last = t
    ...                                         # fill an Odometry and a TransformStamped
    odom.header.stamp = msg.header.stamp        # when the wheels were measured, not "now"
```

Look up joints by name, not position in the array. Integrate over the time between the *measurements*, not between callbacks. Stamp the output with the input's time, so that everything downstream can look up the transform for the right moment (Lesson 14.1, section 5).

## 3. Converting messages

These are the exercises. Each is small, and each is a classic source of bugs.

- **Orientation is a quaternion.** A planar heading $\theta$ is $(x, y, z, w) = (0, 0, \sin\tfrac\theta2, \cos\tfrac\theta2)$ (exercise 1), and reading it back takes `atan2` (exercise 2). Writing `rotation.z = theta` produces a message that looks plausible and is wrong.
- **Time is two integers.** `builtin_interfaces/Time` is `sec` and `nanosec`, with $0 \le$ `nanosec` $< 10^9$, even for negative times (exercise 3).
- **An occupancy grid is a flat array.** `nav_msgs/OccupancyGrid` stores the cell in column $i$, row $j$ at `data[i + j * width]`, with cell (0, 0) at `info.origin`, rows going up in $y$ (exercises 4–6). Values are −1 unknown, 0 free and 100 occupied. Before planning, grow the obstacles by the robot's radius, so that the planner can treat the robot as a point: the configuration space of Lesson 11.1 (exercise 7).
- **A laser scan is ranges and angles.** Range $k$ is at `angle_min + k * angle_increment`. Returns outside `[range_min, range_max]`, or infinite, are not obstacles (exercise 8).
- **Odometry integrates arcs** (exercise 9, from Lesson 8.3).

## 4. Launch files and parameters

Every tunable number is a **parameter**: declared in the node with a default (`self.declare_parameter("lookahead", 0.4)`), set from a launch file or the command line, and changeable at run time with `ros2 param set /follower lookahead 0.8`. The launch file passes them on:

```python
Node(package="robocourse", executable="follower_node", name="follower",
     parameters=[{"lookahead": LaunchConfiguration("lookahead"),
                  "speed": LaunchConfiguration("speed")}]),
```

so `ros2 launch robocourse robot.launch.py lookahead:=0.8` changes the follower without touching its code. The first goal again, with other settings:

| Lookahead | Speed | Time to reach | Furthest from the planned path |
|---|---|---|---|
| 0.2 m | 0.4 m/s | 15.7 s | 10.9 cm |
| 0.4 m | 0.4 m/s | 15.9 s | 14.6 cm |
| 0.8 m | 0.4 m/s | 16.6 s | 25.0 cm |
| 0.4 m | 0.2 m/s | 31.7 s | 14.8 cm |
| 0.4 m | 0.8 m/s | 8.3 s | 32.5 cm |

A short lookahead hugs the path; a long one, or a high speed, cuts the corners. Because the planner inflated the walls by the robot's 0.25 m radius, cutting a corner by 25–30 cm eats into that safety margin.

## 5. Integration bugs

Each node passes its own tests, and the robot can still fail to get there. Three bugs that live between the nodes, each tried on the first goal:

| Bug | Follower says | Truth: off the goal | First warning |
|---|---|---|---|
| none (the system as written) | goal reached | 0.04 m | – |
| the launch file forgets the `map → odom` static transform | – | 4.00 m | `[planner] where am I? "map" passed to lookupTransform argument does not exist.` |
| the planner starts 2 s late and subscribes to `/map` as `VOLATILE` | – | 4.00 m | `[planner] no map yet` |
| the follower reads the quaternion as (w, x, y, z) | **goal reached** | **4.04 m** | none |

The first two stop the robot and say why. The third is worse. With its heading wrong, the follower steers into a wall. The wheels keep turning, odometry keeps counting, and the follower reports the goal reached while the robot sits pressed against the wall, 4 m away. Each of these is in the wiring, not an algorithm: which transforms exist, which QoS two nodes agreed on, what order a message's fields are in. The tools that find them:
- `ros2 run tf2_tools view_frames` draws the TF tree, showing a missing link at once.
- `ros2 topic info /map --verbose` shows both ends' QoS.
- `ros2 node info /planner` lists what a node is connected to.
- **RViz** shows the map, the plan, the scan and the robot's frames together. A robot driving into a wall while its odometry glides on is obvious at a glance there, and invisible in a log.

## 6. Record and replay

`ros2 bag record /joint_states` saves a topic's messages with their times; `ros2 bag play` publishes them again later. The simulation records `/joint_states` from the drive in section 1 and plays it into a fresh odometry node. The simulated robot's wheels are really 0.0505 m in radius and 0.305 m apart, while the nodes assume 0.05 m and 0.30 m:

| Odometry node | `/odom` at the end | vs the original run | vs truth |
|---|---|---|---|
| same parameters (nominal geometry) | (1.090, 3.397) | 0.00 mm | 11.7 cm |
| calibrated: radius 0.0505 m, track 0.305 m | (1.124, 3.509) | 117 mm | **0.1 cm** |
| track 0.33 m (a worse guess) | (1.699, 4.627) | 1 372 mm | 125.6 cm |

Replayed with the same parameters, the node reproduces the original run exactly, so a recorded bag is a **regression test**: change the code, replay, compare. Replayed with the true geometry, the same data gives odometry within millimetres of the truth. A bag lets you calibrate, and compare guesses, without driving the robot again. Field robotics teams live on this: record once, debug many times.

## 7. Running it for real

With ROS 2 (Humble or newer) installed and sourced:

```bash
mkdir -p ~/ros2_ws/src
cp -r modules/14-software/02-ros2-nodes/ros2_ws/src/robocourse ~/ros2_ws/src/
cd ~/ros2_ws
# --symlink-install: edits to the .py files take effect without rebuilding
colcon build --symlink-install
source install/setup.bash
colcon test --packages-select robocourse && colcon test-result --verbose
ros2 launch robocourse robot.launch.py lookahead:=0.4
```

In another terminal, run `rviz2`. Set the fixed frame to `map`; add displays for `/map`, `/plan`, `/scan` and TF; then click a goal with **2D Goal Pose**. Or send one from the command line:

```bash
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
  "{header: {frame_id: map}, pose: {position: {x: 5.0, y: 1.0}, orientation: {w: 1.0}}}"
```

`ros2 node list`, `ros2 topic hz /odom`, `ros2 run tf2_ros tf2_echo map base_link` and `rqt_graph` show the system running. Replace `sim_node` with a real robot's drivers, or with Gazebo, and the rest doesn't change.

<!-- tool: tool.html height=740 -->
> **Interactive:** [Open the Node Lab](tool.html) (works on the course website). **Graph**: the package's nodes and topics; click one to see its code, its parameters and the messages it handles. **Run**: the whole system on the map; click to send goals, set the lookahead and speed, and watch the plan, the odometry and the truth. **Break it**: switch on one integration bug at a time and see what the robot does and what the log says.

---

## Common mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| The algorithm written inside the node's callbacks | Can't test it without ROS; can't reuse it | A ROS-free core; nodes only convert and wire |
| Writing `rotation.z = yaw` | Headings wrong except near zero | `(0, 0, sin(yaw/2), cos(yaw/2))` |
| Stamping outputs with `now()` instead of the input's stamp | Transforms looked up for the wrong time | Copy `msg.header.stamp` through |
| Indexing joint arrays by position | Wheels swapped when another driver orders them differently | `msg.name.index("left_wheel_joint")` |
| Forgetting a launch file entry (a static transform, a parameter) | "frame does not exist", or defaults silently used | Check with `view_frames` and `ros2 param list` |
| Data files not in `setup.py` | The node can't find its map or launch file after `colcon build` | `data_files` entries for `launch/` and `maps/` |
| Trusting odometry's "goal reached" | The robot is stuck while the software is happy | Watch the robot in RViz; compare with another sensor |
| Not recording | Every bug has to be reproduced on the robot | `ros2 bag record` the inputs of anything you debug |

---

## Check your understanding

<details>
<summary>1. Why keep diff_drive_odometry in core.py instead of inside OdometryNode.on_joints?</summary>

The calculation is the part that can be wrong, and it is easiest to test, reuse and read when it takes numbers and returns numbers. In `core.py` a test can call it with a known arc and check the answer, without starting ROS, creating messages or waiting for callbacks. The node is left with what genuinely belongs to ROS: unpacking `JointState`, looking up wheels by name, choosing time stamps, and filling `Odometry` and `TransformStamped`. If the course moved to another framework, only the nodes would change.

</details>

<details>
<summary>2. The odometry node stamps /odom with the JointState's stamp, not with self.get_clock().now(). What would go wrong otherwise?</summary>

The pose is where the robot was when the wheels were measured. Messages take time to arrive and callbacks may run late, so `now()` is always somewhat later. Stamping with it makes the transform claim the robot was there later than it was. Any node that looks up `odom → base_link` for a sensor's stamp then gets a slightly wrong pose, which is the smearing of Lesson 14.1. It would also make two runs of the same bag give different answers, because the callback timing differs.

</details>

<details>
<summary>3. An OccupancyGrid has width 60, resolution 0.1 m and origin (−3, −2). Which entry of data holds the point (0.25, 1.05)?</summary>

Column $i = \lfloor (0.25 + 3) / 0.1 \rfloor = 32$, row $j = \lfloor (1.05 + 2) / 0.1 \rfloor = 30$, so `data[32 + 30 * 60] = data[1832]`. (Row 0 is at the origin, the bottom of the map; images usually put row 0 at the top, which is why maps loaded from images get flipped.)

</details>

<details>
<summary>4. With the quaternion read in the wrong order, the follower said "goal reached" while the robot was 4 m away. How can odometry be so wrong, and how would you catch it?</summary>

The follower steered with a wrong heading and drove into a wall. The simulator stopped the robot, but the motors kept turning the wheels, and odometry only counts wheel rotation. It integrated a path the robot never drove, all the way to the goal. On a real robot, wheels slipping on a wall, a carpet or a ramp do the same. Catch it by comparing with a sensor that sees the world (a lidar scan that should move and doesn't), by watching the robot in RViz against the map, and by recording a bag to replay the moment.

</details>

<details>
<summary>5. How did the bag replace a calibration drive?</summary>

The bag holds the wheel encoders' readings from a run whose true path is known (here from the simulator's ground truth; on a real robot from a motion-capture system, a measured course, or a closed loop that ends where it started). Replaying it through the odometry node with different wheel radii and track widths shows which parameters reproduce the true path, here to within 0.1 cm with the right values. Searching that space takes seconds of replay instead of a drive per guess.

</details>

---

## Your turn

### 1. Run the simulation
```bash
python modules/14-software/02-ros2-nodes/sim/nodes_sim.py
```

It loads the package's nodes through `fake_ros`, prints all five acts (about 15 s) and then animates the drive to the three goals: the plans, the odometry and the truth, and the commands on `/cmd_vel`.

Try:

```bash
# just the numbers
python modules/14-software/02-ros2-nodes/sim/nodes_sim.py --headless

# other wheel slip
python modules/14-software/02-ros2-nodes/sim/nodes_sim.py --seed 2

# save the animation
python modules/14-software/02-ros2-nodes/sim/nodes_sim.py --save nodes.gif
```

Then change a node, a parameter or the map (`maps/room.txt` is plain text) and run it again. With ROS 2 installed, follow section 7 to run the same package for real.

### 2. Do the exercises
Fill in [`exercises.py`](exercises.py), then:

```bash
pytest modules/14-software/02-ros2-nodes
```

| # | Function | Concept |
|---|----------|---------|
| 1 | `yaw_to_quaternion` | A heading as a message wants it |
| 2 | `quaternion_to_yaw` | And back |
| 3 | `sec_to_stamp` | Time stamps |
| 4 | `grid_from_msg` | An occupancy grid from its flat array |
| 5 | `world_to_grid` | World to cell |
| 6 | `grid_to_world` | Cell to world |
| 7 | `inflate` | Room for the robot |
| 8 | `scan_to_points` | A laser scan as points |
| 9 | `diff_drive_odometry` | Odometry from the wheels |

Reference implementations are in [`solutions.py`](solutions.py); the package uses the same functions from its own [`core.py`](ros2_ws/src/robocourse/robocourse/core.py).

---

## Further reading

- The ROS 2 documentation, docs.ros.org, tutorials: "Creating a package", "Writing a simple publisher and subscriber (Python)", "Using parameters in a class (Python)", "Creating a launch file", "Using colcon to build packages", and "Recording and playing back data".
- REP 103 and REP 105 (units, axes and frames), ros.org/reps.
- The Nav2 documentation, docs.nav2.org: the production versions of this lesson's map server, planner and controller, and how they are configured.
- S. Macenski, T. Foote, B. Gerkey, C. Lalancette and W. Woodall, "Robot Operating System 2: design, architecture, and uses in the wild", *Science Robotics*, 7(66), 2022.

**Previous:** [14.1 ROS 2 concepts: nodes, topics, services, TF](../01-ros2-concepts/) · **Next:** [14.3 Multi-robot systems](../03-multi-robot/)
